// src/kernels/cpu/mxfp4_avx2.cpp - MXFP4 multi-token expert rows in AVX2 (mxfp4_avx2_rows.inc) + AVX-VNNI dispatch.
#include "basalt/kernels/cpu/mxfp4_avx2.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <immintrin.h>

#include <bit>
#include <cmath>
#include <cstring>

#include "basalt/kernels/cpu/expert_layout.hpp"

#define BASALT_MXFP4_VNNI 0
#define BASALT_MXFP4_EXPORT(name) name##_base
#include "mxfp4_avx2_rows.inc"

namespace basalt::kernels::cpu {

bool mxfp4_256_fits(int n_embd, int n_ff) noexcept {
    return n_embd > 0 && n_ff > 0 && n_embd % (2 * QK_MXFP4) == 0 && n_ff % (2 * QK_MXFP4) == 0 && n_embd <= kMaxN &&
           n_ff <= kMaxN;
}

void mxfp4_256_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                       const void* const* act, int nt, float* const* ff, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    static const bool vnni = cpu_avxvnni_ok();
    if (vnni) mxfp4_256_gu_rows_vnni(blob, gu_row, up_off, n, glu, act, nt, ff, r0, r1);
    else mxfp4_256_gu_rows_base(blob, gu_row, up_off, n, glu, act, nt, ff, r0, r1);
}

void mxfp4_256_down_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                         int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    static const bool vnni = cpu_avxvnni_ok();
    if (vnni) mxfp4_256_down_rows_vnni(w, row_bytes, n, act, nt, out, r0, r1);
    else mxfp4_256_down_rows_base(w, row_bytes, n, act, nt, out, r0, r1);
}

// Column-major sparse W_down. Keep the AVX-512 order of FP32 FMAs within a group and across its half-scales.
// Each pass uses at most eight YMM group sums. Accumulators between groups live in L1.
namespace {
constexpr int kMaxGroups = kMaxN / 32;

inline __m256 e8m0_half_8(const uint8_t* p) {
    const __m256i e = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) p));
    const __m256i normal = _mm256_slli_epi32(_mm256_sub_epi32(e, _mm256_set1_epi32(1)), 23);
    const __m256i sub_m = _mm256_cmpgt_epi32(_mm256_set1_epi32(2), e);
    if (_mm256_testz_si256(sub_m, sub_m)) [[likely]] return _mm256_castsi256_ps(normal);
    const __m256i sub = _mm256_sllv_epi32(_mm256_set1_epi32(0x00200000), e);
    return _mm256_castsi256_ps(_mm256_blendv_epi8(normal, sub, sub_m));
}

// The 8 int8 weights of rows [8v, 8v + 8) of a pass, as floats: from the pass's decoded bytes `wi8` (lane v of 16 bytes
// per 128-bit register) in the order the AVX-512 rows convert them.
inline __m256 cvt8(__m128i wi8, int half) {
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(half ? _mm_srli_si128(wi8, 8) : wi8));
}

template <int NT>
int active_groups(const float* const* ff, int n_groups, uint32_t* masks, int* active_cg) {
    const __m256 z = _mm256_setzero_ps();
    int n_active = 0;
    for (int cg = 0; cg < n_groups; ++cg) {
        uint32_t mask = 0;
        for (int t = 0; t < NT; ++t) {
            const float* fp = ff[t] + cg * 32;
            for (int q = 0; q < 4; ++q)
                mask |= (uint32_t) _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(fp + 8 * q), z, _CMP_NEQ_UQ)) << (8 * q);
        }
        if (mask != 0) {
            masks[n_active] = mask;
            active_cg[n_active] = cg;
            ++n_active;
        }
    }
    return n_active;
}

// The halved E4M3 scales of 8 rows of an NVFP4 matrix (mxfp4_avx512.cpp's decode_ue4m3_half_16). `normal`: none of them is
// subnormal (ue4m3_normal), which a loop over many rows asks once.
inline __m256 ue4m3_half_8(const uint8_t* p, bool normal) {
    const __m256i v = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) p));
    const __m256 s = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_slli_epi32(v, 20), _mm256_set1_epi32(119 << 23)));
    if (normal) [[likely]] return s;
    const __m256i sub_m = _mm256_cmpgt_epi32(_mm256_set1_epi32(8), v);
    return _mm256_blendv_ps(s, _mm256_mul_ps(_mm256_cvtepi32_ps(v), _mm256_set1_ps(1.0f / 1024.0f)), _mm256_castsi256_ps(sub_m));
}
template <int N>
inline bool ue4m3_normal(const uint8_t* p) {
    __m128i least = _mm_loadu_si128((const __m128i*) p);
    for (int i = 16; i < N; i += 16) least = _mm_min_epu8(least, _mm_loadu_si128((const __m128i*) (p + i)));
    return _mm_movemask_epi8(_mm_cmpeq_epi8(_mm_max_epu8(least, _mm_set1_epi8(8)), least)) == 0xffff;
}

// NV: an NVFP4 matrix (nvfp4_permute_down_colmajor), whose groups have a scale a row for each half of their columns, and its scale `sd`.
template <int NT, int RP, bool NV>
void rows(const uint8_t* w, int n_embd, int n_ff, float sd, const float* const* ff, float* const* out, int r0, int r1) {
    static_assert(RP == 16 || RP == 32 || RP == 64);
    constexpr int V = RP / 8;
    static_assert(NT * V <= 8);
    const int n_groups = n_ff / 32;
    constexpr int kHalves = NV ? 2 : 1;   // the group's scales a row
    const size_t group_bytes = (size_t) n_embd * (16u + kHalves);
    const size_t col_stride = (size_t) (n_embd >> 1);
    const __m128i values = _mm_loadu_si128((const __m128i*) kvalues_mxfp4);
    const __m128i m4b = _mm_set1_epi8(0x0f);
    const __m256 z = _mm256_setzero_ps();

    uint32_t masks[kMaxGroups];
    int active_cg[kMaxGroups];
    const int n_active = active_groups<NT>(ff, n_groups, masks, active_cg);

    constexpr int kPfAhead = 2;
    for (int r_base = r0; r_base < r1; r_base += 64) {
        const size_t ch_byte = (size_t) (r_base >> 6) * 32u;
        const auto pf_group = [&](int idx) {
            const uint8_t* pg = w + (size_t) active_cg[idx] * group_bytes;
            for (int h = 0; h < kHalves; ++h) _mm_prefetch((const char*) (pg + (size_t) (h * n_embd + r_base)), _MM_HINT_T0);
            const uint8_t* pcols = pg + (size_t) n_embd * kHalves + ch_byte;
            uint32_t pm = masks[idx];
            while (pm) {
                const int pj = std::countr_zero(pm);
                pm &= pm - 1;
                _mm_prefetch((const char*) (pcols + (size_t) pj * col_stride), _MM_HINT_T0);
            }
        };
        for (int p = 0; p < 64; p += RP) {
            // rows r_base + p ..: the low nibbles of the column's bytes p.. for the first 32 rows, the high ones of
            // bytes p - 32.. for the last 32
            const int b0 = p & 31, hi_half = p >= 32;
            alignas(32) float acc[NT][RP];
            for (int t = 0; t < NT; ++t)
                for (int v = 0; v < V; ++v) _mm256_store_ps(acc[t] + 8 * v, z);
            if (p == 0) {
                const int prime = n_active < kPfAhead ? n_active : kPfAhead;
                for (int pi = 0; pi < prime; ++pi) pf_group(pi);
            }
            for (int ai = 0; ai < n_active; ++ai) {
                if (p == 0 && ai + kPfAhead < n_active) pf_group(ai + kPfAhead);
                const int cg = active_cg[ai];
                const uint8_t* g_ptr = w + (size_t) cg * group_bytes;
                const uint8_t* cols = g_ptr + (size_t) n_embd * kHalves + ch_byte;
                for (int half = 0; half < kHalves; ++half) {
                    uint32_t mask = !NV ? masks[ai] : half ? masks[ai] & 0xffff0000u : masks[ai] & 0xffffu;
                    if (mask == 0) continue;
                    __m256 g[NT][V];
                    for (int t = 0; t < NT; ++t)
                        for (int v = 0; v < V; ++v) g[t][v] = z;
                    while (mask) {
                        const int j = std::countr_zero(mask);
                        mask &= mask - 1;
                        const uint8_t* cp = cols + (size_t) j * col_stride;
                        const int col = cg * 32 + j;
                        __m256 a[NT];
                        for (int t = 0; t < NT; ++t) a[t] = _mm256_set1_ps(ff[t][col]);
                        if constexpr (RP == 64) {
                            const __m128i q0 = _mm_loadu_si128((const __m128i*) cp);
                            const __m128i q1 = _mm_loadu_si128((const __m128i*) (cp + 16));
                            const __m128i wq[4] = {
                                _mm_shuffle_epi8(values, _mm_and_si128(q0, m4b)),
                                _mm_shuffle_epi8(values, _mm_and_si128(q1, m4b)),
                                _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(q0, 4), m4b)),
                                _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(q1, 4), m4b))};
                            // Constant indices let the compiler keep all eight group sums in registers.
                            static_assert(NT == 1);
                            const auto add = [&](int v) {
                                const __m256 wv = cvt8(wq[v >> 1], v & 1);
                                g[0][v] = _mm256_fmadd_ps(wv, a[0], g[0][v]);
                            };
                            add(0); add(1); add(2); add(3);
                            add(4); add(5); add(6); add(7);
                        } else {
                            const __m128i q = _mm_loadu_si128((const __m128i*) (cp + b0));
                            __m128i nib = hi_half ? _mm_srli_epi16(q, 4) : q;
                            const __m128i w0 = _mm_shuffle_epi8(values, _mm_and_si128(nib, m4b));
                            __m128i w1 = w0;
                            if constexpr (RP == 32) {
                                const __m128i q1 = _mm_loadu_si128((const __m128i*) (cp + b0 + 16));
                                nib = hi_half ? _mm_srli_epi16(q1, 4) : q1;
                                w1 = _mm_shuffle_epi8(values, _mm_and_si128(nib, m4b));
                            }
                            for (int v = 0; v < V; ++v) {
                                const __m256 wv = cvt8(v < 2 ? w0 : w1, v & 1);
                                for (int t = 0; t < NT; ++t) g[t][v] = _mm256_fmadd_ps(wv, a[t], g[t][v]);
                            }
                        }
                    }
                    const uint8_t* sc = g_ptr + (size_t) (half * n_embd + r_base + p);
                    const bool normal = !NV || ue4m3_normal<RP>(sc);
                    for (int v = 0; v < V; ++v) {
                        const __m256 s = NV ? ue4m3_half_8(sc + 8 * v, normal) : e8m0_half_8(sc + 8 * v);
                        for (int t = 0; t < NT; ++t)
                            _mm256_store_ps(acc[t] + 8 * v, _mm256_fmadd_ps(g[t][v], s, _mm256_load_ps(acc[t] + 8 * v)));
                    }
                }
            }
            for (int t = 0; t < NT; ++t) {
                float* dst = out[t] + r_base + p;
                for (int v = 0; v < V; ++v) {
                    const __m256 y = _mm256_load_ps(acc[t] + 8 * v);
                    _mm256_storeu_ps(dst + 8 * v, NV ? _mm256_mul_ps(y, _mm256_set1_ps(sd)) : y);
                }
            }
        }
    }
}

template <bool NV>
void sparse_rows(const uint8_t* w_colmajor, int n_embd, int n_ff, float sd, const float* const* ff, int nt, float* const* out,
                 int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    for (int t = 0; t < nt; t += 4) {
        switch (nt - t) {
            case 1: rows<1, 64, NV>(w_colmajor, n_embd, n_ff, sd, ff + t, out + t, r0, r1); break;
            case 2: rows<2, 32, NV>(w_colmajor, n_embd, n_ff, sd, ff + t, out + t, r0, r1); break;
            case 3: rows<3, 16, NV>(w_colmajor, n_embd, n_ff, sd, ff + t, out + t, r0, r1); break;
            default: rows<4, 16, NV>(w_colmajor, n_embd, n_ff, sd, ff + t, out + t, r0, r1); break;
        }
    }
}
}  // namespace

void mxfp4_256_sparse_down_rows(const uint8_t* w_colmajor, int n_embd, int n_ff, const float* const* ff, int nt,
                                float* const* out, int r0, int r1) {
    sparse_rows<false>(w_colmajor, n_embd, n_ff, 1.f, ff, nt, out, r0, r1);
}
void nvfp4_256_sparse_down_rows(const uint8_t* w_colmajor, int n_embd, int n_ff, float sd, const float* const* ff, int nt,
                                float* const* out, int r0, int r1) {
    sparse_rows<true>(w_colmajor, n_embd, n_ff, sd, ff, nt, out, r0, r1);
}

}  // namespace basalt::kernels::cpu
