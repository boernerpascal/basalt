// src/prefill/moe_fp4_gemm.cuh - the grouped NVFP4 expert GEMM kernels of moe_fp4.cu: the 128-row and 256-row
// tiles and the tails kernel.
#pragma once

#include "moe_fp4_common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::prefill::fp4 {
namespace {
struct GemmArgs {
    const uint8_t* blob[kMaxExperts];
    size_t w_off;
    int w_cols, half;
    const uint8_t* a4;        // tiles, or (GATHER) the token codes
    const uint8_t* a4s;       // GATHER: the token sub-block scales
    const float* gs;
    const int32_t* bounds;
    const int32_t* tile_off;
    const int32_t* ids;       // GATHER: row -> token
    float* dst;
    uint16_t* dst_f16;
    int64_t ld_dst;
    size_t tail_off;          // SWIGLU: the blob's {s_gate, s_up, s_down, -}
    const uint8_t* base;      // FLAT: expert j's blob at base + j * stride (or blobs[j]), its blocks from blk_off
    size_t stride;
    const unsigned long long* blobs;
    const int32_t* blk_off;
    int n;
    const int32_t* dst_ids;   // FLAT: output row r to dst row dst_ids[r] (null: r)
    float cg, cu;             // FLAT SWIGLU: the softcaps (each applied when > 0)
    float swiglu_limit;       // FLAT SWIGLU: optional clamped SwiGLU limit (> 0: gate <= limit, up in [-limit, limit])
    int gelu;                 // FLAT SWIGLU: the tail-scaled GELU gate in place of the SwiGLU
};

// The weight row behind B tile row sr of block rb: 128 consecutive rows, or (SWIGLU) the block's 64 gate rows and the
// 64 up rows of the same outputs
template <bool SWIGLU> __device__ __forceinline__ int64_t b_row(int rb, int sr, int half) {
    if (!SWIGLU) return (int64_t) rb * kRowsPerBlock + sr;
    return sr < 64 ? (int64_t) rb * 64 + sr : (int64_t) half + rb * 64 + (sr - 64);
}
// The first B tile row of a warp's n-tile r: with SWIGLU, tiles 0-1 are gate rows and 2-3 the up rows of the same outputs
template <bool SWIGLU> __device__ __forceinline__ int b_tile_row(int warp_n, int r) {
    if (!SWIGLU) return warp_n * 32 + r * 8;
    return r < 2 ? warp_n * 16 + r * 8 : 64 + warp_n * 16 + (r - 2) * 8;
}

// mmq::swiglu's tail-scaled SwiGLU in the instructions of its fast-math build (FTZ products, ex2 and rcp
// approximations, the division as a reciprocal product), so h is the same bits
__device__ __forceinline__ float swiglu_tail(float g, float u, float4 s);

// mmq::swiglu's softcapped form: (cg tanh(g / cg)) sigmoid(g) (cu tanh(u / cu)) s_down, g and u tail-scaled
// (either softcap <= 0 leaves that branch uncapped; both 0: the plain tail-scaled SwiGLU)
__device__ __forceinline__ float swiglu_cap(float g, float u, float4 s, float cg, float cu, float inv_cg, float inv_cu) {
    if (!(cg > 0.0f) && !(cu > 0.0f)) return swiglu_tail(g, u, s);
    g *= s.x;
    u *= s.y;
    float gc = g;
    if (cg > 0.0f) {
        float tg;
        asm("tanh.approx.f32 %0, %1;" : "=f"(tg) : "f"(g * inv_cg));
        gc = cg * tg;
    }
    float uc = u;
    if (cu > 0.0f) {
        float tu;
        asm("tanh.approx.f32 %0, %1;" : "=f"(tu) : "f"(u * inv_cu));
        uc = cu * tu;
    }
    float t, e, d, sig;
    asm("mul.rn.ftz.f32 %0, %1, 0fBFB8AA3B;" : "=f"(t) : "f"(g));
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
    asm("add.rn.ftz.f32 %0, %1, 0f3F800000;" : "=f"(d) : "f"(e));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(sig) : "f"(d));
    return __fmul_rn(__fmul_rn(gc, sig), uc) * s.z;
}

// The tail-scaled GELU gate (tanh form): gelu_tanh(g s_gate) (u s_up) s_down
__device__ __forceinline__ float gelu_gate(float g, float u, float4 s) {
    g *= s.x;
    return 0.5f * g * (1.0f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g))) * (u * s.y) * s.z;
}
// The FLAT gate/up product's activation: the GELU gate, clamped SwiGLU, or the softcapped SwiGLU
__device__ __forceinline__ float flat_gate(const GemmArgs& a, float g, float u, float4 s, float inv_cg, float inv_cu) {
    if (a.gelu) return gelu_gate(g, u, s);
    if (a.swiglu_limit > 0.0f) {
        g *= s.x;
        u *= s.y;
        g = fminf(g, a.swiglu_limit);
        u = fminf(fmaxf(u, -a.swiglu_limit), a.swiglu_limit);
        return __fmul_rn(__fdividef(g, 1.0f + expf(-g)), u) * s.z;
    }
    return swiglu_cap(g, u, s, a.cg, a.cu, inv_cg, inv_cu);
}

__device__ __forceinline__ float swiglu_tail(float g, float u, float4 s) {
    float g1, u1, t, e, d, rc, q, p, h;
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(g1) : "f"(g), "f"(s.x));
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(u1) : "f"(u), "f"(s.y));
    asm("mul.rn.ftz.f32 %0, %1, 0fBFB8AA3B;" : "=f"(t) : "f"(g1));
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
    asm("add.rn.ftz.f32 %0, %1, 0f3F800000;" : "=f"(d) : "f"(e));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rc) : "f"(d));
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(q) : "f"(g1), "f"(rc));
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(p) : "f"(u1), "f"(q));
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(h) : "f"(s.z), "f"(p));
    return h;
}

// One pipeline stage: the block's activation tiles (runs of the tiled planes, or GATHER: each row's token codes, their
// 16-byte chunks swizzled as quantize() places them, and its scales) and the block's weight rows
template <bool GATHER, bool SWIGLU, int TM = 1, int NS = stages<TM>()>
__device__ __forceinline__ void load_stage(int stage, int kt, uint8_t* smem, const uint8_t* a_src, size_t tile_stride,
                                           int ntiles, const uint8_t* const* a_code, const int* a_dst,
                                           const uint8_t* a_scale, int s_dst, const uint8_t* w_src, size_t row_bytes,
                                           int rb, int half) {
    // kt is a weight k-tile; term u of it is activation k-tile TM kt + u, at as + u * kBlockTiles * kAStage
    uint8_t* as0 = smem + stage * TM * kBlockTiles * kAStage;
    uint8_t* bs = smem + NS * TM * kBlockTiles * kAStage + stage * kBStage;
#pragma unroll
    for (int u = 0; u < TM; ++u) {
        uint8_t* as = as0 + u * kBlockTiles * kAStage;
        const int ka = TM * kt + u;
        if (GATHER) {   // chunk i of a thread lies in tile i, its scale row in tile threadIdx.x / 64
#pragma unroll
            for (int i = 0; i < kBlockTiles * kTileTokens * 4 / kThreads; ++i)
                if (i < ntiles) cp_async16(as + a_dst[i], a_code[i] + (size_t) ka * 64);
            if ((int) threadIdx.x < ntiles * kTileTokens) cp_async8(as + s_dst, a_scale + (size_t) ka * 8);
        } else {
            for (int i = threadIdx.x; i < ntiles * (kAStage / 16); i += kThreads) {
                const int t = i / (kAStage / 16), c = i % (kAStage / 16);
                cp_async16(as + t * kAStage + 16 * c, a_src + t * tile_stride + (size_t) ka * kAStage + 16 * c);
            }
        }
    }
    // 256 threads cover 128 B rows (2 threads per row): 4x cp_async16 (.cg) + 1x cp_async8, shifted by 8B in smem when src is 8 mod 16
    {
        const int row = (int) threadIdx.x >> 1, part = (int) threadIdx.x & 1;
        const uint8_t* src = w_src + (size_t) b_row<SWIGLU>(rb, row, half) * row_bytes + (size_t) kt * kBRowBytes;
        const int odd = (int) (((uintptr_t) src >> 3) & 1u);
        uint8_t* dst = bs + row * kBRowStride;
        const int first = part * 16 + odd * 8;
        cp_async16(dst + first + odd * 8, src + first);
        cp_async16(dst + first + odd * 8 + 32, src + first + 32);
        if (part) {
            const int edge = odd ? 0 : 64;
            cp_async8(dst + edge + odd * 8, src + edge);
        }
    }
}

// One block: up to two consecutive 64-token tiles of an expert x 128 weight rows; each warp owns one tile's 64 tokens
// and 32 rows, so a weight fragment feeds four token groups.  GATHER: a row's activations are its token's (token planes,
// row -> token from ids); SWIGLU: the gate/up product's outputs leave as the tail-scaled SwiGLU of each gate/up pair.
// Every output keeps the same MMA chain over K as the plain product of one tile, so the products are the same bits.
// TWO (FLAT only): the activations are two terms a row (quantize's TWO planes: 2 * w_cols values), each weight k-tile
// used for both.
template <bool GATHER, bool SWIGLU, bool FLAT = false, bool TWO = false>
__global__ __launch_bounds__(kThreads, 1) void gemm_kernel(const GemmArgs a) {
    constexpr int TM = TWO ? 2 : 1, NS = stages<TM>();
    extern __shared__ __align__(1024) uint8_t smem[];
    __shared__ int32_t tok_s[kBlockTiles * kTileTokens];
    int j = blockIdx.z, tp = blockIdx.y;
    const int rb = blockIdx.x;
    if (FLAT) {   // block y of the layer's blocks: its expert (the last j with blk_off[j] <= y) and its place there
        const int y = blockIdx.y;
        if (y >= a.blk_off[a.n]) return;
        int lo = 0, hi = a.n;
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (a.blk_off[mid] <= y) lo = mid; else hi = mid;
        }
        j = lo;
        tp = y - a.blk_off[lo];
    }
    const int cnt = a.bounds[j + 1] - a.bounds[j];
    const int first = tp * kBlockTiles * kTileTokens;   // the block's first row inside the expert
    if (first >= cnt) return;
    const int ntiles = first + kTileTokens < cnt ? 2 : 1;
    const int nkt = (a.w_cols + kKTile - 1) / kKTile;   // weight k-tiles (TM activation k-tiles each); the last may be half
    const size_t row_bytes = (size_t) (a.w_cols / 64) * 36;
    const size_t tile_stride = (size_t) TM * nkt * kAStage;
    const uint8_t* blob = !FLAT ? a.blob[j] : a.blobs ? (const uint8_t*) a.blobs[j] : a.base + (size_t) j * a.stride;
    const uint8_t* w_src = blob + a.w_off;
    const int64_t tile0 = GATHER ? 0 : a.tile_off[j] + kBlockTiles * tp;
    const uint8_t* a_src = GATHER ? nullptr : a.a4 + tile0 * (int64_t) tile_stride;
    const int64_t brow0 = a.bounds[j] + first;          // the block's first absolute row
    const uint8_t* a_code[kBlockTiles * kTileTokens * 4 / kThreads] = {};
    int a_dst[kBlockTiles * kTileTokens * 4 / kThreads] = {};
    const uint8_t* a_scale = nullptr;
    int s_dst = 0;
    if (GATHER) {
        // a padded row reads the block's first token: its outputs are never stored
        if (threadIdx.x < kBlockTiles * kTileTokens)
            tok_s[threadIdx.x] = a.ids[brow0 + (first + (int) threadIdx.x < cnt ? (int) threadIdx.x : 0)];
        __syncthreads();
#pragma unroll
        for (int i = 0; i < kBlockTiles * kTileTokens * 4 / kThreads; ++i) {
            const int c = (int) threadIdx.x + i * kThreads, r = c >> 2, q = c & 3, rr = r % kTileTokens;
            a_code[i] = a.a4 + (size_t) tok_s[r] * (size_t) (TM * a.w_cols / 2) + 16 * q;
            a_dst[i] = (r / kTileTokens) * kAStage + rr * 64 + ((q ^ ((rr >> 1) & 3)) << 4);
        }
        if (threadIdx.x < kBlockTiles * kTileTokens) {
            const int r = threadIdx.x;
            a_scale = a.a4s + (size_t) tok_s[r] * (size_t) (TM * a.w_cols / 16);
            s_dst = (r / kTileTokens) * kAStage + kACodeBytes + (r % kTileTokens) * 8;
        }
    }

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int warp_m = warp >> 2, warp_n = warp & 3;   // tile x 4 row quarters
    const bool live = warp_m < ntiles;
    const int group = lane >> 2, tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = (lane >> 4) * 16;
    const int sfa_row = ((lane & 1) << 3) | (lane >> 2);

    float acc[4][4][4] = {};
#pragma unroll
    for (int s = 0; s < NS - 1; ++s) {
        if (s < nkt)
            load_stage<GATHER, SWIGLU, TM>(s, s, smem, a_src, tile_stride, ntiles, a_code, a_dst, a_scale, s_dst, w_src,
                                       row_bytes, rb, a.half);
        cp_commit();
    }
    for (int kt = 0; kt < nkt; ++kt) {
        cp_wait<NS - 2>();
        __syncthreads();
        if (kt + NS - 1 < nkt)
            load_stage<GATHER, SWIGLU, TM>((kt + NS - 1) % NS, kt + NS - 1, smem, a_src, tile_stride, ntiles,
                                       a_code, a_dst, a_scale, s_dst, w_src, row_bytes, rb, a.half);
        cp_commit();
        if (!live) continue;
        const int stage = kt % NS;
        const uint8_t* as0 = smem + stage * TM * kBlockTiles * kAStage + warp_m * kAStage;
        const uint8_t* bs = smem + NS * TM * kBlockTiles * kAStage + stage * kBStage;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            if (s == 1 && kt == nkt - 1 && (a.w_cols & (kKTile - 1))) break;   // a half last k-tile
            unsigned b0[4], b1[4], sb[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int sr = b_tile_row<SWIGLU>(warp_n, r) + group;
                const int odd = (int) (((uintptr_t) (w_src + (size_t) b_row<SWIGLU>(rb, sr, a.half) * row_bytes + (size_t) kt * kBRowBytes) >> 3) & 1u);
                const uint8_t* p = bs + sr * kBRowStride + (odd << 3) + s * 36;
                b0[r] = *(const uint32_t*) (p + 4 + 4 * tig);
                b1[r] = *(const uint32_t*) (p + 20 + 4 * tig);
                // scale bytes: bit 7 ignored, 0x7F (NaN in hardware) as 0
                unsigned v = *(const uint32_t*) p & 0x7f7f7f7fu;
                sb[r] = v & ~__vcmpeq4(v, 0x7f7f7f7fu);
            }
#pragma unroll
            for (int u = 0; u < TM; ++u) {   // the weight fragments serve both terms
                const uint8_t* as = as0 + u * kBlockTiles * kAStage;
                unsigned af[4][4], asc[4];
#pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    const int row = mt * 16 + a_row;
                    ldmatrix_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                                smem_addr(as + row * 64 + swz(row, s * 32 + a_col)));
                    asc[mt] = *(const uint32_t*) (as + kACodeBytes + (mt * 16 + sfa_row) * 8 + 4 * s);
                }
#pragma unroll
                for (int mt = 0; mt < 4; ++mt)
#pragma unroll
                    for (int r = 0; r < 4; ++r) mma_fp4(acc[mt][r], af[mt], b0[r], b1[r], asc[mt], sb[r]);
            }
        }
    }
    cp_wait<0>();
    if (!live) return;

    const int tl = kBlockTiles * tp + warp_m;   // this warp's tile inside the expert
    const int64_t tile = tile0 + warp_m;
    const int64_t row0 = a.bounds[j] + (int64_t) tl * kTileTokens;
    float4 tail = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (SWIGLU) tail = *(const float4*) (blob + a.tail_off);
    const float inv_cg = (SWIGLU && a.cg > 0.0f) ? 1.0f / a.cg : 0.0f;
    const float inv_cu = (SWIGLU && a.cu > 0.0f) ? 1.0f / a.cu : 0.0f;
#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int t = mt * 16 + group + 8 * h;
            if (tl * kTileTokens + t >= cnt) continue;
            const float g = GATHER ? a.gs[tok_s[warp_m * kTileTokens + t]] : a.gs[tile * kTileTokens + t];
            if (FLAT && SWIGLU) {
                float* out = a.dst + (row0 + t) * a.ld_dst + rb * 64 + warp_n * 16 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 2; ++r)
                    *(float2*) (out + 8 * r) =
                        make_float2(flat_gate(a, acc[mt][r][2 * h] * g, acc[mt][r + 2][2 * h] * g, tail, inv_cg, inv_cu),
                                    flat_gate(a, acc[mt][r][2 * h + 1] * g, acc[mt][r + 2][2 * h + 1] * g, tail, inv_cg, inv_cu));
            } else if (FLAT) {
                const int64_t orow = a.dst_ids ? a.dst_ids[row0 + t] : row0 + t;
                float* out = a.dst + orow * a.ld_dst + rb * kRowsPerBlock + warp_n * 32 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 4; ++r) *(float2*) (out + 8 * r) = make_float2(acc[mt][r][2 * h] * g, acc[mt][r][2 * h + 1] * g);
            } else if (SWIGLU) {
                // the gate/up product's values as the plain product stores them, then mmq::swiglu's arithmetic
                float* out = a.dst + (row0 + t) * a.ld_dst + rb * 64 + warp_n * 16 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 2; ++r)
                    *(float2*) (out + 8 * r) =
                        make_float2(swiglu_tail(__fmul_rn(acc[mt][r][2 * h], g), __fmul_rn(acc[mt][r + 2][2 * h], g), tail),
                                    swiglu_tail(__fmul_rn(acc[mt][r][2 * h + 1], g), __fmul_rn(acc[mt][r + 2][2 * h + 1], g), tail));
            } else {
                float* out = a.dst + (row0 + t) * a.ld_dst + rb * kRowsPerBlock + warp_n * 32 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 4; ++r) *(float2*) (out + 8 * r) = make_float2(acc[mt][r][2 * h] * g, acc[mt][r][2 * h + 1] * g);
            }
        }
}

// 256 weight rows x 128 tokens (2 tiles), 2 activation terms, 2 pipeline stages (76 KiB smem): halves activation
// loads across N-blocks and doubles MMA density per stage (8 warps, each 64 tokens x 64 rows = 4x8 MMA tiles).
constexpr int kRows256 = 256;
constexpr int kBRowStride256 = 112;   // a k-tile's 72 bytes from any 4-byte offset in whole 16-byte chunks; 28 words: no bank conflicts
constexpr int kBStage256 = kRows256 * kBRowStride256;                // 28672
constexpr int kSmem256 = 2 * (2 * kBlockTiles * kAStage + kBStage256); // 94208

template <bool SWIGLU> __device__ __forceinline__ int64_t b_row256(int rb, int sr, int half) {
    if (!SWIGLU) return (int64_t) rb * kRows256 + sr;
    return sr < 128 ? (int64_t) rb * 128 + sr : (int64_t) half + rb * 128 + (sr - 128);
}
template <bool SWIGLU> __device__ __forceinline__ int b_tile_row256(int warp_n, int r) {
    if (!SWIGLU) return warp_n * 64 + r * 8;
    return r < 4 ? warp_n * 32 + r * 8 : 128 + warp_n * 32 + (r - 4) * 8;
}

// CM: a matrix in the column-major layout (kernels::cpu::nvfp4_permute_down_colmajor): group cg of 32 columns is at cg * (rows * 18), the
// rows' scales of its columns 0 .. 15, those of its columns 16 .. 31, then its columns of rows / 2 bytes, byte ch * 32 + k holding row
// ch * 64 + k's code (low nibble) and row ch * 64 + 32 + k's (high). A stage's bytes come as they are, [4 groups][32 columns][128 B] and
// [4 groups][2][256 rows] scales, a column's eight chunks turned by its number, so a warp's reads meet different banks. cm_tile then
// writes the block's 256 rows as rows into one tile both stages use in turn: [4 groups][256 rows][16 B] codes, the bytes an NVFP4 row has
// of a group, and [256 rows][8 B] scales. So the product's bits are the row-major one's.
constexpr int kCmStage = 16384 + 2048;
constexpr int kCmTile = 2 * kCmStage;   // the tile, behind the two stages
static_assert(kCmTile + kCmStage <= 2 * kBStage256);

// Two-step butterfly: lanes m2 = 0 .. 3 (stride 4) hold four rows' bytes of four columns, and get one row's four columns each.
__device__ __forceinline__ uint32_t cm_xpose4(uint32_t v, uint32_t sel1, uint32_t sel2) {
    const uint32_t a = __byte_perm(v, __shfl_xor_sync(0xffffffffu, v, 4), sel1);
    return __byte_perm(a, __shfl_xor_sync(0xffffffffu, a, 8), sel2);
}
// Where a row's code word `w` of a group is in its tile: a warp's writes (four rows 16 or 64 apart) and reads meet different banks.
__device__ __forceinline__ int cm_word(int row, int w) { return ((row ^ (((row >> 4) & 1) << 2)) << 4) | ((w ^ (((row >> 6) & 1) << 1)) << 2); }

// Every thread of the block takes part (warp shuffles), live warp or not.
__device__ __forceinline__ void cm_tile(const uint8_t* raw, uint8_t* tile) {
    const int t = threadIdx.x, gi = t >> 6, m = (t >> 2) & 15, mg = m >> 2, m2 = m & 3;
    const int lo = m + (m & 8), out_m2 = ((m2 & 1) << 1) | (m2 >> 1);   // code byte m holds columns lo and lo + 8
    const uint32_t sel1 = (m2 & 1) ? 0x3726u : 0x5140u, sel2 = (m2 & 2) ? 0x3276u : 0x5410u;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int part = (t & 3) + 4 * u, row0 = (part >> 1) * 64 + (part & 1) * 16 + out_m2;
        const uint8_t* col = raw + gi * 4096 + lo * 128 + ((part ^ (lo & 7)) << 4);   // (columns lo and lo + 8 are turned alike)
        const uint4 a = *reinterpret_cast<const uint4*>(col), b = *reinterpret_cast<const uint4*>(col + 8 * 128);
        const uint32_t A[4] = {a.x, a.y, a.z, a.w}, B[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t x = (A[w] & 0x0F0F0F0Fu) | ((B[w] & 0x0F0F0F0Fu) << 4), y = ((A[w] >> 4) & 0x0F0F0F0Fu) | (B[w] & 0xF0F0F0F0u);
            *reinterpret_cast<uint32_t*>(tile + gi * 4096 + cm_word(row0 + 4 * w, mg)) = cm_xpose4(x, sel1, sel2);
            *reinterpret_cast<uint32_t*>(tile + gi * 4096 + cm_word(row0 + 32 + 4 * w, mg)) = cm_xpose4(y, sel1, sel2);
        }
    }
    uint32_t sc[2] = {0, 0};   // the row's scales of the stage's eight sub-blocks
#pragma unroll
    for (int i = 0; i < 8; ++i) sc[i >> 2] |= (uint32_t) raw[16384 + i * 256 + t] << (8 * (i & 3));
    *reinterpret_cast<uint2*>(tile + 16384 + t * 8) = make_uint2(sc[0], sc[1]);
}

template <bool GATHER, bool SWIGLU, bool CM = false>
__device__ __forceinline__ void load_stage256(int stage, int kt, uint8_t* smem, const uint8_t* a_src, size_t tile_stride,
                                              int ntiles, const uint8_t* const* a_code, const int* a_dst,
                                              const uint8_t* a_scale, int s_dst, const uint8_t* w_src, size_t row_bytes,
                                              int rb, int half) {
    uint8_t* as0 = smem + stage * 2 * kBlockTiles * kAStage;
    uint8_t* bs = smem + 2 * 2 * kBlockTiles * kAStage + stage * kBStage256;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        uint8_t* as = as0 + u * kBlockTiles * kAStage;
        const int ka = 2 * kt + u;
        if (GATHER) {
#pragma unroll
            for (int i = 0; i < kBlockTiles * kTileTokens * 4 / kThreads; ++i)
                if (i < ntiles) cp_async16(as + a_dst[i], a_code[i] + (size_t) ka * 64);
            if ((int) threadIdx.x < ntiles * kTileTokens) cp_async8(as + s_dst, a_scale + (size_t) ka * 8);
        } else {
            for (int i = threadIdx.x; i < ntiles * (kAStage / 16); i += kThreads) {
                const int t = i / (kAStage / 16), c = i % (kAStage / 16);
                cp_async16(as + t * kAStage + 16 * c, a_src + t * tile_stride + (size_t) ka * kAStage + 16 * c);
            }
        }
    }
    if constexpr (CM) {
        static_assert(kThreads == 256 && kRows256 == 256);
        const size_t rows = (size_t) (2 * half), gbytes = rows * 18;
        uint8_t* raw = smem + 2 * 2 * kBlockTiles * kAStage + stage * kCmStage;
#pragma unroll
        for (int gi = 0; gi < 4; ++gi) {
            const int c = (int) (threadIdx.x >> 3), q = (int) (threadIdx.x & 7);
            cp_async16(raw + gi * 4096 + c * 128 + ((q ^ (c & 7)) << 4),
                       w_src + (size_t) (kt * 4 + gi) * gbytes + 2 * rows + (size_t) c * (rows / 2) + (size_t) rb * 128 + 16 * q);
        }
        if (threadIdx.x < 128) {
            const int i = (int) (threadIdx.x >> 4), q = (int) (threadIdx.x & 15);
            cp_async16(raw + 16384 + i * 256 + 16 * q,
                       w_src + (size_t) (kt * 4 + i / 2) * gbytes + (size_t) (i & 1) * rows + (size_t) rb * 256 + 16 * q);
        }
    } else {
        // A row's k-tile as the 16-byte chunks that hold it (rows 4-byte aligned: five or six), eight lanes a row, coalesced
#pragma unroll
        for (int p = 0; p < kRows256 / (kThreads / 8); ++p) {
            const int row = p * (kThreads / 8) + (int) (threadIdx.x >> 3), c = (int) (threadIdx.x & 7);
            const uintptr_t src = (uintptr_t) (w_src + (size_t) b_row256<SWIGLU>(rb, row, half) * row_bytes + (size_t) kt * kBRowBytes);
            const int shift = (int) (src & 15u);
            if (c < (shift + kBRowBytes + 15) / 16) cp_async16(bs + row * kBRowStride256 + 16 * c, (const void*) (src - shift + 16 * c));
        }
    }
}

// A token scale for every row of h = relu(cap tanh(u / cap))^2: the one a row with a value of cap^2, which bounds h, gets from the
// quantizers. A sub-block's own E4M3 scale keeps its three bits down to values of cap^2 / 28,672.
__device__ __forceinline__ float relu2_scale(float cap) { return cap * cap * (1.0f / (6.0f * 448.0f)); }

// RELU2 (run_relu2): the block's outputs, 256 columns of h for the rows of its two tiles, written as the second product's planes.
// `hs`: the pipeline's shared memory, whose stages are done. The rows' token scales carry the blob's s_down.
__device__ __forceinline__ void relu2_planes(const GemmArgs& a, const float (&acc)[4][8][4], uint16_t* hs, const int32_t* tok_s,
                                             const float4 tail, int rb, int64_t tile, int rows, bool live) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warp_m = warp >> 2, warp_n = warp & 3;
    const int group = lane >> 2, tig = lane & 3;
    const float cap = a.cu, inv_cap = 1.0f / cap, gh = relu2_scale(cap);
    const auto relu2 = [&](float u) {
        float t;
        asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(u * inv_cap));
        const float r = fmaxf(cap * t, 0.0f);
        return r * r;
    };
    if (live)
#pragma unroll
        for (int mt = 0; mt < 4; ++mt)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = warp_m * kTileTokens + mt * 16 + group + 8 * h;
                const float g = a.gs[tok_s[row]] * tail.y;
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const __half2 h2 = __floats2half2_rn(relu2(acc[mt][r][2 * h] * g), relu2(acc[mt][r][2 * h + 1] * g));
                    *reinterpret_cast<uint32_t*>(hs + row * kRows256 + warp_n * 64 + 8 * r + 2 * tig) = *reinterpret_cast<const uint32_t*>(&h2);
                }
            }
    __syncthreads();
    uint8_t* planes = reinterpret_cast<uint8_t*>(a.dst_f16);
    const size_t tile_stride = (size_t) (2 * a.half / kKTile * 2) * kAStage;
    for (int i = threadIdx.x; i < rows * (kRows256 / 16); i += kThreads) {
        const int row = i / (kRows256 / 16), b = i % (kRows256 / 16);
        float x[16];
        ld16(hs + row * kRows256 + 16 * b, x);
        two_terms(x, gh, planes + (size_t) (tile + row / kTileTokens) * tile_stride + (size_t) (2 * (2 * rb + b / 8)) * kAStage,
                  row % kTileTokens, b % 8);
    }
    if (rb == 0 && (int) threadIdx.x < rows) a.dst[tile * kTileTokens + threadIdx.x] = gh * tail.z;
}

template <bool GATHER, bool SWIGLU, bool RELU2 = false, bool CM = false>
__global__ __launch_bounds__(kThreads, 1) void gemm_kernel_256(const GemmArgs a) {
    static_assert(!CM || (!GATHER && !SWIGLU && !RELU2), "column-major weights: the plain product");
    extern __shared__ __align__(1024) uint8_t smem[];
    __shared__ int32_t tok_s[kBlockTiles * kTileTokens];
    const int rb = blockIdx.x, y = blockIdx.y;
    if (y >= a.blk_off[a.n]) return;
    int lo = 0, hi = a.n;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (a.blk_off[mid] <= y) lo = mid; else hi = mid;
    }
    const int j = lo, tp = y - a.blk_off[lo];
    const int cnt = a.bounds[j + 1] - a.bounds[j];
    const int first = tp * kBlockTiles * kTileTokens;
    if (first >= cnt) return;
    const int ntiles = first + kTileTokens < cnt ? 2 : 1;
    const int nkt = (a.w_cols + kKTile - 1) / kKTile;   // the last may be half
    const size_t row_bytes = (size_t) (a.w_cols / 64) * 36;
    const size_t tile_stride = (size_t) 2 * nkt * kAStage;
    const uint8_t* blob = a.blobs ? (const uint8_t*) a.blobs[j] : a.base + (size_t) j * a.stride;
    const uint8_t* w_src = blob + a.w_off;
    const int64_t tile0 = GATHER ? 0 : a.tile_off[j] + kBlockTiles * tp;
    const uint8_t* a_src = GATHER ? nullptr : a.a4 + tile0 * (int64_t) tile_stride;
    const int64_t brow0 = a.bounds[j] + first;
    const uint8_t* a_code[kBlockTiles * kTileTokens * 4 / kThreads] = {};
    int a_dst[kBlockTiles * kTileTokens * 4 / kThreads] = {};
    const uint8_t* a_scale = nullptr;
    int s_dst = 0;
    if (GATHER) {
        if (threadIdx.x < kBlockTiles * kTileTokens)
            tok_s[threadIdx.x] = a.ids[brow0 + (first + (int) threadIdx.x < cnt ? (int) threadIdx.x : 0)];
        __syncthreads();
#pragma unroll
        for (int i = 0; i < kBlockTiles * kTileTokens * 4 / kThreads; ++i) {
            const int c = (int) threadIdx.x + i * kThreads, r = c >> 2, q = c & 3, rr = r % kTileTokens;
            a_code[i] = a.a4 + (size_t) tok_s[r] * (size_t) (2 * a.w_cols / 2) + 16 * q;
            a_dst[i] = (r / kTileTokens) * kAStage + rr * 64 + ((q ^ ((rr >> 1) & 3)) << 4);
        }
        if (threadIdx.x < kBlockTiles * kTileTokens) {
            const int r = threadIdx.x;
            a_scale = a.a4s + (size_t) tok_s[r] * (size_t) (2 * a.w_cols / 16);
            s_dst = (r / kTileTokens) * kAStage + kACodeBytes + (r % kTileTokens) * 8;
        }
    }

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int warp_m = warp >> 2, warp_n = warp & 3;
    const bool live = warp_m < ntiles;
    const int group = lane >> 2, tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = (lane >> 4) * 16;
    const int sfa_row = ((lane & 1) << 3) | (lane >> 2);

    int row_shift[8];   // each fragment row's weight row start, mod 16
#pragma unroll
    for (int r = 0; r < 8; ++r)
        row_shift[r] = (int) (((uintptr_t) w_src + (uintptr_t) b_row256<SWIGLU>(rb, b_tile_row256<SWIGLU>(warp_n, r) + group, a.half) *
                               row_bytes) & 15u);

    float acc[4][8][4] = {};
    load_stage256<GATHER, SWIGLU, CM>(0, 0, smem, a_src, tile_stride, ntiles, a_code, a_dst, a_scale, s_dst, w_src, row_bytes, rb,
                                      a.half);
    cp_commit();
    for (int kt = 0; kt < nkt; ++kt) {
        const bool has_next = kt + 1 < nkt;
        if (has_next) {
            load_stage256<GATHER, SWIGLU, CM>((kt + 1) & 1, kt + 1, smem, a_src, tile_stride, ntiles, a_code, a_dst, a_scale, s_dst,
                                              w_src, row_bytes, rb, a.half);
            cp_commit();
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();
        const uint8_t* cm = smem + 2 * 2 * kBlockTiles * kAStage + kCmTile;
        if constexpr (CM) {
            cm_tile(smem + 2 * 2 * kBlockTiles * kAStage + (kt & 1) * kCmStage, const_cast<uint8_t*>(cm));
            __syncthreads();
        }
        if (live) {
            const int stage = kt & 1;
            const uint8_t* as0 = smem + stage * 2 * kBlockTiles * kAStage + warp_m * kAStage;
            const uint8_t* bs = smem + 2 * 2 * kBlockTiles * kAStage + stage * kBStage256;
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                if (s == 1 && kt == nkt - 1 && (a.w_cols & (kKTile - 1))) break;   // a half last k-tile
                unsigned b0[8], b1[8], sb[8];
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int sr = b_tile_row256<SWIGLU>(warp_n, r) + group;
                    if constexpr (CM) {
                        b0[r] = *(const uint32_t*) (cm + 2 * s * 4096 + cm_word(sr, tig));
                        b1[r] = *(const uint32_t*) (cm + (2 * s + 1) * 4096 + cm_word(sr, tig));
                        const unsigned v = *(const uint32_t*) (cm + 16384 + sr * 8 + 4 * s) & 0x7f7f7f7fu;
                        sb[r] = v & ~__vcmpeq4(v, 0x7f7f7f7fu);
                    } else {
                        // the row's k-tile sits at its source address's offset in its 16-byte chunk (a k-tile is 72 bytes)
                        const uint8_t* p = bs + sr * kBRowStride256 + ((row_shift[r] + 8 * kt) & 15) + s * 36;
                        b0[r] = *(const uint32_t*) (p + 4 + 4 * tig);
                        b1[r] = *(const uint32_t*) (p + 20 + 4 * tig);
                        unsigned v = *(const uint32_t*) p & 0x7f7f7f7fu;
                        sb[r] = v & ~__vcmpeq4(v, 0x7f7f7f7fu);
                    }
                }
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const uint8_t* as = as0 + u * kBlockTiles * kAStage;
                    unsigned af[4][4], asc[4];
#pragma unroll
                    for (int mt = 0; mt < 4; ++mt) {
                        const int row = mt * 16 + a_row;
                        ldmatrix_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                                    smem_addr(as + row * 64 + swz(row, s * 32 + a_col)));
                        asc[mt] = *(const uint32_t*) (as + kACodeBytes + (mt * 16 + sfa_row) * 8 + 4 * s);
                    }
#pragma unroll
                    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
                        for (int r = 0; r < 8; ++r) mma_fp4(acc[mt][r], af[mt], b0[r], b1[r], asc[mt], sb[r]);
                }
            }
        }
        if (has_next) __syncthreads();
    }
    if constexpr (RELU2) {
        __syncthreads();   // every warp has read its last stage
        relu2_planes(a, acc, reinterpret_cast<uint16_t*>(smem), tok_s, *(const float4*) (blob + a.tail_off), rb,
                     a.tile_off[j] + kBlockTiles * tp, min(cnt - first, kBlockTiles * kTileTokens), live);
        return;
    }
    if (!live) return;

    const int tl = kBlockTiles * tp + warp_m;
    const int64_t tile = tile0 + warp_m;
    const int64_t row0 = a.bounds[j] + (int64_t) tl * kTileTokens;
    float4 tail = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (SWIGLU) tail = *(const float4*) (blob + a.tail_off);
    const float inv_cg = (SWIGLU && a.cg > 0.0f) ? 1.0f / a.cg : 0.0f;
    const float inv_cu = (SWIGLU && a.cu > 0.0f) ? 1.0f / a.cu : 0.0f;
#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int t = mt * 16 + group + 8 * h;
            if (tl * kTileTokens + t >= cnt) continue;
            const float g = GATHER ? a.gs[tok_s[warp_m * kTileTokens + t]] : a.gs[tile * kTileTokens + t];
            if (SWIGLU && a.dst_f16) {
                uint16_t* out = a.dst_f16 + (row0 + t) * a.ld_dst + rb * 128 + warp_n * 32 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const __half2 h2 = __floats2half2_rn(
                        flat_gate(a, acc[mt][r][2 * h] * g, acc[mt][r + 4][2 * h] * g, tail, inv_cg, inv_cu),
                        flat_gate(a, acc[mt][r][2 * h + 1] * g, acc[mt][r + 4][2 * h + 1] * g, tail, inv_cg, inv_cu));
                    *reinterpret_cast<uint32_t*>(out + 8 * r) = *reinterpret_cast<const uint32_t*>(&h2);
                }
            } else if (SWIGLU) {
                float* out = a.dst + (row0 + t) * a.ld_dst + rb * 128 + warp_n * 32 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 4; ++r)
                    *(float2*) (out + 8 * r) =
                        make_float2(flat_gate(a, acc[mt][r][2 * h] * g, acc[mt][r + 4][2 * h] * g, tail, inv_cg, inv_cu),
                                    flat_gate(a, acc[mt][r][2 * h + 1] * g, acc[mt][r + 4][2 * h + 1] * g, tail, inv_cg, inv_cu));
            } else if (a.dst_f16) {
                const int64_t orow = a.dst_ids ? a.dst_ids[row0 + t] : row0 + t;
                uint16_t* out = a.dst_f16 + orow * a.ld_dst + rb * kRows256 + warp_n * 64 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const __half2 h2 = __floats2half2_rn(acc[mt][r][2 * h] * g, acc[mt][r][2 * h + 1] * g);
                    *reinterpret_cast<uint32_t*>(out + 8 * r) = *reinterpret_cast<const uint32_t*>(&h2);
                }
            } else {
                const int64_t orow = a.dst_ids ? a.dst_ids[row0 + t] : row0 + t;
                float* out = a.dst + orow * a.ld_dst + rb * kRows256 + warp_n * 64 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 8; ++r) *(float2*) (out + 8 * r) = make_float2(acc[mt][r][2 * h] * g, acc[mt][r][2 * h + 1] * g);
            }
        }
}

__global__ void tails_kernel(GemmArgs a, size_t off, int n, float* dst) {
    const int j = threadIdx.x;
    if (j < n) ((float4*) dst)[j] = *(const float4*) (a.blob[j] + off);
}

}  // namespace
}  // namespace basalt::prefill::fp4
