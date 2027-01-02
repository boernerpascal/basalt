// tests/kernels/moe_fp4_relu2_test.cpp - the prompt path's NVFP4 experts without a gate (fp4::run_relu2, then the plain down
// product): random experts at Nemotron 4's widths against y = s_down W_down relu(cap tanh(s_up W_up x / cap))^2 in double precision.
//
//     build/moe_fp4_relu2_test [--bench]
//
// The down product reads the matrices as rows and column by column (kernels::cpu::nvfp4_permute_down_colmajor): the same bits.
// Experts of 0, 1, 63, 64, 65, 129 and 300 rows (empty ones, one and two tiles, whole and part blocks) in plan_halves' two parts,
// rows gathered by token and scattered to another order. The activations are two FP4 terms, so the outputs are close, not equal; a wrong column, row, scale or
// expert is not close. Nothing may be written past the planes, the scales or the output.
#include "basalt/kernels/cpu/mxfp4_avx512.hpp"
#include "basalt/prefill/moe_fp4.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <thread>
#include <vector>

namespace fp4 = basalt::prefill::fp4;

namespace {

int g_fail = 0;
void expect(bool ok, const char* what) {
    if (!ok) std::printf("FAIL: %s\n", what), ++g_fail;
}
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) std::printf("CUDA ERROR (%s): %s\n", what, cudaGetErrorString(e)), std::exit(1);
}
template <class T> T* dev(const std::vector<T>& h) {
    T* p = nullptr;
    ck(cudaMalloc((void**) &p, std::max<size_t>(h.size() * sizeof(T), 16)), "malloc");
    if (!h.empty()) ck(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return p;
}
template <class T> std::vector<T> host(const T* p, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return h;
}

double e4m3(uint8_t c) {
    const int e = (c >> 3) & 15, m = c & 7;
    return e == 0 ? m / 8.0 * std::ldexp(1.0, -6) : (1.0 + m / 8.0) * std::ldexp(1.0, e - 7);
}
double e2m1(unsigned c) {
    static const double mag[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
    return (c & 8u) ? -mag[c & 7u] : mag[c & 7u];
}

// A matrix [rows][cols] of NVFP4 blocks (64 values: four E4M3 scales, then 32 bytes of codes): random bytes, and its values.
void random_matrix(std::mt19937& g, int rows, int cols, std::vector<uint8_t>& out, std::vector<float>& values) {
    for (int r = 0; r < rows; ++r)
        for (int b = 0; b < cols / 64; ++b) {
            uint8_t block[36];
            for (int s = 0; s < 4; ++s) block[s] = (uint8_t) (0x28 + g() % 0x18);   // 0.25 to 1.9
            for (int i = 4; i < 36; ++i) block[i] = (uint8_t) g();
            out.insert(out.end(), block, block + 36);
            for (int j = 0; j < 64; ++j) {
                const int s = j / 16, k = j % 16;
                values.push_back((float) (e2m1((block[4 + 8 * s + k % 8] >> (k < 8 ? 0 : 4)) & 15u) * e4m3(block[s])));
            }
        }
}

void test(int latent, int ff, const std::vector<int>& counts, cudaStream_t st) {
    constexpr float kCap = 16.f;
    const int n = (int) counts.size(), tokens = 211;
    std::mt19937 g(97 + latent);
    std::normal_distribution<float> nrm(0.f, 1.f);
    std::vector<float> x((size_t) tokens * latent);
    for (size_t i = 0; i < x.size(); ++i) x[i] = nrm(g) * std::exp2((float) (i / latent % 5) - 2.f);
    std::vector<int32_t> bounds(1, 0), ids, dst;
    for (int c : counts) bounds.push_back(bounds.back() + c);
    const int rows = bounds.back();
    for (int r = 0; r < rows; ++r) ids.push_back((int32_t) (g() % tokens));
    dst.resize((size_t) rows);
    std::iota(dst.begin(), dst.end(), 0);
    std::shuffle(dst.begin(), dst.end(), g);

    std::vector<std::vector<uint8_t>> blob((size_t) n);
    std::vector<std::vector<float>> up((size_t) n), down((size_t) n);
    std::vector<std::array<float, 2>> scale((size_t) n);
    for (int e = 0; e < n; ++e) {
        random_matrix(g, ff, latent, blob[(size_t) e], up[(size_t) e]);
        random_matrix(g, latent, ff, blob[(size_t) e], down[(size_t) e]);
        scale[(size_t) e] = {2.5f / (1.6f * std::sqrt((float) latent)) * (1.f + 0.3f * e), 0.01f * (1.f + e)};
        const float tail[4] = {scale[(size_t) e][0], scale[(size_t) e][0], scale[(size_t) e][1], 0.f};
        blob[(size_t) e].insert(blob[(size_t) e].end(), (const uint8_t*) tail, (const uint8_t*) tail + 16);
    }
    const size_t down_off = (size_t) ff * (size_t) (latent / 64) * 36, tail_off = blob[0].size() - 16;
    std::vector<unsigned long long> up_at, down_at;
    std::vector<uint8_t*> own;
    for (const auto& b : blob) {
        own.push_back(dev(b));
        up_at.push_back((unsigned long long) own.back());
        down_at.push_back((unsigned long long) own.back() + down_off);
    }

    const int room = (rows + 1) / 2 + *std::max_element(counts.begin(), counts.end());   // rows of a part
    const size_t planes = fp4::a4_bytes(room, 2 * ff, n), scales = fp4::scale_count(room, n), guard = 4096;
    std::vector<uint8_t> hroom(planes + guard, 0xA5);
    std::vector<float> sroom(scales + 64, -7.f), oroom((size_t) rows * latent + 64, -7.f), gs((size_t) tokens);
    uint8_t *d_a4x = dev(std::vector<uint8_t>(fp4::token_bytes(tokens, 2 * latent))), *d_h = dev(hroom);
    float *d_x = dev(x), *d_gsx = dev(gs), *d_gsh = dev(sroom), *d_out = dev(oroom);
    int32_t *d_bounds = dev(bounds), *d_ids = dev(ids), *d_dst = dev(dst), *d_tile = dev(std::vector<int32_t>(2 * (size_t) n + 2)),
            *d_blk = dev(std::vector<int32_t>(2 * (size_t) n + 2));
    auto *d_up = dev(up_at), *d_down = dev(down_at);

    fp4::quantize_tokens(d_x, tokens, latent, latent, d_a4x, d_gsx, st, true);
    fp4::plan_halves(d_bounds, n, rows, d_tile, d_blk, st);
    fp4::Product p;
    p.blobs = d_up, p.n = n, p.blocks = fp4::max_blocks(room, n), p.bounds = d_bounds;
    p.w_rows = ff, p.w_cols = latent, p.two = true, p.a4 = d_a4x, p.gs = d_gsx, p.ids = d_ids, p.tokens = tokens, p.tail_off = tail_off;
    fp4::Product q = p;
    q.blobs = d_down, q.w_rows = latent, q.w_cols = ff, q.a4 = d_h, q.gs = d_gsh, q.ids = nullptr, q.dst = d_out, q.dst_ids = d_dst;
    q.ld_dst = latent;
    std::vector<unsigned long long> cm_at;
    for (const auto& b : blob) {
        std::vector<uint8_t> c = b;
        basalt::kernels::cpu::nvfp4_permute_down_colmajor(c.data() + down_off, latent, ff);
        own.push_back(dev(c));
        cm_at.push_back((unsigned long long) own.back() + down_off);
    }
    auto* d_cm = dev(cm_at);
    float* d_out_cm = dev(oroom);
    fp4::Product c = q;
    c.blobs = d_cm, c.dst = d_out_cm, c.colmajor = true;
    for (int part = 0; part < 2; ++part) {
        p.tile_off = q.tile_off = c.tile_off = d_tile + part * (n + 1), p.blk_off = q.blk_off = c.blk_off = d_blk + part * (n + 1);
        fp4::run_relu2(p, kCap, d_h, d_gsh, st);
        fp4::run(q, st);
        fp4::run(c, st);
    }
    ck(cudaStreamSynchronize(st), "products");
    expect(host(d_out_cm, oroom.size()) == host(d_out, oroom.size()), "the column-major down product's bits");
    cudaFree(d_cm), cudaFree(d_out_cm);
    const auto out = host(d_out, oroom.size());
    const auto hg = host(d_h + planes, guard);
    const auto sg = host(d_gsh + scales, 64);
    expect(std::all_of(hg.begin(), hg.end(), [](uint8_t v) { return v == 0xA5; }), "nothing past the planes");
    expect(std::all_of(sg.begin(), sg.end(), [](float v) { return v == -7.f; }), "nothing past the scales");
    expect(std::all_of(out.end() - 64, out.end(), [](float v) { return v == -7.f; }), "nothing past the output");

    std::vector<double> err((size_t) rows), size((size_t) rows), live((size_t) rows);
    std::vector<std::thread> th;
    const int nth = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    for (int w = 0; w < nth; ++w)
        th.emplace_back([&, w] {
            std::vector<double> h((size_t) ff);
            for (int r = w; r < rows; r += nth) {
                const int e = (int) (std::upper_bound(bounds.begin(), bounds.end(), r) - bounds.begin()) - 1;
                const float* xr = x.data() + (size_t) ids[(size_t) r] * latent;
                for (int i = 0; i < ff; ++i) {
                    double u = 0;
                    const float* wr = up[(size_t) e].data() + (size_t) i * latent;
                    for (int k = 0; k < latent; ++k) u += (double) wr[k] * xr[k];
                    const double v = std::max(0.0, kCap * std::tanh(u * scale[(size_t) e][0] / kCap));
                    h[(size_t) i] = v * v;
                    live[(size_t) r] += v > 0;
                }
                for (int i = 0; i < latent; ++i) {
                    double y = 0;
                    const float* wr = down[(size_t) e].data() + (size_t) i * ff;
                    for (int k = 0; k < ff; ++k) y += (double) wr[k] * h[(size_t) k];
                    y *= scale[(size_t) e][1];
                    const double d = out[(size_t) dst[(size_t) r] * latent + i] - y;
                    err[(size_t) r] += d * d, size[(size_t) r] += y * y;
                }
            }
        });
    for (auto& t : th) t.join();
    double worst = 0, e2 = 0, s2 = 0;
    for (int r = 0; r < rows; ++r) worst = std::max(worst, std::sqrt(err[(size_t) r] / size[(size_t) r])), e2 += err[(size_t) r], s2 += size[(size_t) r];
    std::printf("latent %d, hidden %d, %d experts, %d rows: error of the outputs %.3f%% together, %.3f%% in the worst row (%.0f%% of the hidden "
                "values above zero)\n", latent, ff, n, rows, 100 * std::sqrt(e2 / s2), 100 * worst,
                100 * std::accumulate(live.begin(), live.end(), 0.0) / ((double) rows * ff));
    expect(std::sqrt(e2 / s2) < 0.02 && worst < 0.04, "the experts' outputs against double precision");
    for (auto* b : own) cudaFree(b);
    for (void* v : {(void*) d_a4x, (void*) d_h, (void*) d_x, (void*) d_gsx, (void*) d_gsh, (void*) d_out, (void*) d_bounds, (void*) d_ids,
                    (void*) d_dst, (void*) d_tile, (void*) d_blk, (void*) d_up, (void*) d_down})
        cudaFree(v);
}

// A prompt chunk's experts of one layer: 16,384 rows, 10 of 512 experts each, the matrices of 32 experts used in turn.
void bench(cudaStream_t st) {
    constexpr int kLatent = 768, kHidden = 4096, kExperts = 512, kOwn = 32, kTokens = 16384, kPick = 10;
    std::mt19937 g(5);
    std::vector<unsigned long long> up_at, down_at;
    const size_t down_off = (size_t) kHidden * (kLatent / 64) * 36, bytes = 2 * down_off + 16;
    std::vector<uint8_t*> own;
    for (int e = 0; e < kOwn; ++e) {
        std::vector<uint8_t> b;
        std::vector<float> values;
        random_matrix(g, kHidden, kLatent, b, values);
        random_matrix(g, kLatent, kHidden, b, values);
        const float tail[4] = {0.05f, 0.05f, 0.01f, 0.f};
        b.insert(b.end(), (const uint8_t*) tail, (const uint8_t*) tail + 16);
        own.push_back(dev(b));
    }
    for (int e = 0; e < kExperts; ++e) up_at.push_back((unsigned long long) own[(size_t) (e % kOwn)]), down_at.push_back(up_at.back() + down_off);
    std::vector<std::vector<int32_t>> of((size_t) kExperts);
    for (int t = 0; t < kTokens; ++t)
        for (int k = 0; k < kPick; ++k) of[(size_t) ((g() % kExperts) * (g() % kExperts) / kExperts)].push_back(t);   // some far oftener than others
    std::vector<int32_t> bounds(1, 0), ids;
    for (const auto& v : of) ids.insert(ids.end(), v.begin(), v.end()), bounds.push_back((int32_t) ids.size());
    const int64_t rows = (int64_t) ids.size();
    std::vector<float> x((size_t) kTokens * kLatent);
    for (float& v : x) v = (float) ((int) (g() >> 8) - (1 << 23)) / (1 << 23);
    float *d_x = dev(x), *d_gsx = dev(std::vector<float>(kTokens)), *d_gsh = dev(std::vector<float>(fp4::scale_count(rows, kExperts))),
          *d_out = dev(std::vector<float>((size_t) rows * kLatent));
    const int64_t room = (rows + 1) / 2 + kTokens;
    uint8_t *d_a4x = dev(std::vector<uint8_t>(fp4::token_bytes(kTokens, 2 * kLatent))), *d_h = nullptr;
    ck(cudaMalloc((void**) &d_h, fp4::a4_bytes(room, 2 * kHidden, kExperts)), "planes");
    int32_t *d_bounds = dev(bounds), *d_ids = dev(ids), *d_tile = dev(std::vector<int32_t>(2 * kExperts + 2)), *d_blk = dev(std::vector<int32_t>(2 * kExperts + 2));
    auto *d_up = dev(up_at), *d_down = dev(down_at);
    fp4::Product p;
    p.blobs = d_up, p.n = kExperts, p.blocks = fp4::max_blocks(room, kExperts), p.bounds = d_bounds;
    p.w_rows = kHidden, p.w_cols = kLatent, p.two = true, p.a4 = d_a4x, p.gs = d_gsx, p.ids = d_ids, p.tokens = kTokens, p.tail_off = bytes - 16;
    fp4::Product q = p;
    q.blobs = d_down, q.w_rows = kLatent, q.w_cols = kHidden, q.a4 = d_h, q.gs = d_gsh, q.ids = nullptr, q.dst = d_out, q.ld_dst = kLatent;
    cudaEvent_t ev[6];
    for (auto& e : ev) cudaEventCreate(&e);
    float best[3] = {1e9f, 1e9f, 1e9f};
    for (int i = 0; i < 6; ++i) {
        cudaEventRecord(ev[0], st);
        fp4::quantize_tokens(d_x, kTokens, kLatent, kLatent, d_a4x, d_gsx, st, true);
        fp4::plan_halves(d_bounds, kExperts, rows, d_tile, d_blk, st);
        cudaEventRecord(ev[1], st);
        for (int part = 0; part < 2; ++part) {
            p.tile_off = q.tile_off = d_tile + part * (kExperts + 1), p.blk_off = q.blk_off = d_blk + part * (kExperts + 1);
            fp4::run_relu2(p, 16.f, d_h, d_gsh, st);
            cudaEventRecord(ev[2 + 2 * part], st);
            fp4::run(q, st);
            cudaEventRecord(ev[3 + 2 * part], st);
        }
        ck(cudaStreamSynchronize(st), "bench");
        float ms[5];
        for (int k = 0; k < 5; ++k) cudaEventElapsedTime(&ms[k], ev[k], ev[k + 1]);
        best[0] = std::min(best[0], ms[0]), best[1] = std::min(best[1], ms[1] + ms[3]), best[2] = std::min(best[2], ms[2] + ms[4]);
    }
    q.colmajor = true;   // (the bytes read as the other layout: the time does not depend on them)
    float cm_ms = 1e9f;
    for (int i = 0; i < 6; ++i) {
        cudaEventRecord(ev[0], st);
        for (int part = 0; part < 2; ++part) {
            q.tile_off = d_tile + part * (kExperts + 1), q.blk_off = d_blk + part * (kExperts + 1);
            fp4::run(q, st);
        }
        cudaEventRecord(ev[1], st);
        ck(cudaStreamSynchronize(st), "bench");
        float ms = 0;
        cudaEventElapsedTime(&ms, ev[0], ev[1]);
        cm_ms = std::min(cm_ms, ms);
    }
    const double macs = (double) rows * kLatent * kHidden;
    std::printf("bench %lld rows of %d experts: latent rows and plan %.3f ms, up and squared ReLU %.3f ms (%.0f TMAC/s), down %.3f ms (%.0f TMAC/s), "
                "column-major %.3f ms\n",
                (long long) rows, kExperts, best[0], best[1], macs / best[1] * 1e-9, best[2], macs / best[2] * 1e-9, cm_ms);
}

}  // namespace

int main(int argc, char** argv) {
    int major = 0, device = 0;
    if (cudaGetDevice(&device) != cudaSuccess || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess || major < 12) {
        std::printf("no Blackwell card\n");
        return 77;
    }
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");
    test(768, 4096, {0, 1, 63, 64, 0, 65, 129, 300}, st);
    test(1536, 7168, {3, 64, 0, 130}, st);
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) bench(st);
    std::printf(g_fail ? "moe_fp4_relu2_test: %d FAILED\n" : "moe_fp4_relu2_test: all passed\n", g_fail);
    return g_fail != 0;
}
