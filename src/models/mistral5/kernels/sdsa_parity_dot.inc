// src/models/mistral5/kernels/sdsa_parity_dot.inc - a one-head indexer scored by the plain dot product (idx_prepare without a
// key norm) on the kernels of four heads. Included inside sdsa_parity.cpp's anonymous namespace.

// The heads q, -q, 0 and 0 and their weights, the scores against the FP64 dot product of the same codes, the decode and panel
// kernels against the wide one, and the best keys against a full sort. Rows and keys of very different sizes, as projections
// without a norm give them, and about half the scores below zero.
void test_idx_dot(cudaStream_t st) {
    constexpr int kH = 4, kTop = 2048, kRows = 32;
    constexpr int64_t kKeys = 20000;
    constexpr float kSent = -12345.0f;
    auto q = rnd((size_t) kRows * kIdxDim, -1.f, 1.f, 901), kw = rnd((size_t) kKeys * kIdxDim, -1.f, 1.f, 902);
    for (size_t i = 0; i < q.size(); ++i) q[i] *= std::exp2((float) (i / kIdxDim % 9) - 4.f);
    for (size_t i = 0; i < kw.size(); ++i) kw[i] *= std::exp2((float) (i / kIdxDim % 7) - 3.f);
    std::vector<int32_t> kpos((size_t) kKeys), qpos((size_t) kRows);
    std::iota(kpos.begin(), kpos.end(), 0);
    std::iota(qpos.begin(), qpos.end(), (int32_t) kKeys - kRows);

    SdsaCache c{};
    c.fmt = KvFmt::Fp8;
    c.cs = 720;
    c.idx = zeros<uint8_t>((size_t) kKeys * (size_t) c.cs);
    float *d_q = dev(q), *d_kw = dev(kw);
    int32_t *d_kpos = dev(kpos), *d_qpos = dev(qpos);
    float *d_qf = zeros<float>((size_t) kRows * kH * kIdxDim), *d_qw = zeros<float>((size_t) kRows * kH);
    idx_prepare(nullptr, d_kw, kIdxDim, nullptr, nullptr, 0.f, d_kpos, (int) kKeys, 0, 1.f, c, nullptr, nullptr, st);
    idx_prepare(d_q, d_kw + (size_t) (kKeys - kRows) * kIdxDim, kIdxDim, nullptr, nullptr, 0.f, d_qpos, kRows, kH, 1.f, c, d_qf, d_qw, st);
    ck(cudaStreamSynchronize(st), "dot prepare");
    const auto qf = host(d_qf, (size_t) kRows * kH * kIdxDim), qw = host(d_qw, (size_t) kRows * kH);
    const auto idx = host(c.idx, (size_t) kKeys * (size_t) c.cs);
    bool heads = true;
    double round_q = 0, round_k = 0;
    for (int r = 0; r < kRows; ++r) {
        const float *f = qf.data() + (size_t) r * kH * kIdxDim, *w = qw.data() + (size_t) r * kH;
        heads = heads && w[0] > 0.f && w[1] == -w[0] && w[2] == 0.f && w[3] == 0.f;
        float most = 0.f;
        for (int d = 0; d < kIdxDim; ++d) most = std::max(most, std::fabs(q[(size_t) r * kIdxDim + d]));
        for (int d = 0; d < kIdxDim; ++d) {
            heads = heads && f[kIdxDim + d] == -f[d] && f[2 * kIdxDim + d] == 0.f && f[3 * kIdxDim + d] == 0.f;
            round_q = std::max(round_q, std::fabs((double) f[d] * w[0] - q[(size_t) r * kIdxDim + d]) / most);
        }
    }
    const auto key = [&](int64_t k, int d) {
        float s = 0.f;
        const uint8_t* row = idx.data() + (size_t) k * (size_t) c.cs;
        std::memcpy(&s, row + kIdxDim, 4);
        return (double) host_e4m3(row[d]) * s;
    };
    for (int64_t k = 0; k < kKeys; k += 97) {
        double most = 0;
        for (int d = 0; d < kIdxDim; ++d) most = std::max(most, std::fabs((double) kw[(size_t) k * kIdxDim + d]));
        for (int d = 0; d < kIdxDim; ++d) round_k = std::max(round_k, std::fabs(key(k, d) - kw[(size_t) k * kIdxDim + d]) / most);
    }
    std::printf("idx dot: largest rounding, of a row's largest value: queries %.4f, keys %.4f\n", round_q, round_k);
    expect(heads, "idx dot: the heads are q, -q, 0 and 0, weighted 1, -1, 0 and 0");
    expect(round_q <= 0.0358 && round_k <= 0.0358, "idx dot: queries and keys round to E4M3 once, without a norm");

    const size_t n = (size_t) kRows * (size_t) kKeys;
    float *d_ref = zeros<float>(n), *d_got = zeros<float>(n);
    fill_sentinel_f32(d_ref, n, kSent, st);
    idx_scores(d_qf, d_qw, d_qpos, kRows, kH, kTop, c, kKeys, d_ref, kKeys, st);
    ck(cudaStreamSynchronize(st), "dot scores");
    const auto ref = host(d_ref, n);
    double worst = 0;
    size_t below = 0, seen = 0;
    for (int r = 0; r < kRows; r += 5)
        for (int64_t k = 0; k <= qpos[(size_t) r]; k += 3) {
            double dot = 0, size = 0;
            for (int d = 0; d < kIdxDim; ++d) {
                const double p = (double) qf[(size_t) r * kH * kIdxDim + d] * qw[(size_t) r * kH] * key(k, d);
                dot += p, size += std::fabs(p);
            }
            const double got = ref[(size_t) r * (size_t) kKeys + (size_t) k];
            worst = std::max(worst, std::fabs(got - dot) / size);
            below += got < 0, ++seen;
        }
    std::printf("idx dot: scores against FP64, of the products' sizes added up: %.2e; %.0f%% below zero\n", worst, 100.0 * below / seen);
    expect(worst < 1e-6, "idx dot: the four heads add up to the dot product");
    expect(below > seen / 4 && below < seen * 3 / 4, "idx dot: scores below zero are kept");

    for (int rows : {1, 4, 16}) {
        fill_sentinel_f32(d_got, n, kSent, st);
        idx_scores(d_qf, d_qw, d_qpos, rows, kH, kTop, c, kKeys, d_got, kKeys, st);
        ck(cudaStreamSynchronize(st), "dot decode scores");
        const auto got = host(d_got, n);
        bool same = true;
        for (int r = 0; r < rows; ++r)
            same = same && std::equal(got.begin() + r * kKeys, got.begin() + r * kKeys + qpos[(size_t) r] + 1, ref.begin() + r * kKeys);
        expect(same, "idx dot: a decode window's scores are the wide kernel's");
    }
    uint32_t* d_kp = zeros<uint32_t>(idx_panel_key_bytes((int) kKeys) / sizeof(uint32_t));
    float* d_qp = zeros<float>(idx_panel_query_bytes(kRows) / sizeof(float));
    fill_sentinel_f32(d_got, n, kSent, st);
    idx_panels(c, (int) kKeys, d_qf, kRows, d_kp, d_qp, st);
    idx_panel_scores(d_qp, d_qw, d_qpos, kRows, kTop, d_kp, (int) kKeys, d_got, kKeys, st);
    ck(cudaStreamSynchronize(st), "dot panels");
    const PanelCmp p = compare_scores_bits(ref, host(d_got, n), qpos, kRows, kKeys, kTop, kSent);
    std::printf("idx dot: panels differ in %zu of %zu scores (max_ulp %u)\n", p.diffs, p.checked, p.max_ulp);
    expect(p.diffs == 0 && p.oob_diffs == 0, "idx dot: the prompt's panels give the same bits");

    int32_t* d_sel = zeros<int32_t>((size_t) kRows * kTop);
    void* scr = nullptr;
    ck(cudaMalloc(&scr, idx_topk_scratch_bytes(kRows, kTop, kKeys)), "dot topk scratch");
    idx_topk(d_ref, kKeys, d_qpos, kRows, kTop, kKeys, d_sel, scr, st);
    ck(cudaStreamSynchronize(st), "dot topk");
    auto sel = host(d_sel, (size_t) kRows * kTop);
    bool best = true;
    for (int r = 0; r < kRows; ++r) {
        std::sort(sel.begin() + r * kTop, sel.begin() + (r + 1) * kTop);
        const auto want = cpu_topk_ref(ref.data() + (size_t) r * (size_t) kKeys, qpos[(size_t) r] + 1, kTop);
        best = best && std::equal(want.begin(), want.end(), sel.begin() + r * kTop);
    }
    expect(best, "idx dot: the best 2,048 keys of every row");
    for (void* v : {(void*) c.idx, (void*) d_q, (void*) d_kw, (void*) d_kpos, (void*) d_qpos, (void*) d_qf, (void*) d_qw, (void*) d_ref,
                    (void*) d_got, (void*) d_kp, (void*) d_qp, (void*) d_sel, scr})
        cudaFree(v);
}
