#define ACCELERATE_NEW_LAPACK
#include "ears.h"
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

static uint32_t cdiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }
static constexpr size_t kLayerBytes = size_t(E_MAX_TOKENS) * E_DIM * 4;   // one fp32 sequence in xs

namespace {
using f16 = _Float16;

struct Family { const char *name; int start, stop; };
const Family kFamilies[] = {{"emotion", 0, 40}, {"voicenet", 40, 97}, {"genuineness_blend_quality", 97, 100},
                            {"empathic_plus", 100, 119}, {"audiobox", 119, 123}, {"dnsmos", 123, 130},
                            {"burst_count", 130, 131}, {"voiceclap_attributes", 131, 192}};

// torch Linear weight [N][K] -> fp16 [K][ldd] at column col0 (blocked transpose)
void linear_t(f16 *dst, const float *w, uint32_t N, uint32_t K, uint32_t ldd, uint32_t col0) {
    for (uint32_t n0 = 0; n0 < N; n0 += 64)
        for (uint32_t k0 = 0; k0 < K; k0 += 64)
            for (uint32_t n = n0; n < std::min(N, n0 + 64); ++n)
                for (uint32_t k = k0; k < std::min(K, k0 + 64); ++k) dst[size_t(k) * ldd + col0 + n] = f16(w[size_t(n) * K + k]);
}
// torch Conv1d weight [O][C][T] -> fp16 [(t * C + c)][O]: the GEMM weight for a conv over a padded row-major map
void conv_t(f16 *dst, const float *w, uint32_t O, uint32_t C, uint32_t T) {
    for (uint32_t o = 0; o < O; ++o)
        for (uint32_t c = 0; c < C; ++c)
            for (uint32_t t = 0; t < T; ++t) dst[(static_cast<size_t>(t) * C + c) * O + o] = f16(w[(static_cast<size_t>(o) * C + c) * T + t]);
}

void layer_norm(const float *x, int n, const float *g, const float *b, float *y) {
    double s = 0, q = 0;
    for (int i = 0; i < n; ++i) s += x[i];
    const double mean = s / n;
    for (int i = 0; i < n; ++i) { const double d = x[i] - mean; q += d * d; }
    const float rstd = float(1.0 / std::sqrt(q / n + 1e-5));
    for (int i = 0; i < n; ++i) y[i] = float(x[i] - mean) * rstd * g[i] + b[i];
}
inline float gelu(float v) { return 0.5f * v * (1.0f + std::erf(v * 0.70710678118654752f)); }
std::vector<float> split_softmax(const float *x, int n) {
    float mx = x[0];
    for (int i = 1; i < n; ++i) mx = std::max(mx, x[i]);
    std::vector<float> p(static_cast<size_t>(n));
    float s = 0;
    for (int i = 0; i < n; ++i) { p[size_t(i)] = std::exp(x[i] - mx); s += p[size_t(i)]; }
    for (float &v : p) v /= s;
    return p;
}
std::vector<std::string> lines(const StTensor &t) {
    std::vector<std::string> out;
    const char *p = static_cast<const char *>(t.data), *e = p + t.bytes, *s = p;
    for (; p <= e; ++p)
        if (p == e || *p == '\n') { out.emplace_back(s, p); s = p + 1; }
    return out;
}
}  // namespace

Ears::Ears(Gpu &g, const std::string &weights, const std::string &meta) : g_(g) {
    w_ = std::make_unique<SafeTensors>(weights);
    meta_ = std::make_unique<SafeTensors>(meta);
    const SafeTensors &W = *w_;
    score_names = lines(meta_->get("score_names"));
    class_names = lines(meta_->get("class_names"));
    auto f64 = [&](const char *k) { return static_cast<const double *>(meta_->get(k).data); };
    score_mean = f64("score_mean"); score_std = f64("score_std");
    display_median = f64("display_median"); display_std = f64("display_std");
    cps_mean = f64("cps_norm")[0]; cps_std = f64("cps_norm")[1];
    if (score_names.size() != 192 || class_names.size() != size_t(W.get("event_head.3.bias").numel()))
        throw std::runtime_error("metadata does not match the weights");

    auto f32 = [&](const std::string &k) { return W.f32(k); };
    auto up = [&](const std::string &k) { const StTensor &t = W.get(k); Buf b = g.alloc(t.bytes); std::memcpy(b.ptr(), t.data, t.bytes); return b; };
    auto half = [&](size_t n) { return g.alloc(n * 2); };

    // log-mel tables: periodic Hann (torch.hann_window), exact DFT angles, the extractor's filterbank
    win_ = g.alloc(E_NFFT * 4);
    tw_ = g.alloc(E_NFFT * 8);
    for (int i = 0; i < E_NFFT; ++i) {
        win_.as<float>()[i] = float(0.5 - 0.5 * std::cos(2.0 * M_PI * i / E_NFFT));
        tw_.as<float>()[2 * i] = float(std::cos(2.0 * M_PI * i / E_NFFT));
        tw_.as<float>()[2 * i + 1] = float(-std::sin(2.0 * M_PI * i / E_NFFT));
    }
    filt_ = g.alloc(E_MELS * E_FREQS * 4);
    std::memcpy(filt_.ptr(), meta_->f32("mel_filters", E_MELS * E_FREQS), E_MELS * E_FREQS * 4);

    wc1_ = half(3 * E_MELS * E_DIM); bc1_ = up("encoder.conv1.bias");
    wc2_ = half(3 * E_DIM * E_DIM); bc2_ = up("encoder.conv2.bias");
    pos_ = up("encoder.embed_positions.weight");
    lnfg_ = up("encoder.layer_norm.weight"); lnfb_ = up("encoder.layer_norm.bias");
    fh0g_ = up("frame_head.0.weight"); fh0b_ = up("frame_head.0.bias");
    wf1_ = half(E_DIM * E_FH); bf1_ = up("frame_head.1.bias");
    wf3_ = half(7 * E_FH * E_FH); bf3_ = up("frame_head.3.bias");
    std::vector<std::function<void()>> jobs;
    jobs.push_back([&] { conv_t(wc1_.as<f16>(), f32("encoder.conv1.weight"), E_DIM, E_MELS, 3); });
    jobs.push_back([&] { conv_t(wc2_.as<f16>(), f32("encoder.conv2.weight"), E_DIM, E_DIM, 3); });
    jobs.push_back([&] { linear_t(wf1_.as<f16>(), f32("frame_head.1.weight"), E_FH, E_DIM, E_FH, 0); });
    jobs.push_back([&] { conv_t(wf3_.as<f16>(), f32("frame_head.3.weight"), E_FH, E_FH, 7); });
    for (int l = 0; l < E_LAYERS; ++l) {
        Layer &L = layers_[l];
        const std::string p = "encoder.layers." + std::to_string(l) + ".";
        L.ln1g = up(p + "self_attn_layer_norm.weight"); L.ln1b = up(p + "self_attn_layer_norm.bias");
        L.ln2g = up(p + "final_layer_norm.weight"); L.ln2b = up(p + "final_layer_norm.bias");
        L.wqkv = half(static_cast<size_t>(E_DIM) * E_QKV); L.bqkv = g.alloc(E_QKV * 4);
        std::memcpy(L.bqkv.as<float>(), f32(p + "self_attn.q_proj.bias"), E_DIM * 4);       // k_proj has no bias
        std::memcpy(L.bqkv.as<float>() + 2 * E_DIM, f32(p + "self_attn.v_proj.bias"), E_DIM * 4);
        L.wo = half(static_cast<size_t>(E_DIM) * E_DIM); L.bo = up(p + "self_attn.out_proj.bias");
        L.w1 = half(static_cast<size_t>(E_DIM) * E_FF); L.b1 = up(p + "fc1.bias");
        L.w2 = half(static_cast<size_t>(E_FF) * E_DIM); L.b2 = up(p + "fc2.bias");
        jobs.push_back([&, p] { linear_t(L.wqkv.as<f16>(), f32(p + "self_attn.q_proj.weight"), E_DIM, E_DIM, E_QKV, 0); });
        jobs.push_back([&, p] { linear_t(L.wqkv.as<f16>(), f32(p + "self_attn.k_proj.weight"), E_DIM, E_DIM, E_QKV, E_DIM); });
        jobs.push_back([&, p] { linear_t(L.wqkv.as<f16>(), f32(p + "self_attn.v_proj.weight"), E_DIM, E_DIM, E_QKV, 2 * E_DIM); });
        jobs.push_back([&, p] { linear_t(L.wo.as<f16>(), f32(p + "self_attn.out_proj.weight"), E_DIM, E_DIM, E_DIM, 0); });
        jobs.push_back([&, p] { linear_t(L.w1.as<f16>(), f32(p + "fc1.weight"), E_FF, E_DIM, E_FF, 0); });
        jobs.push_back([&, p] { linear_t(L.w2.as<f16>(), f32(p + "fc2.weight"), E_DIM, E_FF, E_DIM, 0); });
    }
    dispatch_apply_f(jobs.size(), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &jobs,
                     [](void *ctx, size_t i) { (*static_cast<std::vector<std::function<void()>> *>(ctx))[i](); });

    // frame tail: w = [1x1 conv (384)] [onset taps k0..k2 (3 x 384)] [log-duration taps k0..k2], b = [frame, onset, logdur]
    tailw_ = g.alloc(7 * E_FH * 4);
    tailb_ = g.alloc(16);
    {
        float *tw = tailw_.as<float>();
        std::memcpy(tw, f32("frame_head.5.weight"), E_FH * 4);
        const float *wp = f32("proposal_head.weight");   // [2][384][3]
        for (int o = 0; o < 2; ++o)
            for (int k = 0; k < 3; ++k)
                for (int c = 0; c < E_FH; ++c) tw[E_FH + (o * 3 + k) * E_FH + c] = wp[(o * E_FH + c) * 3 + k];
        tailb_.as<float>()[0] = f32("frame_head.5.bias")[0];
        tailb_.as<float>()[1] = f32("proposal_head.bias")[0];
        tailb_.as<float>()[2] = f32("proposal_head.bias")[1];
    }

    // activations, sized for 30 s
    wave_ = g.alloc(480000 * 4);
    logmel_ = g.alloc(static_cast<size_t>(E_MAX_FRAMES) * E_MELS * 4);
    fmax_ = g.alloc(E_MAX_FRAMES * 4);
    melp = half(static_cast<size_t>(E_MAX_FRAMES + 2) * E_MELS);
    h1p = half(static_cast<size_t>(E_MAX_FRAMES + 2) * E_DIM);
    for (Out &o : out_) {
        o.xs = g.alloc(static_cast<size_t>(E_LAYERS + 1) * kLayerBytes);
        o.fin = g.alloc(kLayerBytes);
        o.means = g.alloc(E_LAYERS * E_DIM * 4);
        o.pooled = g.alloc(4 * E_DIM * 4);
        o.ftail = g.alloc(3 * E_MAX_TOKENS * 4);
    }
    xs = out_[0].xs; fin = out_[0].fin; means = out_[0].means; pooled = out_[0].pooled; ftail = out_[0].ftail;
    xh_ = half(static_cast<size_t>(E_MAX_TOKENS) * E_DIM);
    qkv_ = half(static_cast<size_t>(E_MAX_TOKENS) * E_QKV);
    ao_ = half(static_cast<size_t>(E_MAX_TOKENS) * E_DIM);
    hbuf_ = half(static_cast<size_t>(E_MAX_TOKENS) * E_FF);
    fpad_ = half(static_cast<size_t>(E_MAX_TOKENS + 6) * E_FH);
    ybuf_ = half(static_cast<size_t>(E_MAX_TOKENS) * E_FH);
}

double Ears::encode(const float *wave, uint32_t len, const std::function<void(const std::string &)> &tap, int slot, bool wait) {
    if (len > 480000) len = 480000;
    if (len < 2 * E_HOP) throw std::runtime_error("clip too short");
    frames = len / E_HOP;
    frames_even = frames + (frames & 1);
    tokens = frames_even / 2;
    const uint32_t n = tokens, rows = frames_even + 2;
    Out &O = out_[slot];
    O.tokens = n;
    xs = O.xs; fin = O.fin; means = O.means; pooled = O.pooled; ftail = O.ftail;
    std::memcpy(wave_.ptr(), wave, size_t(len) * 4);
    double gpu = 0;
    auto stage = [&](const char *name) {
        if (tap) { gpu += g_.end_wait(); tap(name); g_.begin(); }
        else g_.barrier();
    };
    auto gemm = [&](const char *k, Buf A, Buf B, Buf C, Buf bias, Buf aux, uint32_t M, uint32_t K, uint32_t N, uint32_t lda) {
        g_.dispatch(k, {A, B, C, bias, aux}, GemmP{M, K, N, lda, N, N}, MTL::Size(cdiv(N, 128), cdiv(M, 64), 1), MTL::Size(128, 1, 1));
    };
    auto norm = [&](const char *k, Buf x, Buf gm, Buf bt, Buf yh, Buf yf) {
        g_.dispatch(k, {x, gm, bt, yh, yf}, NormP{n, 1e-5f}, MTL::Size(n, 1, 1), MTL::Size(256, 1, 1));
    };
    auto layer = [&](int l) { return xs.at(static_cast<size_t>(l) * kLayerBytes); };

    g_.begin();
    g_.dispatch("mel_power", {wave_, win_, tw_, filt_, logmel_, fmax_}, MelP{len, frames}, MTL::Size(frames, 1, 1), MTL::Size(256, 1, 1));
    g_.dispatch("zero_half", {h1p.at(static_cast<size_t>(frames_even + 1) * E_DIM * 2)}, ZeroP{E_DIM}, MTL::Size(cdiv(E_DIM, 256), 1, 1), MTL::Size(256, 1, 1));
    g_.dispatch("zero_half", {fpad_.at(static_cast<size_t>(n + 3) * E_FH * 2)}, ZeroP{3 * E_FH}, MTL::Size(cdiv(3 * E_FH, 256), 1, 1), MTL::Size(256, 1, 1));
    g_.barrier();
    g_.dispatch("mel_out", {logmel_, fmax_, melp}, MelOutP{frames, rows}, MTL::Size(cdiv(rows, 16), 1, 1), MTL::Size(128, 1, 1));
    stage("mel");
    gemm("gemm_gelu", melp, wc1_, h1p.at(E_DIM * 2), bc1_, bc1_, frames_even, 3 * E_MELS, E_DIM, E_MELS);
    stage("conv1");
    gemm("gemm_gelu_pos", h1p, wc2_, layer(0), bc2_, pos_, n, 3 * E_DIM, E_DIM, 2 * E_DIM);
    stage("conv2");
    const float scale_log2 = 0.125f * float(M_LOG2E);   // Whisper scales q by head_dim^-0.5 (a power of two)
    for (int l = 0; l < E_LAYERS; ++l) {
        const Layer &L = layers_[l];
        Buf X = layer(l), XN = layer(l + 1);
        norm("layernorm_h", X, L.ln1g, L.ln1b, xh_, xh_);
        g_.barrier();
        gemm("gemm_half", xh_, L.wqkv, qkv_, L.bqkv, L.bqkv, n, E_DIM, E_QKV, E_DIM);
        g_.barrier();
        g_.dispatch("attention", {qkv_, ao_}, AttnP{n, scale_log2}, MTL::Size(cdiv(n, 64), E_HEADS, 1), MTL::Size(128, 1, 1));
        g_.barrier();
        gemm("gemm_resid", ao_, L.wo, XN, L.bo, X, n, E_DIM, E_DIM, E_DIM);
        g_.barrier();
        norm("layernorm_h", XN, L.ln2g, L.ln2b, xh_, xh_);
        g_.barrier();
        gemm("gemm_gelu", xh_, L.w1, hbuf_, L.b1, L.b1, n, E_DIM, E_FF, E_DIM);
        g_.barrier();
        gemm("gemm_resid", hbuf_, L.w2, XN, L.b2, XN, n, E_FF, E_DIM, E_FF);
        stage(("layer" + std::to_string(l)).c_str());
    }
    norm("layernorm_f", layer(E_LAYERS), lnfg_, lnfb_, xh_, fin);
    g_.barrier();
    g_.dispatch("stats", {layer(1), fin, means, pooled}, StatP{n}, MTL::Size(E_DIM / 256, E_LAYERS + 1, 1), MTL::Size(256, 1, 1));
    norm("layernorm_h", fin, fh0g_, fh0b_, xh_, xh_);
    stage("final");
    gemm("gemm_gelu", xh_, wf1_, fpad_.at(3 * E_FH * 2), bf1_, bf1_, n, E_DIM, E_FH, E_DIM);
    g_.barrier();
    gemm("gemm_gelu", fpad_, wf3_, ybuf_, bf3_, bf3_, n, 7 * E_FH, E_FH, E_FH);
    g_.barrier();
    g_.dispatch("frame_tail", {ybuf_, fpad_, tailw_, tailb_, ftail}, StatP{n}, MTL::Size(cdiv(n, 4), 1, 1), MTL::Size(128, 1, 1));
    if (tap || wait) gpu += g_.end_wait();
    else g_.commit();
    if (tap) tap("frame");
    return gpu;
}

// ---------------------------------------------------------------- clip heads on the CPU, fp32 as in PyTorch
namespace {
struct Heads {
    const SafeTensors &W;
    const float *f(const std::string &k) const { return W.f32(k); }
    int rows(const std::string &k) const { return int(W.get(k).shape.at(0)); }
    void linear(const std::string &p, const float *x, int K, float *y) const {   // y = W x + b, W [N][K]
        const int N = rows(p + ".weight");
        cblas_sgemv(CblasRowMajor, CblasNoTrans, N, K, 1.0f, f(p + ".weight"), K, x, 1, 0.0f, y, 1);
        const float *b = f(p + ".bias");
        for (int i = 0; i < N; ++i) y[i] += b[i];
    }
    // LayerNorm -> Linear(in, hidden) -> GELU -> Linear(hidden, out); hidden is 512 (clip heads) or 256 (event head)
    std::vector<float> clip_head(const std::string &p, const float *x, int in) const {
        const int hidden = rows(p + ".1.weight");
        std::vector<float> t(static_cast<size_t>(in)), a(static_cast<size_t>(hidden)), y(static_cast<size_t>(rows(p + ".3.weight")));
        layer_norm(x, in, f(p + ".0.weight"), f(p + ".0.bias"), t.data());
        linear(p + ".1", t.data(), in, a.data());
        for (float &v : a) v = gelu(v);
        linear(p + ".3", a.data(), hidden, y.data());
        return y;
    }
    // LayerMixture: per-layer projection MLP, sample-specific softmax gate over layers, LayerNorm
    std::vector<float> mix(const std::string &p, const float *means /*[12][768]*/) const {
        const int L = E_LAYERS, w = rows(p + ".project.1.weight");
        std::vector<float> t(static_cast<size_t>(L) * E_DIM), a(static_cast<size_t>(L) * w), z(static_cast<size_t>(L) * w), gate(static_cast<size_t>(L)), s(static_cast<size_t>(w), 0.0f), out(static_cast<size_t>(w));
        for (int l = 0; l < L; ++l) layer_norm(means + l * E_DIM, E_DIM, f(p + ".project.0.weight"), f(p + ".project.0.bias"), &t[size_t(l) * E_DIM]);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, L, w, E_DIM, 1.0f, t.data(), E_DIM, f(p + ".project.1.weight"), E_DIM, 0.0f, a.data(), w);
        const float *b1 = f(p + ".project.1.bias"), *b3 = f(p + ".project.3.bias");
        for (int l = 0; l < L; ++l)
            for (int j = 0; j < w; ++j) a[size_t(l) * w + j] = gelu(a[size_t(l) * w + j] + b1[j]);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, L, w, w, 1.0f, a.data(), w, f(p + ".project.3.weight"), w, 0.0f, z.data(), w);
        const float *gw = f(p + ".gate.weight"), gb = f(p + ".gate.bias")[0], *lb = f(p + ".layer_bias");
        for (int l = 0; l < L; ++l) {
            float g = 0;
            for (int j = 0; j < w; ++j) { z[size_t(l) * w + j] += b3[j]; g += gw[j] * z[size_t(l) * w + j]; }
            gate[size_t(l)] = g + gb + lb[l];
        }
        const std::vector<float> wt = split_softmax(gate.data(), L);
        for (int l = 0; l < L; ++l)
            for (int j = 0; j < w; ++j) s[size_t(j)] += z[size_t(l) * w + j] * wt[size_t(l)];
        layer_norm(s.data(), w, f(p + ".out_norm.weight"), f(p + ".out_norm.bias"), out.data());
        return out;
    }
};
void normalize(std::vector<float> &v) {
    double s = 0;
    for (float x : v) s += double(x) * x;
    const float d = float(std::max(std::sqrt(s), 1e-12));
    for (float &x : v) x /= d;
}
std::vector<float> cat(const float *a, int na, const std::vector<float> &b) {
    std::vector<float> o(a, a + na);
    o.insert(o.end(), b.begin(), b.end());
    return o;
}
}  // namespace

void Ears::heads(EarsOutput &o, float thr, int max_events, int slot) {
    const Heads H{*w_};
    const Out &O = out_[slot];
    const int n = int(O.tokens);
    const float *M = O.means.as<float>(), *P = O.pooled.as<float>();
    o.tokens = O.tokens;
    o.scores = H.clip_head("score_head", P, 4 * E_DIM);
    for (const Family &fam : kFamilies) {
        const std::vector<float> z = H.mix(std::string("score_mix.") + fam.name, M);
        std::vector<float> d(static_cast<size_t>(fam.stop - fam.start));
        H.linear(std::string("score_delta.") + fam.name, z.data(), int(z.size()), d.data());
        for (int i = fam.start; i < fam.stop; ++i) o.scores[size_t(i)] += d[size_t(i - fam.start)];
    }
    { auto x = cat(P, 4 * E_DIM, H.mix("timbre_mix", M)); o.timbre = H.clip_head("timbre_head", x.data(), int(x.size())); normalize(o.timbre); }
    { auto x = cat(P, 4 * E_DIM, H.mix("identity_mix", M)); o.identity = H.clip_head("identity_head", x.data(), int(x.size())); normalize(o.identity); }
    { auto x = cat(P, 4 * E_DIM, H.mix("cps_mix", M)); o.cps = H.clip_head("cps_head", x.data(), int(x.size()))[0]; }
    const float *T = O.ftail.as<float>();
    o.frame.assign(T, T + n);
    o.onset.assign(T + E_MAX_TOKENS, T + E_MAX_TOKENS + n);
    o.log_duration.assign(T + 2 * E_MAX_TOKENS, T + 2 * E_MAX_TOKENS + n);

    // event proposals: onset peaks >= threshold, strongest first, 3-frame suppression, duration from the log head
    std::vector<float> prob(static_cast<size_t>(n));
    for (int t = 0; t < n; ++t) prob[size_t(t)] = 1.0f / (1.0f + std::exp(-o.onset[size_t(t)]));
    std::vector<int> peaks;
    for (int t = 0; t < n; ++t) {
        const float l = t > 0 ? prob[size_t(t - 1)] : -1.0f, r = t + 1 < n ? prob[size_t(t + 1)] : -1.0f;
        if (prob[size_t(t)] >= thr && prob[size_t(t)] >= l && prob[size_t(t)] > r) peaks.push_back(t);
    }
    std::stable_sort(peaks.begin(), peaks.end(), [&](int a, int b) { return prob[size_t(a)] > prob[size_t(b)]; });
    std::vector<int> chosen;
    for (int s : peaks) {
        bool near = false;
        for (int c : chosen) near |= std::abs(s - c) < 3;
        if (near) continue;
        chosen.push_back(s);
        if (int(chosen.size()) >= max_events) break;
    }
    std::vector<std::pair<int, int>> spans;
    for (int s : chosen) {
        const float ld = std::min(std::max(o.log_duration[size_t(s)], 0.0f), 8.0f);
        const int dur = int(std::nearbyint(double(std::expm1(ld))));   // Python round(): half to even
        spans.push_back({s, std::min(n, s + std::max(1, dur))});
    }
    std::sort(spans.begin(), spans.end());

    // event classes: mean over the event's frames of every layer output (mixture) and of the final sequence
    o.events.clear();
    const float *F = O.fin.as<float>();
    std::vector<float> lm(static_cast<size_t>(E_LAYERS) * E_DIM), local(E_DIM);
    for (auto [s, e] : spans) {
        const double inv = 1.0 / std::max(1, e - s);
        for (int l = 0; l <= E_LAYERS; ++l) {
            const float *src = l < E_LAYERS ? O.xs.as<float>() + size_t(l + 1) * E_MAX_TOKENS * E_DIM : F;
            float *dst = l < E_LAYERS ? &lm[size_t(l) * E_DIM] : local.data();
            for (int c = 0; c < E_DIM; ++c) {
                double acc = 0;
                for (int t = s; t < e; ++t) acc += src[size_t(t) * E_DIM + c];
                dst[c] = float(acc * inv);
            }
        }
        const std::vector<float> x = cat(local.data(), E_DIM, H.mix("event_mix", lm.data()));
        const std::vector<float> logits = H.clip_head("event_head", x.data(), int(x.size()));
        EarsEvent ev;
        ev.start = s;
        ev.end = e;
        ev.onset = prob[size_t(s)];
        ev.probs = split_softmax(logits.data(), int(logits.size()));
        o.events.push_back(std::move(ev));
    }
}
