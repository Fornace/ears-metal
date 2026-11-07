// Humaneness Ears Medium on Metal 4.1: Whisper log-mel, the Whisper Small encoder, pooling and the frame head.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "params.h"
using namespace metal;
using namespace mpp::tensor_ops;

// ---------------------------------------------------------------- log-mel (transformers WhisperFeatureExtractor, torch path)
// One frame per threadgroup: reflect-padded 400-sample window (periodic Hann), direct DFT of 201 bins against an exact
// angle table, power, 80 mel filters, log10(max(., 1e-10)). Writes the frame's max for the global clip.
kernel void mel_power(device const float *wave [[buffer(0)]], device const float *win [[buffer(1)]],
                      device const float2 *tw [[buffer(2)]], device const float *filt [[buffer(3)]],
                      device float *logmel [[buffer(4)]], device float *fmax [[buffer(5)]],
                      constant MelP &p [[buffer(6)]], uint t [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float xs[E_NFFT];
    threadgroup float pw[E_FREQS];
    threadgroup float red[8];
    const int L = int(p.samples);
    for (uint i = tid; i < E_NFFT; i += 256) {
        int j = int(t) * E_HOP - E_NFFT / 2 + int(i);
        if (j < 0) j = -j;
        if (j >= L) j = 2 * (L - 1) - j;
        xs[i] = wave[j] * win[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < E_FREQS) {
        float re = 0.0f, im = 0.0f;
        uint idx = 0;
        for (uint i = 0; i < E_NFFT; ++i) {
            const float2 cs = tw[idx];
            re = fma(xs[i], cs.x, re);
            im = fma(xs[i], cs.y, im);
            idx += tid;
            if (idx >= E_NFFT) idx -= E_NFFT;
        }
        pw[tid] = re * re + im * im;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v = -INFINITY;
    if (tid < E_MELS) {
        device const float *f = filt + tid * E_FREQS;
        float s = 0.0f;
        for (uint k = 0; k < E_FREQS; ++k) s = fma(f[k], pw[k], s);
        v = precise::log10(max(s, 1e-10f));
        logmel[t * E_MELS + tid] = v;
    }
    v = simd_max(v);
    if (lane == 0) red[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float m = red[0];
        for (uint i = 1; i < 8; ++i) m = max(m, red[i]);
        fmax[t] = m;
    }
}

// Padded mel map for conv1: row 0 and rows past the clip are zero; row r holds frame r - 1 as
// (max(logmel, clip max - 8) + 4) / 4, in fp16. 16 rows per threadgroup.
kernel void mel_out(device const float *logmel [[buffer(0)]], device const float *fmax [[buffer(1)]],
                    device half *melp [[buffer(2)]], constant MelOutP &p [[buffer(3)]],
                    uint g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[4];
    float m = -INFINITY;
    for (uint i = tid; i < p.frames; i += 128) m = max(m, fmax[i]);
    m = simd_max(m);
    if (lane == 0) red[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float lo = max(max(red[0], red[1]), max(red[2], red[3])) - 8.0f;
    for (uint e = tid; e < 16 * E_MELS; e += 128) {
        const uint r = g * 16 + e / E_MELS, c = e % E_MELS;
        if (r >= p.rows) break;
        float v = 0.0f;
        if (r >= 1 && r - 1 < p.frames) v = (max(logmel[(r - 1) * E_MELS + c], lo) + 4.0f) / 4.0f;
        melp[r * E_MELS + c] = half(v);
    }
}

kernel void zero_half(device half *x [[buffer(0)]], constant ZeroP &p [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if (i < p.count) x[i] = half(0.0f);
}

// ---------------------------------------------------------------- LayerNorm over 768, eps from params, fp32 statistics
// MODE 0: fp16 out, 1: fp32 out, 2: both. One row per threadgroup of 256 threads.
template <int MODE>
kernel void layernorm(device const float *x [[buffer(0)]], device const float *g [[buffer(1)]], device const float *b [[buffer(2)]],
                      device half *yh [[buffer(3)]], device float *yf [[buffer(4)]], constant NormP &p [[buffer(5)]],
                      uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[8];
    device const float *xr = x + ulong(row) * E_DIM;
    float v[3];
    float s = 0.0f;
    for (uint j = 0; j < 3; ++j) { v[j] = xr[tid + 256 * j]; s += v[j]; }
    s = simd_sum(s);
    if (lane == 0) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint i = 0; i < 8; ++i) tot += red[i];
    const float mean = tot / float(E_DIM);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float q = 0.0f;
    for (uint j = 0; j < 3; ++j) { const float d = v[j] - mean; q += d * d; }
    q = simd_sum(q);
    if (lane == 0) red[sg] = q;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float var = 0.0f;
    for (uint i = 0; i < 8; ++i) var += red[i];
    const float rstd = 1.0f / precise::sqrt(var / float(E_DIM) + p.eps);
    for (uint j = 0; j < 3; ++j) {
        const uint c = tid + 256 * j;
        const float y = (v[j] - mean) * rstd * g[c] + b[c];
        if (MODE != 1) yh[ulong(row) * E_DIM + c] = half(y);
        if (MODE != 0) yf[ulong(row) * E_DIM + c] = y;
    }
}
template [[host_name("layernorm_h")]] kernel void layernorm<0>(device const float *, device const float *, device const float *, device half *, device float *, constant NormP &, uint, uint, uint, uint);
template [[host_name("layernorm_f")]] kernel void layernorm<1>(device const float *, device const float *, device const float *, device half *, device float *, constant NormP &, uint, uint, uint, uint);

// ---------------------------------------------------------------- GEMM: C = epi(A[M,K] * B[K,N] + bias), 64x128 tiles
// A rows may overlap (lda < K): that is how the convolutions run as GEMMs over a padded row-major map.
// The bias is a row-broadcast view (stride 0) loaded by the library, so epilogues carry no index math.
enum { EPI_HALF = 0, EPI_GELU = 1, EPI_RESID = 2, EPI_GELU_POS = 3 };

static inline float erf_as(float x) {   // Abramowitz-Stegun 7.1.26, |err| < 1.5e-7
    const float s = sign(x), a = fabs(x);
    const float t = 1.0f / (1.0f + 0.3275911f * a);
    const float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * exp(-a * a);
    return s * y;
}
static inline float gelu(float v) { return 0.5f * v * (1.0f + erf_as(v * 0.70710678118654752f)); }

// EPI_HALF / EPI_GELU: fp16 out. EPI_RESID: C(fp32) = aux + A*B + bias (aux may alias C).
// EPI_GELU_POS: C(fp32) = gelu(A*B + bias) + aux[row] (aux = position table, row stride ldc).
template <int EPI>
kernel void gemm(device half *A [[buffer(0)]], device half *B [[buffer(1)]], device void *Cv [[buffer(2)]],
                 device float *bias [[buffer(3)]], device float *aux [[buffer(4)]], constant GemmP &p [[buffer(5)]],
                 uint3 tg [[threadgroup_position_in_grid]]) {
    const int N = int(p.N), M = int(p.M), c0 = int(tg.x) * 128, r0 = int(tg.y) * 64;
    if (c0 >= N) return;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(p.K, M), array<int32_t, 2>{1, int(p.lda)});
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tB(B, dextents<int32_t, 2>(N, p.K), array<int32_t, 2>{1, int(p.ldb)});
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tBias(bias, dextents<int32_t, 2>(N, M), array<int32_t, 2>{1, 0});
    constexpr auto d = matmul2d_descriptor(64, 128, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d, execution_simdgroups<4>> op;
    auto mA = tA.slice(0, r0);
    auto mB = tB.slice(c0, 0);
    auto mBias = tBias.slice(c0, r0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    if (EPI == EPI_RESID) {
        tensor<device float, dextents<int32_t, 2>, tensor_inline> tS(aux, dextents<int32_t, 2>(N, M), array<int32_t, 2>{1, int(p.ldc)});
        tensor<device float, dextents<int32_t, 2>, tensor_inline> tC((device float *)Cv, dextents<int32_t, 2>(N, M), array<int32_t, 2>{1, int(p.ldc)});
        auto mS = tS.slice(c0, r0);
        auto mC = tC.slice(c0, r0);
        auto bT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
        cT.load(mS);
        bT.load(mBias);
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] += bT[i];
        op.run(mA, mB, cT);
        cT.store(mC);
    } else if (EPI == EPI_GELU_POS) {
        tensor<device float, dextents<int32_t, 2>, tensor_inline> tP(aux, dextents<int32_t, 2>(N, M), array<int32_t, 2>{1, int(p.ldc)});
        tensor<device float, dextents<int32_t, 2>, tensor_inline> tC((device float *)Cv, dextents<int32_t, 2>(N, M), array<int32_t, 2>{1, int(p.ldc)});
        auto mP = tP.slice(c0, r0);
        auto mC = tC.slice(c0, r0);
        auto pT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
        cT.load(mBias);
        op.run(mA, mB, cT);
        pT.load(mP);
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = gelu(cT[i]) + pT[i];
        cT.store(mC);
    } else {
        cT.load(mBias);
        op.run(mA, mB, cT);
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tC((device half *)Cv, dextents<int32_t, 2>(N, M), array<int32_t, 2>{1, int(p.ldc)});
        auto mC = tC.slice(c0, r0);
        auto hT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), half>();
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) hT[i] = half(EPI == EPI_GELU ? gelu(cT[i]) : cT[i]);
        hT.store(mC);
    }
}
#define GEMM(NAME, EPI) template [[host_name(NAME)]] kernel void gemm<EPI>(device half *, device half *, device void *, \
    device float *, device float *, constant GemmP &, uint3);
GEMM("gemm_half", EPI_HALF)
GEMM("gemm_gelu", EPI_GELU)
GEMM("gemm_resid", EPI_RESID)
GEMM("gemm_gelu_pos", EPI_GELU_POS)

// ---------------------------------------------------------------- attention: flash softmax over one sequence, 12 heads of 64
// Fragment layout of a 16x32 matmul2d destination on one simdgroup: element i = f*8 + r*4 + j sits at
// row fm + r*8, column fn + f*16 + j.
static inline short2 frag_coord(ushort lane) {
    const short qid = short(lane >> 2);
    const short fm = (qid & 4) | short((lane >> 1) & 3);
    const short fn = short(((qid & 2) | short(lane & 1)) * 4);
    return short2(fn, fm);
}
constant constexpr ushort LDK = 72;

template <ushort FSTEP, typename T>
static inline void load_staged(thread T &dst, threadgroup const half *base) {
    #pragma clang loop unroll(full)
    for (ushort f = 0; f < 2; ++f)
        #pragma clang loop unroll(full)
        for (ushort r = 0; r < 2; ++r)
            *(thread half4 *)(&dst[f * 8 + r * 4]) = *(threadgroup const half4 *)(base + f * FSTEP + r * 8 * LDK);
}

template <int WM>
kernel void attention(device const half *qkv [[buffer(0)]], device half *out [[buffer(1)]],
                      constant AttnP &p [[buffer(2)]], uint3 tg [[threadgroup_position_in_grid]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                      ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half Ks[32 * LDK], Vs[32 * LDK];
    const short2 fc = frag_coord(lane);
    const uint head = tg.y;
    const int L = int(p.seq_len);
    const int q_i = int(tg.x) * (WM * 16) + int(sg) * 16 + fc.y;

    half qf[4][8];
    #pragma clang loop unroll(full)
    for (ushort r = 0; r < 2; ++r) {
        const int qi = min(q_i + r * 8, L - 1);
        device const half *src = qkv + ulong(qi) * E_QKV + head * E_DHEAD + fc.x;
        #pragma clang loop unroll(full)
        for (ushort id = 0; id < 4; ++id) {
            const half4 v = *(device const half4 *)(src + id * 16);
            qf[id][r * 4 + 0] = v.x; qf[id][r * 4 + 1] = v.y; qf[id][r * 4 + 2] = v.z; qf[id][r * 4 + 3] = v.w;
        }
    }
    float o[2][16];
    #pragma clang loop unroll(full)
    for (ushort d = 0; d < 2; ++d)
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 16; ++i) o[d][i] = 0.0f;
    float mrow[2] = {-FLT_MAX, -FLT_MAX}, lrow[2] = {0.0f, 0.0f};
    threadgroup const half *kl = Ks + fc.y * LDK + fc.x, *vl = Vs + fc.y * LDK + fc.x;

    constexpr auto desc_qk = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroup> op_qk;
    constexpr auto desc_pv = matmul2d_descriptor(16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_pv, execution_simdgroup> op_pv;

    for (int k0 = 0; k0 < L; k0 += 32) {
        for (ushort e = tid; e < 256; e += WM * 32) {   // 32 keys x 8 groups of 8 dims
            const ushort row = e >> 3, col = (e & 7) * 8;
            const int ki = min(k0 + int(row), L - 1);
            device const half *src = qkv + ulong(ki) * E_QKV + head * E_DHEAD + col;
            *(threadgroup uint4 *)(Ks + row * LDK + col) = *(device const uint4 *)(src + E_DIM);
            *(threadgroup uint4 *)(Vs + row * LDK + col) = *(device const uint4 *)(src + 2 * E_DIM);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto ca = op_qk.get_left_input_cooperative_tensor<half, half, float>();
        auto cb = op_qk.get_right_input_cooperative_tensor<half, half, float>();
        auto cc = op_qk.get_destination_cooperative_tensor<
            mpp::tensor_ops::__tensor_ops_detail::__remove_addrspace_t<decltype(ca)>,
            mpp::tensor_ops::__tensor_ops_detail::__remove_addrspace_t<decltype(cb)>, float>();
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 16; ++i) cc[i] = 0.0f;
        #pragma clang loop unroll(full)
        for (ushort id = 0; id < 4; ++id) {
            *(thread half4 *)(&ca[0]) = *(thread const half4 *)(&qf[id][0]);
            *(thread half4 *)(&ca[4]) = *(thread const half4 *)(&qf[id][4]);
            load_staged<16 * LDK>(cb, kl + id * 16);
            op_qk.run(ca, cb, cc);
        }
        float s[16];
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 16; ++i) s[i] = cc[i] * p.scale_log2;
        if (k0 + 32 > L) {
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < 16; ++i)
                if (k0 + (i >> 3) * 16 + fc.x + (i & 3) >= L) s[i] = -FLT_MAX;
        }
        float factor[2];
        #pragma clang loop unroll(full)
        for (ushort r = 0; r < 2; ++r) {
            float mx = mrow[r];
            #pragma clang loop unroll(full)
            for (ushort f = 0; f < 2; ++f)
                #pragma clang loop unroll(full)
                for (ushort j = 0; j < 4; ++j) mx = max(mx, s[f * 8 + r * 4 + j]);
            mx = max(mx, simd_shuffle_xor(mx, ushort(1)));
            mx = max(mx, simd_shuffle_xor(mx, ushort(8)));
            factor[r] = exp2(mrow[r] - mx);
            mrow[r] = mx;
            float sum = 0.0f;
            #pragma clang loop unroll(full)
            for (ushort f = 0; f < 2; ++f)
                #pragma clang loop unroll(full)
                for (ushort j = 0; j < 4; ++j) {
                    const ushort i = f * 8 + r * 4 + j;
                    s[i] = exp2(s[i] - mx);
                    sum += s[i];
                }
            sum += simd_shuffle_xor(sum, ushort(1));
            sum += simd_shuffle_xor(sum, ushort(8));
            lrow[r] = lrow[r] * factor[r] + sum;
        }
        #pragma clang loop unroll(full)
        for (ushort d = 0; d < 2; ++d) {
            *(thread float4 *)&o[d][0] *= factor[0]; *(thread float4 *)&o[d][4] *= factor[1];
            *(thread float4 *)&o[d][8] *= factor[0]; *(thread float4 *)&o[d][12] *= factor[1];
        }
        auto pa = op_pv.get_left_input_cooperative_tensor<float, half, float>();
        auto pb = op_pv.get_right_input_cooperative_tensor<float, half, float>();
        auto pc = op_pv.get_destination_cooperative_tensor<
            mpp::tensor_ops::__tensor_ops_detail::__remove_addrspace_t<decltype(pa)>,
            mpp::tensor_ops::__tensor_ops_detail::__remove_addrspace_t<decltype(pb)>, float>();
        #pragma clang loop unroll(full)
        for (ushort d = 0; d < 2; ++d) {
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < 16; i += 4) *(thread float4 *)(&pc[i]) = *(thread const float4 *)(&o[d][i]);
            #pragma clang loop unroll(full)
            for (ushort kc = 0; kc < 2; ++kc) {
                *(thread float4 *)(&pa[0]) = *(thread const float4 *)(&s[kc * 8 + 0]);
                *(thread float4 *)(&pa[4]) = *(thread const float4 *)(&s[kc * 8 + 4]);
                load_staged<16>(pb, vl + kc * 16 * LDK + d * 32);
                op_pv.run(pa, pb, pc);
            }
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < 16; i += 4) *(thread float4 *)(&o[d][i]) = *(thread const float4 *)(&pc[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for (ushort r = 0; r < 2; ++r) {
        const int qi = q_i + r * 8;
        if (qi >= L) continue;
        const float sc = 1.0f / lrow[r];
        device half *dst = out + ulong(qi) * E_DIM + head * E_DHEAD + fc.x;
        #pragma clang loop unroll(full)
        for (ushort d = 0; d < 2; ++d)
            #pragma clang loop unroll(full)
            for (ushort f = 0; f < 2; ++f) {
                const ushort b = f * 8 + r * 4;
                *(device half4 *)(dst + d * 32 + f * 16) = half4(float4(o[d][b], o[d][b + 1], o[d][b + 2], o[d][b + 3]) * sc);
            }
    }
}
template [[host_name("attention")]] kernel void attention<4>(device const half *, device half *, constant AttnP &, uint3, ushort, ushort, ushort);

// ---------------------------------------------------------------- pooling
// grid.y < 12: mean over tokens of layer grid.y's output; grid.y == 12: mean, min, max, std of the final sequence.
kernel void stats(device const float *layers [[buffer(0)]], device const float *fin [[buffer(1)]],
                  device float *means [[buffer(2)]], device float *pooled [[buffer(3)]],
                  constant StatP &p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint col = tg.x * 256 + tid, n = p.rows;
    if (tg.y < E_LAYERS) {
        device const float *src = layers + ulong(tg.y) * E_MAX_TOKENS * E_DIM + col;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        uint r = 0;
        for (; r + 4 <= n; r += 4) {
            s0 += src[ulong(r) * E_DIM]; s1 += src[ulong(r + 1) * E_DIM];
            s2 += src[ulong(r + 2) * E_DIM]; s3 += src[ulong(r + 3) * E_DIM];
        }
        for (; r < n; ++r) s0 += src[ulong(r) * E_DIM];
        means[tg.y * E_DIM + col] = ((s0 + s1) + (s2 + s3)) / float(n);
        return;
    }
    device const float *src = fin + col;
    float s = 0.0f, lo = INFINITY, hi = -INFINITY;
    for (uint r = 0; r < n; ++r) { const float v = src[ulong(r) * E_DIM]; s += v; lo = min(lo, v); hi = max(hi, v); }
    const float mean = s / float(n);
    float q = 0.0f;
    for (uint r = 0; r < n; ++r) { const float d = src[ulong(r) * E_DIM] - mean; q += d * d; }
    pooled[col] = mean;
    pooled[E_DIM + col] = lo;
    pooled[2 * E_DIM + col] = hi;
    pooled[3 * E_DIM + col] = precise::sqrt(max(q / float(n), 1e-8f));
}

// ---------------------------------------------------------------- frame head tail
// y = gelu(conv7(x)) [n][384]; xp = x padded by 3 rows each side. Per token: frame logit (1x1 conv of y) and the
// proposal head (3-tap conv of x: onset logit, log duration). One simdgroup per token.
kernel void frame_tail(device const half *y [[buffer(0)]], device const half *xp [[buffer(1)]],
                       device const float *w [[buffer(2)]], device const float *b [[buffer(3)]],
                       device float *out [[buffer(4)]], constant StatP &p [[buffer(5)]],
                       uint g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    const uint t = g * 4 + sg;
    if (t >= p.rows) return;
    float f = 0.0f, on = 0.0f, ld = 0.0f;
    for (uint c = lane; c < E_FH; c += 32) {
        f = fma(w[c], float(y[ulong(t) * E_FH + c]), f);
        for (uint k = 0; k < 3; ++k) {
            const float xv = float(xp[ulong(t + 2 + k) * E_FH + c]);
            on = fma(w[E_FH + k * E_FH + c], xv, on);
            ld = fma(w[4 * E_FH + k * E_FH + c], xv, ld);
        }
    }
    f = simd_sum(f); on = simd_sum(on); ld = simd_sum(ld);
    if (lane == 0) {
        out[t] = f + b[0];
        out[E_MAX_TOKENS + t] = on + b[1];
        out[2 * E_MAX_TOKENS + t] = ld + b[2];
    }
}
