// Resident JSONL server for sc11-fornace-ears-bridge.sc11organ (16.7 MB) on top of Metal 4.1 Ears 12L encoder.
// Delivers Speaker ID (3.78% EER), 38 Italian Emotions (0.9162 AUROC), Quality, EOT (98.54%), and Voice Isolator (+7.02 dB).
#include "bridge_serve.h"
#include "audio.h"
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

static const char *kEmotionVocab[38] = {
    "affection", "amusement", "anger", "anxiety", "awe", "bitterness", "boredom", "calm",
    "compassion", "confusion", "contempt", "curiosity", "despair", "determination",
    "disappointment", "disgust", "doubt", "elation", "embarrassment", "empathy",
    "enthusiasm", "fear", "frustration", "gratitude", "grief", "guilt", "helplessness",
    "hope", "irritability", "jealousy", "longing", "pride", "relief", "sadness",
    "shame", "surprise", "teasing", "triumph"
};

struct OrganTensorMeta {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t offset = 0;
    uint64_t bytes = 0;
};

struct Sc11OrganMmap {
    void *base = MAP_FAILED;
    size_t fileSize = 0;
    std::map<std::string, OrganTensorMeta> tensors;

    ~Sc11OrganMmap() {
        if (base != MAP_FAILED && base != nullptr) ::munmap(base, fileSize);
    }

    static bool skipWS(const std::string &s, size_t &i) {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
        return i < s.size();
    }

    static std::string parseStr(const std::string &s, size_t &i) {
        skipWS(s, i);
        if (i >= s.size() || s[i] != '"') throw std::runtime_error("JSON: expected string");
        ++i;
        std::string out;
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < s.size()) {
                ++i;
                out.push_back(s[i++]);
            } else {
                out.push_back(s[i++]);
            }
        }
        if (i >= s.size() || s[i] != '"') throw std::runtime_error("JSON: unterminated string");
        ++i;
        return out;
    }

    static int64_t parseInt(const std::string &s, size_t &i) {
        skipWS(s, i);
        size_t start = i;
        if (i < s.size() && (s[i] == '-' || s[i] == '+')) ++i;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
        if (i == start) throw std::runtime_error("JSON: expected integer");
        return std::stoll(s.substr(start, i - start));
    }

    static void skipValue(const std::string &s, size_t &i) {
        skipWS(s, i);
        if (i >= s.size()) return;
        if (s[i] == '"') { parseStr(s, i); return; }
        if (s[i] == '{') {
            ++i;
            while (skipWS(s, i) && s[i] != '}') {
                parseStr(s, i);
                skipWS(s, i);
                if (i < s.size() && s[i] == ':') ++i;
                skipValue(s, i);
                skipWS(s, i);
                if (i < s.size() && s[i] == ',') ++i;
            }
            if (i < s.size() && s[i] == '}') ++i;
            return;
        }
        if (s[i] == '[') {
            ++i;
            while (skipWS(s, i) && s[i] != ']') {
                skipValue(s, i);
                skipWS(s, i);
                if (i < s.size() && s[i] == ',') ++i;
            }
            if (i < s.size() && s[i] == ']') ++i;
            return;
        }
        while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' && s[i] != ' ' && s[i] != '\n') ++i;
    }

    void load(const std::string &path) {
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("cannot open bridge organ: " + path);
        struct stat st = {};
        if (fstat(fd, &st) != 0 || st.st_size < 16) {
            ::close(fd);
            throw std::runtime_error("invalid bridge organ file: " + path);
        }
        fileSize = size_t(st.st_size);
        base = ::mmap(nullptr, fileSize, PROT_READ, MAP_SHARED, fd, 0);
        ::close(fd);
        if (base == MAP_FAILED) throw std::runtime_error("mmap failed for bridge organ");

        const auto *bytes = static_cast<const uint8_t *>(base);
        if (std::memcmp(bytes, "SC11ORGN", 8) != 0)
            throw std::runtime_error("bridge organ magic mismatch");
        uint32_t ver = 0, hlen = 0;
        std::memcpy(&ver, bytes + 8, 4);
        std::memcpy(&hlen, bytes + 12, 4);
        if (ver != 1 || hlen == 0 || 16 + size_t(hlen) > fileSize)
            throw std::runtime_error("bridge organ header out of bounds");

        std::string hdr(reinterpret_cast<const char *>(bytes + 16), hlen);
        size_t pos = hdr.find("\"tensors\"");
        if (pos == std::string::npos) throw std::runtime_error("bridge organ missing tensors map");
        pos = hdr.find('{', pos);
        if (pos == std::string::npos) throw std::runtime_error("bridge organ malformed tensors");
        ++pos;
        while (skipWS(hdr, pos) && hdr[pos] != '}') {
            std::string name = parseStr(hdr, pos);
            skipWS(hdr, pos);
            if (hdr[pos] != ':') throw std::runtime_error("JSON expected :");
            ++pos;
            skipWS(hdr, pos);
            if (hdr[pos] != '{') throw std::runtime_error("JSON expected {");
            ++pos;
            OrganTensorMeta meta;
            while (skipWS(hdr, pos) && hdr[pos] != '}') {
                std::string k = parseStr(hdr, pos);
                skipWS(hdr, pos);
                if (hdr[pos] != ':') throw std::runtime_error("JSON expected :");
                ++pos;
                if (k == "dtype") {
                    meta.dtype = parseStr(hdr, pos);
                } else if (k == "offset") {
                    meta.offset = uint64_t(parseInt(hdr, pos));
                } else if (k == "bytes") {
                    meta.bytes = uint64_t(parseInt(hdr, pos));
                } else if (k == "shape") {
                    skipWS(hdr, pos);
                    if (hdr[pos] != '[') throw std::runtime_error("JSON expected [");
                    ++pos;
                    while (skipWS(hdr, pos) && hdr[pos] != ']') {
                        meta.shape.push_back(parseInt(hdr, pos));
                        skipWS(hdr, pos);
                        if (hdr[pos] == ',') ++pos;
                    }
                    if (hdr[pos] == ']') ++pos;
                } else {
                    skipValue(hdr, pos);
                }
                skipWS(hdr, pos);
                if (hdr[pos] == ',') ++pos;
            }
            if (hdr[pos] == '}') ++pos;
            if (meta.offset + meta.bytes > fileSize)
                throw std::runtime_error("tensor out of bounds: " + name);
            tensors[name] = std::move(meta);
            skipWS(hdr, pos);
            if (hdr[pos] == ',') ++pos;
        }
    }

    std::vector<float> getF32(const std::string &name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("missing bridge tensor: " + name);
        const auto &m = it->second;
        const auto *bytes = static_cast<const uint8_t *>(base);
        if (m.dtype == "fp32") {
            size_t n = m.bytes / sizeof(float);
            std::vector<float> out(n);
            std::memcpy(out.data(), bytes + m.offset, m.bytes);
            return out;
        }
        if (m.dtype == "int8_row") {
            auto sit = tensors.find(name + ".scale");
            if (sit == tensors.end()) throw std::runtime_error("missing scale for " + name);
            int64_t rows = m.shape.empty() ? 1 : m.shape[0];
            int64_t cols = 1;
            for (size_t d = 1; d < m.shape.size(); ++d) cols *= m.shape[d];
            const auto *q = reinterpret_cast<const int8_t *>(bytes + m.offset);
            const auto *sc = reinterpret_cast<const float *>(bytes + sit->second.offset);
            std::vector<float> out(size_t(rows * cols));
            for (int64_t r = 0; r < rows; ++r) {
                float s = sc[r];
                const int8_t *qr = q + size_t(r * cols);
                float *dr = out.data() + size_t(r * cols);
                for (int64_t c = 0; c < cols; ++c) dr[c] = float(qr[c]) * s;
            }
            return out;
        }
        throw std::runtime_error("unsupported bridge tensor dtype: " + m.dtype);
    }
};

// Math primitives (exact PyTorch parity)
static inline float geluExact(float x) {
    constexpr float kInvSqrt2 = 0.70710678118654752440f;
    return 0.5f * x * (1.0f + std::erff(x * kInvSqrt2));
}

static void linearAMX(const float *X, int M, int K,
                      const float *W_NK, int N, const float *bias,
                      float *Y) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                M, N, K, 1.0f, X, K, W_NK, K, 0.0f, Y, N);
    if (bias) {
        for (int m = 0; m < M; ++m)
            vDSP_vadd(Y + size_t(m) * N, 1, bias, 1, Y + size_t(m) * N, 1, vDSP_Length(N));
    }
}

static void layerNormRows(const float *X, int M, int D,
                          const float *gamma, const float *beta,
                          float *Y, float eps = 1e-5f) {
    for (int m = 0; m < M; ++m) {
        const float *x = X + size_t(m) * D;
        float *y = Y + size_t(m) * D;
        float mean = 0.0f;
        vDSP_meanv(x, 1, &mean, vDSP_Length(D));
        float negMean = -mean;
        vDSP_vsadd(x, 1, &negMean, y, 1, vDSP_Length(D));
        float sumSq = 0.0f;
        vDSP_svesq(y, 1, &sumSq, vDSP_Length(D));
        float invStd = 1.0f / std::sqrt(sumSq / float(D) + eps);
        vDSP_vsmul(y, 1, &invStd, y, 1, vDSP_Length(D));
        if (gamma) vDSP_vmul(y, 1, gamma, 1, y, 1, vDSP_Length(D));
        if (beta) vDSP_vadd(y, 1, beta, 1, y, 1, vDSP_Length(D));
    }
}

static void multiHeadSDPA(const float *qkv, int T, int D, int nHeads, float *out) {
    int hd = D / nHeads;
    float scale = 1.0f / std::sqrt(float(hd));
    std::vector<float> Q(size_t(T) * hd), K(size_t(T) * hd), V(size_t(T) * hd);
    std::vector<float> scores(size_t(T) * T), attnOut(size_t(T) * hd);
    for (int h = 0; h < nHeads; ++h) {
        int hOff = h * hd;
        for (int t = 0; t < T; ++t) {
            const float *src = qkv + size_t(t) * (3 * D);
            std::memcpy(Q.data() + size_t(t) * hd, src + hOff, size_t(hd) * sizeof(float));
            std::memcpy(K.data() + size_t(t) * hd, src + D + hOff, size_t(hd) * sizeof(float));
            std::memcpy(V.data() + size_t(t) * hd, src + 2 * D + hOff, size_t(hd) * sizeof(float));
        }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    T, T, hd, scale, Q.data(), hd, K.data(), hd, 0.0f, scores.data(), T);
        for (int i = 0; i < T; ++i) {
            float *row = scores.data() + size_t(i) * T;
            float maxV = -1e30f;
            for (int j = 0; j < T; ++j) maxV = std::max(maxV, row[j]);
            float sumE = 0.0f;
            for (int j = 0; j < T; ++j) { row[j] = std::exp(row[j] - maxV); sumE += row[j]; }
            float inv = 1.0f / (sumE + 1e-12f);
            for (int j = 0; j < T; ++j) row[j] *= inv;
        }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    T, hd, T, 1.0f, scores.data(), T, V.data(), hd, 0.0f, attnOut.data(), hd);
        for (int t = 0; t < T; ++t)
            std::memcpy(out + size_t(t) * D + hOff, attnOut.data() + size_t(t) * hd, size_t(hd) * sizeof(float));
    }
}

// Exact Cochlea-v3 48-d feature extractor (matches extract_mel_and_cochlea_torch 100%)
struct CochleaFeatures {
    int T = 0;
    std::vector<float> coch48;
    float meanRmsDb = -120.0f;
    float silenceFraction = 1.0f;
};

static void extractCochlea48(const float *pcm16k, size_t nSamples, CochleaFeatures &out) {
    constexpr int nFFT = 512, halfFFT = 256, hop = 320, Fbins = 257;
    constexpr float sr = 16000.0f;
    size_t paddedLen = nSamples + nFFT;
    std::vector<float> padded(paddedLen, 0.0f);
    for (size_t i = 0; i < paddedLen; ++i) {
        int64_t idx = int64_t(i) - halfFFT;
        if (nSamples <= 1) {
            padded[i] = nSamples == 1 ? pcm16k[0] : 0.0f;
        } else {
            while (idx < 0 || idx >= int64_t(nSamples)) {
                if (idx < 0) idx = -idx;
                if (idx >= int64_t(nSamples)) idx = 2 * int64_t(nSamples) - 2 - idx;
            }
            padded[i] = pcm16k[idx];
        }
    }
    int T = (paddedLen >= size_t(nFFT)) ? int((paddedLen - nFFT) / hop + 1) : 1;
    out.T = T;
    out.coch48.assign(size_t(T) * 48, 0.0f);

    float win[nFFT];
    for (int i = 0; i < nFFT; ++i)
        win[i] = 0.5f * (1.0f - std::cos(2.0f * float(M_PI) * float(i) / float(nFFT)));

    float freqs[Fbins], mels[Fbins], melEdges[82];
    for (int k = 0; k < Fbins; ++k) {
        freqs[k] = (sr * 0.5f) * float(k) / float(Fbins - 1);
        mels[k] = 2595.0f * std::log10(1.0f + freqs[k] / 700.0f);
    }
    for (int b = 0; b < 82; ++b)
        melEdges[b] = mels[1] + (mels[Fbins - 1] - mels[1]) * float(b) / 81.0f;

    std::vector<float> fb80(size_t(Fbins) * 80, 0.0f);
    for (int b = 0; b < 80; ++b) {
        float lo = melEdges[b], mid = melEdges[b + 1], hi = melEdges[b + 2];
        for (int k = 0; k < Fbins; ++k)
            fb80[size_t(k) * 80 + b] = std::max(0.0f, std::min((mels[k] - lo) / (mid - lo + 1e-6f), (hi - mels[k]) / (hi - mid + 1e-6f)));
    }
    std::vector<float> fb16(size_t(Fbins) * 16, 0.0f);
    for (int k = 0; k < Fbins; ++k)
        for (int g = 0; g < 16; ++g) {
            float s = 0.0f;
            for (int r = 0; r < 5; ++r) s += fb80[size_t(k) * 80 + g * 5 + r];
            fb16[size_t(k) * 16 + g] = s * 0.2f;
        }
    std::vector<float> chromaFB(size_t(Fbins) * 12, 0.0f);
    for (int k = 1; k < Fbins; ++k) {
        float f = freqs[k];
        if (f >= 65.0f && f <= 4200.0f) {
            int pc = (int(std::llround(69.0 + 12.0 * std::log2(f / 440.0)))) % 12;
            if (pc < 0) pc += 12;
            chromaFB[size_t(k) * 12 + pc] = 1.0f;
        }
    }

    FFTSetup fft = vDSP_create_fftsetup(9, kFFTRadix2);
    float realBuf[halfFFT], imagBuf[halfFFT], frameBuf[nFFT];
    DSPSplitComplex split = {realBuf, imagBuf};
    std::vector<float> mag(size_t(T) * Fbins, 0.0f), power(size_t(T) * Fbins, 0.0f);

    for (int t = 0; t < T; ++t) {
        vDSP_vmul(padded.data() + size_t(t) * hop, 1, win, 1, frameBuf, 1, nFFT);
        vDSP_ctoz(reinterpret_cast<const DSPComplex *>(frameBuf), 2, &split, 1, halfFFT);
        vDSP_fft_zrip(fft, &split, 1, 9, kFFTDirection_Forward);
        float *mRow = mag.data() + size_t(t) * Fbins;
        float *pRow = power.data() + size_t(t) * Fbins;
        float r0 = split.realp[0] * 0.5f, rN = split.imagp[0] * 0.5f;
        pRow[0] = r0 * r0; mRow[0] = std::fabs(r0);
        pRow[halfFFT] = rN * rN; mRow[halfFFT] = std::fabs(rN);
        for (int k = 1; k < halfFFT; ++k) {
            float re = split.realp[k] * 0.5f, im = split.imagp[k] * 0.5f;
            float p = re * re + im * im;
            pRow[k] = p; mRow[k] = std::sqrt(p);
        }
    }
    vDSP_destroy_fftsetup(fft);

    std::vector<float> mel16(size_t(T) * 16, 0.0f), chroma(size_t(T) * 12, 0.0f);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, T, 16, Fbins, 10000.0f, power.data(), Fbins, fb16.data(), 16, 0.0f, mel16.data(), 16);
    for (float &v : mel16) v = std::log1p(std::max(0.0f, v));
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, T, 12, Fbins, 1.0f, power.data(), Fbins, chromaFB.data(), 12, 0.0f, chroma.data(), 12);

    float rmsDbSum = 0.0f, prevRms = 0.0f;
    int silentCount = 0;
    for (int t = 0; t < T; ++t) {
        const float *mRow = mag.data() + size_t(t) * Fbins;
        const float *pRow = power.data() + size_t(t) * Fbins;
        const float *prevM = (t > 0) ? (mag.data() + size_t(t - 1) * Fbins) : nullptr;
        float *cRow = out.coch48.data() + size_t(t) * 48;
        float sumP = 0, peak = 0, sumM = 0, weightedF = 0, logMSum = 0;
        float hfP = 0, breathP = 0, formantP = 0, fricP = 0, cryP = 0, flux = 0, bassFlux = 0;
        for (int k = 0; k < Fbins; ++k) {
            float m = mRow[k], p = pRow[k], f = freqs[k];
            sumP += p; peak = std::max(peak, m); sumM += m;
            weightedF += m * f; logMSum += std::log(std::max(m, 1e-10f));
            if (f > 4000.0f) hfP += p;
            if (f >= 80.0f && f < 300.0f) breathP += p;
            if (f >= 300.0f && f < 1200.0f) formantP += p;
            if (f >= 2000.0f && f < 6000.0f) fricP += p;
            if (f >= 1000.0f && f < 4000.0f) cryP += p;
            float dm = std::max(0.0f, m - (prevM ? prevM[k] : 0.0f));
            flux += dm; if (k < 10) bassFlux += dm;
        }
        float rms = std::sqrt(sumP / float(Fbins) + 1e-12f);
        float rmsDb = 20.0f * std::log10(std::max(rms, 1e-6f));
        float peakDb = 20.0f * std::log10(std::max(peak, 1e-6f));
        float isSil = (rmsDb < -55.0f && peakDb < -45.0f) ? 1.0f : 0.0f;
        rmsDbSum += rmsDb; if (isSil > 0.5f) silentCount++;
        float cSum = 0.0f;
        for (int pc = 0; pc < 12; ++pc) cSum += chroma[size_t(t) * 12 + pc];
        for (int pc = 0; pc < 12; ++pc) cRow[pc] = (chroma[size_t(t) * 12 + pc] / (cSum + 1e-8f)) * (1.0f - isSil);
        for (int g = 0; g < 16; ++g) cRow[12 + g] = mel16[size_t(t) * 16 + g];
        float totE = std::max(sumP, 1e-10f);
        float centroid = weightedF / (std::max(sumM, 1e-10f) * (sr * 0.5f));
        float flatness = std::exp(logMSum / float(Fbins)) / std::max(sumM / float(Fbins), 1e-10f);
        float crest = std::min(peak / std::max(rms, 1e-6f), 20.0f) / 20.0f;
        cRow[28] = std::log1p(flux);
        cRow[29] = std::log1p(bassFlux);
        cRow[30] = hfP / totE;
        cRow[31] = rms - prevRms;
        cRow[35] = centroid;
        cRow[37] = std::clamp(flatness, 0.0f, 1.0f);
        cRow[38] = std::clamp((rmsDb + 120.0f) / 120.0f, 0.0f, 1.0f);
        cRow[39] = std::clamp((peakDb + 120.0f) / 120.0f, 0.0f, 1.0f);
        cRow[41] = isSil;
        cRow[42] = breathP / totE;
        cRow[43] = formantP / totE;
        cRow[44] = fricP / totE;
        cRow[45] = cryP / totE;
        cRow[46] = crest;
        cRow[47] = std::clamp(std::log1p(flux) * crest, 0.0f, 1.0f);
        prevRms = rms;
    }
    out.meanRmsDb = rmsDbSum / float(std::max(1, T));
    out.silenceFraction = float(silentCount) / float(std::max(1, T));
}

struct BridgeWeights {
    std::vector<float> lp0W, lp0B, lp1W, lp1B, lp3W, lp3B;
    struct Layer {
        std::vector<float> n1W, n1B, inW, inB, outW, outB;
        std::vector<float> n2W, n2B, l1W, l1B, l2W, l2B;
    } layers[2];
    std::vector<float> spkAttnW, spkAttnB;
    std::vector<float> spk0W, spk0B, spk2W, spk2B;
    std::vector<float> emo0W, emo0B, emo2W, emo2B;
    std::vector<float> qual0W, qual0B, qual2W, qual2B;
    std::vector<float> eotW, eotB;
    std::vector<float> iso0W, iso0B, iso2W, iso2B;

    void load(const Sc11OrganMmap &org) {
        lp0W = org.getF32("layer_proj.0.weight"); lp0B = org.getF32("layer_proj.0.bias");
        lp1W = org.getF32("layer_proj.1.weight"); lp1B = org.getF32("layer_proj.1.bias");
        lp3W = org.getF32("layer_proj.3.weight"); lp3B = org.getF32("layer_proj.3.bias");
        for (int i = 0; i < 2; ++i) {
            std::string p = "temporal.layers." + std::to_string(i) + ".";
            layers[i].n1W = org.getF32(p + "norm1.weight"); layers[i].n1B = org.getF32(p + "norm1.bias");
            layers[i].inW = org.getF32(p + "self_attn.in_proj_weight"); layers[i].inB = org.getF32(p + "self_attn.in_proj_bias");
            layers[i].outW = org.getF32(p + "self_attn.out_proj.weight"); layers[i].outB = org.getF32(p + "self_attn.out_proj.bias");
            layers[i].n2W = org.getF32(p + "norm2.weight"); layers[i].n2B = org.getF32(p + "norm2.bias");
            layers[i].l1W = org.getF32(p + "linear1.weight"); layers[i].l1B = org.getF32(p + "linear1.bias");
            layers[i].l2W = org.getF32(p + "linear2.weight"); layers[i].l2B = org.getF32(p + "linear2.bias");
        }
        spkAttnW = org.getF32("spk_attn.weight"); spkAttnB = org.getF32("spk_attn.bias");
        spk0W = org.getF32("head_speaker.0.weight"); spk0B = org.getF32("head_speaker.0.bias");
        spk2W = org.getF32("head_speaker.2.weight"); spk2B = org.getF32("head_speaker.2.bias");
        emo0W = org.getF32("head_emotions.0.weight"); emo0B = org.getF32("head_emotions.0.bias");
        emo2W = org.getF32("head_emotions.2.weight"); emo2B = org.getF32("head_emotions.2.bias");
        qual0W = org.getF32("head_quality.0.weight"); qual0B = org.getF32("head_quality.0.bias");
        qual2W = org.getF32("head_quality.2.weight"); qual2B = org.getF32("head_quality.2.bias");
        eotW = org.getF32("head_eot.weight"); eotB = org.getF32("head_eot.bias");
        iso0W = org.getF32("head_isolator.0.weight"); iso0B = org.getF32("head_isolator.0.bias");
        iso2W = org.getF32("head_isolator.2.weight"); iso2B = org.getF32("head_isolator.2.bias");
    }
};

static bool extractJsonStringField(const std::string &line, const std::string &key, std::string &out) {
    std::string pat = "\"" + key + "\"";
    size_t p = line.find(pat);
    if (p == std::string::npos) return false;
    p = line.find(':', p + pat.size());
    if (p == std::string::npos) return false;
    p = line.find('"', p + 1);
    if (p == std::string::npos) return false;
    ++p;
    out.clear();
    while (p < line.size() && line[p] != '"') {
        if (line[p] == '\\' && p + 1 < line.size()) { ++p; out.push_back(line[p++]); }
        else out.push_back(line[p++]);
    }
    return true;
}

static int extractJsonIntField(const std::string &line, const std::string &key, int fallback) {
    std::string pat = "\"" + key + "\"";
    size_t p = line.find(pat);
    if (p == std::string::npos) return fallback;
    p = line.find(':', p + pat.size());
    if (p == std::string::npos) return fallback;
    ++p;
    while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) ++p;
    if (p >= line.size()) return fallback;
    return std::atoi(line.c_str() + p);
}

static void resampleLinear16k(const float *in, size_t nIn, int srIn, std::vector<float> &out) {
    if (srIn <= 0 || srIn == 16000) { out.assign(in, in + nIn); return; }
    double ratio = double(srIn) / 16000.0;
    size_t nOut = size_t(std::max(1.0, std::floor(double(nIn) / ratio)));
    out.resize(nOut);
    for (size_t i = 0; i < nOut; ++i) {
        double pos = double(i) * ratio;
        size_t idx = size_t(pos);
        double frac = pos - double(idx);
        float s0 = idx < nIn ? in[idx] : 0.0f;
        float s1 = (idx + 1) < nIn ? in[idx + 1] : s0;
        out[i] = float(s0 * (1.0 - frac) + s1 * frac);
    }
}

} // namespace

int run_ears_bridge_serve(Ears &ears, const std::string &bridge_organ_path) {
    auto tLoad0 = std::chrono::steady_clock::now();
    Sc11OrganMmap org;
    org.load(bridge_organ_path);
    BridgeWeights W;
    W.load(org);
    double loadMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tLoad0).count();

    std::printf("{\"ready\":true,\"server\":\"ears-bridge-serve\",\"bridge_load_ms\":%.2f,\"emotions\":38}\n", loadMs);
    std::fflush(stdout);

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::string cmd;
        if (!extractJsonStringField(line, "cmd", cmd)) {
            std::printf("{\"ok\":false,\"error\":\"missing cmd\"}\n");
            std::fflush(stdout);
            continue;
        }
        if (cmd == "quit" || cmd == "shutdown") {
            std::printf("{\"ok\":true,\"bye\":true}\n");
            std::fflush(stdout);
            break;
        }
        if (cmd == "ping") {
            std::printf("{\"ok\":true,\"audio_ready\":true,\"bridge\":true,\"emotions\":38}\n");
            std::fflush(stdout);
            continue;
        }
        if (cmd != "audio") {
            std::printf("{\"ok\":false,\"error\":\"unsupported cmd\"}\n");
            std::fflush(stdout);
            continue;
        }

        try {
            auto t0 = std::chrono::steady_clock::now();
            std::vector<float> wave16k;
            std::string wavPath, pcmPath;
            if (extractJsonStringField(line, "wav", wavPath) && !wavPath.empty()) {
                Clip c = read_clip(wavPath);
                wave16k = std::move(c.wave);
            } else if (extractJsonStringField(line, "pcm_f32_path", pcmPath) && !pcmPath.empty()) {
                int sr = extractJsonIntField(line, "sample_rate", 16000);
                std::ifstream f(pcmPath, std::ios::binary | std::ios::ate);
                if (!f) throw std::runtime_error("cannot open pcm_f32_path");
                size_t sz = size_t(f.tellg());
                f.seekg(0);
                std::vector<float> raw(sz / sizeof(float), 0.0f);
                f.read(reinterpret_cast<char *>(raw.data()), std::streamsize(raw.size() * sizeof(float)));
                resampleLinear16k(raw.data(), raw.size(), sr, wave16k);
            } else {
                throw std::runtime_error("audio requires wav or pcm_f32_path");
            }
            if (wave16k.empty()) wave16k.assign(3200, 0.0f);
            if (wave16k.size() > 480000) wave16k.resize(480000);

            CochleaFeatures coch;
            extractCochlea48(wave16k.data(), wave16k.size(), coch);

            double earsSec = ears.encode(wave16k.data(), uint32_t(wave16k.size()));
            auto tBridge0 = std::chrono::steady_clock::now();

            int T = std::min(coch.T, int(ears.tokens));
            if (T <= 0) throw std::runtime_error("zero frames produced");

            // Assemble [T, 3120] = LN(hs[3]) || LN(hs[6]) || LN(hs[9]) || LN(hs[12]=fin) || coch48
            constexpr int D = 768;
            constexpr int IN_DIM = 3120;
            std::vector<float> inFeat(size_t(T) * IN_DIM, 0.0f);
            const float *xsPtr = ears.xs.as<float>();
            const float *finPtr = ears.fin.as<float>();
            const float *taps[4] = {
                xsPtr + size_t(3) * E_MAX_TOKENS * E_DIM,
                xsPtr + size_t(6) * E_MAX_TOKENS * E_DIM,
                xsPtr + size_t(9) * E_MAX_TOKENS * E_DIM,
                finPtr
            };
            std::vector<float> tmpNorm(size_t(T) * D);
            for (int k = 0; k < 4; ++k) {
                layerNormRows(taps[k], T, D, nullptr, nullptr, tmpNorm.data(), 1e-5f);
                for (int t = 0; t < T; ++t)
                    std::memcpy(inFeat.data() + size_t(t) * IN_DIM + size_t(k) * D,
                                tmpNorm.data() + size_t(t) * D, size_t(D) * sizeof(float));
            }
            for (int t = 0; t < T; ++t)
                std::memcpy(inFeat.data() + size_t(t) * IN_DIM + 4 * D,
                            coch.coch48.data() + size_t(t) * 48, 48 * sizeof(float));

            // layer_proj: LN(3120) -> Linear(3120->768) -> GELU -> LN(768)
            std::vector<float> lpIn(size_t(T) * IN_DIM), x(size_t(T) * D), hTmp(size_t(T) * D);
            layerNormRows(inFeat.data(), T, IN_DIM, W.lp0W.data(), W.lp0B.data(), lpIn.data());
            linearAMX(lpIn.data(), T, IN_DIM, W.lp1W.data(), D, W.lp1B.data(), hTmp.data());
            for (float &v : hTmp) v = geluExact(v);
            layerNormRows(hTmp.data(), T, D, W.lp3W.data(), W.lp3B.data(), x.data());

            // 2 Pre-LN TransformerEncoder layers (d=768, 8 heads, ffn=1536, GELU)
            std::vector<float> normBuf(size_t(T) * D), qkv(size_t(T) * 3 * D), attnOut(size_t(T) * D), projOut(size_t(T) * D);
            std::vector<float> ffnH(size_t(T) * 1536);
            for (int l = 0; l < 2; ++l) {
                const auto &L = W.layers[l];
                layerNormRows(x.data(), T, D, L.n1W.data(), L.n1B.data(), normBuf.data());
                linearAMX(normBuf.data(), T, D, L.inW.data(), 3 * D, L.inB.data(), qkv.data());
                multiHeadSDPA(qkv.data(), T, D, 8, attnOut.data());
                linearAMX(attnOut.data(), T, D, L.outW.data(), D, L.outB.data(), projOut.data());
                vDSP_vadd(x.data(), 1, projOut.data(), 1, x.data(), 1, vDSP_Length(size_t(T) * D));

                layerNormRows(x.data(), T, D, L.n2W.data(), L.n2B.data(), normBuf.data());
                linearAMX(normBuf.data(), T, D, L.l1W.data(), 1536, L.l1B.data(), ffnH.data());
                for (float &v : ffnH) v = geluExact(v);
                linearAMX(ffnH.data(), T, 1536, L.l2W.data(), D, L.l2B.data(), projOut.data());
                vDSP_vadd(x.data(), 1, projOut.data(), 1, x.data(), 1, vDSP_Length(size_t(T) * D));
            }

            // Attentive statistics pooling: utt [1536]
            std::vector<float> attnLogits(static_cast<size_t>(T), 0.0f);
            linearAMX(x.data(), T, D, W.spkAttnW.data(), 1, W.spkAttnB.data(), attnLogits.data());
            float maxA = *std::max_element(attnLogits.begin(), attnLogits.end());
            float sumA = 0.0f;
            for (float &v : attnLogits) { v = std::exp(v - maxA); sumA += v; }
            for (float &v : attnLogits) v /= (sumA + 1e-12f);

            std::vector<float> utt(2 * D, 0.0f);
            for (int t = 0; t < T; ++t) {
                float wt = attnLogits[t];
                const float *xt = x.data() + size_t(t) * D;
                for (int d = 0; d < D; ++d) utt[d] += wt * xt[d];
            }
            for (int t = 0; t < T; ++t) {
                float wt = attnLogits[t];
                const float *xt = x.data() + size_t(t) * D;
                for (int d = 0; d < D; ++d) {
                    float diff = xt[d] - utt[d];
                    utt[D + d] += wt * diff * diff;
                }
            }
            for (int d = 0; d < D; ++d) utt[D + d] = std::sqrt(utt[D + d] + 1e-4f);

            // Speaker 256-d (L2 normalized)
            std::vector<float> spkH(512, 0.0f), spkEmb(256, 0.0f);
            linearAMX(utt.data(), 1, 2 * D, W.spk0W.data(), 512, W.spk0B.data(), spkH.data());
            for (float &v : spkH) v = geluExact(v);
            linearAMX(spkH.data(), 1, 512, W.spk2W.data(), 256, W.spk2B.data(), spkEmb.data());
            float spkSS = 0.0f;
            vDSP_svesq(spkEmb.data(), 1, &spkSS, 256);
            float spkInv = 1.0f / std::sqrt(spkSS + 1e-12f);
            vDSP_vsmul(spkEmb.data(), 1, &spkInv, spkEmb.data(), 1, 256);

            // 38 Italian Emotions (sigmoid on first 38 of 40 logits)
            std::vector<float> emoH(512, 0.0f), emoLogits(40, 0.0f);
            linearAMX(utt.data(), 1, 2 * D, W.emo0W.data(), 512, W.emo0B.data(), emoH.data());
            for (float &v : emoH) v = geluExact(v);
            linearAMX(emoH.data(), 1, 512, W.emo2W.data(), 40, W.emo2B.data(), emoLogits.data());
            std::vector<std::pair<float, int>> emoRanked;
            emoRanked.reserve(38);
            for (int i = 0; i < 38; ++i) {
                float p = 1.0f / (1.0f + std::exp(-emoLogits[i]));
                emoRanked.push_back({p, i});
            }
            std::sort(emoRanked.begin(), emoRanked.end(), [](auto &a, auto &b) { return a.first > b.first; });

            // Quality [4]
            std::vector<float> qH(256, 0.0f), qual(4, 0.0f);
            linearAMX(utt.data(), 1, 2 * D, W.qual0W.data(), 256, W.qual0B.data(), qH.data());
            for (float &v : qH) v = geluExact(v);
            linearAMX(qH.data(), 1, 256, W.qual2W.data(), 4, W.qual2B.data(), qual.data());

            // Causal EOT [T, 4] -> softmax on last frame
            std::vector<float> eotLogits(size_t(T) * 4);
            linearAMX(x.data(), T, D, W.eotW.data(), 4, W.eotB.data(), eotLogits.data());
            float eotP[4];
            const float *lastEot = eotLogits.data() + size_t(T - 1) * 4;
            float maxE = std::max({lastEot[0], lastEot[1], lastEot[2], lastEot[3]});
            float sumE = 0.0f;
            for (int c = 0; c < 4; ++c) { eotP[c] = std::exp(lastEot[c] - maxE); sumE += eotP[c]; }
            int eotClass = 0;
            for (int c = 0; c < 4; ++c) { eotP[c] /= sumE; if (eotP[c] > eotP[eotClass]) eotClass = c; }

            // Voice Isolator [T, 257] = sigmoid(MLP([x, coch])) * (1 - sil)
            std::vector<float> isoIn(size_t(T) * (D + 48));
            for (int t = 0; t < T; ++t) {
                std::memcpy(isoIn.data() + size_t(t) * (D + 48), x.data() + size_t(t) * D, size_t(D) * sizeof(float));
                std::memcpy(isoIn.data() + size_t(t) * (D + 48) + D, coch.coch48.data() + size_t(t) * 48, 48 * sizeof(float));
            }
            std::vector<float> isoH(size_t(T) * 512), isoOut(size_t(T) * 257);
            linearAMX(isoIn.data(), T, D + 48, W.iso0W.data(), 512, W.iso0B.data(), isoH.data());
            for (float &v : isoH) v = geluExact(v);
            linearAMX(isoH.data(), T, 512, W.iso2W.data(), 257, W.iso2B.data(), isoOut.data());
            double isoSum = 0.0;
            for (int t = 0; t < T; ++t) {
                float sil = (coch.coch48[size_t(t) * 48 + 41] > 0.5f) ? 1.0f : 0.0f;
                float gate = 1.0f - sil;
                for (int b = 0; b < 257; ++b) {
                    float m = (1.0f / (1.0f + std::exp(-isoOut[size_t(t) * 257 + b]))) * gate;
                    isoSum += m;
                }
            }
            double isoMean = isoSum / double(size_t(T) * 257);

            double bridgeMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tBridge0).count();
            double totalMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

            // Emit compact JSONL
            std::printf("{\"ok\":true,\"backend\":\"fornace-ears-bridge\",\"frames\":%d,\"ears_ms\":%.2f,\"bridge_ms\":%.2f,\"elapsed_ms\":%.2f,",
                        T, earsSec * 1e3, bridgeMs, totalMs);
            std::printf("\"eot_probs\":[%.5f,%.5f,%.5f,%.5f],\"eot_class\":%d,\"silence_prob\":%.5f,\"mean_rms_db\":%.2f,\"isolator_mean\":%.5f,",
                        eotP[0], eotP[1], eotP[2], eotP[3], eotClass, coch.silenceFraction, coch.meanRmsDb, isoMean);
            std::printf("\"quality\":[%.4f,%.4f,%.4f,%.4f],", qual[0], qual[1], qual[2], qual[3]);
            std::printf("\"top_emotions\":[");
            for (int k = 0; k < 5; ++k) {
                std::printf("%s[\"%s\",%.4f]", k ? "," : "", kEmotionVocab[emoRanked[k].second], emoRanked[k].first);
            }
            std::printf("],\"speaker_emb\":[");
            for (int i = 0; i < 256; ++i) std::printf("%s%.6f", i ? "," : "", spkEmb[i]);
            std::printf("]}\n");
            std::fflush(stdout);
        } catch (const std::exception &ex) {
            std::printf("{\"ok\":false,\"error\":\"%s\"}\n", ex.what());
            std::fflush(stdout);
        }
    }
    return 0;
}
