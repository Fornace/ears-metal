#include "audio.h"
#include "wav.h"
#include <dispatch/dispatch.h>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

static double bessel_i0(double x) {   // power series; converges fast for the |x| <= 5 a Kaiser(5) window needs
    double sum = 1.0, term = 1.0;
    const double q = x * x / 4.0;
    for (int k = 1; k < 200; ++k) {
        term *= q / (double(k) * k);
        sum += term;
        if (term < sum * 1e-17) break;
    }
    return sum;
}

std::vector<float> resample_poly(const std::vector<float> &x, int up, int down) {
    const int g = std::gcd(up, down);
    up /= g;
    down /= g;
    if (up == 1 && down == 1) return x;
    const long n_in = long(x.size());
    const long n_out = (n_in * up) / down + ((n_in * up) % down ? 1 : 0);
    // firwin(2 * half_len + 1, 1 / max_rate, window=('kaiser', 5.0)), scaled to unit DC gain, in float64
    const int max_rate = std::max(up, down), half_len = 10 * max_rate, taps = 2 * half_len + 1;
    const double fc = 1.0 / max_rate, beta = 5.0, alpha = (taps - 1) / 2.0, i0b = bessel_i0(beta);
    std::vector<double> hd(taps);
    double sum = 0;
    for (int i = 0; i < taps; ++i) {
        const double m = i - alpha, a = M_PI * fc * m;
        const double sinc = m == 0 ? 1.0 : std::sin(a) / a;
        const double r = (i - alpha) / alpha;
        hd[i] = fc * sinc * bessel_i0(beta * std::sqrt(std::max(0.0, 1.0 - r * r))) / i0b;
        sum += hd[i];
    }
    // cast to the input dtype (float32), then h *= up in float32, as resample_poly does
    std::vector<float> h(taps);
    for (int i = 0; i < taps; ++i) h[i] = float(hd[i] / sum) * float(up);
    const long pre = down - half_len % down, pre_remove = (half_len + pre) / down;
    std::vector<float> y(static_cast<size_t>(n_out));
    struct Ctx { const float *x, *h; float *y; long n_in, n_out, pre, pre_remove; int up, down, taps; } ctx{
        x.data(), h.data(), y.data(), n_in, n_out, pre, pre_remove, up, down, taps};
    constexpr long kChunk = 4096;   // outputs per task; each output is independent, so threads change no arithmetic
    dispatch_apply_f(size_t((n_out + kChunk - 1) / kChunk), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &ctx,
                     [](void *cv, size_t chunk) {
        const Ctx &c = *static_cast<const Ctx *>(cv);
        const long k1 = std::min(c.n_out, long(chunk + 1) * kChunk);
        for (long k = long(chunk) * kChunk; k < k1; ++k) {
            // y[k] = sum_i x[i] * hp[(k + pre_remove) * down - i * up], hp = [pre zeros, h, zeros]
            const long j = (k + c.pre_remove) * c.down - c.pre;   // index into h for i = 0
            const long i_lo = j - (c.taps - 1) > 0 ? (j - (c.taps - 1) + c.up - 1) / c.up : 0;
            const long i_hi = std::min(c.n_in - 1, j >= 0 ? j / c.up : -1);
            double acc = 0;
            for (long i = i_lo; i <= i_hi; ++i) acc += double(c.x[i]) * c.h[j - i * c.up];
            c.y[k] = float(acc);
        }
    });
    return y;
}

Clip read_clip(const std::string &path) {
    Wav w = read_wav(path);
    const size_t n = w.frames();
    if (!w.rate || !n) throw std::runtime_error(path + ": empty audio");
    std::vector<float> mono(n);
    for (size_t i = 0; i < n; ++i) {
        float s = 0;
        for (uint32_t c = 0; c < w.channels; ++c) s += w.data[i * w.channels + c];
        mono[i] = w.channels == 1 ? s : s / float(w.channels);
    }
    Clip c;
    c.duration_s = double(n) / w.rate;
    if (!(c.duration_s >= 0.1 && c.duration_s <= 30.0)) throw std::runtime_error(path + ": audio must last 0.1-30 seconds");
    for (float v : mono) if (!std::isfinite(v)) throw std::runtime_error(path + ": audio contains nonfinite values");
    c.wave = w.rate == 16000 ? std::move(mono) : resample_poly(mono, 16000, int(w.rate));
    if (c.wave.size() > 480000) c.wave.resize(480000);
    return c;
}
