// ears: LAION Humaneness Ears Medium (emotion, voice, quality, speaker vectors, vocal bursts), native C++20 + Metal 4.1.
//   ears analyze IN.wav [IN2.wav ...] [--list FILE] [options]   one JSON object per line (upstream inference.py keys)
//   ears taps TAPS.safetensors [IN.wav]                          stage-by-stage parity vs PyTorch fp32 taps
//   ears profile TAPS.safetensors                                per-kernel GPU times on the taps clip
#include "audio.h"
#include "bridge_serve.h"
#include "ears.h"
#include "safetensors.h"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <future>
#include <optional>
#include <mach-o/dyld.h>
#include <numeric>
#include <string>
#include <unistd.h>
#include <vector>

static std::string home() { const char *h = getenv("HOME"); return h ? h : "."; }
static std::string exe_dir() {   // real directory of this executable (works through PATH symlinks)
    char buf[PATH_MAX], real[PATH_MAX];
    uint32_t n = sizeof(buf);
    if (_NSGetExecutablePath(buf, &n) != 0 || !realpath(buf, real)) return ".";
    std::string s = real;
    return s.substr(0, s.find_last_of('/'));
}
static std::string first_readable(std::initializer_list<std::string> c) {
    for (const auto &p : c) if (!p.empty() && access(p.c_str(), R_OK) == 0) return p;
    return *c.begin();
}

struct Args {
    std::string weights, meta, metallib, bridge;
    std::vector<std::string> pos;
    float frame_threshold = 0.5f, event_threshold = 0.5f;
    int max_events = 32;
    bool frames = false;
};

static Args parse(int argc, char **argv) {
    Args a;
    const char *env = getenv("EARS_WEIGHTS");
    a.weights = first_readable({env ? env : "", exe_dir() + "/../models/model.safetensors",
                                home() + "/Models/ears-current/models/model.safetensors"});
    a.metallib = exe_dir() + "/ears.metallib";
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) throw std::runtime_error(s + " needs a value"); return argv[++i]; };
        if (s == "--weights") a.weights = next();
        else if (s == "--meta") a.meta = next();
        else if (s == "--metallib") a.metallib = next();
        else if (s == "--bridge") a.bridge = next();
        else if (s == "--frame-threshold") a.frame_threshold = std::stof(next());
        else if (s == "--event-threshold") a.event_threshold = std::stof(next());
        else if (s == "--max-events") a.max_events = std::stoi(next());
        else if (s == "--include-frame-probabilities") a.frames = true;
        else if (s == "--list") { std::ifstream f(next()); for (std::string l; std::getline(f, l);) if (!l.empty()) a.pos.push_back(l); }
        else a.pos.push_back(s);
    }
    if (a.meta.empty()) a.meta = a.weights.substr(0, a.weights.find_last_of('/') + 1) + "ears-meta.safetensors";
    if (!(a.frame_threshold > 0 && a.frame_threshold < 1 && a.event_threshold > 0 && a.event_threshold < 1 && a.max_events >= 1))
        throw std::runtime_error("thresholds must be between zero and one, max events positive");
    return a;
}

// ---------------------------------------------------------------- JSON
struct Json {
    std::string s;
    void num(double v) {
        if (!std::isfinite(v)) { s += "null"; return; }
        char b[32];
        auto r = std::to_chars(b, b + sizeof(b), v);
        s.append(b, r.ptr);
    }
    void str(const std::string &v) {
        s += '"';
        for (unsigned char c : v) {
            if (c == '"' || c == '\\') { s += '\\'; s += char(c); }
            else if (c < 0x20) { char b[8]; snprintf(b, sizeof(b), "\\u%04x", c); s += b; }
            else s += char(c);
        }
        s += '"';
    }
    void key(const char *k) { if (s.back() != '{') s += ','; str(k); s += ':'; }
    void sep() { if (s.back() != '[') s += ','; }
};
static double r6(double v) { char b[64]; snprintf(b, sizeof(b), "%.6f", v); return std::strtod(b, nullptr); }   // Python round(v, 6)
static float sigmoid(float v) { return 1.0f / (1.0f + std::exp(-v)); }

static std::string result_json(const std::string &file, const Ears &e, const EarsOutput &o, double duration, const Args &a) {
    Json j;
    j.s = "{";
    j.key("file"); j.str(file);
    j.key("model"); j.str("medium");
    j.key("checkpoint"); j.str("best Gemini Flash 3.8 fine-tune; epoch 2");
    j.key("duration_s"); j.num(duration);
    std::vector<double> raw(192);
    for (int i = 0; i < 192; ++i) raw[size_t(i)] = double(o.scores[size_t(i)]) * e.score_std[i] + e.score_mean[i];
    j.key("scores_raw"); j.s += '{';
    for (int i = 0; i < 192; ++i) { j.key(e.score_names[size_t(i)].c_str()); j.num(raw[size_t(i)]); }
    j.s += '}';
    j.key("scores_training_z"); j.s += '{';
    for (int i = 0; i < 192; ++i) { j.key(e.score_names[size_t(i)].c_str()); j.num(o.scores[size_t(i)]); }
    j.s += '}';
    j.key("scores_z"); j.s += '{';
    for (int i = 0; i < 192; ++i) { j.key(e.score_names[size_t(i)].c_str()); j.num((raw[size_t(i)] - e.display_median[i]) / e.display_std[i]); }
    j.s += '}';
    j.key("characters_per_second"); j.num(double(o.cps) * e.cps_std + e.cps_mean);
    j.key("characters_per_second_training_z"); j.num(o.cps);
    j.key("estimated_burst_count"); j.num(std::expm1(std::clamp(raw[130], 0.0, 8.0)));
    j.key("orange_timbre_128d"); j.s += '[';
    for (float v : o.timbre) { j.sep(); j.num(v); }
    j.s += ']';
    j.key("orange_identity_250d"); j.s += '[';
    for (float v : o.identity) { j.sep(); j.num(v); }
    j.s += ']';
    // frame regions where the burst probability is >= threshold, merged, in seconds
    const int n = int(o.frame.size());
    j.key("binary_burst_regions"); j.s += '[';
    for (int t = 0; t < n;) {
        if (sigmoid(o.frame[size_t(t)]) < a.frame_threshold) { ++t; continue; }
        int b = t;
        while (b < n && sigmoid(o.frame[size_t(b)]) >= a.frame_threshold) ++b;
        if (t * .02 < duration) {
            j.sep(); j.s += '{';
            j.key("start_s"); j.num(r6(t * .02));
            j.key("end_s"); j.num(r6(std::min(b * .02, duration)));
            j.s += '}';
        }
        t = b;
    }
    j.s += ']';
    j.key("burst_event_proposals"); j.s += '[';
    for (const EarsEvent &ev : o.events) {
        const double st = ev.start * .02, en = std::min(ev.end * .02, duration);
        if (st >= en) continue;
        std::vector<int> idx(ev.probs.size());
        std::iota(idx.begin(), idx.end(), 0);
        std::stable_sort(idx.begin(), idx.end(), [&](int x, int y) { return ev.probs[size_t(x)] > ev.probs[size_t(y)]; });
        j.sep(); j.s += '{';
        j.key("start_s"); j.num(r6(st));
        j.key("end_s"); j.num(r6(en));
        j.key("onset_probability"); j.num(ev.onset);
        j.key("top3_classes"); j.s += '[';
        for (int k = 0; k < 3 && k < int(idx.size()); ++k) {
            j.sep(); j.s += '{';
            j.key("label"); j.str(e.class_names[size_t(idx[size_t(k)])]);
            j.key("softmax_probability"); j.num(ev.probs[size_t(idx[size_t(k)])]);
            j.s += '}';
        }
        j.s += "]}";
    }
    j.s += ']';
    j.key("decoding"); j.s += '{';
    j.key("frame_threshold"); j.num(a.frame_threshold);
    j.key("event_threshold"); j.num(a.event_threshold);
    j.key("max_events"); j.num(a.max_events);
    j.s += '}';
    j.key("notes"); j.str("Encoder only: no transcript or captions. Raw regression scores are not clipped to ordinal scales. "
                          "Display z-scores use the original train-only reference median/std; they are not probabilities. "
                          "Class probabilities are uncalibrated. Blend is only meaningful when vocal bursts are present.");
    if (a.frames) {
        j.key("burst_probability_per_20ms_frame"); j.s += '[';
        for (float v : o.frame) { j.sep(); j.num(sigmoid(v)); }
        j.s += ']';
    }
    j.s += '}';
    return j.s;
}

// Pipeline: a prefetch thread reads and resamples clip i+1, the GPU encodes clip i into one output slot, and the CPU
// runs the heads and writes the JSON of clip i-1 from the other slot. Lines come out in input order.
static int cmd_analyze(const Args &a) {
    auto t0 = std::chrono::steady_clock::now();
    Gpu g(a.metallib);
    Ears e(g, a.weights, a.meta);
    auto t1 = std::chrono::steady_clock::now();
    const std::vector<std::string> files(a.pos.begin() + 1, a.pos.end());
    double audio_s = 0;
    int ok = 0, failed = 0;
    struct Pending { std::string file; double duration; int slot; };
    std::optional<Pending> pending;
    auto finish = [&] {
        if (!pending) return;
        EarsOutput o;
        e.heads(o, a.event_threshold, a.max_events, pending->slot);
        std::string js = result_json(pending->file, e, o, pending->duration, a);
        js += '\n';
        fwrite(js.data(), 1, js.size(), stdout);
        audio_s += pending->duration;
        ++ok;
        pending.reset();
    };
    auto error_line = [&](const std::string &f, const char *msg) {
        Json j;
        j.s = "{";
        j.key("file"); j.str(f);
        j.key("error"); j.str(msg);
        j.s += "}\n";
        fwrite(j.s.data(), 1, j.s.size(), stdout);
        ++failed;
    };
    std::future<Clip> next;
    if (!files.empty()) next = std::async(std::launch::async, read_clip, files[0]);
    for (size_t i = 0; i < files.size(); ++i) {
        Clip c;
        try { c = next.get(); }
        catch (const std::exception &ex) {
            if (i + 1 < files.size()) next = std::async(std::launch::async, read_clip, files[i + 1]);
            finish();
            error_line(files[i], ex.what());
            continue;
        }
        if (i + 1 < files.size()) next = std::async(std::launch::async, read_clip, files[i + 1]);
        const int slot = pending ? 1 - pending->slot : 0;
        try { e.encode(c.wave.data(), uint32_t(c.wave.size()), nullptr, slot, false); }
        catch (const std::exception &ex) { finish(); error_line(files[i], ex.what()); continue; }
        finish();   // previous clip's heads and JSON while the GPU encodes this one
        g.wait();
        pending = Pending{files[i], c.duration_s, slot};
    }
    finish();
    fflush(stdout);
    auto t2 = std::chrono::steady_clock::now();
    const double load_s = std::chrono::duration<double>(t1 - t0).count(), run_s = std::chrono::duration<double>(t2 - t1).count();
    fprintf(stderr, "ears: %d files (%d failed), %.1f s audio, load %.2f s, run %.2f s, %.2f ms per file, %.3f s per audio minute\n",
            ok, failed, audio_s, load_s, run_s, ok ? 1e3 * run_s / ok : 0.0, audio_s > 0 ? run_s / (audio_s / 60.0) : 0.0);
    return failed ? 1 : 0;
}

// ---------------------------------------------------------------- parity
static void compare(const char *name, const float *ref, const float *got, size_t n) {
    double se = 0, sr = 0, maxabs = 0;
    size_t bad = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = double(got[i]) - ref[i];
        if (!std::isfinite(got[i])) ++bad;
        se += d * d;
        sr += double(ref[i]) * ref[i];
        maxabs = std::max(maxabs, std::fabs(d));
    }
    printf("%-14s n=%-9zu snr %7.2f dB  max|d| %.3e  rel-l2 %.3e  nonfinite %zu\n", name, n, 10 * std::log10(sr / std::max(se, 1e-300)),
           maxabs, std::sqrt(se / std::max(sr, 1e-300)), bad);
}
static std::vector<float> halves(const Buf &b, size_t off_elems, size_t n) {
    std::vector<float> v(n);
    const _Float16 *h = b.as<_Float16>() + off_elems;
    for (size_t i = 0; i < n; ++i) v[i] = float(h[i]);
    return v;
}

static int cmd_taps(const Args &a) {
    Gpu g(a.metallib);
    Ears e(g, a.weights, a.meta);
    SafeTensors taps(a.pos.at(1));
    const StTensor &w16 = taps.get("wave16k");
    const uint32_t len = uint32_t(w16.numel());
    if (a.pos.size() > 2) {
        Clip c = read_clip(a.pos[2]);
        if (c.wave.size() != len) printf("resample length %zu, reference %u\n", c.wave.size(), len);
        else compare("resample", taps.f32("wave16k"), c.wave.data(), len);
    }
    auto tap = [&](const std::string &name) {
        const size_t n = e.tokens, T = e.frames_even;
        if (name == "mel") { auto v = halves(e.melp, E_MELS, T * E_MELS); compare("mel", taps.f32("mel"), v.data(), v.size()); }
        else if (name == "conv1") { auto v = halves(e.h1p, E_DIM, T * E_DIM); compare("conv1", taps.f32("conv1"), v.data(), v.size()); }
        else if (name == "conv2") {
            std::vector<float> v(n * E_DIM);
            for (size_t i = 0; i < v.size(); ++i) v[i] = e.xs.as<float>()[i] - e.pos_table()[i];
            compare("conv2", taps.f32("conv2"), v.data(), v.size());
        } else if (name.rfind("layer", 0) == 0) {
            const int l = std::stoi(name.substr(5));
            compare(name.c_str(), taps.f32(name), e.xs.as<float>() + size_t(l + 1) * E_MAX_TOKENS * E_DIM, n * E_DIM);
        } else if (name == "final") {
            compare("final", taps.f32("final"), e.fin.as<float>(), n * E_DIM);
            compare("pooled", taps.f32("pooled"), e.pooled.as<float>(), 4 * E_DIM);
            compare("layer_means", taps.f32("layer_means"), e.means.as<float>(), E_LAYERS * E_DIM);
        } else if (name == "frame") {
            compare("frame", taps.f32("frame"), e.ftail.as<float>(), n);
            compare("onset", taps.f32("onset"), e.ftail.as<float>() + E_MAX_TOKENS, n);
            compare("log_duration", taps.f32("log_duration"), e.ftail.as<float>() + 2 * E_MAX_TOKENS, n);
        }
    };
    e.encode(taps.f32("wave16k"), len, tap);
    EarsOutput o;
    e.heads(o, 0.5f, 32);
    compare("scores", taps.f32("scores"), o.scores.data(), o.scores.size());
    compare("timbre", taps.f32("timbre"), o.timbre.data(), o.timbre.size());
    compare("identity", taps.f32("identity"), o.identity.data(), o.identity.size());
    compare("cps", taps.f32("cps"), &o.cps, 1);
    const int32_t *rs = taps.i32("event_starts"), *re = taps.i32("event_ends"), *rv = taps.i32("event_valid");
    const size_t ne = size_t(taps.get("event_starts").numel());
    std::vector<std::pair<int, int>> ref;
    for (size_t i = 0; i < ne; ++i) if (rv[i]) ref.push_back({rs[i], re[i]});
    bool same = ref.size() == o.events.size();
    for (size_t i = 0; same && i < ref.size(); ++i) same = ref[i].first == o.events[i].start && ref[i].second == o.events[i].end;
    printf("events         reference %zu, native %zu, spans %s\n", ref.size(), o.events.size(), same ? "identical" : "DIFFER");
    if (same && !ref.empty()) {
        const float *cls = taps.f32("event_class");
        const size_t C = e.class_names.size();
        std::vector<float> rp, gp;
        for (size_t i = 0; i < ref.size(); ++i) {
            std::vector<float> lg(cls + i * C, cls + (i + 1) * C);
            float mx = *std::max_element(lg.begin(), lg.end()), s = 0;
            for (float &v : lg) { v = std::exp(v - mx); s += v; }
            for (float v : lg) rp.push_back(v / s);
            gp.insert(gp.end(), o.events[i].probs.begin(), o.events[i].probs.end());
        }
        compare("event_probs", rp.data(), gp.data(), rp.size());
    }
    return 0;
}

static int cmd_profile(const Args &a) {
    Gpu g(a.metallib);
    Ears e(g, a.weights, a.meta);
    SafeTensors taps(a.pos.at(1));
    const uint32_t len = uint32_t(taps.get("wave16k").numel());
    const float *w = taps.f32("wave16k");
    EarsOutput o;
    for (int i = 0; i < 3; ++i) { e.encode(w, len); e.heads(o, 0.5f, 32); }
    std::vector<double> ts, hs;
    for (int i = 0; i < 20; ++i) {
        ts.push_back(e.encode(w, len));
        auto t0 = std::chrono::steady_clock::now();
        e.heads(o, 0.5f, 32);
        hs.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    std::sort(ts.begin(), ts.end());
    std::sort(hs.begin(), hs.end());
    g.profile = true;
    e.encode(w, len);
    double tot = 0;
    std::vector<std::pair<double, std::string>> v;
    for (auto &kv : g.prof) { v.push_back({kv.second.second, kv.first}); tot += kv.second.second; }
    std::sort(v.rbegin(), v.rend());
    printf("%.2f s clip, %u tokens: encode min %.2f median %.2f ms, heads min %.2f median %.2f ms (20 runs); per-dispatch sum %.2f ms\n",
           len / 16000.0, e.tokens, ts[0] * 1e3, ts[10] * 1e3, hs[0] * 1e3, hs[10] * 1e3, tot * 1e3);
    for (auto &x : v) printf("  %-14s %4d calls %8.3f ms  %5.1f%%\n", x.second.c_str(), g.prof[x.second].first, x.first * 1e3, 100 * x.first / tot);
    return 0;
}

int main(int argc, char **argv) {
    NS::AutoreleasePool *pool = NS::AutoreleasePool::alloc()->init();
    int rc = 2;
    try {
        Args a = parse(argc, argv);
        if (a.pos.size() >= 2 && a.pos[0] == "analyze") rc = cmd_analyze(a);
        else if (a.pos.size() >= 2 && a.pos[0] == "taps") rc = cmd_taps(a);
        else if (a.pos.size() == 2 && a.pos[0] == "profile") rc = cmd_profile(a);
        else if (a.pos.size() >= 1 && a.pos[0] == "bridge-serve") {
            std::string bpath = !a.bridge.empty() ? a.bridge : (a.pos.size() >= 2 ? a.pos[1] : home() + "/works/artifacts/scintilla/platonic-core-20261206/organs/sc11-fornace-ears-bridge.sc11organ");
            Gpu g(a.metallib);
            Ears e(g, a.weights, a.meta);
            rc = run_ears_bridge_serve(e, bpath);
        }
        else fprintf(stderr, "usage: ears analyze IN.wav [IN2.wav ...] [--list FILE] [--frame-threshold 0.5] [--event-threshold 0.5]\n"
                             "                    [--max-events 32] [--include-frame-probabilities] [--weights W] [--meta M] [--metallib L]\n"
                             "       ears taps TAPS.safetensors [IN.wav]\n"
                             "       ears profile TAPS.safetensors\n");
    } catch (const std::exception &e) {
        fprintf(stderr, "ears: %s\n", e.what());
        rc = 1;
    }
    pool->release();
    return rc;
}
