// Humaneness Ears Medium: the Whisper Small encoder and frame head on Metal 4, the clip heads on the CPU (fp32).
#pragma once
#include "gpu.h"
#include "params.h"
#include "safetensors.h"
#include <functional>
#include <memory>
#include <string>
#include <vector>

struct EarsEvent {
    int start = 0, end = 0;       // encoder frames (20 ms)
    float onset = 0;              // sigmoid of the onset logit at start
    std::vector<float> probs;     // 53-way softmax
};

struct EarsOutput {
    uint32_t tokens = 0;
    std::vector<float> scores;    // 192, training-standardized network outputs
    std::vector<float> timbre, identity;
    float cps = 0;                // standardized
    std::vector<float> frame, onset, log_duration;   // logits per 20 ms frame
    std::vector<EarsEvent> events;
};

class Ears {
public:
    Ears(Gpu &g, const std::string &weights, const std::string &meta);
    // Encoder + frame head on the GPU for one mono 16 kHz clip (<= 480000 samples). Returns GPU seconds.
    // tap(name) runs after each stage with the GPU idle (parity checks); nullptr in production.
    // Outputs go to one of two slots, so the CPU can run heads() on one slot while the GPU encodes into the other.
    // wait=false commits without waiting (the caller waits with Gpu::wait()); taps always wait.
    double encode(const float *wave, uint32_t len, const std::function<void(const std::string &)> &tap = nullptr,
                  int slot = 0, bool wait = true);
    // Clip heads, event proposals and event classes on the CPU, from the slot's finished encode().
    void heads(EarsOutput &o, float event_threshold, int max_events, int slot = 0);

    std::vector<std::string> score_names, class_names;
    const double *score_mean = nullptr, *score_std = nullptr, *display_median = nullptr, *display_std = nullptr;
    double cps_mean = 0, cps_std = 0;

    // device buffers readable at tap points
    Buf melp, h1p, xs, fin, means, pooled, ftail;   // xs..ftail: views of the slot last encoded
    uint32_t frames = 0, frames_even = 0, tokens = 0;
    const float *pos_table() const { return pos_.as<float>(); }

private:
    struct Layer { Buf ln1g, ln1b, wqkv, bqkv, wo, bo, ln2g, ln2b, w1, b1, w2, b2; };
    struct Out { Buf xs, fin, means, pooled, ftail; uint32_t tokens = 0; };
    Out out_[2];
    Gpu &g_;
    std::unique_ptr<SafeTensors> w_, meta_;
    Buf wave_, win_, tw_, filt_, logmel_, fmax_;
    Buf wc1_, bc1_, wc2_, bc2_, pos_, lnfg_, lnfb_;
    Layer layers_[E_LAYERS];
    Buf xh_, qkv_, ao_, hbuf_;
    Buf fh0g_, fh0b_, wf1_, bf1_, fpad_, wf3_, bf3_, ybuf_, tailw_, tailb_;
};
