// Audio front: mono mix and scipy.signal.resample_poly to 16 kHz, matching the upstream read_audio().
#pragma once
#include <string>
#include <vector>

struct Clip {
    std::vector<float> wave;   // mono 16 kHz, at most 480000 samples
    double duration_s = 0;     // of the source file, before resampling
};

// scipy.signal.resample_poly(x, up, down) with its default Kaiser(5.0) window: float32 filter, same alignment.
std::vector<float> resample_poly(const std::vector<float> &x, int up, int down);
// Read a WAV, average channels, check 0.1-30 s and finite, resample to 16 kHz (as upstream read_audio()).
Clip read_clip(const std::string &path);
