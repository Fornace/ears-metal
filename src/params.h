// Kernel parameter blocks shared by the C++ host and the Metal kernels.
#pragma once
#ifdef __METAL_VERSION__
typedef uint u32;
#else
#include <cstdint>
typedef uint32_t u32;
#endif

#define E_DIM 768          // Whisper Small encoder width
#define E_HEADS 12
#define E_DHEAD 64
#define E_FF 3072
#define E_LAYERS 12
#define E_QKV 2304         // q | k | v columns of the fused projection
#define E_MELS 80
#define E_NFFT 400
#define E_HOP 160
#define E_FREQS 201
#define E_FH 384           // frame head width
#define E_MAX_FRAMES 3000  // 30 s at 16 kHz
#define E_MAX_TOKENS 1500

struct MelP { u32 samples, frames; };              // frames = samples / hop (the last STFT frame is dropped)
struct MelOutP { u32 frames, rows; };              // rows of the padded mel map = even frames + 2
struct NormP { u32 rows; float eps; };
// GEMM: C = epilogue(A[M,K] * B[K,N]); grouped by grid.z with per-group tables (or one group).
struct GemmP { u32 M, K, N, lda, ldb, ldc; };
struct GroupEntry { u32 a_off, b_off, c_off, bias_off, N, ldb, ldc, src_off; };
struct AttnP { u32 seq_len; float scale_log2; };
struct StatP { u32 rows; };
struct ZeroP { u32 count; };
