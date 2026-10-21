#include "matmul.h"

#include <cmath>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

using namespace std;

namespace flm {

#if defined(__AVX2__)
// horizontal sum of a __m256
static inline float hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(lo);
    __m128 s = _mm_add_ps(lo, sh);
    sh = _mm_movehl_ps(sh, s);
    s = _mm_add_ss(s, sh);
    return _mm_cvtss_f32(s);
}

#endif

float dot(const float* a, const float* b, int n) {
#if defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),     _mm256_loadu_ps(b + i),     acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    for (; i + 8 <= n; i += 8)
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    float s = hsum256(_mm256_add_ps(acc0, acc1));
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
#else
    float s = 0.0f;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
#endif
}

// Thread the output-row loop only when there's enough work to amortize the
// OpenMP fork/join. On the Phase 5 tiny model (decode matmuls <= 64K elems)
// threading decode was net-negative, so the threshold was 1<<18. On the 7.16M
// PII model (decode matmuls 221K-1.2M elems) 1<<16 with 4 threads is faster:
// decode p50 60 -> 33 ms per 33 tokens (2026-10-22, interleaved 40 reps,
// BENCHMARKS.md). Each output is still one dot(), so results are unchanged.
static constexpr long kThreadMinWork = 1 << 16;  // rows*out*in elements

// Multi-row (prefill / batched) path: ONE parallel region per matmul over
// blocks of output rows, and inside a block every input row streams past the
// same few weight rows (kept hot in L1). The previous version opened a
// parallel region per input row (~6k fork/joins for a 146-token prefill).
// Each y[r][o] is still exactly b[o] + dot(x_r, w_o), so the result is
// bit-identical to the single-row loop (parity unchanged).
static constexpr int kOutBlock = 16;

void linear(float* y, const float* x, const float* W, const float* b,
            int rows, int in, int out) {
    const long work = (long)rows * out * in;
    if (rows == 1) {
        #pragma omp parallel for schedule(static) if(work >= kThreadMinWork)
        for (int o = 0; o < out; ++o)
            y[o] = (b ? b[o] : 0.0f) + dot(x, W + (size_t)o * in, in);
        return;
    }
    const int nblk = (out + kOutBlock - 1) / kOutBlock;
    #pragma omp parallel for schedule(dynamic, 1) if(work >= kThreadMinWork)
    for (int blk = 0; blk < nblk; ++blk) {
        const int o0 = blk * kOutBlock;
        const int o1 = o0 + kOutBlock < out ? o0 + kOutBlock : out;
        for (int r = 0; r < rows; ++r) {
            const float* xr = x + (size_t)r * in;
            float* yr = y + (size_t)r * out;
            for (int o = o0; o < o1; ++o)
                yr[o] = (b ? b[o] : 0.0f) + dot(xr, W + (size_t)o * in, in);
        }
    }
}

void layernorm(float* y, const float* x, const float* w, const float* b,
               int rows, int dim, float eps) {
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + (size_t)r * dim;
        float* yr = y + (size_t)r * dim;
        float mean = 0.0f;
        for (int c = 0; c < dim; ++c) mean += xr[c];
        mean /= (float)dim;
        float var = 0.0f;
        for (int c = 0; c < dim; ++c) {
            float d = xr[c] - mean;
            var += d * d;
        }
        var /= (float)dim;                       // biased variance
        float inv = 1.0f / sqrt(var + eps);
        for (int c = 0; c < dim; ++c) {
            yr[c] = (xr[c] - mean) * inv * w[c] + b[c];
        }
    }
}

void rmsnorm(float* y, const float* x, const float* w,
             int rows, int dim, float eps) {
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + (size_t)r * dim;
        float* yr = y + (size_t)r * dim;
        float ms = 0.0f;
        for (int c = 0; c < dim; ++c) ms += xr[c] * xr[c];
        ms /= (float)dim;                        // biased mean of squares
        float inv = 1.0f / sqrtf(ms + eps);
        for (int c = 0; c < dim; ++c) yr[c] = xr[c] * inv * w[c];
    }
}

void silu_mul(float* g, const float* u, int n) {
    for (int i = 0; i < n; ++i) {
        float v = g[i];
        g[i] = (v / (1.0f + expf(-v))) * u[i];
    }
}

void gelu_tanh(float* x, int n) {
    const float k = 0.7978845608028654f;  // sqrt(2/pi)
    for (int i = 0; i < n; ++i) {
        float v = x[i];
        float inner = k * (v + 0.044715f * v * v * v);
        x[i] = 0.5f * v * (1.0f + tanh(inner));
    }
}

void softmax(float* x, int n) {
    float mx = x[0];
    for (int i = 1; i < n; ++i) if (x[i] > mx) mx = x[i];
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        float e = exp(x[i] - mx);
        x[i] = e;
        sum += e;
    }
    float inv = 1.0f / sum;
    for (int i = 0; i < n; ++i) x[i] *= inv;
}

}  // namespace flm
