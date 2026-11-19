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

// expf for 8 lanes: Cephes range reduction x = n ln2 + r and a degree-5
// polynomial for e^r (relative error about 1e-7, same as libm expf to within
// a few ulp). Inputs below -88.38 return 0, above 88.38 are clamped.
static inline __m256 exp256(__m256 x) {
    const __m256 one = _mm256_set1_ps(1.0f);
    x = _mm256_min_ps(x, _mm256_set1_ps(88.3762626647949f));
    const __m256 under = _mm256_cmp_ps(x, _mm256_set1_ps(-88.3762626647949f), _CMP_LT_OQ);
    x = _mm256_max_ps(x, _mm256_set1_ps(-88.3762626647949f));
    __m256 fx = _mm256_floor_ps(_mm256_fmadd_ps(x, _mm256_set1_ps(1.44269504088896341f),
                                                _mm256_set1_ps(0.5f)));
    x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693359375f), x);
    x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.12194440e-4f), x);
    const __m256 z = _mm256_mul_ps(x, x);
    __m256 y = _mm256_set1_ps(1.9875691500e-4f);
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.3981999507e-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.3334519073e-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665795894e-2f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666665459e-1f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(5.0000001201e-1f));
    y = _mm256_add_ps(_mm256_fmadd_ps(y, z, x), one);
    __m256i n = _mm256_cvttps_epi32(fx);
    n = _mm256_slli_epi32(_mm256_add_epi32(n, _mm256_set1_epi32(127)), 23);
    y = _mm256_mul_ps(y, _mm256_castsi256_ps(n));
    return _mm256_andnot_ps(under, y);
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
// With AVX2, groups of 3 rows go through the register-tiled kernel below,
// which sums in a different order than dot(); the result is not bit-identical
// to the single-row loop but stays within the parity gate (< 1e-4).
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
        int r = 0;
#if defined(__AVX2__)
        // Register-tiled micro-kernel (v3): 3 input rows x 4 outputs in 12
        // AVX2 accumulators, so each loaded weight vector feeds 3 FMAs and
        // each input vector 4 (the dot-per-output loop did 2 loads per FMA
        // and was load-bound). 12 accumulators + 3 x + 1 w = 16 ymm registers.
        // The summation order differs from dot() for multi-row inputs; parity
        // vs PyTorch stays within tolerance (engine/tests).
        const int in8 = in & ~7;
        {
            for (; r + 3 <= rows; r += 3) {
                const float* x0 = x + (size_t)r * in;
                const float* x1 = x0 + in;
                const float* x2 = x1 + in;
                int o = o0;
                for (; o + 4 <= o1; o += 4) {
                    const float* w0 = W + (size_t)o * in;
                    const float* w1 = w0 + in;
                    const float* w2 = w1 + in;
                    const float* w3 = w2 + in;
                    __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps(),
                           a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps(),
                           a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps(),
                           a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps(),
                           a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps(),
                           a22 = _mm256_setzero_ps(), a23 = _mm256_setzero_ps();
                    for (int k = 0; k < in8; k += 8) {
                        const __m256 v0 = _mm256_loadu_ps(x0 + k);
                        const __m256 v1 = _mm256_loadu_ps(x1 + k);
                        const __m256 v2 = _mm256_loadu_ps(x2 + k);
                        __m256 w = _mm256_loadu_ps(w0 + k);
                        a00 = _mm256_fmadd_ps(v0, w, a00); a10 = _mm256_fmadd_ps(v1, w, a10);
                        a20 = _mm256_fmadd_ps(v2, w, a20);
                        w = _mm256_loadu_ps(w1 + k);
                        a01 = _mm256_fmadd_ps(v0, w, a01); a11 = _mm256_fmadd_ps(v1, w, a11);
                        a21 = _mm256_fmadd_ps(v2, w, a21);
                        w = _mm256_loadu_ps(w2 + k);
                        a02 = _mm256_fmadd_ps(v0, w, a02); a12 = _mm256_fmadd_ps(v1, w, a12);
                        a22 = _mm256_fmadd_ps(v2, w, a22);
                        w = _mm256_loadu_ps(w3 + k);
                        a03 = _mm256_fmadd_ps(v0, w, a03); a13 = _mm256_fmadd_ps(v1, w, a13);
                        a23 = _mm256_fmadd_ps(v2, w, a23);
                    }
                    float* y0 = y + (size_t)r * out + o;
                    float* y1 = y0 + out;
                    float* y2 = y1 + out;
                    const float b0 = b ? b[o] : 0.0f, b1 = b ? b[o + 1] : 0.0f,
                                b2 = b ? b[o + 2] : 0.0f, b3 = b ? b[o + 3] : 0.0f;
                    float s00 = hsum256(a00), s01 = hsum256(a01), s02 = hsum256(a02), s03 = hsum256(a03),
                          s10 = hsum256(a10), s11 = hsum256(a11), s12 = hsum256(a12), s13 = hsum256(a13),
                          s20 = hsum256(a20), s21 = hsum256(a21), s22 = hsum256(a22), s23 = hsum256(a23);
                    for (int k = in8; k < in; ++k) {      // tail when in is not a multiple of 8
                        s00 += x0[k] * w0[k]; s01 += x0[k] * w1[k]; s02 += x0[k] * w2[k]; s03 += x0[k] * w3[k];
                        s10 += x1[k] * w0[k]; s11 += x1[k] * w1[k]; s12 += x1[k] * w2[k]; s13 += x1[k] * w3[k];
                        s20 += x2[k] * w0[k]; s21 += x2[k] * w1[k]; s22 += x2[k] * w2[k]; s23 += x2[k] * w3[k];
                    }
                    y0[0] = b0 + s00; y0[1] = b1 + s01; y0[2] = b2 + s02; y0[3] = b3 + s03;
                    y1[0] = b0 + s10; y1[1] = b1 + s11; y1[2] = b2 + s12; y1[3] = b3 + s13;
                    y2[0] = b0 + s20; y2[1] = b1 + s21; y2[2] = b2 + s22; y2[3] = b3 + s23;
                }
                for (; o < o1; ++o) {          // leftover outputs of this block
                    const float* wo = W + (size_t)o * in;
                    const float bo = b ? b[o] : 0.0f;
                    y[(size_t)r * out + o] = bo + dot(x0, wo, in);
                    y[(size_t)(r + 1) * out + o] = bo + dot(x1, wo, in);
                    y[(size_t)(r + 2) * out + o] = bo + dot(x2, wo, in);
                }
            }
        }
#endif
        for (; r < rows; ++r) {               // leftover rows (and non-AVX2 builds)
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
    int i = 0;
#if defined(__AVX2__)
    const __m256 one = _mm256_set1_ps(1.0f), zero = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(g + i);
        const __m256 e = exp256(_mm256_sub_ps(zero, v));
        _mm256_storeu_ps(g + i, _mm256_mul_ps(_mm256_div_ps(v, _mm256_add_ps(one, e)),
                                              _mm256_loadu_ps(u + i)));
    }
#endif
    for (; i < n; ++i) {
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
    int i = 0;
#if defined(__AVX2__)
    const __m256 vm = _mm256_set1_ps(mx);
    __m256 vs = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        const __m256 e = exp256(_mm256_sub_ps(_mm256_loadu_ps(x + i), vm));
        _mm256_storeu_ps(x + i, e);
        vs = _mm256_add_ps(vs, e);
    }
    sum = hsum256(vs);
#endif
    for (; i < n; ++i) {
        float e = expf(x[i] - mx);
        x[i] = e;
        sum += e;
    }
    float inv = 1.0f / sum;
    for (int j = 0; j < n; ++j) x[j] *= inv;
}

}  // namespace flm
