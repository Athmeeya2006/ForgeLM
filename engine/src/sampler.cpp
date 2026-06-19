#include "sampler.h"

#include <algorithm>
#include <cmath>
#include <numeric>

using namespace std;

namespace flm {

Sampler::Sampler(const SamplerConfig& cfg) : cfg_(cfg), rng_state_(cfg.seed ? cfg.seed : 1) {}

float Sampler::next_uniform() {
    // xorshift64* - small, deterministic PRNG (our own, not mt19937).
    uint64_t x = rng_state_;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    rng_state_ = x;
    uint64_t r = x * 0x2545F4914F6CDD1DULL;
    return (float)((r >> 11) * (1.0 / 9007199254740992.0));  // 53-bit mantissa
}

int Sampler::argmax(const float* logits, int vocab) {
    int best = 0;
    float bv = logits[0];
    for (int i = 1; i < vocab; ++i) {
        if (logits[i] > bv) { bv = logits[i]; best = i; }
    }
    return best;
}

int Sampler::sample(const float* logits, int vocab) {
    if (cfg_.temperature <= 0.0f) return argmax(logits, vocab);

    vector<float> p(logits, logits + vocab);
    const float inv_t = 1.0f / cfg_.temperature;
    for (float& v : p) v *= inv_t;

    // optional top-k: keep the k largest, mask the rest
    if (cfg_.top_k > 0 && cfg_.top_k < vocab) {
        vector<int> idx(vocab);
        iota(idx.begin(), idx.end(), 0);
        nth_element(idx.begin(), idx.begin() + (cfg_.top_k - 1), idx.end(),
                         [&](int a, int b) { return p[a] > p[b]; });
        float kth = p[idx[cfg_.top_k - 1]];
        for (float& v : p) if (v < kth) v = -INFINITY;
    }

    // softmax
    float mx = -INFINITY;
    for (float v : p) mx = max(mx, v);
    float sum = 0.0f;
    for (float& v : p) { v = exp(v - mx); sum += v; }
    for (float& v : p) v /= sum;

    // optional top-p (nucleus): sort desc, keep smallest prefix with cumsum>=p
    if (cfg_.top_p > 0.0f && cfg_.top_p < 1.0f) {
        vector<int> order(vocab);
        iota(order.begin(), order.end(), 0);
        sort(order.begin(), order.end(), [&](int a, int b) { return p[a] > p[b]; });
        float cum = 0.0f;
        bool past = false;
        for (int i = 0; i < vocab; ++i) {
            if (past) { p[order[i]] = 0.0f; continue; }
            cum += p[order[i]];
            if (cum >= cfg_.top_p) past = true;  // include this one, drop the rest
        }
        float renorm = 0.0f;
        for (float v : p) renorm += v;
        for (float& v : p) v /= renorm;
    }

    // inverse-CDF sample
    float r = next_uniform();
    float cum = 0.0f;
    for (int i = 0; i < vocab; ++i) {
        cum += p[i];
        if (r < cum) return i;
    }
    return vocab - 1;
}

}  // namespace flm
