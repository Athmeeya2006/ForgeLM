// Sampling from a logits vector. Greedy is the parity-friendly default;
// temperature / top-k / top-p added for generation. Our code, not borrowed.
#pragma once
#include <cstdint>
#include <vector>

namespace flm {

struct SamplerConfig {
    float temperature = 1.0f;  // 0 => greedy/argmax
    int top_k = 0;             // 0 => disabled
    float top_p = 0.0f;        // 0 => disabled
    uint64_t seed = 1337;
};

class Sampler {
public:
    explicit Sampler(const SamplerConfig& cfg);
    // logits: length `vocab`. Returns the chosen token id. Mutates a local copy.
    int sample(const float* logits, int vocab);
    static int argmax(const float* logits, int vocab);

private:
    SamplerConfig cfg_;
    uint64_t rng_state_;
    float next_uniform();  // xorshift64* -> [0,1)
};

}  // namespace flm
