// Encoder: mmap an FLE1 `encoder.bin` (bidirectional Llama-style blocks +
// linear tagging head) and run one full-sequence forward pass with no KV
// cache. tag() turns text into PII spans with the decode rule documented in
// train/tagging.py (mirrored here exactly; the parity test checks both).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "model.h"
#include "tokenizer.h"

namespace flm {

struct EncoderConfig {
    int32_t vocab_size = 0, n_layer = 0, n_head = 0, n_embd = 0;
    int32_t block_size = 0, ffn_hidden = 0, n_labels = 0;
    float rms_eps = 1e-5f, rope_theta = 10000.0f;
    int head_dim() const { return n_embd / n_head; }
};

struct TagSpan {
    int start, end;       // str (unicode code point) indices into the text
    std::string type;
    float score;          // mean over tokens of p[B-type] + p[I-type]
};

class Encoder {
public:
    explicit Encoder(const std::string& path);
    ~Encoder();
    Encoder(const Encoder&) = delete;
    Encoder& operator=(const Encoder&) = delete;

    const EncoderConfig& config() const { return cfg_; }
    const std::vector<std::string>& types() const { return types_; }

    // Logits [n, n_labels] for n <= block_size tokens.
    std::vector<float> forward(const std::vector<int>& tokens) const;

    // Per-token label probabilities [n, n_labels] for any n: sequences longer
    // than block_size run in overlapping windows, and each token takes its
    // probabilities from the window where it is most central.
    std::vector<float> probs(const std::vector<int>& tokens) const;

    // Full pipeline: tokenize, probs, decode (train/tagging.py decode()).
    std::vector<TagSpan> tag(const std::string& text, const BPETokenizer& tok,
                             float min_prob = 0.5f) const;

    // Decode only (exposed for the parity test).
    std::vector<TagSpan> decode(const std::string& text, const std::vector<float>& p,
                                const std::vector<int>& starts,
                                const std::vector<int>& ends, float min_prob) const;

private:
    EncoderConfig cfg_;
    std::vector<std::string> types_;
    const float* wte_ = nullptr;
    std::vector<LayerWeights> layers_;
    const float* rms_f_w_ = nullptr;
    const float* head_w_ = nullptr;   // [n_labels, C]
    const float* head_b_ = nullptr;   // [n_labels]
    std::vector<float> rope_cos_, rope_sin_;
    void* map_ = nullptr;
    size_t map_size_ = 0;
    int fd_ = -1;
};

}  // namespace flm
