// Model: mmap a WEIGHT_FORMAT v2 `model.bin` (Llama-style: RoPE + RMSNorm +
// SwiGLU, no biases, tied embeddings), expose config + weight pointers, and
// run the forward pass on four paths: naive, KV-cached, batched, paged.
// All math is ours.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "quant.h"
#include "paged_cache.h"

namespace flm {

struct ModelConfig {
    int32_t vocab_size = 0;
    int32_t n_layer = 0;
    int32_t n_head = 0;
    int32_t n_embd = 0;
    int32_t block_size = 0;
    int32_t ffn_hidden = 0;
    int32_t tie_embeddings = 1;
    float rms_eps = 1e-5f;
    float rope_theta = 10000.0f;
    int head_dim() const { return n_embd / n_head; }
};

// Pointers into the mmap'd file for one transformer block (v2 order).
struct LayerWeights {
    const float* rms_1_w;   // [C]
    const float* c_attn_w;  // [3C, C]  fused QKV
    const float* c_proj_w;  // [C, C]
    const float* rms_2_w;   // [C]
    const float* w_gate;    // [H, C]   SwiGLU gate
    const float* w_up;      // [H, C]   SwiGLU up
    const float* w_down;    // [C, H]   SwiGLU down
};

// Per-layer key/value cache (Phase 3). k rows are stored POST-rope (the
// rotation depends only on the key's own position, so cached keys stay
// valid). Layout: [n_layer, block_size, C].
struct KVCache {
    int n_layer, block_size, n_embd;
    int pos = 0;                 // number of positions currently cached
    std::vector<float> k;        // [n_layer * block_size * C]
    std::vector<float> v;        // [n_layer * block_size * C]

    explicit KVCache(const ModelConfig& cfg)
        : n_layer(cfg.n_layer), block_size(cfg.block_size), n_embd(cfg.n_embd),
          k((size_t)n_layer * block_size * n_embd),
          v((size_t)n_layer * block_size * n_embd) {}
    void reset() { pos = 0; }
};

class Model {
public:
    explicit Model(const std::string& path);
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    const ModelConfig& config() const { return cfg_; }

    // Naive forward: recompute the whole sequence (no KV-cache).
    // tokens: length n (n <= block_size). Returns logits, row-major [n, vocab].
    std::vector<float> forward(const std::vector<int>& tokens) const;

    // Cached forward (Phase 3): process ONE token at position cache.pos, append
    // its k/v to the cache, attend to positions [0, cache.pos], advance pos.
    // Returns logits for this position [vocab].
    std::vector<float> forward_one(int token, KVCache& cache) const;

    // Batched cached forward (Phase 6 verify / efficient prefill): process K
    // tokens starting at cache.pos, append their k/v, attend causally to
    // [0, cache.pos+i], advance pos by K. Returns logits row-major [K, vocab].
    std::vector<float> forward_batch(const std::vector<int>& tokens, KVCache& cache) const;

    // Roll the cache back to `new_pos` positions (drop rejected speculative k/v).
    static void truncate(KVCache& cache, int new_pos) { cache.pos = new_pos; }

    // --- Phase 7: paged KV-cache paths (PagedAttention-style) ---
    std::vector<float> paged_prefill(const std::vector<int>& tokens,
                                     PagedSequence& seq, PagedKVPool& pool) const;
    std::vector<float> paged_decode_step(const std::vector<PagedSequence*>& seqs,
                                         const std::vector<int>& cur,
                                         PagedKVPool& pool) const;

    // Phase 4: quantize all dense weight matrices (the five per-layer linears +
    // the tied wte/lm_head) to grouped int4. forward paths then dequant on the
    // fly. Lossy. `group` must divide each `in` dim and be even.
    void quantize(int group = 64);
    bool is_quantized() const { return quantized_; }
    size_t quant_weight_bytes() const { return quant_bytes_; }   // int4 footprint
    size_t dense_weight_bytes() const { return dense_bytes_; }   // same matrices as f32

private:
    ModelConfig cfg_;
    const float* wte_ = nullptr;   // [V, C]  (tied lm_head)
    std::vector<LayerWeights> layers_;
    const float* rms_f_w_ = nullptr;

    // RoPE tables [block_size, head_dim/2], built at load (float32 math,
    // mirrors train/model.py rope_tables()).
    std::vector<float> rope_cos_, rope_sin_;

    // Phase 4 quantized weights (populated by quantize()).
    struct QuantLayer { QuantMatrix c_attn, c_proj, w_gate, w_up, w_down; };
    bool quantized_ = false;
    QuantMatrix q_wte_;
    std::vector<QuantLayer> qlayers_;
    size_t quant_bytes_ = 0, dense_bytes_ = 0;

    // dispatch: float linear, or int4 matmul if quantized and qm != null.
    void lin(float* y, const float* x, const float* fw, const QuantMatrix* qm,
             const float* b, int rows, int in, int out) const;
    // write embedding row for `token` into dst[n_embd] (float or dequantized).
    void embed(float* dst, int token) const;
    // rotate q (qkv[0..C)) and k (qkv[C..2C)) in place for a token at `pos`.
    void rope_qk(float* qkv, int pos) const;

    void* map_ = nullptr;
    size_t map_size_ = 0;
    int fd_ = -1;
};

}  // namespace flm
