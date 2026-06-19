#include "model.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cmath>
#include <cstring>
#include <stdexcept>

#include "matmul.h"

using namespace std;

namespace flm {

namespace {
constexpr size_t HEADER_BYTES = 256;
constexpr char MAGIC[4] = {'F', 'L', 'M', '1'};
}  // namespace

Model::Model(const string& path) {
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) throw runtime_error("cannot open weights: " + path);

    struct stat st;
    if (::fstat(fd_, &st) != 0) { ::close(fd_); throw runtime_error("fstat failed"); }
    map_size_ = (size_t)st.st_size;
    if (map_size_ < HEADER_BYTES) { ::close(fd_); throw runtime_error("file too small"); }

    map_ = ::mmap(nullptr, map_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (map_ == MAP_FAILED) { ::close(fd_); throw runtime_error("mmap failed"); }

    const char* base = static_cast<const char*>(map_);
    if (memcmp(base, MAGIC, 4) != 0)
        throw runtime_error("bad magic (not a FLM1 file)");

    // Header layout: see docs/WEIGHT_FORMAT.md
    auto rd_i32 = [&](size_t off) { int32_t v; memcpy(&v, base + off, 4); return v; };
    auto rd_f32 = [&](size_t off) { float v; memcpy(&v, base + off, 4); return v; };
    int32_t version = rd_i32(4);
    if (version != 1) throw runtime_error("unsupported weight version");
    cfg_.vocab_size     = rd_i32(8);
    cfg_.n_layer        = rd_i32(12);
    cfg_.n_head         = rd_i32(16);
    cfg_.n_embd         = rd_i32(20);
    cfg_.block_size     = rd_i32(24);
    cfg_.ffn_hidden     = rd_i32(28);
    cfg_.tie_embeddings = rd_i32(32);
    cfg_.ln_eps         = rd_f32(36);

    const int C = cfg_.n_embd, H = cfg_.ffn_hidden, V = cfg_.vocab_size;
    const int L = cfg_.n_layer, T = cfg_.block_size;
    if (cfg_.n_head <= 0 || C % cfg_.n_head != 0)
        throw runtime_error("invalid n_head / n_embd");

    const float* p = reinterpret_cast<const float*>(base + HEADER_BYTES);
    auto take = [&](size_t count) { const float* r = p; p += count; return r; };

    wte_ = take((size_t)V * C);
    wpe_ = take((size_t)T * C);
    layers_.resize(L);
    for (int i = 0; i < L; ++i) {
        LayerWeights& lw = layers_[i];
        lw.ln_1_w     = take(C);
        lw.ln_1_b     = take(C);
        lw.c_attn_w   = take((size_t)3 * C * C);
        lw.c_attn_b   = take((size_t)3 * C);
        lw.c_proj_w   = take((size_t)C * C);
        lw.c_proj_b   = take(C);
        lw.ln_2_w     = take(C);
        lw.ln_2_b     = take(C);
        lw.fc_w       = take((size_t)H * C);
        lw.fc_b       = take(H);
        lw.mlp_proj_w = take((size_t)C * H);
        lw.mlp_proj_b = take(C);
    }
    ln_f_w_ = take(C);
    ln_f_b_ = take(C);

    // Drift trip-wire: consumed bytes must equal the file payload exactly.
    size_t consumed = (size_t)(reinterpret_cast<const char*>(p) - base);
    if (consumed != map_size_)
        throw runtime_error("weight size mismatch: consumed " +
                                 to_string(consumed) + " of " +
                                 to_string(map_size_) +
                                 " bytes (Python export / C++ loader drift)");
}

Model::~Model() {
    if (map_ && map_ != MAP_FAILED) ::munmap(map_, map_size_);
    if (fd_ >= 0) ::close(fd_);
}

void Model::lin(float* y, const float* x, const float* fw, const QuantMatrix* qm,
                const float* b, int rows, int in, int out) const {
    if (quantized_ && qm) matmul_q4(y, x, *qm, b, rows);
    else                  linear(y, x, fw, b, rows, in, out);
}

void Model::embed(float* dst, int token) const {
    if (quantized_) {
        dequant_row(dst, q_wte_, token);
    } else {
        const float* we = wte_ + (size_t)token * cfg_.n_embd;
        for (int c = 0; c < cfg_.n_embd; ++c) dst[c] = we[c];
    }
}

void Model::quantize(int group) {
    const int C = cfg_.n_embd, H = cfg_.ffn_hidden, V = cfg_.vocab_size, L = cfg_.n_layer;
    q_wte_ = quantize_q4(wte_, V, C, group);
    qlayers_.resize(L);
    for (int l = 0; l < L; ++l) {
        const LayerWeights& w = layers_[l];
        qlayers_[l].c_attn   = quantize_q4(w.c_attn_w,   3 * C, C, group);
        qlayers_[l].c_proj   = quantize_q4(w.c_proj_w,   C,     C, group);
        qlayers_[l].fc       = quantize_q4(w.fc_w,       H,     C, group);
        qlayers_[l].mlp_proj = quantize_q4(w.mlp_proj_w, C,     H, group);
    }
    quantized_ = true;

    // memory accounting: the same matrices as int4 vs as float32
    quant_bytes_ = q_wte_.bytes();
    for (const auto& ql : qlayers_)
        quant_bytes_ += ql.c_attn.bytes() + ql.c_proj.bytes() + ql.fc.bytes() + ql.mlp_proj.bytes();
    size_t dense_floats = (size_t)V * C
        + (size_t)L * ((size_t)3 * C * C + (size_t)C * C + (size_t)H * C + (size_t)C * H);
    dense_bytes_ = dense_floats * sizeof(float);
}

vector<float> Model::forward(const vector<int>& tokens) const {
    const int n = (int)tokens.size();
    const int C = cfg_.n_embd, H = cfg_.ffn_hidden, V = cfg_.vocab_size;
    const int nh = cfg_.n_head, hd = cfg_.head_dim();
    const float scale = 1.0f / sqrt((float)hd);
    if (n <= 0) return {};
    if (n > cfg_.block_size) throw runtime_error("sequence longer than block_size");

    // hidden state x: [n, C]
    vector<float> x((size_t)n * C);
    for (int t = 0; t < n; ++t) {
        float* xr = x.data() + (size_t)t * C;
        embed(xr, tokens[t]);
        const float* pe = wpe_ + (size_t)t * C;
        for (int c = 0; c < C; ++c) xr[c] += pe[c];
    }

    // scratch buffers
    vector<float> ln((size_t)n * C);
    vector<float> qkv((size_t)n * 3 * C);
    vector<float> attn_out((size_t)n * C);
    vector<float> proj((size_t)n * C);
    vector<float> ff((size_t)n * H);
    vector<float> scores((size_t)n);  // per (head, query) row, reused

    for (int l = 0; l < cfg_.n_layer; ++l) {
        const LayerWeights& w = layers_[l];
        const QuantLayer* ql = quantized_ ? &qlayers_[l] : nullptr;

        // --- attention block ---
        layernorm(ln.data(), x.data(), w.ln_1_w, w.ln_1_b, n, C, cfg_.ln_eps);
        lin(qkv.data(), ln.data(), w.c_attn_w, ql ? &ql->c_attn : nullptr,
            w.c_attn_b, n, C, 3 * C);
        // q,k,v are interleaved as [t, 3C]: q=[0,C), k=[C,2C), v=[2C,3C)
        // head h of q at column h*hd .. within the q block.
        for (int h = 0; h < nh; ++h) {
            const int qoff = h * hd;          // within [0,C)
            const int koff = C + h * hd;      // within [C,2C)
            const int voff = 2 * C + h * hd;  // within [2C,3C)
            for (int tq = 0; tq < n; ++tq) {
                const float* q = qkv.data() + (size_t)tq * 3 * C + qoff;
                // scores over keys 0..tq (causal)
                for (int tk = 0; tk <= tq; ++tk) {
                    const float* k = qkv.data() + (size_t)tk * 3 * C + koff;
                    float s = 0.0f;
                    for (int d = 0; d < hd; ++d) s += q[d] * k[d];
                    scores[tk] = s * scale;
                }
                softmax(scores.data(), tq + 1);
                // weighted sum of v -> attn_out[tq, head h]
                float* out = attn_out.data() + (size_t)tq * C + qoff;
                for (int d = 0; d < hd; ++d) out[d] = 0.0f;
                for (int tk = 0; tk <= tq; ++tk) {
                    const float* v = qkv.data() + (size_t)tk * 3 * C + voff;
                    float p = scores[tk];
                    for (int d = 0; d < hd; ++d) out[d] += p * v[d];
                }
            }
        }
        lin(proj.data(), attn_out.data(), w.c_proj_w, ql ? &ql->c_proj : nullptr,
            w.c_proj_b, n, C, C);
        for (size_t i = 0; i < (size_t)n * C; ++i) x[i] += proj[i];  // residual

        // --- MLP block ---
        layernorm(ln.data(), x.data(), w.ln_2_w, w.ln_2_b, n, C, cfg_.ln_eps);
        lin(ff.data(), ln.data(), w.fc_w, ql ? &ql->fc : nullptr, w.fc_b, n, C, H);
        gelu_tanh(ff.data(), n * H);
        lin(proj.data(), ff.data(), w.mlp_proj_w, ql ? &ql->mlp_proj : nullptr,
            w.mlp_proj_b, n, H, C);
        for (size_t i = 0; i < (size_t)n * C; ++i) x[i] += proj[i];  // residual
    }

    layernorm(x.data(), x.data(), ln_f_w_, ln_f_b_, n, C, cfg_.ln_eps);

    // logits = x @ wte^T  (tied), no bias -> [n, V]
    vector<float> logits((size_t)n * V);
    lin(logits.data(), x.data(), wte_, quantized_ ? &q_wte_ : nullptr, nullptr, n, C, V);
    return logits;
}

vector<float> Model::forward_one(int token, KVCache& cache) const {
    const int C = cfg_.n_embd, H = cfg_.ffn_hidden, V = cfg_.vocab_size;
    const int nh = cfg_.n_head, hd = cfg_.head_dim(), bs = cfg_.block_size;
    const float scale = 1.0f / sqrt((float)hd);
    const int p = cache.pos;
    if (p >= bs) throw runtime_error("KV-cache full (pos >= block_size)");

    // single-token hidden state x: [C]
    vector<float> x(C);
    {
        embed(x.data(), token);
        const float* pe = wpe_ + (size_t)p * C;
        for (int c = 0; c < C; ++c) x[c] += pe[c];
    }

    vector<float> ln(C), qkv(3 * C), attn_out(C), proj(C), ff(H);
    vector<float> scores(p + 1);

    for (int l = 0; l < cfg_.n_layer; ++l) {
        const LayerWeights& w = layers_[l];
        const QuantLayer* ql = quantized_ ? &qlayers_[l] : nullptr;

        // --- attention ---
        layernorm(ln.data(), x.data(), w.ln_1_w, w.ln_1_b, 1, C, cfg_.ln_eps);
        lin(qkv.data(), ln.data(), w.c_attn_w, ql ? &ql->c_attn : nullptr,
            w.c_attn_b, 1, C, 3 * C);

        // append this position's k,v to the cache: layout [L, bs, C]
        float* Kl = cache.k.data() + ((size_t)l * bs + p) * C;
        float* Vl = cache.v.data() + ((size_t)l * bs + p) * C;
        memcpy(Kl, qkv.data() + C, sizeof(float) * C);
        memcpy(Vl, qkv.data() + 2 * C, sizeof(float) * C);

        const float* Kbase = cache.k.data() + (size_t)l * bs * C;
        const float* Vbase = cache.v.data() + (size_t)l * bs * C;
        for (int h = 0; h < nh; ++h) {
            const float* q = qkv.data() + h * hd;       // q head (within [0,C))
            // scores against cached keys 0..p
            for (int tk = 0; tk <= p; ++tk) {
                const float* k = Kbase + (size_t)tk * C + h * hd;
                float s = 0.0f;
                for (int d = 0; d < hd; ++d) s += q[d] * k[d];
                scores[tk] = s * scale;
            }
            softmax(scores.data(), p + 1);
            float* out = attn_out.data() + h * hd;
            for (int d = 0; d < hd; ++d) out[d] = 0.0f;
            for (int tk = 0; tk <= p; ++tk) {
                const float* vv = Vbase + (size_t)tk * C + h * hd;
                float pr = scores[tk];
                for (int d = 0; d < hd; ++d) out[d] += pr * vv[d];
            }
        }
        lin(proj.data(), attn_out.data(), w.c_proj_w, ql ? &ql->c_proj : nullptr,
            w.c_proj_b, 1, C, C);
        for (int c = 0; c < C; ++c) x[c] += proj[c];

        // --- MLP ---
        layernorm(ln.data(), x.data(), w.ln_2_w, w.ln_2_b, 1, C, cfg_.ln_eps);
        lin(ff.data(), ln.data(), w.fc_w, ql ? &ql->fc : nullptr, w.fc_b, 1, C, H);
        gelu_tanh(ff.data(), H);
        lin(proj.data(), ff.data(), w.mlp_proj_w, ql ? &ql->mlp_proj : nullptr,
            w.mlp_proj_b, 1, H, C);
        for (int c = 0; c < C; ++c) x[c] += proj[c];
    }

    layernorm(x.data(), x.data(), ln_f_w_, ln_f_b_, 1, C, cfg_.ln_eps);
    vector<float> logits(V);
    lin(logits.data(), x.data(), wte_, quantized_ ? &q_wte_ : nullptr, nullptr, 1, C, V);

    cache.pos = p + 1;
    return logits;
}

vector<float> Model::forward_batch(const vector<int>& tokens, KVCache& cache) const {
    const int K = (int)tokens.size();
    const int C = cfg_.n_embd, H = cfg_.ffn_hidden, V = cfg_.vocab_size;
    const int nh = cfg_.n_head, hd = cfg_.head_dim(), bs = cfg_.block_size;
    const float scale = 1.0f / sqrt((float)hd);
    const int p0 = cache.pos;
    if (K == 0) return {};
    if (p0 + K > bs) throw runtime_error("forward_batch overruns block_size");

    vector<float> x((size_t)K * C);
    for (int i = 0; i < K; ++i) {
        float* xr = x.data() + (size_t)i * C;
        embed(xr, tokens[i]);
        const float* pe = wpe_ + (size_t)(p0 + i) * C;
        for (int c = 0; c < C; ++c) xr[c] += pe[c];
    }

    vector<float> ln((size_t)K * C), qkv((size_t)K * 3 * C);
    vector<float> attn_out((size_t)K * C), proj((size_t)K * C), ff((size_t)K * H);
    vector<float> scores(p0 + K);

    for (int l = 0; l < cfg_.n_layer; ++l) {
        const LayerWeights& w = layers_[l];
        const QuantLayer* ql = quantized_ ? &qlayers_[l] : nullptr;

        layernorm(ln.data(), x.data(), w.ln_1_w, w.ln_1_b, K, C, cfg_.ln_eps);
        lin(qkv.data(), ln.data(), w.c_attn_w, ql ? &ql->c_attn : nullptr,
            w.c_attn_b, K, C, 3 * C);

        float* Kbase = cache.k.data() + (size_t)l * bs * C;
        float* Vbase = cache.v.data() + (size_t)l * bs * C;
        for (int i = 0; i < K; ++i) {
            memcpy(Kbase + (size_t)(p0 + i) * C, qkv.data() + (size_t)i * 3 * C + C,
                        sizeof(float) * C);
            memcpy(Vbase + (size_t)(p0 + i) * C, qkv.data() + (size_t)i * 3 * C + 2 * C,
                        sizeof(float) * C);
        }
        for (int h = 0; h < nh; ++h) {
            for (int i = 0; i < K; ++i) {
                const int qpos = p0 + i;
                const float* q = qkv.data() + (size_t)i * 3 * C + h * hd;
                for (int tk = 0; tk <= qpos; ++tk)
                    scores[tk] = dot(q, Kbase + (size_t)tk * C + h * hd, hd) * scale;
                softmax(scores.data(), qpos + 1);
                float* out = attn_out.data() + (size_t)i * C + h * hd;
                for (int d = 0; d < hd; ++d) out[d] = 0.0f;
                for (int tk = 0; tk <= qpos; ++tk) {
                    const float* vv = Vbase + (size_t)tk * C + h * hd;
                    float pr = scores[tk];
                    for (int d = 0; d < hd; ++d) out[d] += pr * vv[d];
                }
            }
        }
        lin(proj.data(), attn_out.data(), w.c_proj_w, ql ? &ql->c_proj : nullptr,
            w.c_proj_b, K, C, C);
        for (size_t i = 0; i < (size_t)K * C; ++i) x[i] += proj[i];

        layernorm(ln.data(), x.data(), w.ln_2_w, w.ln_2_b, K, C, cfg_.ln_eps);
        lin(ff.data(), ln.data(), w.fc_w, ql ? &ql->fc : nullptr, w.fc_b, K, C, H);
        gelu_tanh(ff.data(), K * H);
        lin(proj.data(), ff.data(), w.mlp_proj_w, ql ? &ql->mlp_proj : nullptr,
            w.mlp_proj_b, K, H, C);
        for (size_t i = 0; i < (size_t)K * C; ++i) x[i] += proj[i];
    }

    layernorm(x.data(), x.data(), ln_f_w_, ln_f_b_, K, C, cfg_.ln_eps);
    vector<float> logits((size_t)K * V);
    lin(logits.data(), x.data(), wte_, quantized_ ? &q_wte_ : nullptr, nullptr, K, C, V);
    cache.pos = p0 + K;
    return logits;
}

vector<float> Model::paged_prefill(const vector<int>& tokens,
                                        PagedSequence& seq, PagedKVPool& pool) const {
    const int L = (int)tokens.size();
    const int C = cfg_.n_embd, H = cfg_.ffn_hidden, V = cfg_.vocab_size;
    const int nh = cfg_.n_head, hd = cfg_.head_dim(), tpb = pool.tokens_per_block();
    const float scale = 1.0f / sqrt((float)hd);
    const int p0 = seq.len;
    if (L == 0) return {};
    for (int i = 0; i < L; ++i) seq.ensure(p0 + i, pool);

    vector<float> x((size_t)L * C);
    for (int i = 0; i < L; ++i) {
        float* xr = x.data() + (size_t)i * C;
        embed(xr, tokens[i]);
        const float* pe = wpe_ + (size_t)(p0 + i) * C;
        for (int c = 0; c < C; ++c) xr[c] += pe[c];
    }
    vector<float> ln((size_t)L * C), qkv((size_t)L * 3 * C);
    vector<float> attn_out((size_t)L * C), proj((size_t)L * C), ff((size_t)L * H);
    vector<float> sc(p0 + L);

    for (int l = 0; l < cfg_.n_layer; ++l) {
        const LayerWeights& w = layers_[l];
        const QuantLayer* ql = quantized_ ? &qlayers_[l] : nullptr;
        layernorm(ln.data(), x.data(), w.ln_1_w, w.ln_1_b, L, C, cfg_.ln_eps);
        lin(qkv.data(), ln.data(), w.c_attn_w, ql ? &ql->c_attn : nullptr, w.c_attn_b, L, C, 3 * C);
        for (int i = 0; i < L; ++i) {
            int pos = p0 + i, b = seq.phys_block(pos, tpb), s = seq.slot(pos, tpb);
            memcpy(pool.k_at(b, l, s), qkv.data() + (size_t)i * 3 * C + C, sizeof(float) * C);
            memcpy(pool.v_at(b, l, s), qkv.data() + (size_t)i * 3 * C + 2 * C, sizeof(float) * C);
        }
        for (int h = 0; h < nh; ++h) {
            for (int i = 0; i < L; ++i) {
                const int qpos = p0 + i;
                const float* q = qkv.data() + (size_t)i * 3 * C + h * hd;
                for (int tk = 0; tk <= qpos; ++tk) {
                    int b = seq.phys_block(tk, tpb), s = seq.slot(tk, tpb);
                    sc[tk] = dot(q, pool.k_at(b, l, s) + h * hd, hd) * scale;
                }
                softmax(sc.data(), qpos + 1);
                float* out = attn_out.data() + (size_t)i * C + h * hd;
                for (int d = 0; d < hd; ++d) out[d] = 0.0f;
                for (int tk = 0; tk <= qpos; ++tk) {
                    int b = seq.phys_block(tk, tpb), s = seq.slot(tk, tpb);
                    const float* vv = pool.v_at(b, l, s) + h * hd;
                    float pr = sc[tk];
                    for (int d = 0; d < hd; ++d) out[d] += pr * vv[d];
                }
            }
        }
        lin(proj.data(), attn_out.data(), w.c_proj_w, ql ? &ql->c_proj : nullptr, w.c_proj_b, L, C, C);
        for (size_t i = 0; i < (size_t)L * C; ++i) x[i] += proj[i];
        layernorm(ln.data(), x.data(), w.ln_2_w, w.ln_2_b, L, C, cfg_.ln_eps);
        lin(ff.data(), ln.data(), w.fc_w, ql ? &ql->fc : nullptr, w.fc_b, L, C, H);
        gelu_tanh(ff.data(), L * H);
        lin(proj.data(), ff.data(), w.mlp_proj_w, ql ? &ql->mlp_proj : nullptr, w.mlp_proj_b, L, H, C);
        for (size_t i = 0; i < (size_t)L * C; ++i) x[i] += proj[i];
    }
    layernorm(x.data(), x.data(), ln_f_w_, ln_f_b_, L, C, cfg_.ln_eps);
    vector<float> logits((size_t)L * V);
    lin(logits.data(), x.data(), wte_, quantized_ ? &q_wte_ : nullptr, nullptr, L, C, V);
    seq.len = p0 + L;
    return vector<float>(logits.begin() + (size_t)(L - 1) * V, logits.end());
}

vector<float> Model::paged_decode_step(const vector<PagedSequence*>& seqs,
                                            const vector<int>& cur,
                                            PagedKVPool& pool) const {
    const int N = (int)seqs.size();
    const int C = cfg_.n_embd, H = cfg_.ffn_hidden, V = cfg_.vocab_size;
    const int nh = cfg_.n_head, hd = cfg_.head_dim(), tpb = pool.tokens_per_block();
    const float scale = 1.0f / sqrt((float)hd);
    if (N == 0) return {};
    for (int i = 0; i < N; ++i) seqs[i]->ensure(seqs[i]->len, pool);

    vector<float> x((size_t)N * C);
    for (int i = 0; i < N; ++i) {
        float* xr = x.data() + (size_t)i * C;
        embed(xr, cur[i]);
        const float* pe = wpe_ + (size_t)seqs[i]->len * C;
        for (int c = 0; c < C; ++c) xr[c] += pe[c];
    }
    vector<float> ln((size_t)N * C), qkv((size_t)N * 3 * C);
    vector<float> attn_out((size_t)N * C), proj((size_t)N * C), ff((size_t)N * H);
    vector<float> sc;

    for (int l = 0; l < cfg_.n_layer; ++l) {
        const LayerWeights& w = layers_[l];
        const QuantLayer* ql = quantized_ ? &qlayers_[l] : nullptr;
        layernorm(ln.data(), x.data(), w.ln_1_w, w.ln_1_b, N, C, cfg_.ln_eps);
        lin(qkv.data(), ln.data(), w.c_attn_w, ql ? &ql->c_attn : nullptr, w.c_attn_b, N, C, 3 * C);
        // write each sequence's new k/v at its own position
        for (int i = 0; i < N; ++i) {
            int pos = seqs[i]->len, b = seqs[i]->phys_block(pos, tpb), s = seqs[i]->slot(pos, tpb);
            memcpy(pool.k_at(b, l, s), qkv.data() + (size_t)i * 3 * C + C, sizeof(float) * C);
            memcpy(pool.v_at(b, l, s), qkv.data() + (size_t)i * 3 * C + 2 * C, sizeof(float) * C);
        }
        // per-sequence paged attention
        for (int i = 0; i < N; ++i) {
            const int qpos = seqs[i]->len;
            if ((int)sc.size() < qpos + 1) sc.resize(qpos + 1);
            for (int h = 0; h < nh; ++h) {
                const float* q = qkv.data() + (size_t)i * 3 * C + h * hd;
                for (int tk = 0; tk <= qpos; ++tk) {
                    int b = seqs[i]->phys_block(tk, tpb), s = seqs[i]->slot(tk, tpb);
                    sc[tk] = dot(q, pool.k_at(b, l, s) + h * hd, hd) * scale;
                }
                softmax(sc.data(), qpos + 1);
                float* out = attn_out.data() + (size_t)i * C + h * hd;
                for (int d = 0; d < hd; ++d) out[d] = 0.0f;
                for (int tk = 0; tk <= qpos; ++tk) {
                    int b = seqs[i]->phys_block(tk, tpb), s = seqs[i]->slot(tk, tpb);
                    const float* vv = pool.v_at(b, l, s) + h * hd;
                    float pr = sc[tk];
                    for (int d = 0; d < hd; ++d) out[d] += pr * vv[d];
                }
            }
        }
        lin(proj.data(), attn_out.data(), w.c_proj_w, ql ? &ql->c_proj : nullptr, w.c_proj_b, N, C, C);
        for (size_t i = 0; i < (size_t)N * C; ++i) x[i] += proj[i];
        layernorm(ln.data(), x.data(), w.ln_2_w, w.ln_2_b, N, C, cfg_.ln_eps);
        lin(ff.data(), ln.data(), w.fc_w, ql ? &ql->fc : nullptr, w.fc_b, N, C, H);
        gelu_tanh(ff.data(), N * H);
        lin(proj.data(), ff.data(), w.mlp_proj_w, ql ? &ql->mlp_proj : nullptr, w.mlp_proj_b, N, H, C);
        for (size_t i = 0; i < (size_t)N * C; ++i) x[i] += proj[i];
    }
    layernorm(x.data(), x.data(), ln_f_w_, ln_f_b_, N, C, cfg_.ln_eps);
    vector<float> logits((size_t)N * V);
    lin(logits.data(), x.data(), wte_, quantized_ ? &q_wte_ : nullptr, nullptr, N, C, V);
    for (int i = 0; i < N; ++i) seqs[i]->len += 1;
    return logits;
}

}  // namespace flm
