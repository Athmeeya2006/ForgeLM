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
constexpr char MAGIC[4] = {'F', 'L', 'M', '2'};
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
        throw runtime_error("bad magic (not a FLM2 file - re-export with train/export.py)");

    // Header layout: see docs/WEIGHT_FORMAT.md (v2)
    auto rd_i32 = [&](size_t off) { int32_t v; memcpy(&v, base + off, 4); return v; };
    auto rd_f32 = [&](size_t off) { float v; memcpy(&v, base + off, 4); return v; };
    int32_t version = rd_i32(4);
    if (version != 2) throw runtime_error("unsupported weight version");
    cfg_.vocab_size     = rd_i32(8);
    cfg_.n_layer        = rd_i32(12);
    cfg_.n_head         = rd_i32(16);
    cfg_.n_embd         = rd_i32(20);
    cfg_.block_size     = rd_i32(24);
    cfg_.ffn_hidden     = rd_i32(28);
    cfg_.tie_embeddings = rd_i32(32);
    cfg_.rms_eps        = rd_f32(36);
    cfg_.rope_theta     = rd_f32(40);

    const int C = cfg_.n_embd, H = cfg_.ffn_hidden, V = cfg_.vocab_size;
    const int L = cfg_.n_layer;
    if (cfg_.n_head <= 0 || C % cfg_.n_head != 0)
        throw runtime_error("invalid n_head / n_embd");
    if (cfg_.head_dim() % 2 != 0)
        throw runtime_error("head_dim must be even (rope)");

    const float* p = reinterpret_cast<const float*>(base + HEADER_BYTES);
    auto take = [&](size_t count) { const float* r = p; p += count; return r; };

    wte_ = take((size_t)V * C);
    layers_.resize(L);
    for (int i = 0; i < L; ++i) {
        LayerWeights& lw = layers_[i];
        lw.rms_1_w  = take(C);
        lw.c_attn_w = take((size_t)3 * C * C);
        lw.c_proj_w = take((size_t)C * C);
        lw.rms_2_w  = take(C);
        lw.w_gate   = take((size_t)H * C);
        lw.w_up     = take((size_t)H * C);
        lw.w_down   = take((size_t)C * H);
    }
    rms_f_w_ = take(C);

    // Drift trip-wire: consumed bytes must equal the file payload exactly.
    size_t consumed = (size_t)(reinterpret_cast<const char*>(p) - base);
    if (consumed != map_size_)
        throw runtime_error("weight size mismatch: consumed " +
                                 to_string(consumed) + " of " +
                                 to_string(map_size_) +
                                 " bytes (Python export / C++ loader drift)");

    // RoPE tables, float32 math - mirror of train/model.py rope_tables().
    const int hd = cfg_.head_dim(), half = hd / 2, T = cfg_.block_size;
    rope_cos_.resize((size_t)T * half);
    rope_sin_.resize((size_t)T * half);
    for (int i = 0; i < half; ++i) {
        float inv_freq = powf(cfg_.rope_theta, -2.0f * (float)i / (float)hd);
        for (int t = 0; t < T; ++t) {
            float ang = (float)t * inv_freq;
            rope_cos_[(size_t)t * half + i] = cosf(ang);
            rope_sin_[(size_t)t * half + i] = sinf(ang);
        }
    }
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

// Rotate q and k halves in place: out[i] = a*cos - b*sin, out[i+half] = b*cos + a*sin
// (half-split rotate-half form; see docs/WEIGHT_FORMAT.md).
void Model::rope_qk(float* qkv, int pos) const {
    const int C = cfg_.n_embd, nh = cfg_.n_head, hd = cfg_.head_dim();
    const int half = hd / 2;
    const float* cs = rope_cos_.data() + (size_t)pos * half;
    const float* sn = rope_sin_.data() + (size_t)pos * half;
    for (int part = 0; part < 2; ++part) {   // 0 = q block, 1 = k block
        float* blockp = qkv + (size_t)part * C;
        for (int h = 0; h < nh; ++h) {
            float* x = blockp + (size_t)h * hd;
            for (int i = 0; i < half; ++i) {
                float a = x[i], b = x[i + half];
                x[i]        = a * cs[i] - b * sn[i];
                x[i + half] = b * cs[i] + a * sn[i];
            }
        }
    }
}

void Model::quantize(int group) {
    const int C = cfg_.n_embd, H = cfg_.ffn_hidden, V = cfg_.vocab_size, L = cfg_.n_layer;
    q_wte_ = quantize_q4(wte_, V, C, group);
    qlayers_.resize(L);
    for (int l = 0; l < L; ++l) {
        const LayerWeights& w = layers_[l];
        qlayers_[l].c_attn = quantize_q4(w.c_attn_w, 3 * C, C, group);
        qlayers_[l].c_proj = quantize_q4(w.c_proj_w, C,     C, group);
        qlayers_[l].w_gate = quantize_q4(w.w_gate,   H,     C, group);
        qlayers_[l].w_up   = quantize_q4(w.w_up,     H,     C, group);
        qlayers_[l].w_down = quantize_q4(w.w_down,   C,     H, group);
    }
    quantized_ = true;

    // memory accounting: the same matrices as int4 vs as float32
    quant_bytes_ = q_wte_.bytes();
    for (const auto& ql : qlayers_)
        quant_bytes_ += ql.c_attn.bytes() + ql.c_proj.bytes() +
                        ql.w_gate.bytes() + ql.w_up.bytes() + ql.w_down.bytes();
    size_t dense_floats = (size_t)V * C
        + (size_t)L * ((size_t)3 * C * C + (size_t)C * C
                       + 2 * (size_t)H * C + (size_t)C * H);
    dense_bytes_ = dense_floats * sizeof(float);
}

vector<float> Model::forward(const vector<int>& tokens) const {
    const int n = (int)tokens.size();
    const int C = cfg_.n_embd, H = cfg_.ffn_hidden, V = cfg_.vocab_size;
    const int nh = cfg_.n_head, hd = cfg_.head_dim();
    const float scale = 1.0f / sqrtf((float)hd);
    if (n <= 0) return {};
    if (n > cfg_.block_size) throw runtime_error("sequence longer than block_size");

    // hidden state x: [n, C] - token embedding only (positions come from rope)
    vector<float> x((size_t)n * C);
    for (int t = 0; t < n; ++t) embed(x.data() + (size_t)t * C, tokens[t]);

    // scratch buffers
    vector<float> nrm((size_t)n * C);
    vector<float> qkv((size_t)n * 3 * C);
    vector<float> attn_out((size_t)n * C);
    vector<float> proj((size_t)n * C);
    vector<float> ffg((size_t)n * H), ffu((size_t)n * H);
    vector<float> scores((size_t)n);  // per (head, query) row, reused

    for (int l = 0; l < cfg_.n_layer; ++l) {
        const LayerWeights& w = layers_[l];
        const QuantLayer* ql = quantized_ ? &qlayers_[l] : nullptr;

        // --- attention block ---
        rmsnorm(nrm.data(), x.data(), w.rms_1_w, n, C, cfg_.rms_eps);
        lin(qkv.data(), nrm.data(), w.c_attn_w, ql ? &ql->c_attn : nullptr,
            nullptr, n, C, 3 * C);
        for (int t = 0; t < n; ++t) rope_qk(qkv.data() + (size_t)t * 3 * C, t);

        // q,k,v interleaved as [t, 3C]: q=[0,C), k=[C,2C), v=[2C,3C)
        for (int h = 0; h < nh; ++h) {
            const int qoff = h * hd;
            const int koff = C + h * hd;
            const int voff = 2 * C + h * hd;
            for (int tq = 0; tq < n; ++tq) {
                const float* q = qkv.data() + (size_t)tq * 3 * C + qoff;
                for (int tk = 0; tk <= tq; ++tk) {
                    const float* k = qkv.data() + (size_t)tk * 3 * C + koff;
                    scores[tk] = dot(q, k, hd) * scale;
                }
                softmax(scores.data(), tq + 1);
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
            nullptr, n, C, C);
        for (size_t i = 0; i < (size_t)n * C; ++i) x[i] += proj[i];  // residual

        // --- SwiGLU MLP block ---
        rmsnorm(nrm.data(), x.data(), w.rms_2_w, n, C, cfg_.rms_eps);
        lin(ffg.data(), nrm.data(), w.w_gate, ql ? &ql->w_gate : nullptr, nullptr, n, C, H);
        lin(ffu.data(), nrm.data(), w.w_up,   ql ? &ql->w_up   : nullptr, nullptr, n, C, H);
        silu_mul(ffg.data(), ffu.data(), n * H);
        lin(proj.data(), ffg.data(), w.w_down, ql ? &ql->w_down : nullptr, nullptr, n, H, C);
        for (size_t i = 0; i < (size_t)n * C; ++i) x[i] += proj[i];  // residual
    }

    rmsnorm(x.data(), x.data(), rms_f_w_, n, C, cfg_.rms_eps);

    // logits = x @ wte^T  (tied), no bias -> [n, V]
    vector<float> logits((size_t)n * V);
    lin(logits.data(), x.data(), wte_, quantized_ ? &q_wte_ : nullptr, nullptr, n, C, V);
    return logits;
}

vector<float> Model::forward_one(int token, KVCache& cache) const {
    const int C = cfg_.n_embd, H = cfg_.ffn_hidden, V = cfg_.vocab_size;
    const int nh = cfg_.n_head, hd = cfg_.head_dim(), bs = cfg_.block_size;
    const float scale = 1.0f / sqrtf((float)hd);
    const int p = cache.pos;
    if (p >= bs) throw runtime_error("KV-cache full (pos >= block_size)");

    vector<float> x(C);
    embed(x.data(), token);

    vector<float> nrm(C), qkv(3 * C), attn_out(C), proj(C), ffg(H), ffu(H);
    vector<float> scores(p + 1);

    for (int l = 0; l < cfg_.n_layer; ++l) {
        const LayerWeights& w = layers_[l];
        const QuantLayer* ql = quantized_ ? &qlayers_[l] : nullptr;

        // --- attention ---
        rmsnorm(nrm.data(), x.data(), w.rms_1_w, 1, C, cfg_.rms_eps);
        lin(qkv.data(), nrm.data(), w.c_attn_w, ql ? &ql->c_attn : nullptr,
            nullptr, 1, C, 3 * C);
        rope_qk(qkv.data(), p);

        // append this position's (post-rope) k and v: layout [L, bs, C]
        float* Kl = cache.k.data() + ((size_t)l * bs + p) * C;
        float* Vl = cache.v.data() + ((size_t)l * bs + p) * C;
        memcpy(Kl, qkv.data() + C, sizeof(float) * C);
        memcpy(Vl, qkv.data() + 2 * C, sizeof(float) * C);

        const float* Kbase = cache.k.data() + (size_t)l * bs * C;
        const float* Vbase = cache.v.data() + (size_t)l * bs * C;
        for (int h = 0; h < nh; ++h) {
            const float* q = qkv.data() + h * hd;
            for (int tk = 0; tk <= p; ++tk)
                scores[tk] = dot(q, Kbase + (size_t)tk * C + h * hd, hd) * scale;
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
            nullptr, 1, C, C);
        for (int c = 0; c < C; ++c) x[c] += proj[c];

        // --- SwiGLU MLP ---
        rmsnorm(nrm.data(), x.data(), w.rms_2_w, 1, C, cfg_.rms_eps);
        lin(ffg.data(), nrm.data(), w.w_gate, ql ? &ql->w_gate : nullptr, nullptr, 1, C, H);
        lin(ffu.data(), nrm.data(), w.w_up,   ql ? &ql->w_up   : nullptr, nullptr, 1, C, H);
        silu_mul(ffg.data(), ffu.data(), H);
        lin(proj.data(), ffg.data(), w.w_down, ql ? &ql->w_down : nullptr, nullptr, 1, H, C);
        for (int c = 0; c < C; ++c) x[c] += proj[c];
    }

    rmsnorm(x.data(), x.data(), rms_f_w_, 1, C, cfg_.rms_eps);
    vector<float> logits(V);
    lin(logits.data(), x.data(), wte_, quantized_ ? &q_wte_ : nullptr, nullptr, 1, C, V);

    cache.pos = p + 1;
    return logits;
}

vector<float> Model::forward_batch(const vector<int>& tokens, KVCache& cache) const {
    const int K = (int)tokens.size();
    const int C = cfg_.n_embd, H = cfg_.ffn_hidden, V = cfg_.vocab_size;
    const int nh = cfg_.n_head, hd = cfg_.head_dim(), bs = cfg_.block_size;
    const float scale = 1.0f / sqrtf((float)hd);
    const int p0 = cache.pos;
    if (K == 0) return {};
    if (p0 + K > bs) throw runtime_error("forward_batch overruns block_size");

    vector<float> x((size_t)K * C);
    for (int i = 0; i < K; ++i) embed(x.data() + (size_t)i * C, tokens[i]);

    vector<float> nrm((size_t)K * C), qkv((size_t)K * 3 * C);
    vector<float> attn_out((size_t)K * C), proj((size_t)K * C);
    vector<float> ffg((size_t)K * H), ffu((size_t)K * H);
    vector<float> scores(p0 + K);

    for (int l = 0; l < cfg_.n_layer; ++l) {
        const LayerWeights& w = layers_[l];
        const QuantLayer* ql = quantized_ ? &qlayers_[l] : nullptr;

        rmsnorm(nrm.data(), x.data(), w.rms_1_w, K, C, cfg_.rms_eps);
        lin(qkv.data(), nrm.data(), w.c_attn_w, ql ? &ql->c_attn : nullptr,
            nullptr, K, C, 3 * C);
        for (int i = 0; i < K; ++i)
            rope_qk(qkv.data() + (size_t)i * 3 * C, p0 + i);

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
            nullptr, K, C, C);
        for (size_t i = 0; i < (size_t)K * C; ++i) x[i] += proj[i];

        rmsnorm(nrm.data(), x.data(), w.rms_2_w, K, C, cfg_.rms_eps);
        lin(ffg.data(), nrm.data(), w.w_gate, ql ? &ql->w_gate : nullptr, nullptr, K, C, H);
        lin(ffu.data(), nrm.data(), w.w_up,   ql ? &ql->w_up   : nullptr, nullptr, K, C, H);
        silu_mul(ffg.data(), ffu.data(), K * H);
        lin(proj.data(), ffg.data(), w.w_down, ql ? &ql->w_down : nullptr, nullptr, K, H, C);
        for (size_t i = 0; i < (size_t)K * C; ++i) x[i] += proj[i];
    }

    rmsnorm(x.data(), x.data(), rms_f_w_, K, C, cfg_.rms_eps);
    vector<float> logits((size_t)K * V);
    lin(logits.data(), x.data(), wte_, quantized_ ? &q_wte_ : nullptr, nullptr, K, C, V);
    cache.pos = p0 + K;
    return logits;
}

vector<float> Model::paged_prefill(const vector<int>& tokens,
                                        PagedSequence& seq, PagedKVPool& pool) const {
    const int Lp = (int)tokens.size();
    const int C = cfg_.n_embd, H = cfg_.ffn_hidden, V = cfg_.vocab_size;
    const int nh = cfg_.n_head, hd = cfg_.head_dim(), tpb = pool.tokens_per_block();
    const float scale = 1.0f / sqrtf((float)hd);
    const int p0 = seq.len;
    if (Lp == 0) return {};
    for (int i = 0; i < Lp; ++i) seq.ensure(p0 + i, pool);

    vector<float> x((size_t)Lp * C);
    for (int i = 0; i < Lp; ++i) embed(x.data() + (size_t)i * C, tokens[i]);

    vector<float> nrm((size_t)Lp * C), qkv((size_t)Lp * 3 * C);
    vector<float> attn_out((size_t)Lp * C), proj((size_t)Lp * C);
    vector<float> ffg((size_t)Lp * H), ffu((size_t)Lp * H);
    vector<float> sc(p0 + Lp);

    for (int l = 0; l < cfg_.n_layer; ++l) {
        const LayerWeights& w = layers_[l];
        const QuantLayer* ql = quantized_ ? &qlayers_[l] : nullptr;
        rmsnorm(nrm.data(), x.data(), w.rms_1_w, Lp, C, cfg_.rms_eps);
        lin(qkv.data(), nrm.data(), w.c_attn_w, ql ? &ql->c_attn : nullptr, nullptr, Lp, C, 3 * C);
        for (int i = 0; i < Lp; ++i)
            rope_qk(qkv.data() + (size_t)i * 3 * C, p0 + i);
        for (int i = 0; i < Lp; ++i) {
            int pos = p0 + i, b = seq.phys_block(pos, tpb), s = seq.slot(pos, tpb);
            memcpy(pool.k_at(b, l, s), qkv.data() + (size_t)i * 3 * C + C, sizeof(float) * C);
            memcpy(pool.v_at(b, l, s), qkv.data() + (size_t)i * 3 * C + 2 * C, sizeof(float) * C);
        }
        for (int h = 0; h < nh; ++h) {
            for (int i = 0; i < Lp; ++i) {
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
        lin(proj.data(), attn_out.data(), w.c_proj_w, ql ? &ql->c_proj : nullptr, nullptr, Lp, C, C);
        for (size_t i = 0; i < (size_t)Lp * C; ++i) x[i] += proj[i];
        rmsnorm(nrm.data(), x.data(), w.rms_2_w, Lp, C, cfg_.rms_eps);
        lin(ffg.data(), nrm.data(), w.w_gate, ql ? &ql->w_gate : nullptr, nullptr, Lp, C, H);
        lin(ffu.data(), nrm.data(), w.w_up,   ql ? &ql->w_up   : nullptr, nullptr, Lp, C, H);
        silu_mul(ffg.data(), ffu.data(), Lp * H);
        lin(proj.data(), ffg.data(), w.w_down, ql ? &ql->w_down : nullptr, nullptr, Lp, H, C);
        for (size_t i = 0; i < (size_t)Lp * C; ++i) x[i] += proj[i];
    }
    // only the last position's logits are returned: final norm + lm_head on
    // that row alone (both are row-wise, so the row is identical) instead of
    // Lp x V logits that were thrown away (~23% of prefill FLOPs at Lp=146)
    float* last = x.data() + (size_t)(Lp - 1) * C;
    rmsnorm(last, last, rms_f_w_, 1, C, cfg_.rms_eps);
    vector<float> logits((size_t)V);
    lin(logits.data(), last, wte_, quantized_ ? &q_wte_ : nullptr, nullptr, 1, C, V);
    seq.len = p0 + Lp;
    return logits;
}

vector<float> Model::paged_decode_step(const vector<PagedSequence*>& seqs,
                                            const vector<int>& cur,
                                            PagedKVPool& pool) const {
    const int N = (int)seqs.size();
    const int C = cfg_.n_embd, H = cfg_.ffn_hidden, V = cfg_.vocab_size;
    const int nh = cfg_.n_head, hd = cfg_.head_dim(), tpb = pool.tokens_per_block();
    const float scale = 1.0f / sqrtf((float)hd);
    if (N == 0) return {};
    for (int i = 0; i < N; ++i) seqs[i]->ensure(seqs[i]->len, pool);

    vector<float> x((size_t)N * C);
    for (int i = 0; i < N; ++i) embed(x.data() + (size_t)i * C, cur[i]);

    vector<float> nrm((size_t)N * C), qkv((size_t)N * 3 * C);
    vector<float> attn_out((size_t)N * C), proj((size_t)N * C);
    vector<float> ffg((size_t)N * H), ffu((size_t)N * H);
    vector<float> sc;

    for (int l = 0; l < cfg_.n_layer; ++l) {
        const LayerWeights& w = layers_[l];
        const QuantLayer* ql = quantized_ ? &qlayers_[l] : nullptr;
        rmsnorm(nrm.data(), x.data(), w.rms_1_w, N, C, cfg_.rms_eps);
        lin(qkv.data(), nrm.data(), w.c_attn_w, ql ? &ql->c_attn : nullptr, nullptr, N, C, 3 * C);
        for (int i = 0; i < N; ++i)
            rope_qk(qkv.data() + (size_t)i * 3 * C, seqs[i]->len);
        // write each sequence's new (post-rope) k/v at its own position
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
        lin(proj.data(), attn_out.data(), w.c_proj_w, ql ? &ql->c_proj : nullptr, nullptr, N, C, C);
        for (size_t i = 0; i < (size_t)N * C; ++i) x[i] += proj[i];
        rmsnorm(nrm.data(), x.data(), w.rms_2_w, N, C, cfg_.rms_eps);
        lin(ffg.data(), nrm.data(), w.w_gate, ql ? &ql->w_gate : nullptr, nullptr, N, C, H);
        lin(ffu.data(), nrm.data(), w.w_up,   ql ? &ql->w_up   : nullptr, nullptr, N, C, H);
        silu_mul(ffg.data(), ffu.data(), N * H);
        lin(proj.data(), ffg.data(), w.w_down, ql ? &ql->w_down : nullptr, nullptr, N, H, C);
        for (size_t i = 0; i < (size_t)N * C; ++i) x[i] += proj[i];
    }
    rmsnorm(x.data(), x.data(), rms_f_w_, N, C, cfg_.rms_eps);
    vector<float> logits((size_t)N * V);
    lin(logits.data(), x.data(), wte_, quantized_ ? &q_wte_ : nullptr, nullptr, N, C, V);
    for (int i = 0; i < N; ++i) seqs[i]->len += 1;
    return logits;
}

}  // namespace flm
