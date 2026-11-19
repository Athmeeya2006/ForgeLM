#include "encoder.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "matmul.h"

using namespace std;

namespace flm {

namespace {
constexpr size_t HEADER_BYTES = 256;
constexpr char MAGIC[4] = {'F', 'L', 'E', '1'};
// Attention work (heads x queries x keys x head_dim) below which threads cost
// more than they save; mirrors the kThreadMinWork gate in matmul.cpp.
constexpr long kAttnMinWork = 1L << 18;

inline bool is_ws(unsigned char b) {
    return b == 0x20 || b == 0x09 || b == 0x0A || b == 0x0D || b == 0x0B || b == 0x0C;
}
}  // namespace

Encoder::Encoder(const string& path) {
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) throw runtime_error("cannot open encoder weights: " + path);
    struct stat st;
    if (::fstat(fd_, &st) != 0) { ::close(fd_); throw runtime_error("fstat failed"); }
    map_size_ = (size_t)st.st_size;
    if (map_size_ < HEADER_BYTES) { ::close(fd_); throw runtime_error("file too small"); }
    map_ = ::mmap(nullptr, map_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (map_ == MAP_FAILED) { ::close(fd_); throw runtime_error("mmap failed"); }
    const char* base = static_cast<const char*>(map_);
    if (memcmp(base, MAGIC, 4) != 0)
        throw runtime_error("bad magic (not an FLE1 encoder file)");

    auto rd_i32 = [&](size_t off) { int32_t v; memcpy(&v, base + off, 4); return v; };
    auto rd_f32 = [&](size_t off) { float v; memcpy(&v, base + off, 4); return v; };
    if (rd_i32(4) != 1) throw runtime_error("unsupported encoder version");
    cfg_.vocab_size = rd_i32(8);
    cfg_.n_layer    = rd_i32(12);
    cfg_.n_head     = rd_i32(16);
    cfg_.n_embd     = rd_i32(20);
    cfg_.block_size = rd_i32(24);
    cfg_.ffn_hidden = rd_i32(28);
    cfg_.n_labels   = rd_i32(32);
    cfg_.rms_eps    = rd_f32(36);
    cfg_.rope_theta = rd_f32(40);
    int32_t tlen = rd_i32(44);
    if (tlen <= 0 || 48 + tlen > (int)HEADER_BYTES) throw runtime_error("bad type list");
    string tl(base + 48, (size_t)tlen);
    for (size_t a = 0; a <= tl.size();) {
        size_t b = tl.find(',', a);
        if (b == string::npos) b = tl.size();
        types_.push_back(tl.substr(a, b - a));
        a = b + 1;
    }
    if ((int)types_.size() * 2 + 1 != cfg_.n_labels)
        throw runtime_error("n_labels does not match the type list");

    const int C = cfg_.n_embd, H = cfg_.ffn_hidden, V = cfg_.vocab_size;
    if (cfg_.n_head <= 0 || C % cfg_.n_head != 0 || cfg_.head_dim() % 2 != 0)
        throw runtime_error("invalid n_head / n_embd");
    const float* p = reinterpret_cast<const float*>(base + HEADER_BYTES);
    auto take = [&](size_t count) { const float* r = p; p += count; return r; };
    wte_ = take((size_t)V * C);
    layers_.resize(cfg_.n_layer);
    for (auto& lw : layers_) {
        lw.rms_1_w  = take(C);
        lw.c_attn_w = take((size_t)3 * C * C);
        lw.c_proj_w = take((size_t)C * C);
        lw.rms_2_w  = take(C);
        lw.w_gate   = take((size_t)H * C);
        lw.w_up     = take((size_t)H * C);
        lw.w_down   = take((size_t)C * H);
    }
    rms_f_w_ = take(C);
    head_w_ = take((size_t)cfg_.n_labels * C);
    head_b_ = take(cfg_.n_labels);
    size_t consumed = (size_t)(reinterpret_cast<const char*>(p) - base);
    if (consumed != map_size_)
        throw runtime_error("encoder size mismatch: consumed " + to_string(consumed) +
                            " of " + to_string(map_size_) + " bytes (export / loader drift)");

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

Encoder::~Encoder() {
    if (map_ && map_ != MAP_FAILED) ::munmap(map_, map_size_);
    if (fd_ >= 0) ::close(fd_);
}

vector<float> Encoder::forward(const vector<int>& tokens) const {
    const int n = (int)tokens.size();
    const int C = cfg_.n_embd, H = cfg_.ffn_hidden, NL = cfg_.n_labels;
    const int nh = cfg_.n_head, hd = cfg_.head_dim(), half = hd / 2;
    const float scale = 1.0f / sqrtf((float)hd);
    if (n <= 0) return {};
    if (n > cfg_.block_size) throw runtime_error("sequence longer than block_size");

    vector<float> x((size_t)n * C);
    for (int t = 0; t < n; ++t) {
        int id = tokens[t];
        if (id < 0 || id >= cfg_.vocab_size) throw runtime_error("token id out of range");
        memcpy(x.data() + (size_t)t * C, wte_ + (size_t)id * C, sizeof(float) * C);
    }
    vector<float> nrm((size_t)n * C), qkv((size_t)n * 3 * C), att((size_t)n * C),
        proj((size_t)n * C), ffg((size_t)n * H), ffu((size_t)n * H);

    for (const LayerWeights& w : layers_) {
        rmsnorm(nrm.data(), x.data(), w.rms_1_w, n, C, cfg_.rms_eps);
        linear(qkv.data(), nrm.data(), w.c_attn_w, nullptr, n, C, 3 * C);
        // RoPE on q and k at each token's absolute position
        for (int t = 0; t < n; ++t) {
            const float* cs = rope_cos_.data() + (size_t)t * half;
            const float* sn = rope_sin_.data() + (size_t)t * half;
            for (int part = 0; part < 2; ++part)
                for (int h = 0; h < nh; ++h) {
                    float* v = qkv.data() + (size_t)t * 3 * C + (size_t)part * C + (size_t)h * hd;
                    for (int i = 0; i < half; ++i) {
                        float a = v[i], b = v[i + half];
                        v[i] = a * cs[i] - b * sn[i];
                        v[i + half] = b * cs[i] + a * sn[i];
                    }
                }
        }
        // full (bidirectional) attention as two matmuls per head through the
        // tiled linear(): S = (scale Q_h) K_h^T, softmax rows, O_h = S V_h
        // (V_h stored transposed so it is linear()'s [out, in] weight).
        // Heads are independent, so they run in parallel; the linear() calls
        // inside run single-threaded (nested OpenMP regions are inactive).
        const long work = (long)nh * n * n * hd;
        #pragma omp parallel if(work >= kAttnMinWork)
        {
            vector<float> qh((size_t)n * hd), kh((size_t)n * hd), vt((size_t)hd * n),
                s((size_t)n * n), oh((size_t)n * hd);
            #pragma omp for schedule(static)
            for (int h = 0; h < nh; ++h) {
                for (int t = 0; t < n; ++t) {
                    const float* row = qkv.data() + (size_t)t * 3 * C + (size_t)h * hd;
                    for (int d = 0; d < hd; ++d) {
                        qh[(size_t)t * hd + d] = row[d] * scale;
                        kh[(size_t)t * hd + d] = row[C + d];
                        vt[(size_t)d * n + t] = row[2 * C + d];
                    }
                }
                linear(s.data(), qh.data(), kh.data(), nullptr, n, hd, n);
                for (int tq = 0; tq < n; ++tq) softmax(s.data() + (size_t)tq * n, n);
                linear(oh.data(), s.data(), vt.data(), nullptr, n, n, hd);
                for (int t = 0; t < n; ++t)
                    memcpy(att.data() + (size_t)t * C + (size_t)h * hd,
                           oh.data() + (size_t)t * hd, sizeof(float) * hd);
            }
        }
        linear(proj.data(), att.data(), w.c_proj_w, nullptr, n, C, C);
        for (size_t i = 0; i < (size_t)n * C; ++i) x[i] += proj[i];
        rmsnorm(nrm.data(), x.data(), w.rms_2_w, n, C, cfg_.rms_eps);
        linear(ffg.data(), nrm.data(), w.w_gate, nullptr, n, C, H);
        linear(ffu.data(), nrm.data(), w.w_up, nullptr, n, C, H);
        silu_mul(ffg.data(), ffu.data(), n * H);
        linear(proj.data(), ffg.data(), w.w_down, nullptr, n, H, C);
        for (size_t i = 0; i < (size_t)n * C; ++i) x[i] += proj[i];
    }
    rmsnorm(x.data(), x.data(), rms_f_w_, n, C, cfg_.rms_eps);
    vector<float> logits((size_t)n * NL);
    linear(logits.data(), x.data(), head_w_, head_b_, n, C, NL);
    return logits;
}

vector<float> Encoder::probs(const vector<int>& tokens) const {
    const int n = (int)tokens.size(), T = cfg_.block_size, NL = cfg_.n_labels;
    vector<float> out((size_t)n * NL);
    if (n == 0) return out;
    // window starts: stride T - 2M so every token has >= M tokens of context
    // on each side (except at the text edges)
    vector<int> starts;
    if (n <= T) {
        starts.push_back(0);
    } else {
        const int M = min(64, T / 4), S = T - 2 * M;
        for (int s = 0;; s += S) {
            int st = min(s, n - T);
            starts.push_back(st);
            if (st + T >= n) break;
        }
    }
    vector<int> best_w(n, 0), best_c(n, -1);
    for (size_t w = 0; w < starts.size(); ++w)
        for (int t = starts[w]; t < min(n, starts[w] + T); ++t) {
            int c = min(t - starts[w], starts[w] + T - 1 - t);
            if (c > best_c[t]) { best_c[t] = c; best_w[t] = (int)w; }
        }
    for (size_t w = 0; w < starts.size(); ++w) {
        int s = starts[w], len = min(T, n - s);
        vector<int> sub(tokens.begin() + s, tokens.begin() + s + len);
        vector<float> lg = forward(sub);
        for (int i = 0; i < len; ++i) {
            if (best_w[s + i] != (int)w) continue;
            float* row = out.data() + (size_t)(s + i) * NL;
            memcpy(row, lg.data() + (size_t)i * NL, sizeof(float) * NL);
            softmax(row, NL);
        }
    }
    return out;
}

vector<TagSpan> Encoder::decode(const string& text, const vector<float>& p,
                                const vector<int>& starts, const vector<int>& ends,
                                float min_prob) const {
    const int NL = cfg_.n_labels, K = (int)types_.size();
    const int n = (int)starts.size();
    const unsigned char* d = (const unsigned char*)text.data();
    const int nb = (int)text.size();
    // byte -> code point index (a continuation byte maps to its character)
    vector<int> b2c(nb + 1);
    int ci = -1;
    for (int b = 0; b < nb; ++b) {
        if ((d[b] & 0xC0) != 0x80) ++ci;
        b2c[b] = ci;
    }
    b2c[nb] = ci + 1;
    auto char_end = [&](int b) {
        while (b < nb && (d[b] & 0xC0) == 0x80) ++b;
        return b2c[b];
    };
    // code point index -> byte offset, to trim ASCII whitespace by character
    vector<int> c2b;
    for (int b = 0; b < nb; ++b) if ((d[b] & 0xC0) != 0x80) c2b.push_back(b);
    c2b.push_back(nb);

    struct Cur { int t, bs, be; double sum; int cnt; };
    vector<Cur> raw;
    bool open = false;
    Cur cur{};
    int prev_t = -1;
    for (int i = 0; i < n; ++i) {
        const float* pr = p.data() + (size_t)i * NL;
        float ent = 1.0f - pr[0];
        int tag_t = -1;
        bool is_b = false;
        if (!(ent < min_prob)) {
            int bt = 0;
            float bv = -1.0f;
            for (int k = 0; k < K; ++k) {
                float v = pr[1 + 2 * k] + pr[2 + 2 * k];
                if (v > bv) { bt = k; bv = v; }
            }
            tag_t = bt;
            is_b = pr[1 + 2 * bt] >= pr[2 + 2 * bt];
        }
        if (tag_t < 0) {
            if (open) raw.push_back(cur);
            open = false;
            prev_t = -1;
            continue;
        }
        double conf = (double)pr[1 + 2 * tag_t] + (double)pr[2 + 2 * tag_t];
        if (is_b || prev_t != tag_t || !open) {
            if (open) raw.push_back(cur);
            cur = Cur{tag_t, starts[i], ends[i], conf, 1};
            open = true;
        } else {
            cur.be = ends[i];
            cur.sum += conf;
            cur.cnt += 1;
        }
        prev_t = tag_t;
    }
    if (open) raw.push_back(cur);

    vector<TagSpan> out;
    for (const Cur& c : raw) {
        int s = b2c[c.bs], e = char_end(c.be);
        while (s < e && is_ws(d[c2b[s]]) && c2b[s + 1] - c2b[s] == 1) ++s;
        while (e > s && is_ws(d[c2b[e - 1]]) && c2b[e] - c2b[e - 1] == 1) --e;
        if (e <= s) continue;
        out.push_back(TagSpan{s, e, types_[c.t], (float)(c.sum / c.cnt)});
    }
    return out;
}

vector<TagSpan> Encoder::tag(const string& text, const BPETokenizer& tok,
                             float min_prob) const {
    vector<int> starts, ends;
    vector<int> ids = tok.encode_with_offsets(text, starts, ends);
    vector<float> p = probs(ids);
    return decode(text, p, starts, ends, min_prob);
}

}  // namespace flm
