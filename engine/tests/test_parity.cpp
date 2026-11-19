// Parity test: the C++ forward pass must match the PyTorch golden reference.
// This is the gate for everything after Phase 2 (docs/SPEC.md section 4).
//
//   parity <model.bin> <golden_tokens.bin> <golden_logits.bin> [abs_tol]
//
// golden_tokens.bin : int32 n, then n int32 token ids   (train/reference.py)
// golden_logits.bin : float32 [n, vocab], row-major      (train/reference.py)
//
// PASS iff: argmax matches at every position AND max |deltalogit| < abs_tol.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "model.h"

using namespace std;

static vector<int32_t> read_i32(const string& path) {
    ifstream f(path, ios::binary);
    if (!f) { fprintf(stderr, "cannot open %s\n", path.c_str()); exit(2); }
    f.seekg(0, ios::end);
    streamsize bytes = f.tellg();
    f.seekg(0, ios::beg);
    vector<int32_t> v(bytes / 4);
    f.read(reinterpret_cast<char*>(v.data()), bytes);
    return v;
}

static vector<float> read_f32(const string& path) {
    ifstream f(path, ios::binary);
    if (!f) { fprintf(stderr, "cannot open %s\n", path.c_str()); exit(2); }
    f.seekg(0, ios::end);
    streamsize bytes = f.tellg();
    f.seekg(0, ios::beg);
    vector<float> v(bytes / 4);
    f.read(reinterpret_cast<char*>(v.data()), bytes);
    return v;
}

static int argmax(const float* p, int n) {
    int b = 0; for (int i = 1; i < n; ++i) if (p[i] > p[b]) b = i; return b;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s model.bin tokens.bin logits.bin [abs_tol]\n", argv[0]);
        return 2;
    }
    const string wpath = argv[1], tpath = argv[2], lpath = argv[3];
    const float abs_tol = (argc > 4) ? stof(argv[4]) : 1e-3f;

    flm::Model model(wpath);
    const auto& cfg = model.config();
    const int V = cfg.vocab_size;

    vector<int32_t> traw = read_i32(tpath);
    if (traw.empty()) { fprintf(stderr, "empty tokens file\n"); return 2; }
    int n = traw[0];
    if ((int)traw.size() != n + 1) {
        fprintf(stderr, "tokens file malformed: header=%d size=%zu\n", n, traw.size());
        return 2;
    }
    vector<int> tokens(traw.begin() + 1, traw.end());

    vector<float> golden = read_f32(lpath);
    if ((int)golden.size() != n * V) {
        fprintf(stderr, "golden logits size %zu != n*V = %d*%d = %d\n",
                     golden.size(), n, V, n * V);
        return 2;
    }

    // helper: compare a [n,V] logits buffer against golden
    auto compare = [&](const char* label, const vector<float>& got) -> bool {
        double max_abs = 0.0, sum_abs = 0.0, max_rel = 0.0;
        int argmax_mismatch = 0;
        for (int t = 0; t < n; ++t) {
            const float* g = golden.data() + (size_t)t * V;
            const float* o = got.data() + (size_t)t * V;
            for (int v = 0; v < V; ++v) {
                double d = fabs((double)g[v] - (double)o[v]);
                max_abs = max(max_abs, d);
                sum_abs += d;
                max_rel = max(max_rel, d / (fabs((double)g[v]) + 1e-6));
            }
            if (argmax(g, V) != argmax(o, V)) ++argmax_mismatch;
        }
        double mean_abs = sum_abs / ((double)n * V);
        bool ok = (argmax_mismatch == 0) && (max_abs < abs_tol);
        printf("[%-6s] max|delta|=%.3e mean|delta|=%.3e max_rel=%.3e argmax_mismatch=%d/%d -> %s\n",
                    label, max_abs, mean_abs, max_rel, argmax_mismatch, n, ok ? "PASS" : "FAIL");
        return ok;
    };

    // --- naive path (Phase 2) ---
    vector<float> got = model.forward(tokens);
    if (got.size() != golden.size()) {
        fprintf(stderr, "forward produced %zu logits, expected %zu\n",
                     got.size(), golden.size());
        return 1;
    }
    bool pass_naive = compare("naive", got);

    // --- cached path (Phase 3): feed tokens one at a time, collect per-pos logits ---
    flm::KVCache cache(cfg);
    vector<float> got_cached((size_t)n * V);
    for (int t = 0; t < n; ++t) {
        vector<float> lg = model.forward_one(tokens[t], cache);
        copy(lg.begin(), lg.end(), got_cached.begin() + (size_t)t * V);
    }
    bool pass_cached = compare("cached", got_cached);

    // --- paged path (Phase 7): single seq via paged_decode_step, per-pos logits ---
    flm::PagedKVPool pool(cfg.n_layer, cfg.n_embd, 16, n / 16 + 2);
    flm::PagedSequence pseq;
    vector<float> got_paged((size_t)n * V);
    for (int t = 0; t < n; ++t) {
        vector<flm::PagedSequence*> ss{&pseq};
        vector<int> cc{tokens[t]};
        vector<float> lg = model.paged_decode_step(ss, cc, pool);
        copy(lg.begin(), lg.end(), got_paged.begin() + (size_t)t * V);
    }
    bool pass_paged = compare("paged", got_paged);

    // cached vs naive should be ~0 (identical math, just reused k/v)
    double max_cn = 0.0;
    for (size_t i = 0; i < got.size(); ++i)
        max_cn = max(max_cn, (double)fabs(got[i] - got_cached[i]));
    printf("cached-vs-naive max|delta|=%.3e\n", max_cn);

    printf("n=%d V=%d  last-pos argmax golden=%d naive=%d cached=%d paged=%d\n",
                n, V, argmax(golden.data() + (size_t)(n - 1) * V, V),
                argmax(got.data() + (size_t)(n - 1) * V, V),
                argmax(got_cached.data() + (size_t)(n - 1) * V, V),
                argmax(got_paged.data() + (size_t)(n - 1) * V, V));

    bool pass = pass_naive && pass_cached && pass_paged;
    printf("%s (abs_tol=%.1e)\n", pass ? "PASS" : "FAIL", abs_tol);
    return pass ? 0 : 1;
}
