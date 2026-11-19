// Phase 6 bench: plain greedy (target only) vs speculative (draft proposes,
// target verifies). Confirms the speculative output is IDENTICAL to greedy
// (correctness gate), and reports accept-rate, tokens/target-forward, and
// wall-clock tok/s for both.
//
//   spec_bench --target weights/model.bin --draft weights/draft.bin \
//              --prompt "Once upon a time" --n 240 --K 4
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "model.h"
#include "speculative.h"
#include "tokenizer.h"

using namespace std;

using clk = chrono::steady_clock;
static double secs(clk::time_point t0) { return chrono::duration<double>(clk::now() - t0).count(); }
static int argmax(const float* p, int n) { int b = 0; for (int i = 1; i < n; ++i) if (p[i] > p[b]) b = i; return b; }

// plain greedy decode on the target using the KV cache; same per-position
// argmax that speculative must reproduce.
static vector<int> greedy(const flm::Model& m, const vector<int>& prompt, int n) {
    flm::KVCache c(m.config());
    const int bs = m.config().block_size, V = m.config().vocab_size;
    int L = (int)prompt.size();
    if (L >= 2) { vector<int> pre(prompt.begin(), prompt.end() - 1); m.forward_batch(pre, c); }
    vector<float> lg = m.forward_one(prompt.back(), c);
    vector<int> out;
    while ((int)out.size() < n && c.pos < bs) {
        int t = argmax(lg.data(), V);
        out.push_back(t);
        if (c.pos >= bs) break;
        lg = m.forward_one(t, c);
    }
    return out;
}

int main(int argc, char** argv) {
    string tpath = "weights/model.bin", dpath = "weights/draft.bin";
    string prompt = "Once upon a time";
    int n = 240, K = 4;
    string tokpath;   // BPE tokenizer.bin for real models (default: byte ids)
    for (int i = 1; i < argc; ++i) {
        string a = argv[i];
        auto nx = [&]() { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--target") tpath = nx();
        else if (a == "--draft") dpath = nx();
        else if (a == "--prompt") prompt = nx();
        else if (a == "--n") n = atoi(nx());
        else if (a == "--K") K = atoi(nx());
        else if (a == "--tokenizer") tokpath = nx();
    }

    flm::Model target(tpath), draft(dpath);
    flm::ByteTokenizer tok;
    flm::BPETokenizer bpe;
    vector<int> ids;
    if (!tokpath.empty()) { bpe.load(tokpath); ids = bpe.encode_with_specials(prompt); }
    else ids = tok.encode(prompt);
    if (ids.empty()) ids.push_back(0);

    printf("target C=%d L=%d | draft C=%d L=%d | K=%d | prompt=%d tok, gen=%d\n",
                target.config().n_embd, target.config().n_layer,
                draft.config().n_embd, draft.config().n_layer, K, (int)ids.size(), n);

    // plain greedy
    auto t0 = clk::now();
    vector<int> g = greedy(target, ids, n);
    double gs = secs(t0);

    // speculative
    flm::SpeculativeDecoder spec(target, draft, K);
    flm::SpecStats st;
    auto t1 = clk::now();
    vector<int> s = spec.generate(ids, n, st);
    double ss = secs(t1);

    // correctness: identical token streams (greedy-match acceptance => same output)
    size_t cmp = min(g.size(), s.size());
    size_t mism = (g.size() != s.size());
    for (size_t i = 0; i < cmp; ++i) if (g[i] != s[i]) { mism = 1; break; }

    printf("\noutput match (spec == greedy): %s  (greedy=%zu tok, spec=%zu tok)\n",
                mism ? "NO" : "YES", g.size(), s.size());
    printf("accept-rate: %.1f%%  (%ld/%ld draft tokens)  | tokens/target-forward: %.2f\n",
                100.0 * st.accept_rate(), st.accepted, st.proposed, st.tokens_per_target_forward());
    printf("steps=%ld target_forwards=%ld draft_forwards=%ld\n",
                st.steps, st.target_forwards, st.draft_forwards);
    printf("greedy     : %zu tok in %.4fs = %.1f tok/s\n", g.size(), gs, g.size() / gs);
    printf("speculative: %zu tok in %.4fs = %.1f tok/s  (%.2fx vs greedy)\n",
                s.size(), ss, s.size() / ss, (s.size() / ss) / (g.size() / gs));
    printf("\nsample: %s%s\n", prompt.c_str(),
           tokpath.empty() ? tok.decode(s).c_str() : bpe.decode(s).c_str());
    return mism ? 1 : 0;
}
