// Encoder + offsets parity against the PyTorch goldens
// (tools/make_test_fixtures.py):
//   1. tokenizer offsets: C++ encode_with_offsets == Python, for every case,
//      and the byte slices concatenate back to the text;
//   2. first-window logits: max |delta| < 1e-4 (the parity gate);
//   3. windowed probabilities over a text longer than block_size: < 1e-4;
//   4. decoded spans: identical start/end/type, score within 1e-4.
//
//   test_encoder <encoder.bin> <tokenizer.bin> <enc_golden.bin> <tok_offsets.bin>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "encoder.h"
#include "tokenizer.h"

using namespace std;

static bool rd(FILE* f, void* p, size_t n) { return fread(p, 1, n, f) == n; }

int main(int argc, char** argv) {
    if (argc != 5) {
        fprintf(stderr, "usage: %s encoder.bin tokenizer.bin enc_golden.bin tok_offsets.bin\n", argv[0]);
        return 2;
    }
    flm::Encoder enc(argv[1]);
    flm::BPETokenizer tok(argv[2]);
    int fails = 0;

    // ---- 1. offsets ----
    FILE* fo = fopen(argv[4], "rb");
    if (!fo) { fprintf(stderr, "cannot open %s\n", argv[4]); return 2; }
    int n_cases = 0;
    for (;;) {
        uint32_t len;
        if (!rd(fo, &len, 4)) break;
        string text(len, '\0');
        uint32_t n;
        if ((len && !rd(fo, &text[0], len)) || !rd(fo, &n, 4)) { fprintf(stderr, "truncated offsets file\n"); return 2; }
        vector<int32_t> ws(n), we(n);
        if ((n && !rd(fo, ws.data(), 4 * n)) || (n && !rd(fo, we.data(), 4 * n))) { fprintf(stderr, "truncated\n"); return 2; }
        vector<int> s, e;
        tok.encode_with_offsets(text, s, e);
        bool ok = s.size() == n;
        string cat;
        for (size_t i = 0; ok && i < n; ++i) {
            ok = s[i] == ws[i] && e[i] == we[i];
            cat += text.substr(s[i], e[i] - s[i]);
        }
        if (!ok || cat != text) { fprintf(stderr, "OFFSETS MISMATCH case %d: %.40s\n", n_cases, text.c_str()); fails++; }
        n_cases++;
    }
    fclose(fo);
    printf("offsets: %d cases %s\n", n_cases, fails ? "FAIL" : "match Python");

    // ---- encoder goldens ----
    FILE* f = fopen(argv[3], "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", argv[3]); return 2; }
    uint32_t tl, n, nl, nfirst;
    float min_prob;
    if (!rd(f, &tl, 4)) return 2;
    string text(tl, '\0');
    rd(f, &text[0], tl);
    rd(f, &min_prob, 4); rd(f, &n, 4); rd(f, &nl, 4); rd(f, &nfirst, 4);
    vector<float> g_first((size_t)nfirst * nl), g_probs((size_t)n * nl);
    rd(f, g_first.data(), 4 * g_first.size());
    rd(f, g_probs.data(), 4 * g_probs.size());
    uint32_t ns;
    rd(f, &ns, 4);
    struct GS { int32_t s, e, t; float score; };
    vector<GS> g_spans(ns);
    for (auto& g : g_spans) rd(f, &g, 16);
    fclose(f);

    vector<int> s, e;
    vector<int> ids = tok.encode_with_offsets(text, s, e);
    if (ids.size() != n) { fprintf(stderr, "token count %zu != golden %u\n", ids.size(), n); return 1; }

    // ---- 2. first-window logits ----
    vector<int> first(ids.begin(), ids.begin() + nfirst);
    vector<float> lg = enc.forward(first);
    double dl = 0;
    for (size_t i = 0; i < lg.size(); ++i) dl = max(dl, (double)fabs(lg[i] - g_first[i]));
    bool ok_l = dl < 1e-4;
    printf("[logits ] window %u tokens: max|delta|=%.3e -> %s\n", nfirst, dl, ok_l ? "PASS" : "FAIL");

    // ---- 3. windowed probs ----
    vector<float> pr = enc.probs(ids);
    double dp = 0;
    for (size_t i = 0; i < pr.size(); ++i) dp = max(dp, (double)fabs(pr[i] - g_probs[i]));
    bool ok_p = dp < 1e-4;
    printf("[probs  ] %u tokens (block %d, windowed): max|delta|=%.3e -> %s\n",
           n, enc.config().block_size, dp, ok_p ? "PASS" : "FAIL");

    // ---- 4. decode ----
    vector<flm::TagSpan> sp = enc.decode(text, pr, s, e, min_prob);
    bool ok_s = sp.size() == g_spans.size();
    double ds = 0;
    for (size_t i = 0; ok_s && i < sp.size(); ++i) {
        const GS& g = g_spans[i];
        ok_s = sp[i].start == g.s && sp[i].end == g.e && sp[i].type == enc.types()[g.t];
        ds = max(ds, (double)fabs(sp[i].score - g.score));
    }
    ok_s = ok_s && ds < 1e-4;
    printf("[decode ] %zu spans vs %u golden, max|score delta|=%.3e -> %s\n",
           sp.size(), ns, ds, ok_s ? "PASS" : "FAIL");

    // tag() end to end equals decode(probs)
    vector<flm::TagSpan> sp2 = enc.tag(text, tok, min_prob);
    bool ok_t = sp2.size() == sp.size();
    for (size_t i = 0; ok_t && i < sp.size(); ++i)
        ok_t = sp2[i].start == sp[i].start && sp2[i].end == sp[i].end && sp2[i].type == sp[i].type;
    if (!ok_t) { fprintf(stderr, "tag() differs from decode(probs())\n"); fails++; }

    bool pass = !fails && ok_l && ok_p && ok_s;
    printf("%s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
