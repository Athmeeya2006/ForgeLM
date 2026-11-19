// Encoder benchmark: latency of tag() (tokenize + forward + decode) on texts of
// a given length, after warm-up, reporting mean / p50 / p95 per call and
// tokens/sec. Thread count comes from OMP_NUM_THREADS.
//
//   enc_bench --encoder weights/encoder.bin --tokenizer weights/tokenizer.bin \
//             --chars 500 --iters 200
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "encoder.h"
#include "tokenizer.h"

using namespace std;
using clk = chrono::steady_clock;

static string make_text(int chars) {
    const string base =
        "Ticket 4417: customer Priya Sharma (priya.sharma@example.com, +91 98765 43210) reports "
        "that order 7781 for a standing desk was delayed. She lives at 14 MG Road, Bengaluru "
        "560001. Please call back before Friday and confirm the new delivery date. ";
    string t;
    while ((int)t.size() < chars) t += base;
    return t.substr(0, chars);
}

int main(int argc, char** argv) {
    string encp = "weights/encoder.bin", tokp = "weights/tokenizer.bin";
    int chars = 500, iters = 200;
    for (int i = 1; i < argc; ++i) {
        string a = argv[i];
        auto nx = [&]() { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--encoder") encp = nx();
        else if (a == "--tokenizer") tokp = nx();
        else if (a == "--chars") chars = atoi(nx());
        else if (a == "--iters") iters = atoi(nx());
    }
    flm::Encoder enc(encp);
    flm::BPETokenizer tok(tokp);
    string text = make_text(chars);
    vector<int> s, e;
    int ntok = (int)tok.encode_with_offsets(text, s, e).size();
    for (int w = 0; w < 5; ++w) enc.tag(text, tok, 0.5f);
    vector<double> ms;
    for (int it = 0; it < iters; ++it) {
        auto t0 = clk::now();
        auto spans = enc.tag(text, tok, 0.5f);
        ms.push_back(chrono::duration<double, milli>(clk::now() - t0).count());
        if (spans.size() > 100000) printf(" ");
    }
    vector<double> srt = ms;
    sort(srt.begin(), srt.end());
    double mean = 0;
    for (double v : ms) mean += v;
    mean /= ms.size();
    double p50 = srt[srt.size() / 2], p95 = srt[(size_t)(0.95 * (srt.size() - 1))];
    const char* th = getenv("OMP_NUM_THREADS");
    printf("{\"chars\": %d, \"tokens\": %d, \"iters\": %d, \"threads\": \"%s\", \"mean_ms\": %.3f, "
           "\"p50_ms\": %.3f, \"p95_ms\": %.3f, \"tok_per_s\": %.1f, \"layers\": %d, \"embd\": %d}\n",
           chars, ntok, iters, th ? th : "", mean, p50, p95, ntok / (mean / 1000.0),
           enc.config().n_layer, enc.config().n_embd);
    return 0;
}
