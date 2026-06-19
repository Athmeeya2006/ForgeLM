// Phase 4 quality gate: int4 quantization is lossy, so validate by OUTPUT
// QUALITY, not bit-parity. Computes held-out perplexity for the float model vs
// the int4-quantized model (same protocol), reports the delta and the int4
// memory footprint, and prints a greedy sample from each for an eyeball check.
//
//   quant_eval --weights weights/model.bin --data data/sample.txt [--group 64]
//
// Perplexity protocol: take the last 10% of the file (the training val split),
// chop into non-overlapping windows of block_size, run the full forward on each
// window, and accumulate next-token NLL over positions [0, len-2]. The same
// protocol is used for both models, so the comparison is fair.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "model.h"
#include "tokenizer.h"

using namespace std;

static string read_file(const string& path) {
    ifstream f(path, ios::binary);
    if (!f) { fprintf(stderr, "cannot open %s\n", path.c_str()); exit(2); }
    return string((istreambuf_iterator<char>(f)), istreambuf_iterator<char>());
}

// mean next-token NLL over the val ids using the naive full forward in windows.
static double mean_nll(const flm::Model& m, const vector<int>& ids, int block) {
    const int V = m.config().vocab_size;
    double total = 0.0;
    long count = 0;
    for (size_t start = 0; start + 1 < ids.size(); start += block) {
        int len = (int)min((size_t)block, ids.size() - start);
        if (len < 2) break;
        vector<int> win(ids.begin() + start, ids.begin() + start + len);
        vector<float> logits = m.forward(win);  // [len, V]
        for (int t = 0; t + 1 < len; ++t) {
            const float* lg = logits.data() + (size_t)t * V;
            int target = win[t + 1];
            float mx = lg[0];
            for (int v = 1; v < V; ++v) mx = max(mx, lg[v]);
            double sum = 0.0;
            for (int v = 0; v < V; ++v) sum += exp((double)lg[v] - mx);
            double logZ = mx + log(sum);
            total += (logZ - (double)lg[target]);
            ++count;
        }
    }
    return count ? total / count : 0.0;
}

static string greedy_sample(const flm::Model& m, const string& prompt, int n) {
    flm::ByteTokenizer tok;
    vector<int> ids = tok.encode(prompt);
    flm::KVCache cache(m.config());
    vector<float> lg;
    for (int t = 0; t < (int)ids.size(); ++t) lg = m.forward_one(ids[t], cache);
    vector<int> out;
    for (int s = 0; s < n && cache.pos < m.config().block_size; ++s) {
        int best = 0; for (int v = 1; v < m.config().vocab_size; ++v) if (lg[v] > lg[best]) best = v;
        out.push_back(best);
        lg = m.forward_one(best, cache);
    }
    return prompt + tok.decode(out);
}

int main(int argc, char** argv) {
    string weights = "weights/model.bin", data = "data/sample.txt";
    int group = 64;
    for (int i = 1; i < argc; ++i) {
        string a = argv[i];
        auto next = [&]() { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--weights") weights = next();
        else if (a == "--data") data = next();
        else if (a == "--group") group = atoi(next());
    }

    string text = read_file(data);
    flm::ByteTokenizer tok;
    vector<int> all = tok.encode(text);
    size_t n_val = max((size_t)1, all.size() / 10);          // last 10% = val
    vector<int> val(all.end() - n_val, all.end());

    flm::Model fmodel(weights);
    const int block = fmodel.config().block_size;
    double nll_f = mean_nll(fmodel, val, block);

    flm::Model qmodel(weights);
    qmodel.quantize(group);
    double nll_q = mean_nll(qmodel, val, block);

    double ppl_f = exp(nll_f), ppl_q = exp(nll_q);
    // dense_weight_bytes() is populated by quantize(), so read both from qmodel.
    double mem_f = qmodel.dense_weight_bytes() / 1024.0;
    double mem_q = qmodel.quant_weight_bytes() / 1024.0;

    printf("group=%d  val tokens=%zu  block=%d\n", group, val.size(), block);
    printf("perplexity  float=%.4f   int4=%.4f   delta=%+.4f (%+.2f%%)\n",
                ppl_f, ppl_q, ppl_q - ppl_f, 100.0 * (ppl_q - ppl_f) / ppl_f);
    printf("NLL/byte    float=%.4f   int4=%.4f\n", nll_f, nll_q);
    printf("dense weights  float=%.1f KiB  int4=%.1f KiB  (%.2fx smaller)\n",
                mem_f, mem_q, mem_f / mem_q);
    printf("\nfloat sample: %s\n", greedy_sample(fmodel, "Once upon a time", 120).c_str());
    printf("\nint4  sample: %s\n", greedy_sample(qmodel, "Once upon a time", 120).c_str());
    return 0;
}
