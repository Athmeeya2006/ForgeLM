// Benchmark harness: prefill + decode tokens/sec for the naive engine.
// Phase 2 records the baseline (the slow denominator). Later phases re-run this
// same harness on the same model/prompt/seed and record the speedup.
//
//   bench --weights weights/model.bin --prompt "Once upon a time" --n 256
//         [--seed 1337] [--temp 0.0] [--topk 0]
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "model.h"
#include "sampler.h"
#include "tokenizer.h"

using namespace std;

using clk = chrono::steady_clock;
static double secs_since(clk::time_point t0) {
    return chrono::duration<double>(clk::now() - t0).count();
}

int main(int argc, char** argv) {
    string weights = "weights/model.bin";
    string prompt = "Once upon a time";
    int n = 256;
    float temp = 0.0f;   // greedy by default (deterministic for the ledger)
    int topk = 0;
    uint64_t seed = 1337;
    int use_cache = 1;   // Phase 3+: KV-cache on. --cache 0 = naive baseline.
    int quant = 0;       // Phase 4: int4 group size (0 = float weights).
    string tokpath;      // BPE tokenizer.bin: encode the prompt with it (specials
                         // recognised); default byte ids (toy models)

    for (int i = 1; i < argc; ++i) {
        string a = argv[i];
        auto next = [&]() { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--weights") weights = next();
        else if (a == "--prompt") prompt = next();
        else if (a == "--n") n = atoi(next());
        else if (a == "--temp") temp = atof(next());
        else if (a == "--topk") topk = atoi(next());
        else if (a == "--seed") seed = strtoull(next(), nullptr, 10);
        else if (a == "--cache") use_cache = atoi(next());
        else if (a == "--quant") quant = atoi(next());
        else if (a == "--tokenizer") tokpath = next();
        else { fprintf(stderr, "unknown arg: %s\n", a.c_str()); return 2; }
    }

    flm::Model model(weights);
    if (quant > 0) model.quantize(quant);
    const auto& cfg = model.config();
    flm::ByteTokenizer tok;
    flm::SamplerConfig scfg; scfg.temperature = temp; scfg.top_k = topk; scfg.seed = seed;
    flm::Sampler sampler(scfg);

    vector<int> ids;
    flm::BPETokenizer bpe;
    if (!tokpath.empty()) { bpe.load(tokpath); ids = bpe.encode_with_specials(prompt); }
    else ids = tok.encode(prompt);
    if (ids.empty()) ids.push_back(0);
    const int V = cfg.vocab_size;
    const int prompt_len = (int)ids.size();

    printf("model: vocab=%d L=%d H=%d C=%d T=%d ffn=%d\n",
                cfg.vocab_size, cfg.n_layer, cfg.n_head, cfg.n_embd,
                cfg.block_size, cfg.ffn_hidden);
    printf("prompt: %s (%d tokens) | generating %d | temp=%.2f topk=%d | cache=%s | quant=%s\n",
                prompt.c_str(), prompt_len, n, temp, topk, use_cache ? "on" : "off",
                quant > 0 ? ("int4/g" + to_string(quant)).c_str() : "off");

    vector<int> generated;
    generated.reserve(n);
    double prefill_s = 0.0, decode_s = 0.0;

    if (use_cache) {
        // --- prefill: feed prompt through the KV-cache ---
        flm::KVCache cache(cfg);
        vector<float> last_logits;
        auto t0 = clk::now();
        for (int t = 0; t < prompt_len; ++t) last_logits = model.forward_one(ids[t], cache);
        prefill_s = secs_since(t0);

        // --- decode: one token at a time, attend to cached history ---
        auto td = clk::now();
        for (int step = 0; step < n && cache.pos < cfg.block_size; ++step) {
            int next = sampler.sample(last_logits.data(), V);
            generated.push_back(next);
            if (cache.pos >= cfg.block_size) break;
            last_logits = model.forward_one(next, cache);
        }
        decode_s = secs_since(td);
    } else {
        // --- naive baseline: recompute the whole growing sequence each step ---
        auto t0 = clk::now();
        vector<float> logits = model.forward(ids);
        prefill_s = secs_since(t0);
        auto td = clk::now();
        for (int step = 0; step < n; ++step) {
            const float* last = logits.data() + (size_t)(ids.size() - 1) * V;
            int next = sampler.sample(last, V);
            generated.push_back(next);
            ids.push_back(next);
            if ((int)ids.size() > cfg.block_size) break;
            logits = model.forward(ids);  // NO cache: full recompute
        }
        decode_s = secs_since(td);
    }
    int decoded = (int)generated.size();

    double prefill_tps = prompt_len / prefill_s;
    double decode_tps = decoded / decode_s;

    printf("\n--- output ---\n%s%s\n", prompt.c_str(),
           tokpath.empty() ? tok.decode(generated).c_str() : bpe.decode(generated).c_str());
    printf("\n--- timing ---\n");
    printf("prefill: %d tok in %.4fs = %.2f tok/s\n", prompt_len, prefill_s, prefill_tps);
    printf("decode : %d tok in %.4fs = %.2f tok/s\n", decoded, decode_s, decode_tps);
    return 0;
}
