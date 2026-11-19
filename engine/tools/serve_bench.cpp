// Phase 7 throughput-under-load: fire R requests at the serve engine and measure
// aggregate tok/s. Run with max_batch=1 (sequential, no batching) vs max_batch=R
// (continuous batching) to show the batching speedup under concurrent load.
//
//   serve_bench --weights weights/model.bin --reqs 16 --n 128 [--quant 0]
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <string>
#include <vector>

#include "model.h"
#include "server.h"
#include "tokenizer.h"

using namespace std;

using clk = chrono::steady_clock;

static string g_tokpath;   // BPE tokenizer.bin for real models (default: byte ids)

static double run(const flm::Model& model, int reqs, int n, int max_batch,
                  int tpb, const string& prompt) {
    vector<int> p;
    if (!g_tokpath.empty()) { flm::BPETokenizer bpe(g_tokpath); p = bpe.encode_with_specials(prompt); }
    else { flm::ByteTokenizer tok; p = tok.encode(prompt); }
    int per_seq_blocks = ((int)p.size() + n + tpb - 1) / tpb + 1;
    int blocks = max_batch * per_seq_blocks + 4;
    flm::ServeEngine engine(model, tpb, blocks, max_batch);

    vector<future<flm::GenResult>> futs;
    auto t0 = clk::now();
    for (int r = 0; r < reqs; ++r) {
        flm::Request req;
        req.prompt = p;
        req.max_new = n;
        req.temperature = 0.0f;
        futs.push_back(engine.submit(move(req)));
    }
    long total = 0;
    for (auto& f : futs) total += (long)f.get().tokens.size();
    double s = chrono::duration<double>(clk::now() - t0).count();
    engine.shutdown();
    printf("  max_batch=%-3d : %d reqs x %d tok = %ld tok in %.3fs = %.1f tok/s aggregate\n",
                max_batch, reqs, n, total, s, total / s);
    return total / s;
}

int main(int argc, char** argv) {
    string weights = "weights/model.bin", prompt = "Once upon a time";
    int reqs = 16, n = 128, quant = 0, tpb = 16;
    for (int i = 1; i < argc; ++i) {
        string a = argv[i];
        auto nx = [&]() { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--weights") weights = nx();
        else if (a == "--reqs") reqs = atoi(nx());
        else if (a == "--n") n = atoi(nx());
        else if (a == "--quant") quant = atoi(nx());
        else if (a == "--prompt") prompt = nx();
        else if (a == "--tokenizer") g_tokpath = nx();
    }
    flm::Model model(weights);
    if (quant > 0) model.quantize(quant);
    printf("throughput-under-load: %d concurrent requests, %d tokens each, quant=%d\n",
                reqs, n, quant);
    double seq = run(model, reqs, n, 1, tpb, prompt);          // no batching
    double bat = run(model, reqs, n, reqs, tpb, prompt);       // continuous batching
    printf("continuous-batching speedup under load: %.2fx\n", bat / seq);
    return 0;
}
