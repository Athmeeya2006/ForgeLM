// `server` executable - serve the model over HTTP with continuous batching.
//   server --weights weights/model.bin --tokenizer weights/tokenizer.bin \
//          --port 8080 [--host 127.0.0.1] [--max-batch 16] [--quant 32]
#include <cstdio>
#include <cstdlib>
#include <string>

#include "model.h"
#include "server.h"
#include "tokenizer.h"

using namespace std;

int main(int argc, char** argv) {
    string weights = "weights/model.bin";
    string tokpath = "weights/tokenizer.bin";
    string host = "127.0.0.1";
    int port = 8080, max_batch = 16, tpb = 16, blocks = 0, quant = 0;
    for (int i = 1; i < argc; ++i) {
        string a = argv[i];
        auto nx = [&]() { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--weights") weights = nx();
        else if (a == "--tokenizer") tokpath = nx();
        else if (a == "--port") port = atoi(nx());
        else if (a == "--host") host = nx();
        else if (a == "--max-batch") max_batch = atoi(nx());
        else if (a == "--tpb") tpb = atoi(nx());
        else if (a == "--blocks") blocks = atoi(nx());
        else if (a == "--quant") quant = atoi(nx());
    }
    flm::Model model(weights);
    if (quant > 0) model.quantize(quant);
    flm::BPETokenizer tok(tokpath);
    // default pool: enough blocks for max_batch sequences at full context
    if (blocks == 0) blocks = max_batch * ((model.config().block_size + tpb - 1) / tpb) + 4;
    flm::ServeEngine engine(model, tpb, blocks, max_batch);
    printf("model %s | tok %s (vocab %d) | max_batch=%d | pool=%d x %d tok | quant=%d\n",
                weights.c_str(), tokpath.c_str(), tok.vocab_size(),
                max_batch, blocks, tpb, quant);
    return flm::run_http_server(engine, tok, port, host);
}
