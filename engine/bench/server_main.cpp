// `server` executable - serve the models over HTTP.
//   server --weights weights/model.bin --tokenizer weights/tokenizer.bin \
//          [--encoder weights/encoder.bin] --port 8080 [--host 127.0.0.1]
//          [--max-batch 16] [--quant 32]
// --weights none serves only the encoder (/tag); without --encoder only the
// decoder (/generate, continuous batching) is served.
#include <cstdio>
#include <cstdlib>
#include <string>

#include <memory>

#include "encoder.h"
#include "model.h"
#include "server.h"
#include "tokenizer.h"

using namespace std;

int main(int argc, char** argv) {
    string weights = "weights/model.bin";
    string tokpath = "weights/tokenizer.bin";
    string host = "127.0.0.1";
    string encpath;
    int port = 8080, max_batch = 16, tpb = 16, blocks = 0, quant = 0;
    for (int i = 1; i < argc; ++i) {
        string a = argv[i];
        auto nx = [&]() { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--weights") weights = nx();
        else if (a == "--tokenizer") tokpath = nx();
        else if (a == "--encoder") encpath = nx();
        else if (a == "--port") port = atoi(nx());
        else if (a == "--host") host = nx();
        else if (a == "--max-batch") max_batch = atoi(nx());
        else if (a == "--tpb") tpb = atoi(nx());
        else if (a == "--blocks") blocks = atoi(nx());
        else if (a == "--quant") quant = atoi(nx());
    }
    flm::BPETokenizer tok(tokpath);
    std::unique_ptr<flm::Encoder> enc;
    if (!encpath.empty()) {
        enc = std::make_unique<flm::Encoder>(encpath);
        const auto& ec = enc->config();
        if (ec.vocab_size != tok.vocab_size())
            fprintf(stderr, "warning: encoder vocab %d != tokenizer vocab %d\n",
                    ec.vocab_size, tok.vocab_size());
        printf("encoder %s | L=%d C=%d T=%d labels=%d\n", encpath.c_str(),
               ec.n_layer, ec.n_embd, ec.block_size, ec.n_labels);
    }
    std::unique_ptr<flm::Model> model;
    std::unique_ptr<flm::ServeEngine> engine;
    if (weights != "none") {
        model = std::make_unique<flm::Model>(weights);
        if (quant > 0) model->quantize(quant);
        // default pool: enough blocks for max_batch sequences at full context
        if (blocks == 0) blocks = max_batch * ((model->config().block_size + tpb - 1) / tpb) + 4;
        engine = std::make_unique<flm::ServeEngine>(*model, tpb, blocks, max_batch);
        printf("model %s | tok %s (vocab %d) | max_batch=%d | pool=%d x %d tok | quant=%d\n",
               weights.c_str(), tokpath.c_str(), tok.vocab_size(),
               max_batch, blocks, tpb, quant);
    }
    if (!engine && !enc) { fprintf(stderr, "nothing to serve\n"); return 2; }
    return flm::run_http_server(engine.get(), enc.get(), tok, port, host);
}
