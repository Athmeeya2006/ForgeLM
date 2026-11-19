// Phase 1 gate: stop-token support in the serve engine.
//   1. Generation with a stop token halts BEFORE emitting it (stop_reason=stop,
//      and the stop id never appears in the output).
//   2. Without a stop token, generation runs to max_new (stop_reason=length).
//   3. Greedy generation is deterministic across two runs.
//   4. Special-token round-trip: encode_with_specials("<|input|>") is one id.
//
//   usage: test_stop weights/model.bin weights/tokenizer.bin
#include <cstdio>
#include <string>
#include <vector>

#include "model.h"
#include "server.h"
#include "tokenizer.h"

using namespace std;

static flm::GenResult gen(const flm::Model& model, int tpb, int blocks,
                          const vector<int>& prompt, int max_new,
                          const vector<int>& stop_ids) {
    flm::ServeEngine engine(model, tpb, blocks, 1);
    flm::Request req;
    req.prompt = prompt;
    req.max_new = max_new;
    req.temperature = 0.0f;  // greedy
    req.stop_ids = stop_ids;
    flm::GenResult r = engine.submit(move(req)).get();
    engine.shutdown();
    return r;
}

int main(int argc, char** argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s model.bin tokenizer.bin\n", argv[0]);
        return 2;
    }
    flm::Model model(argv[1]);
    flm::BPETokenizer tok(argv[2]);
    const int bs = model.config().block_size;
    const int tpb = 16, blocks = (bs + tpb - 1) / tpb + 4;
    int fails = 0;

    // (4) special-token round-trip
    for (const char* sp : {"<|input|>", "<|redact|>", "<|endoftext|>"}) {
        vector<int> ids = tok.encode_with_specials(sp);
        int sid = tok.special_id(sp);
        if (ids.size() != 1 || ids[0] != sid) {
            fprintf(stderr, "FAIL special round-trip %s: got %zu ids, special_id=%d\n",
                    sp, ids.size(), sid);
            fails++;
        }
    }

    vector<int> prompt = tok.encode_with_specials("<|input|>The cat sat on the mat. <|redact|>");
    const int eot = tok.special_id("<|endoftext|>");

    // (1) with stop: run long, must halt at stop and never contain eot
    flm::GenResult with_stop = gen(model, tpb, blocks, prompt, 200, {eot});
    bool eot_in_out = false;
    for (int t : with_stop.tokens) if (t == eot) eot_in_out = true;
    // The model may or may not choose to emit eot within 200 tokens; if it
    // stopped, stop_reason must be "stop"; if it ran out, "length". Either way
    // the stop token must never be in the output.
    if (eot_in_out) {
        fprintf(stderr, "FAIL: stop token present in output despite stop set\n");
        fails++;
    }
    if (with_stop.stop_reason == "stop" &&
        (int)with_stop.tokens.size() >= 200) {
        fprintf(stderr, "FAIL: stop_reason=stop but produced full length\n");
        fails++;
    }
    printf("with stop:   %zu tokens, stop_reason=%s, eot_in_output=%d\n",
           with_stop.tokens.size(), with_stop.stop_reason.c_str(), eot_in_out);

    // (1b) deterministic stop on ANY model (a random test fixture never picks
    // eot on its own): take the greedy run, pick the last token that first appears at
    // some position k >= 1 (greedy runs loop, so k is as deep as possible), and
    // use it as the stop id. Generation must halt exactly at k
    // with stop_reason=stop, and the prefix must match the unstopped run.
    {
        flm::GenResult ref = gen(model, tpb, blocks, prompt, 24, {});
        int k = -1;
        for (int i = 1; i < (int)ref.tokens.size(); ++i) {   // LAST fresh token
            bool seen = false;
            for (int j = 0; j < i; ++j) if (ref.tokens[j] == ref.tokens[i]) seen = true;
            if (!seen) k = i;
        }
        if (k < 0) {
            fprintf(stderr, "FAIL: greedy run has no fresh token to stop on\n");
            fails++;
        } else {
            flm::GenResult st = gen(model, tpb, blocks, prompt, 24, {ref.tokens[k]});
            vector<int> want(ref.tokens.begin(), ref.tokens.begin() + k);
            if (st.stop_reason != "stop" || st.tokens != want) {
                fprintf(stderr, "FAIL: stop on id %d: got %zu tokens reason=%s, want %d tokens reason=stop\n",
                        ref.tokens[k], st.tokens.size(), st.stop_reason.c_str(), k);
                fails++;
            } else {
                printf("deterministic stop: halted at %d tokens before id %d, stop_reason=stop\n",
                       k, ref.tokens[k]);
            }
        }
    }

    // (2) without stop: must run to exactly max_new, stop_reason=length
    const int MAXN = 24;
    flm::GenResult no_stop = gen(model, tpb, blocks, prompt, MAXN, {});
    if ((int)no_stop.tokens.size() != MAXN || no_stop.stop_reason != "length") {
        fprintf(stderr, "FAIL: no-stop produced %zu tokens (want %d), reason=%s\n",
                no_stop.tokens.size(), MAXN, no_stop.stop_reason.c_str());
        fails++;
    }
    printf("without stop: %zu tokens, stop_reason=%s\n",
           no_stop.tokens.size(), no_stop.stop_reason.c_str());

    // (3) greedy determinism
    flm::GenResult a = gen(model, tpb, blocks, prompt, MAXN, {});
    flm::GenResult b = gen(model, tpb, blocks, prompt, MAXN, {});
    if (a.tokens != b.tokens) {
        fprintf(stderr, "FAIL: greedy not deterministic across runs\n");
        fails++;
    } else {
        printf("greedy deterministic: %zu tokens identical across 2 runs\n",
               a.tokens.size());
    }

    if (fails) { printf("FAIL (%d)\n", fails); return 1; }
    printf("PASS\n");
    return 0;
}
