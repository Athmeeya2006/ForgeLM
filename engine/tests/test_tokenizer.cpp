// Tokenizer round-trip test: C++ BPE must produce byte-identical ids to the
// Python tokenizer (goldens from tools/tokenizer_golden.py) and decode back
// to the original text.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "tokenizer.h"

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s tok_test.bin tok_golden.bin\n", argv[0]);
        return 2;
    }
    flm::BPETokenizer tok(argv[1]);
    std::printf("tokenizer: vocab %d, eot id %d\n", tok.vocab_size(),
                tok.eot_id());

    FILE* f = std::fopen(argv[2], "rb");
    if (!f) { std::fprintf(stderr, "cannot open %s\n", argv[2]); return 2; }

    int n_cases = 0, failures = 0;
    for (;;) {
        uint32_t text_len;
        if (std::fread(&text_len, 4, 1, f) != 1) break;  // EOF
        std::string text(text_len, '\0');
        if (text_len && std::fread(&text[0], 1, text_len, f) != text_len) {
            std::fprintf(stderr, "truncated golden file\n"); return 2;
        }
        uint32_t n_ids;
        if (std::fread(&n_ids, 4, 1, f) != 1) {
            std::fprintf(stderr, "truncated golden file\n"); return 2;
        }
        std::vector<int32_t> want(n_ids);
        if (n_ids && std::fread(want.data(), 4, n_ids, f) != n_ids) {
            std::fprintf(stderr, "truncated golden file\n"); return 2;
        }
        n_cases++;

        std::vector<int> got = tok.encode(text);
        bool ok = got.size() == want.size();
        if (ok)
            for (size_t i = 0; i < got.size(); i++)
                if (got[i] != (int)want[i]) { ok = false; break; }
        if (!ok) {
            failures++;
            std::fprintf(stderr, "ENCODE MISMATCH case %d: %.60s\n  want:",
                         n_cases, text.c_str());
            for (auto v : want) std::fprintf(stderr, " %d", (int)v);
            std::fprintf(stderr, "\n  got: ");
            for (auto v : got) std::fprintf(stderr, " %d", v);
            std::fprintf(stderr, "\n");
            continue;
        }
        if (tok.decode(got) != text) {
            failures++;
            std::fprintf(stderr, "DECODE MISMATCH case %d: %.60s\n", n_cases,
                         text.c_str());
        }
    }
    std::fclose(f);

    std::printf("tokenizer round-trip: %d/%d cases pass\n",
                n_cases - failures, n_cases);
    if (failures || n_cases == 0) { std::printf("FAIL\n"); return 1; }
    std::printf("PASS\n");
    return 0;
}
