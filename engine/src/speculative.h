// Speculative decoding (Phase 6). A small draft model proposes K tokens; the
// target verifies them in ONE batched forward and accepts the longest prefix
// that matches the target's own greedy argmax, plus a free "bonus" token when
// all K are accepted. With greedy-match acceptance the emitted sequence is
// exactly what plain greedy target decoding would produce (the correctness
// gate). Exact speculative sampling (for temperature>0) is the rigorous
// generalization; we ship the greedy-match version. Our own code.
#pragma once
#include <vector>

#include "model.h"

namespace flm {

struct SpecStats {
    long emitted = 0;         // tokens generated
    long accepted = 0;        // draft tokens accepted
    long proposed = 0;        // draft tokens proposed
    long steps = 0;           // speculative rounds
    long target_forwards = 0; // batched target verifies
    long draft_forwards = 0;  // single-token draft steps
    double accept_rate() const { return proposed ? (double)accepted / proposed : 0.0; }
    double tokens_per_target_forward() const {
        return target_forwards ? (double)emitted / target_forwards : 0.0;
    }
};

class SpeculativeDecoder {
public:
    SpeculativeDecoder(const Model& target, const Model& draft, int K)
        : target_(target), draft_(draft), K_(K) {}

    // Greedy speculative generation. Returns generated tokens (not the prompt).
    std::vector<int> generate(const std::vector<int>& prompt, int max_new, SpecStats& stats) const;

private:
    const Model& target_;
    const Model& draft_;
    int K_;
};

}  // namespace flm
