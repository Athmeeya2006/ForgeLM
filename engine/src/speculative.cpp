#include "speculative.h"

#include "sampler.h"

using namespace std;

namespace flm {

static int argmax(const float* p, int n) {
    int b = 0; for (int i = 1; i < n; ++i) if (p[i] > p[b]) b = i; return b;
}

vector<int> SpeculativeDecoder::generate(const vector<int>& prompt,
                                              int max_new, SpecStats& stats) const {
    const int Vt = target_.config().vocab_size;
    const int bs = target_.config().block_size;
    KVCache tcache(target_.config());
    KVCache dcache(draft_.config());

    // Prime both caches with prompt[0..L-2]; `cur` = last prompt token (not yet
    // in the caches). Invariant: caches hold positions [0, cur_pos-1].
    int L = (int)prompt.size();
    if (L >= 2) {
        vector<int> pre(prompt.begin(), prompt.end() - 1);
        target_.forward_batch(pre, tcache);
        draft_.forward_batch(pre, dcache);
    }
    int cur = prompt.back();

    vector<int> out;
    while ((int)out.size() < max_new) {
        const int Lpos = tcache.pos;             // position of `cur` (= committed_len - 1)
        int k = K_;
        if (Lpos + 1 + k > bs) k = bs - 1 - Lpos;  // verify feeds k+1 from Lpos
        if (k <= 0) break;                          // context full

        // 1) draft proposes k tokens; feed cur + all k proposals to keep dcache synced.
        vector<int> proposals;
        proposals.reserve(k);
        vector<float> dl = draft_.forward_one(cur, dcache);
        ++stats.draft_forwards;
        for (int j = 0; j < k; ++j) {
            int p = argmax(dl.data(), Vt);
            proposals.push_back(p);
            dl = draft_.forward_one(p, dcache);
            ++stats.draft_forwards;
        }

        // 2) target verifies [cur, p1..pk] in one batched forward.
        vector<int> verify;
        verify.reserve(k + 1);
        verify.push_back(cur);
        for (int p : proposals) verify.push_back(p);
        vector<float> tl = target_.forward_batch(verify, tcache);  // [k+1, Vt]
        ++stats.target_forwards;

        // 3) accept the longest prefix matching the target's greedy argmax.
        int m = 0, corrected = -1;
        for (int j = 0; j < k; ++j) {
            int a = argmax(tl.data() + (size_t)j * Vt, Vt);  // target token at pos Lpos+1+j
            if (proposals[j] == a) ++m;
            else { corrected = a; break; }
        }
        int newtok = (m == k) ? argmax(tl.data() + (size_t)k * Vt, Vt)  // bonus token
                              : corrected;

        // 4) emit accepted drafts + the corrected/bonus token.
        for (int j = 0; j < m; ++j) out.push_back(proposals[j]);
        out.push_back(newtok);

        stats.accepted += m;
        stats.proposed += k;
        stats.emitted += m + 1;
        ++stats.steps;

        // 5) roll both caches back to the accepted boundary; advance cur.
        Model::truncate(tcache, Lpos + 1 + m);
        Model::truncate(dcache, Lpos + 1 + m);
        cur = newtok;
    }
    // a step emits up to K+1 tokens, so we can overshoot max_new by < K; trim.
    if ((int)out.size() > max_new) out.resize(max_new);
    return out;
}

}  // namespace flm
