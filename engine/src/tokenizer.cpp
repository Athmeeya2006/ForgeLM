// Byte-level BPE tokenizer - exact mirror of train/tokenizer.py.
// Pre-tokenizer scanner and lowest-rank-first merge loop must stay in lockstep
// with the Python side; the round-trip test (test_tokenizer) enforces this.
#include "tokenizer.h"

#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace flm {

namespace {

inline bool is_alpha(unsigned char b) {
    return (b >= 0x41 && b <= 0x5A) || (b >= 0x61 && b <= 0x7A) || b >= 0x80;
}
inline bool is_digit(unsigned char b) { return b >= 0x30 && b <= 0x39; }
inline bool is_space(unsigned char b) {
    return b == 0x20 || b == 0x09 || b == 0x0A || b == 0x0D || b == 0x0B ||
           b == 0x0C;
}
inline uint32_t pack(int a, int b) {
    return ((uint32_t)a << 16) | (uint32_t)b;
}

}  // namespace

void BPETokenizer::load(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open tokenizer: " + path);

    auto read_or_die = [&](void* dst, size_t n) {
        if (std::fread(dst, 1, n, f) != n) {
            std::fclose(f);
            throw std::runtime_error("truncated tokenizer file: " + path);
        }
    };

    char magic[4];
    read_or_die(magic, 4);
    if (std::memcmp(magic, "FLT1", 4) != 0) {
        std::fclose(f);
        throw std::runtime_error("bad tokenizer magic in " + path);
    }
    uint32_t ver, vs, base, nm, ns;
    read_or_die(&ver, 4); read_or_die(&vs, 4); read_or_die(&base, 4);
    read_or_die(&nm, 4);  read_or_die(&ns, 4);
    if (ver != 1 || base != 256) {
        std::fclose(f);
        throw std::runtime_error("unsupported tokenizer version");
    }

    vocab_.clear();
    vocab_.reserve(base + nm);
    for (int i = 0; i < 256; i++) vocab_.emplace_back(1, (char)i);
    ranks_.clear();
    ranks_.reserve(nm * 2);
    for (uint32_t m = 0; m < nm; m++) {
        uint16_t a, b;
        read_or_die(&a, 2); read_or_die(&b, 2);
        ranks_[pack(a, b)] = (int)m;
        vocab_.push_back(vocab_[a] + vocab_[b]);
    }
    for (uint32_t s = 0; s < ns; s++) {
        uint16_t sid, len;
        read_or_die(&sid, 2); read_or_die(&len, 2);
        std::string name(len, '\0');
        read_or_die(&name[0], len);
        if ((size_t)sid != vocab_.size()) {
            std::fclose(f);
            throw std::runtime_error("non-contiguous special token id");
        }
        vocab_.push_back(name);  // decode maps specials to their literal text
        special_ids_[name] = sid;
        if (name == "<|endoftext|>") eot_id_ = sid;
    }
    std::fclose(f);
    vocab_size_ = (int)vocab_.size();
    if ((uint32_t)vocab_size_ != vs)
        throw std::runtime_error("tokenizer vocab size mismatch");
}

// Merge loop: repeatedly merge the adjacent pair with the lowest rank.
// Chunks are single words (a handful of bytes), so O(n^2) is irrelevant.
void BPETokenizer::bpe_chunk(const unsigned char* p, size_t len,
                             std::vector<int>& out) const {
    static thread_local std::vector<int> ids;
    ids.clear();
    for (size_t i = 0; i < len; i++) ids.push_back((int)p[i]);

    while (ids.size() > 1) {
        int best_rank = -1, best_i = -1;
        for (size_t i = 0; i + 1 < ids.size(); i++) {
            auto it = ranks_.find(pack(ids[i], ids[i + 1]));
            if (it != ranks_.end() &&
                (best_rank < 0 || it->second < best_rank)) {
                best_rank = it->second;
                best_i = (int)i;
            }
        }
        if (best_rank < 0) break;
        ids[best_i] = 256 + best_rank;
        ids.erase(ids.begin() + best_i + 1);
    }
    out.insert(out.end(), ids.begin(), ids.end());
}

std::vector<int> BPETokenizer::encode(const std::string& text) const {
    const unsigned char* s = (const unsigned char*)text.data();
    const size_t n = text.size();
    std::vector<int> out;
    out.reserve(n / 3 + 8);

    // Scanner mirrors train/tokenizer.py pretokenize(); chunks feed bpe_chunk.
    size_t i = 0;
    while (i < n) {
        unsigned char c = s[i];
        size_t lead = (c == 0x20 && i + 1 < n) ? 1 : 0;
        size_t k = i + lead;
        unsigned char d = (k < n) ? s[k] : 0;
        if (k < n && is_alpha(d)) {
            size_t j = k;
            while (j < n && is_alpha(s[j])) j++;
            bpe_chunk(s + i, j - i, out); i = j;
        } else if (k < n && is_digit(d)) {
            size_t j = k;
            while (j < n && is_digit(s[j])) j++;
            bpe_chunk(s + i, j - i, out); i = j;
        } else if (k < n && !is_space(d)) {
            size_t j = k;
            while (j < n && !is_space(s[j]) && !is_alpha(s[j]) &&
                   !is_digit(s[j]))
                j++;
            bpe_chunk(s + i, j - i, out); i = j;
        } else {
            size_t j = i;
            while (j < n && is_space(s[j])) j++;
            if (j < n && s[j - 1] == 0x20) {
                // whitespace run donates its trailing ' ' to the next chunk;
                // run length >= 2 here (lone ' '+word went via lead above)
                bpe_chunk(s + i, j - 1 - i, out);
                i = j - 1;
            } else {
                bpe_chunk(s + i, j - i, out); i = j;
            }
        }
    }
    return out;
}

std::vector<int> BPETokenizer::encode_with_offsets(const std::string& text,
                                                   std::vector<int>& starts,
                                                   std::vector<int>& ends) const {
    std::vector<int> ids = encode(text);
    starts.resize(ids.size());
    ends.resize(ids.size());
    int pos = 0;
    for (size_t i = 0; i < ids.size(); ++i) {
        starts[i] = pos;
        pos += (int)vocab_[ids[i]].size();
        ends[i] = pos;
    }
    return ids;
}

int BPETokenizer::special_id(const std::string& name) const {
    auto it = special_ids_.find(name);
    return it == special_ids_.end() ? -1 : it->second;
}

// Encode text, turning literal special-token strings into their single ids.
// Mirror of Python encode_with_specials: repeatedly find the earliest
// occurrence of any special literal, plain-encode the text before it, emit the
// special id, continue past it.
std::vector<int> BPETokenizer::encode_with_specials(const std::string& text) const {
    std::vector<int> out;
    size_t pos = 0;
    while (pos < text.size()) {
        size_t best_at = std::string::npos;
        const std::string* best_name = nullptr;
        for (const auto& kv : special_ids_) {
            size_t at = text.find(kv.first, pos);
            if (at != std::string::npos &&
                (best_at == std::string::npos || at < best_at ||
                 (at == best_at && kv.first.size() >
                                       (best_name ? best_name->size() : 0)))) {
                best_at = at;
                best_name = &kv.first;
            }
        }
        if (best_at == std::string::npos) {
            std::vector<int> tail = encode(text.substr(pos));
            out.insert(out.end(), tail.begin(), tail.end());
            break;
        }
        if (best_at > pos) {
            std::vector<int> gap = encode(text.substr(pos, best_at - pos));
            out.insert(out.end(), gap.begin(), gap.end());
        }
        out.push_back(special_ids_.at(*best_name));
        pos = best_at + best_name->size();
    }
    return out;
}

std::string BPETokenizer::decode(const std::vector<int>& ids) const {
    std::string out;
    for (int id : ids)
        if (id >= 0 && id < vocab_size_) out += vocab_[id];
    return out;
}

std::string BPETokenizer::decode_one(int id) const {
    if (id < 0 || id >= vocab_size_) return {};
    return vocab_[id];
}

}  // namespace flm
