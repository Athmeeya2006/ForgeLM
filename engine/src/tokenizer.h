// Tokenizers. ByteTokenizer (v1, vocab 256) and BPETokenizer (v2) - exact
// mirrors of train/tokenizer.py. The BPE artifact format ('FLT1') is specified
// in docs/WEIGHT_FORMAT.md; the id->bytes vocab is rebuilt from the merge list
// at load time (single source of truth).
#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace flm {

class ByteTokenizer {
public:
    static constexpr int kVocabSize = 256;

    std::vector<int> encode(const std::string& text) const {
        std::vector<int> ids;
        ids.reserve(text.size());
        for (unsigned char ch : text) ids.push_back((int)ch);
        return ids;
    }

    std::string decode(const std::vector<int>& ids) const {
        std::string s;
        s.reserve(ids.size());
        for (int id : ids) s.push_back((char)(unsigned char)(id & 0xFF));
        return s;
    }

    std::string decode_one(int id) const {
        return std::string(1, (char)(unsigned char)(id & 0xFF));
    }
};

// Byte-level BPE: 256 base byte tokens + learned merges + special tokens on
// the top ids. encode() applies the same pre-tokenizer scanner and
// lowest-rank-first merge loop as the Python side, so ids match exactly.
class BPETokenizer {
public:
    explicit BPETokenizer(const std::string& path) { load(path); }
    BPETokenizer() = default;

    void load(const std::string& path);

    // Plain encode: ordinary text, no special-token parsing (used by the
    // round-trip test and inside encode_with_specials for the gaps).
    std::vector<int> encode(const std::string& text) const;
    // Encode where literal special-token strings (e.g. "<|input|>") become
    // their single special id. The firewall inserts these, so the server uses
    // this path. Mirror of BPETokenizer.encode_with_specials in Python.
    std::vector<int> encode_with_specials(const std::string& text) const;
    // Plain encode plus per-token BYTE offsets [starts[i], ends[i]) into text.
    // Byte-level BPE tokens concatenate back to the input, so offsets are the
    // running sum of token byte lengths (mirror of Python encode_with_offsets).
    std::vector<int> encode_with_offsets(const std::string& text,
                                         std::vector<int>& starts,
                                         std::vector<int>& ends) const;
    std::string decode(const std::vector<int>& ids) const;
    // Raw bytes of one token (may be an incomplete utf-8 sequence; streaming
    // callers must buffer until valid utf-8 - see server.cpp).
    std::string decode_one(int id) const;

    int vocab_size() const { return vocab_size_; }
    int eot_id() const { return eot_id_; }
    // Token id for a special-token literal (e.g. "<|endoftext|>"), or -1.
    int special_id(const std::string& name) const;

private:
    std::vector<std::string> vocab_;           // id -> bytes (specials literal)
    std::unordered_map<uint32_t, int> ranks_;  // (a<<16)|b -> merge rank
    std::unordered_map<std::string, int> special_ids_;  // literal -> id
    int vocab_size_ = 0;
    int eot_id_ = -1;

    void bpe_chunk(const unsigned char* p, size_t len,
                   std::vector<int>& out) const;
};

}  // namespace flm
