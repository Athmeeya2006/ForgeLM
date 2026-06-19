// Byte-level tokenizer (vocab 256). Identity byte<->id map; mirror of
// train/tokenizer.py's ByteTokenizer.
#pragma once
#include <string>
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

}  // namespace flm
