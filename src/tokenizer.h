// GPT-2 style byte-pair tokenizer, using the vocabulary stored in the GGUF file.
//
//   text -> split into words -> each word's bytes become one-byte tokens ->
//   repeatedly join the adjacent pair that was learned earliest in training
#pragma once
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "gguf.h"

class Tokenizer {
  public:
    explicit Tokenizer(const Gguf& file);

    // With parse_special, control tokens written out in the text, such as
    // <|im_start|>, become single tokens. Leave it off for untrusted input.
    std::vector<int> encode(std::string_view text, bool parse_special = false) const;

    // Raw bytes of a token. One character may span several tokens, so a single
    // piece is not always valid UTF-8. Control tokens decode to their name.
    const std::string& piece(int id) const { return pieces_.at(id); }

    int eos() const { return eos_; }
    int size() const { return int(pieces_.size()); }

  private:
    struct Merge {
        int rank, result;
    };
    void encode_text(std::string_view text, std::vector<int>& out) const;
    void encode_word(std::string_view word, std::vector<int>& out) const;

    std::vector<std::string> pieces_;
    std::unordered_map<uint64_t, Merge> merges_;            // (left id, right id) -> merge
    std::vector<std::pair<std::string, int>> special_;
    int byte_token_[256];  // -1 where the vocabulary has no token for that byte
    int eos_;
};
