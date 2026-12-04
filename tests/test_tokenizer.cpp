// Compares token ids with the Hugging Face tokenizer's.
#include <fstream>
#include <sstream>

#include "check.h"
#include "tokenizer.h"

int main(int argc, char** argv) {
    CHECK(argc == 3, "usage: test_tokenizer MODEL REFERENCE");
    const Gguf file(argv[1]);
    const Tokenizer tok(file);

    std::ifstream in(argv[2]);
    CHECK(in, "cannot open %s", argv[2]);
    int cases = 0;
    for (std::string line; std::getline(in, line); cases++) {
        const size_t tab = line.find('\t');
        std::string text;
        for (size_t i = 0; i < tab; i += 2) text += char(std::stoi(line.substr(i, 2), nullptr, 16));
        std::istringstream ids(line.substr(tab + 1));
        std::vector<int> want;
        for (int id; ids >> id;) want.push_back(id);
        CHECK(tok.encode(text) == want, "wrong tokens for case %d: \"%s\"", cases + 1, text.c_str());

        std::string back;
        for (const int id : want) back += tok.piece(id);
        // A few control bytes have no token at all in this vocabulary.
        if (text.find('\x04') == text.npos) CHECK(back == text, "case %d does not round-trip", cases + 1);
    }
    CHECK(cases > 100, "reference file is empty");

    CHECK(tok.encode("<|im_start|>", true).size() == 1, "control token was split");
    CHECK(tok.encode("<|im_start|>").size() > 1, "control token parsed from plain text");
    CHECK(tok.encode("a<|im_end|>b", true).size() == 3, "text around a control token was lost");
    tok.encode(std::string("\xff\xc3 \xe2\x82", 5));  // malformed UTF-8 must not crash
    std::printf("tokenizer  %d cases match\n", cases);
}
