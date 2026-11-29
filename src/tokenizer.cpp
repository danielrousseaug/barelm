#include "tokenizer.h"

#include <algorithm>
#include <iterator>
#include <queue>
#include <stdexcept>
#include <tuple>

#include "unicode_tables.h"

namespace {

template <size_t N>
bool in_ranges(const CodeRange (&table)[N], uint32_t cp) {
    const auto* it = std::upper_bound(std::begin(table), std::end(table), cp,
                                      [](uint32_t c, const CodeRange& r) { return c < r.first; });
    return it != std::begin(table) && cp <= std::prev(it)->last;
}

bool is_letter(uint32_t c) { return c < 128 ? (c | 32) >= 'a' && (c | 32) <= 'z' : in_ranges(kLetters, c); }
bool is_number(uint32_t c) { return c < 128 ? c >= '0' && c <= '9' : in_ranges(kNumbers, c); }
bool is_space(uint32_t c) {
    return (c >= 9 && c <= 13) || c == ' ' || c == 0x85 || c == 0xa0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200a) ||
           c == 0x2028 || c == 0x2029 || c == 0x202f || c == 0x205f || c == 0x3000;
}

struct Char {
    uint32_t cp;
    size_t offset;  // in bytes
};

// Malformed bytes come through one at a time as U+FFFD, so any input tokenizes.
std::vector<Char> decode_utf8(std::string_view s) {
    std::vector<Char> out;
    out.reserve(s.size() + 1);
    for (size_t i = 0; i < s.size();) {
        const uint8_t b = s[i];
        const int len = b < 0x80 ? 1 : b >> 5 == 6 ? 2 : b >> 4 == 14 ? 3 : b >> 3 == 30 ? 4 : 0;
        uint32_t cp = len == 1 ? b : len ? b & (0x7f >> len) : 0xfffd;
        bool ok = len && i + len <= s.size();
        for (int k = 1; ok && k < len; k++) {
            const uint8_t c = s[i + k];
            ok = c >> 6 == 2;
            cp = cp << 6 | (c & 63);
        }
        out.push_back({ok ? cp : 0xfffd, i});
        i += ok ? len : 1;
    }
    return out;
}

void append_utf8(std::string& s, uint32_t cp) {
    if (cp >= 0x80) s += char(0xc0 | cp >> 6), s += char(0x80 | (cp & 63));
    else s += char(cp);
}

// GPT-2 vocabularies store raw bytes as printable characters: a printable Latin-1
// byte stands for itself and the other 68 are assigned U+0100 upwards in order.
uint32_t byte_to_codepoint(int byte) {
    auto printable = [](int b) { return (b >= '!' && b <= '~') || (b >= 0xa1 && b <= 0xac) || b >= 0xae; };
    if (printable(byte)) return byte;
    int n = 0;
    for (int b = 0; b < byte; b++) n += !printable(b);
    return 256 + n;
}

uint64_t pair_key(int a, int b) { return uint64_t(uint32_t(a)) << 32 | uint32_t(b); }

}  // namespace

Tokenizer::Tokenizer(const Gguf& file) {
    if (file.get_string("tokenizer.ggml.model") != "gpt2" || file.get_string("tokenizer.ggml.pre") != "smollm")
        throw std::runtime_error("tokenizer: only the SmolLM byte-pair tokenizer is supported");
    const auto& vocab = file.get_strings("tokenizer.ggml.tokens");
    const auto& types = file.get_ints("tokenizer.ggml.token_type");
    const auto& merges = file.get_strings("tokenizer.ggml.merges");
    if (types.size() != vocab.size()) throw std::runtime_error("tokenizer: vocabulary and type counts differ");
    eos_ = int(file.get_uint("tokenizer.ggml.eos_token_id"));

    std::unordered_map<std::string_view, int> ids;
    for (size_t i = 0; i < vocab.size(); i++) ids.emplace(vocab[i], int(i));

    std::unordered_map<uint32_t, char> bytes;
    for (int b = 0; b < 256; b++) {
        const uint32_t cp = byte_to_codepoint(b);
        bytes[cp] = char(b);
        std::string s;
        append_utf8(s, cp);
        const auto it = ids.find(s);
        byte_token_[b] = it == ids.end() ? -1 : it->second;
    }

    constexpr int kControl = 3, kUserDefined = 4;
    pieces_.resize(vocab.size());
    for (size_t i = 0; i < vocab.size(); i++) {
        if (types[i] == kControl || types[i] == kUserDefined) {
            special_.emplace_back(vocab[i], int(i));
            pieces_[i] = vocab[i];
            continue;
        }
        for (const Char& c : decode_utf8(vocab[i])) {
            const auto it = bytes.find(c.cp);
            if (it != bytes.end()) pieces_[i] += it->second;
        }
    }

    for (size_t r = 0; r < merges.size(); r++) {
        const std::string& m = merges[r];
        const size_t space = m.find(' ', 1);
        if (space == std::string::npos) throw std::runtime_error("tokenizer: malformed merge");
        const std::string left = m.substr(0, space), right = m.substr(space + 1), joined = left + right;
        const auto a = ids.find(left), b = ids.find(right), c = ids.find(joined);
        if (a == ids.end() || b == ids.end() || c == ids.end()) continue;
        merges_.emplace(pair_key(a->second, b->second), Merge{int(r), c->second});
    }
}

std::vector<int> Tokenizer::encode(std::string_view text, bool parse_special) const {
    std::vector<int> out;
    while (parse_special && !text.empty()) {
        size_t at = std::string_view::npos;
        const std::pair<std::string, int>* found = nullptr;
        for (const auto& s : special_) {
            const size_t p = text.find(s.first);
            if (p < at || (found && p == at && p != text.npos && s.first.size() > found->first.size()))
                at = p, found = &s;
        }
        if (!found) break;
        encode_text(text.substr(0, at), out);
        out.push_back(found->second);
        text.remove_prefix(at + found->first.size());
    }
    encode_text(text, out);
    return out;
}

// Splits text the way the model's training tokenizer did. Every digit stands alone;
// the text between digits is then matched against GPT-2's pattern:
//   's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
void Tokenizer::encode_text(std::string_view text, std::vector<int>& out) const {
    std::vector<Char> c = decode_utf8(text);
    const size_t n = c.size();
    c.push_back({0, text.size()});

    auto symbol = [](uint32_t x) { return !is_space(x) && !is_letter(x) && !is_number(x); };

    for (size_t i = 0; i < n;) {
        size_t j = i;
        if (is_number(c[i].cp)) {
            j = i + 1;
        } else {
            if (c[i].cp == '\'') {
                for (std::string_view s : {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"})
                    if (text.substr(c[i].offset, s.size()) == s) {
                        j = i + s.size();
                        break;
                    }
            }
            if (j == i) {
                const size_t start = i + (c[i].cp == ' ' && i + 1 < n);  // optional leading space
                j = start;
                if (is_letter(c[start].cp)) {
                    while (j < n && is_letter(c[j].cp)) j++;
                } else if (symbol(c[start].cp)) {
                    while (j < n && symbol(c[j].cp)) j++;
                } else {
                    j = i;
                    while (j < n && is_space(c[j].cp)) j++;
                    // Leave the last space to be the leading space of the next word. A
                    // digit starts a new piece, so it never takes one.
                    if (j < n && !is_number(c[j].cp) && j - i > 1) j--;
                }
            }
        }
        encode_word(text.substr(c[i].offset, c[j].offset - c[i].offset), out);
        i = j;
    }
}

// Applies merges lowest rank first, leftmost first on ties. A heap over a linked
// list of symbols keeps this O(n log n) even for one very long word.
void Tokenizer::encode_word(std::string_view word, std::vector<int>& out) const {
    struct Symbol {
        int id, prev, next;
    };
    std::vector<Symbol> sym;
    sym.reserve(word.size());
    for (const char ch : word) {
        const int id = byte_token_[uint8_t(ch)];
        if (id >= 0) sym.push_back({id, int(sym.size()) - 1, int(sym.size()) + 1});
    }
    if (sym.empty()) return;
    sym.back().next = -1;

    struct Candidate {
        int rank, left, right, left_id, right_id, result;
        bool operator>(const Candidate& o) const { return std::tie(rank, left) > std::tie(o.rank, o.left); }
    };
    std::priority_queue<Candidate, std::vector<Candidate>, std::greater<>> heap;
    auto consider = [&](int left, int right) {
        if (left < 0 || right < 0) return;
        const auto it = merges_.find(pair_key(sym[left].id, sym[right].id));
        if (it != merges_.end())
            heap.push({it->second.rank, left, right, sym[left].id, sym[right].id, it->second.result});
    };
    for (int i = 0; i + 1 < int(sym.size()); i++) consider(i, i + 1);

    while (!heap.empty()) {
        const Candidate m = heap.top();
        heap.pop();
        // Skip pairs that an earlier merge already consumed or changed.
        if (sym[m.left].id != m.left_id || sym[m.right].id != m.right_id || sym[m.left].next != m.right) continue;
        sym[m.left].id = m.result;
        sym[m.left].next = sym[m.right].next;
        if (sym[m.right].next >= 0) sym[sym[m.right].next].prev = m.left;
        sym[m.right].id = -1;
        consider(sym[m.left].prev, m.left);
        consider(m.left, sym[m.left].next);
    }
    for (int i = 0; i >= 0; i = sym[i].next) out.push_back(sym[i].id);
}
