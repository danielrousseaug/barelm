#include "perplexity.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

// -log(softmax(logits)[target])
static double negative_log_prob(const float* logits, int n, int target) {
    const float max = *std::max_element(logits, logits + n);
    double sum = 0;
    for (int i = 0; i < n; i++) sum += std::exp(logits[i] - max);
    return std::log(sum) - (logits[target] - max);
}

PerplexityResult perplexity(Model& model, const std::vector<int>& tokens, int max_chunks) {
    constexpr int kWindow = kPerplexityWindow, kFirst = kWindow / 2;
    int chunks = int(tokens.size()) / kWindow;
    if (max_chunks > 0) chunks = std::min(chunks, max_chunks);
    if (!chunks) throw std::runtime_error("perplexity needs at least 512 tokens of text");

    const int vocab = model.config().vocab;
    double total = 0;
    for (int c = 0; c < chunks; c++) {
        const int* window = &tokens[size_t(c) * kWindow];
        model.rewind();
        model.forward(window, kFirst);
        const float* logits = model.forward(window + kFirst, kWindow - kFirst, Model::Logits::All);
        for (int i = kFirst; i + 1 < kWindow; i++)
            total += negative_log_prob(logits + size_t(i - kFirst) * vocab, vocab, window[i + 1]);
    }
    return {std::exp(total / (double(chunks) * (kWindow - kFirst - 1))), chunks};
}
