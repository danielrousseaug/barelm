// Perplexity: how surprised the model is by real text. Lower is better.
#pragma once
#include <vector>

#include "model.h"

constexpr int kPerplexityWindow = 512;

struct PerplexityResult {
    double value;
    int chunks;
};

// Same procedure as llama-perplexity: independent 512-token chunks, scoring only the
// second half of each so every scored token has at least 256 tokens of context.
PerplexityResult perplexity(Model& model, const std::vector<int>& tokens, int max_chunks);
