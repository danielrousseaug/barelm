// Picks the next token from the model's scores.
#pragma once
#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <vector>

class Sampler {
  public:
    // temperature 0 always takes the best token. Otherwise samples from the smallest
    // set of tokens whose total probability reaches top_p.
    Sampler(float temperature, float top_p, uint64_t seed) : temperature_(temperature), top_p_(top_p), rng_(seed) {}

    int pick(const float* logits, int n) {
        const int best = int(std::max_element(logits, logits + n) - logits);
        if (temperature_ <= 0) return best;

        order_.clear();
        // Tokens this far below the best have negligible probability; dropping them
        // first makes the sort cheap.
        const float cutoff = logits[best] - 16 * temperature_;
        for (int i = 0; i < n; i++)
            if (logits[i] >= cutoff) order_.push_back(i);
        std::sort(order_.begin(), order_.end(), [&](int a, int b) { return logits[a] > logits[b]; });

        prob_.resize(order_.size());
        for (size_t i = 0; i < order_.size(); i++) prob_[i] = std::exp((logits[order_[i]] - logits[best]) / temperature_);
        const float total = std::accumulate(prob_.begin(), prob_.end(), 0.0f);
        size_t keep = 0;
        float mass = 0;
        while (keep < prob_.size() && mass < top_p_ * total) mass += prob_[keep++];
        keep = std::max<size_t>(keep, 1);

        float r = std::uniform_real_distribution<float>(0, std::max(mass, prob_[0]))(rng_);
        for (size_t i = 0; i < keep; i++)
            if ((r -= prob_[i]) < 0) return order_[i];
        return order_[keep - 1];
    }

  private:
    float temperature_, top_p_;
    std::mt19937_64 rng_;
    std::vector<int> order_;
    std::vector<float> prob_;
};
