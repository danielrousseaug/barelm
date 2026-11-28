// A Llama-architecture transformer: load from GGUF, run forward with a KV cache.
#pragma once
#include <string>
#include <vector>

#include "gguf.h"
#include "matmul.h"
#include "ops.h"

struct Config {
    int dim, hidden, layers, heads, kv_heads, head_dim, vocab, max_context;
    float norm_eps, rope_base;
};

struct Options {
    int threads = 4;
    int context = 2048;
    Kernel kernel = Kernel::Packed;
};

class Model {
  public:
    Model(const Gguf& file, const Options& options);
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    enum class Logits { Last, All };

    // Appends n tokens to the context. Returns next-token scores, one row of `vocab`
    // floats for the last token or for every token; valid until the next call.
    const float* forward(const int* tokens, int n, Logits want = Logits::Last);

    // Forgets everything after the first n tokens.
    void rewind(int n = 0) { pos_ = n; }
    int position() const { return pos_; }
    int context() const { return context_; }
    const Config& config() const { return cfg_; }

  private:
    struct Layer {
        std::vector<float> attn_norm, ffn_norm;
        Matrix q, k, v, attn_out, gate, up, down;
    };

    void forward_batch(const int* tokens, int n);
    void attention(int layer, int n);
    void feed_forward(int layer, int n);
    float* cache(float* base, int layer, int head, int pos) const {
        return base + ((size_t(layer) * cfg_.kv_heads + head) * context_ + pos) * cfg_.head_dim;
    }

    Config cfg_;
    ThreadPool pool_;
    Multiplier mul_;
    const Ops& ops_;
    int context_, pos_ = 0;

    Matrix embed_, output_;
    std::vector<float> output_norm_;
    std::vector<Layer> layers_;

    // KV cache, indexed [layer][head][position][head_dim]. One head's history is
    // contiguous, so attention scans memory in order.
    size_t cache_bytes_;
    float *keys_, *values_;

    // Per-batch buffers, one row per token.
    std::vector<float> rope_;  // [position][head_dim] of (cos, sin) pairs
    std::vector<float> x_, norm_, q_, k_, v_, att_, gate_, up_, tmp_, logits_;
};
