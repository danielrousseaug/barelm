#include "model.h"

#include <sys/mman.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace {
// Prompt tokens processed together: enough to fill the 4- and 8-input kernels many
// times over while the activations still fit in L2.
constexpr int kBatch = 128;

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("model: " + what); }

Config read_config(const Gguf& f) {
    const std::string arch = f.get_string("general.architecture");
    if (arch != "llama") fail("unsupported architecture '" + arch + "' (only llama)");
    Config c{};
    c.dim = int(f.get_uint("llama.embedding_length"));
    c.hidden = int(f.get_uint("llama.feed_forward_length"));
    c.layers = int(f.get_uint("llama.block_count"));
    c.heads = int(f.get_uint("llama.attention.head_count"));
    c.kv_heads = int(f.get_uint("llama.attention.head_count_kv", c.heads));
    if (c.dim <= 0 || c.heads <= 0 || c.kv_heads <= 0 || c.heads % c.kv_heads) fail("bad attention shape");
    c.head_dim = int(f.get_uint("llama.attention.key_length", c.dim / c.heads));
    if (c.head_dim <= 0 || c.head_dim % 2) fail("bad head size");
    c.vocab = int(f.tensor("token_embd.weight").rows());
    c.max_context = int(f.get_uint("llama.context_length"));
    c.norm_eps = float(f.get_float("llama.attention.layer_norm_rms_epsilon"));
    c.rope_base = float(f.get_float("llama.rope.freq_base", 10000.0));
    if (f.has("llama.rope.scaling.type") && f.get_string("llama.rope.scaling.type") != "none")
        fail("rope scaling is not supported");
    if (f.find_tensor("rope_freqs.weight")) fail("rope scaling is not supported");
    return c;
}

float* map_zeroed(size_t bytes) {
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (p == MAP_FAILED) throw std::bad_alloc();
    return static_cast<float*>(p);
}
}  // namespace

Model::Model(const Gguf& file, const Options& opt)
    : cfg_(read_config(file)),
      pool_(std::max(1, opt.threads)),
      mul_(pool_, opt.kernel),
      ops_(opt.kernel == Kernel::Scalar ? scalar_ops : neon_ops),
      context_(std::min(opt.context, cfg_.max_context)) {
    if (context_ < 1) fail("context must be at least 1");

    auto matrix = [&](const std::string& name, int rows, int cols) {
        const TensorInfo& t = file.tensor(name);
        if (int(t.rows()) != rows || int(t.cols()) != cols) fail("unexpected shape for " + name);
        return make_matrix(t.type, rows, cols, t.data, opt.kernel, pool_);
    };
    auto vector = [&](const std::string& name) {
        const TensorInfo& t = file.tensor(name);
        if (t.rows() != 1 || int(t.cols()) != cfg_.dim) fail("unexpected shape for " + name);
        std::vector<float> v(cfg_.dim);
        dequantize_row(t.type, t.data, v.data(), v.size());
        return v;
    };

    const int q_dim = cfg_.heads * cfg_.head_dim, kv_dim = cfg_.kv_heads * cfg_.head_dim;
    embed_ = matrix("token_embd.weight", cfg_.vocab, cfg_.dim);
    // Small models tie the output layer to the embedding table and ship only one.
    if (file.find_tensor("output.weight")) output_ = matrix("output.weight", cfg_.vocab, cfg_.dim);
    output_norm_ = vector("output_norm.weight");
    for (int i = 0; i < cfg_.layers; i++) {
        const std::string p = "blk." + std::to_string(i) + ".";
        Layer l;
        l.attn_norm = vector(p + "attn_norm.weight");
        l.ffn_norm = vector(p + "ffn_norm.weight");
        l.q = matrix(p + "attn_q.weight", q_dim, cfg_.dim);
        l.k = matrix(p + "attn_k.weight", kv_dim, cfg_.dim);
        l.v = matrix(p + "attn_v.weight", kv_dim, cfg_.dim);
        l.attn_out = matrix(p + "attn_output.weight", cfg_.dim, q_dim);
        l.gate = matrix(p + "ffn_gate.weight", cfg_.hidden, cfg_.dim);
        l.up = matrix(p + "ffn_up.weight", cfg_.hidden, cfg_.dim);
        l.down = matrix(p + "ffn_down.weight", cfg_.dim, cfg_.hidden);
        layers_.push_back(std::move(l));
    }

    // Untouched pages cost nothing, so a large context only uses memory as it fills.
    cache_bytes_ = size_t(cfg_.layers) * kv_dim * context_ * sizeof(float);
    keys_ = map_zeroed(cache_bytes_);
    values_ = map_zeroed(cache_bytes_);

    rope_.resize(size_t(context_) * cfg_.head_dim);
    for (int p = 0; p < context_; p++)
        for (int i = 0; i < cfg_.head_dim; i += 2) {
            const double angle = p * std::pow(double(cfg_.rope_base), -double(i) / cfg_.head_dim);
            rope_[size_t(p) * cfg_.head_dim + i] = float(std::cos(angle));
            rope_[size_t(p) * cfg_.head_dim + i + 1] = float(std::sin(angle));
        }

    const size_t b = kBatch;
    x_.resize(b * cfg_.dim), norm_.resize(b * cfg_.dim), tmp_.resize(b * cfg_.dim);
    q_.resize(b * q_dim), att_.resize(b * q_dim);
    k_.resize(b * kv_dim), v_.resize(b * kv_dim);
    gate_.resize(b * cfg_.hidden), up_.resize(b * cfg_.hidden);
}

Model::~Model() {
    munmap(keys_, cache_bytes_);
    munmap(values_, cache_bytes_);
}

const float* Model::forward(const int* tokens, int n, Logits want) {
    if (n < 1) fail("empty input");
    if (n > context_ - pos_) fail("context is full");
    for (int i = 0; i < n; i++)
        if (tokens[i] < 0 || tokens[i] >= cfg_.vocab) fail("token id out of range");

    const Matrix& out = output_.data ? output_ : embed_;
    const size_t rows = want == Logits::All ? n : 1;
    if (logits_.size() < rows * cfg_.vocab) logits_.resize(rows * cfg_.vocab);

    for (int i = 0; i < n; i += kBatch) {
        const int m = std::min(kBatch, n - i);
        forward_batch(tokens + i, m);
        // The output layer is an eighth of the model: skip it for tokens nobody asked about.
        const int first = want == Logits::All ? 0 : i + m == n ? m - 1 : m;
        if (first == m) continue;
        pool_.parallel_for(m - first, [&](int t) {
            ops_.rms_norm(&x_[size_t(first + t) * cfg_.dim], output_norm_.data(), cfg_.dim, cfg_.norm_eps,
                          &norm_[size_t(t) * cfg_.dim]);
        });
        float* dst = logits_.data() + (want == Logits::All ? size_t(i) * cfg_.vocab : 0);
        mul_.run({{&out, dst}}, norm_.data(), m - first);
    }
    return logits_.data();
}

void Model::forward_batch(const int* tokens, int n) {
    for (int t = 0; t < n; t++) embed_.get_row(tokens[t], &x_[size_t(t) * cfg_.dim]);
    for (int l = 0; l < cfg_.layers; l++) {
        attention(l, n);
        feed_forward(l, n);
    }
    pos_ += n;
}

// x += attn_out * attention(norm(x))
void Model::attention(int l, int n) {
    const Layer& layer = layers_[l];
    const int hd = cfg_.head_dim, dim = cfg_.dim;
    const int q_dim = cfg_.heads * hd, kv_dim = cfg_.kv_heads * hd;

    pool_.parallel_for(n, [&](int t) {
        ops_.rms_norm(&x_[size_t(t) * dim], layer.attn_norm.data(), dim, cfg_.norm_eps, &norm_[size_t(t) * dim]);
    });
    mul_.run({{&layer.q, q_.data()}, {&layer.k, k_.data()}, {&layer.v, v_.data()}}, norm_.data(), n);

    // Rotate queries and keys by position, and append keys and values to the cache.
    pool_.parallel_for(n, [&](int t) {
        const float* angles = &rope_[size_t(pos_ + t) * hd];
        for (int h = 0; h < cfg_.heads; h++) ops_.rotate(&q_[size_t(t) * q_dim + h * hd], angles, hd);
        for (int h = 0; h < cfg_.kv_heads; h++) {
            float* key = cache(keys_, l, h, pos_ + t);
            std::memcpy(key, &k_[size_t(t) * kv_dim + h * hd], hd * sizeof(float));
            ops_.rotate(key, angles, hd);
            std::memcpy(cache(values_, l, h, pos_ + t), &v_[size_t(t) * kv_dim + h * hd], hd * sizeof(float));
        }
    });

    // Each token attends to itself and everything before it. Several query heads
    // share one key/value head (grouped-query attention).
    const int share = cfg_.heads / cfg_.kv_heads;
    const float scale = 1 / std::sqrt(float(hd));
    constexpr int kTokens = 16, kQueries = 4;  // tokens per task, tokens per kernel call
    const int groups = (n + kTokens - 1) / kTokens;
    pool_.parallel_for(cfg_.heads * groups, [&](int task) {
        thread_local std::vector<float> scores;
        const int h = task % cfg_.heads, first = task / cfg_.heads * kTokens;
        const float* keys = cache(keys_, l, h / share, 0);
        const float* values = cache(values_, l, h / share, 0);
        for (int t = first; t < std::min(n, first + kTokens); t += kQueries) {
            // Score a few tokens together against all the keys the last of them can
            // see, then give each token zero weight on anything after itself.
            const int m = std::min({kQueries, n - t, first + kTokens - t}), len = pos_ + t + m;
            if (int(scores.size()) < kQueries * len) scores.resize(size_t(kQueries) * context_);
            ops_.rows_dot(keys, len, hd, &q_[size_t(t) * q_dim + h * hd], q_dim, m, scores.data(), len);
            for (int k = 0; k < m; k++) {
                float* s = &scores[size_t(k) * len];
                const int visible = pos_ + t + k + 1;
                for (int i = 0; i < visible; i++) s[i] *= scale;
                ops_.softmax(s, visible);
                std::fill(s + visible, s + len, 0.0f);
            }
            ops_.rows_sum(values, len, hd, scores.data(), len, m, &att_[size_t(t) * q_dim + h * hd], q_dim);
        }
    });

    mul_.run({{&layer.attn_out, tmp_.data()}}, att_.data(), n);
    ops_.add(x_.data(), tmp_.data(), n * dim);
}

// x += down * (silu(gate * norm(x)) * (up * norm(x)))
void Model::feed_forward(int l, int n) {
    const Layer& layer = layers_[l];
    const int dim = cfg_.dim, hidden = cfg_.hidden;
    pool_.parallel_for(n, [&](int t) {
        ops_.rms_norm(&x_[size_t(t) * dim], layer.ffn_norm.data(), dim, cfg_.norm_eps, &norm_[size_t(t) * dim]);
    });
    mul_.run({{&layer.gate, gate_.data()}, {&layer.up, up_.data()}}, norm_.data(), n);
    pool_.parallel_for(n, [&](int t) {
        ops_.silu_mul(&gate_[size_t(t) * hidden], &up_[size_t(t) * hidden], hidden);
    });
    mul_.run({{&layer.down, tmp_.data()}}, gate_.data(), n);
    ops_.add(x_.data(), tmp_.data(), n * dim);
}
