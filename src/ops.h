// Vector operations used outside the big matrix multiplies: attention scores,
// softmax, SiLU, RMS norm, rotary embeddings. Each exists twice, as plain C++ and
// as NEON, so the fast version can always be checked against the simple one.
#pragma once

struct Ops {
    // Both take n contiguous rows of length d and work on m vectors at once, each
    // stored `ldv` or `ldo` floats after the previous one.
    // out[k][i] = dot(rows[i], v[k])
    void (*rows_dot)(const float* rows, int n, int d, const float* v, int ldv, int m, float* out, int ldo);
    // out[k] = sum over i of w[k][i] * rows[i]
    void (*rows_sum)(const float* rows, int n, int d, const float* w, int ldw, int m, float* out, int ldo);
    void (*softmax)(float* x, int n);
    // gate = silu(gate) * up, where silu(x) = x / (1 + exp(-x))
    void (*silu_mul)(float* gate, const float* up, int n);
    // out = x / rms(x) * weight
    void (*rms_norm)(const float* x, const float* weight, int n, float eps, float* out);
    // Rotates each pair (x[2i], x[2i+1]) by the angle with cosine cs[2i], sine cs[2i+1]
    void (*rotate)(float* x, const float* cs, int n);
    void (*add)(float* x, const float* y, int n);
};

extern const Ops scalar_ops;
extern const Ops neon_ops;
