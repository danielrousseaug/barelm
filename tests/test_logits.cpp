// Compares next-token scores with float64 PyTorch, for every kernel, several thread
// counts, and with the prompt fed both all at once and one token at a time.
#include <algorithm>
#include <cmath>
#include <fstream>
#include <vector>

#include "check.h"
#include "model.h"

constexpr float kTolerance = 1e-4f;
// The first token of a sequence picks up activations hundreds of times larger than
// the rest, which costs float32 about a digit. PyTorch in float32 shows the same error.
constexpr float kFirstTokenTolerance = 1e-3f;

struct Case {
    std::vector<int> ids;
    std::vector<float> scores;
};

template <class T>
static void read(std::ifstream& in, T* p, size_t n) {
    in.read(reinterpret_cast<char*>(p), std::streamsize(n * sizeof(T)));
    CHECK(in, "truncated reference file");
}

int main(int argc, char** argv) {
    CHECK(argc == 4, "usage: test_logits MODEL REFERENCE scalar|neon|packed");
    std::ifstream in(argv[2], std::ios::binary);
    CHECK(in, "cannot open %s", argv[2]);
    int count, stride, vocab;
    read(in, &count, 1), read(in, &stride, 1), read(in, &vocab, 1);
    const int kept = (vocab + stride - 1) / stride;
    std::vector<Case> cases(count);
    for (Case& c : cases) {
        int n;
        read(in, &n, 1);
        c.ids.resize(n), c.scores.resize(size_t(n) * kept);
        read(in, c.ids.data(), c.ids.size());
        read(in, c.scores.data(), c.scores.size());
    }

    const Gguf file(argv[1]);
    const std::string name = argv[3];
    CHECK(name == "scalar" || name == "neon" || name == "packed", "unknown kernel %s", argv[3]);
    const Kernel kernel = name == "scalar" ? Kernel::Scalar : name == "neon" ? Kernel::Neon : Kernel::Packed;
    const bool slow = kernel == Kernel::Scalar;
    for (const int threads : {1, 4}) {
        if (slow && threads == 1) continue;
        Model model(file, {.threads = threads, .context = 512, .kernel = kernel});
        for (const bool stepwise : {false, true}) {
            if (stepwise && slow) continue;
            float worst = 0, worst_first = 0;
            size_t compared = 0;
            for (const Case& c : cases) {
                model.rewind();
                const int n = int(c.ids.size());
                const float* all = stepwise ? nullptr : model.forward(c.ids.data(), n, Model::Logits::All);
                for (int t = 0; t < n; t++) {
                    const float* got = stepwise ? model.forward(&c.ids[t], 1) : all + size_t(t) * vocab;
                    for (int k = 0; k < kept; k++) {
                        const float diff = std::fabs(got[k * stride] - c.scores[size_t(t) * kept + k]);
                        CHECK(std::isfinite(diff), "non-finite score at token %d", t);
                        float& w = t ? worst : worst_first;
                        w = std::max(w, diff);
                    }
                    compared += kept;
                }
            }
            std::printf("logits  %-6s  %d thread%s  %-14s  %zu scores, max error %.1e (first token %.1e)\n", argv[3], threads,
                        threads > 1 ? "s" : " ", stepwise ? "token by token" : "batched", compared, worst, worst_first);
            CHECK(worst < kTolerance && worst_first < kFirstTokenTolerance, "scores differ from PyTorch");
        }
    }
}
