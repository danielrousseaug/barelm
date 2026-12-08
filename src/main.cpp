#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <random>
#include <stdexcept>

#include "model.h"
#include "perplexity.h"
#include "quantize.h"
#include "sampler.h"
#include "tokenizer.h"

namespace {

const char* kUsage = R"(barelm: a small CPU inference engine for Llama-style models

  barelm run        -m MODEL -p TEXT [-n 256] [--chat] [--temp 0] [--top-p 0.95] [--seed 1]
  barelm bench      -m MODEL [-p 512] [-n 128] [-r 5] [--json]
  barelm perplexity -m MODEL -f FILE [--chunks 0]
  barelm tokenize   -m MODEL -f FILE
  barelm quantize   INPUT OUTPUT q8_0|q4_0

common options
  -t N              threads (default 4; use the number of performance cores)
  -c N              context length in tokens (default 2048)
  --kernel NAME     packed (default), neon or scalar
)";

using Clock = std::chrono::steady_clock;
double seconds_since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

// Options after the command name: "--flag value", or a bare "--flag" for switches.
class Args {
  public:
    Args(int argc, char** argv, int first) {
        for (int i = first; i < argc; i++) {
            const std::string a = argv[i];
            if (a.empty() || a[0] != '-') positional.push_back(a);
            else if (a == "--chat" || a == "--json") values_[a] = "1";
            else if (i + 1 < argc) values_[a] = argv[++i];
            else throw std::runtime_error(a + " needs a value");
        }
    }
    bool has(const std::string& k) { return used_[k] = true, values_.count(k) > 0; }
    std::string str(const std::string& k) {
        if (!has(k)) throw std::runtime_error("missing option " + k);
        return values_[k];
    }
    std::string str(const std::string& k, const std::string& fallback) { return has(k) ? values_[k] : fallback; }
    double num(const std::string& k, double fallback) {
        if (!has(k)) return fallback;
        size_t end = 0;
        double v = 0;
        try {
            v = std::stod(values_[k], &end);
        } catch (const std::exception&) {
        }
        if (!end || end != values_[k].size()) throw std::runtime_error(k + " needs a number");
        return v;
    }
    // Catches typos, which would otherwise silently run with defaults.
    void reject_unknown() {
        for (const auto& [k, v] : values_)
            if (!used_.count(k)) throw std::runtime_error("unknown option " + k);
    }

    std::vector<std::string> positional;

  private:
    std::map<std::string, std::string> values_;
    std::map<std::string, bool> used_;
};

Options model_options(Args& args) {
    Options o;
    o.threads = int(args.num("-t", o.threads));
    o.context = int(args.num("-c", o.context));
    if (o.threads < 1 || o.context < 1) throw std::runtime_error("-t and -c must be at least 1");
    const std::string k = args.str("--kernel", "packed");
    if (k == "scalar") o.kernel = Kernel::Scalar;
    else if (k == "neon") o.kernel = Kernel::Neon;
    else if (k != "packed") throw std::runtime_error("unknown kernel " + k);
    return o;
}

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    return {std::istreambuf_iterator<char>(in), {}};
}

int cmd_run(Args& args) {
    const auto start = Clock::now();
    const std::string path = args.str("-m");
    std::string prompt = args.str("-p");
    const bool chat = args.has("--chat");
    const int limit = int(args.num("-n", 256));
    Sampler sampler(float(args.num("--temp", 0)), float(args.num("--top-p", 0.95)), uint64_t(args.num("--seed", 1)));
    const Options options = model_options(args);
    args.reject_unknown();

    Gguf file(path);
    Tokenizer tok(file);
    Model model(file, options);

    std::vector<int> tokens;
    if (chat) {
        auto append = [&](const std::vector<int>& t) { tokens.insert(tokens.end(), t.begin(), t.end()); };
        append(tok.encode("<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging "
                          "Face<|im_end|>\n<|im_start|>user\n", true));
        append(tok.encode(prompt));  // as plain text: a prompt cannot forge control tokens
        append(tok.encode("<|im_end|>\n<|im_start|>assistant\n", true));
    } else {
        tokens = tok.encode(prompt);
    }
    if (tokens.empty()) throw std::runtime_error("empty prompt");
    const double load = seconds_since(start);

    const auto prompt_start = Clock::now();
    const float* logits = model.forward(tokens.data(), int(tokens.size()));
    const double prompt_time = seconds_since(prompt_start);

    if (!chat) std::fwrite(prompt.data(), 1, prompt.size(), stdout);
    const auto gen_start = Clock::now();
    int generated = 0;
    for (; generated < limit; generated++) {
        const int next = sampler.pick(logits, model.config().vocab);
        if (next == tok.eos() || next == 0) break;  // <|im_end|> or <|endoftext|>
        const std::string& s = tok.piece(next);
        std::fwrite(s.data(), 1, s.size(), stdout);
        std::fflush(stdout);
        if (model.position() == model.context()) break;
        logits = model.forward(&next, 1);
    }
    const double gen_time = seconds_since(gen_start);
    std::printf("\n");
    std::fprintf(stderr, "\nload %.0f ms | prompt %zu tokens, %.0f tok/s | generated %d tokens, %.0f tok/s\n",
                 load * 1e3, tokens.size(), tokens.size() / prompt_time, generated, generated / gen_time);
    return 0;
}

// Same procedure as llama-bench: random prompt tokens processed as one batch, then
// generation one token at a time from an empty context, after a warm-up.
int cmd_bench(Args& args) {
    const std::string path = args.str("-m");
    const int n_prompt = int(args.num("-p", 512)), n_gen = int(args.num("-n", 128)), reps = int(args.num("-r", 5));
    const bool json = args.has("--json");
    Options options = model_options(args);
    args.reject_unknown();
    options.context = std::max({n_prompt, n_gen, 1});

    Gguf file(path);
    Model model(file, options);
    std::mt19937 rng(1);
    std::vector<int> tokens(options.context);
    for (int& t : tokens) t = int(rng() % model.config().vocab);

    auto measure = [&](int n, bool one_at_a_time) {
        std::vector<double> rates;
        if (!n) return rates;
        for (int r = -1; r < reps; r++) {  // r == -1 is the warm-up
            model.rewind();
            const int count = r < 0 && one_at_a_time ? 1 : n;
            const auto t0 = Clock::now();
            if (one_at_a_time)
                for (int i = 0; i < count; i++) model.forward(&tokens[i], 1);
            else model.forward(tokens.data(), count);
            if (r >= 0) rates.push_back(count / seconds_since(t0));
        }
        return rates;
    };
    const auto prompt = measure(n_prompt, false), gen = measure(n_gen, true);

    auto print = [&](const char* name, const std::vector<double>& v) {
        if (v.empty() && !json) return;
        std::printf(json ? "\"%s\": [" : "%-9s", name);
        for (size_t i = 0; i < v.size(); i++) std::printf(json ? "%s%.3f" : "%s%.1f", i ? (json ? ", " : "  ") : "", v[i]);
        std::printf(json ? "]" : "  tok/s\n");
    };
    if (json) std::printf("{");
    print("prompt", prompt);
    if (json) std::printf(", ");
    print("generate", gen);
    if (json) std::printf("}\n");
    return 0;
}

int cmd_perplexity(Args& args) {
    const std::string path = args.str("-m"), text_path = args.str("-f");
    const int max_chunks = int(args.num("--chunks", 0));
    Options options = model_options(args);
    args.reject_unknown();
    options.context = kPerplexityWindow;

    Gguf file(path);
    Tokenizer tok(file);
    Model model(file, options);
    const auto tokens = tok.encode(read_file(text_path));
    const auto r = perplexity(model, tokens, max_chunks);
    std::printf("perplexity %.4f over %d chunks\n", r.value, r.chunks);
    return 0;
}

int cmd_tokenize(Args& args) {
    const std::string path = args.str("-m"), text_path = args.str("-f");
    args.reject_unknown();
    Gguf file(path);
    for (const int id : Tokenizer(file).encode(read_file(text_path))) std::printf("%d\n", id);
    return 0;
}

int cmd_quantize(Args& args) {
    args.reject_unknown();
    if (args.positional.size() != 3) throw std::runtime_error("usage: barelm quantize INPUT OUTPUT q8_0|q4_0");
    const std::string& type = args.positional[2];
    if (type != "q8_0" && type != "q4_0") throw std::runtime_error("unknown type " + type);
    quantize_file(args.positional[0], args.positional[1], type == "q8_0" ? DType::Q8_0 : DType::Q4_0);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string cmd = argc > 1 ? argv[1] : "";
    try {
        if (cmd.empty() || cmd == "-h" || cmd == "--help" || cmd == "help") return std::fputs(kUsage, stdout), 0;
        Args args(argc, argv, 2);
        if (cmd != "quantize" && !args.positional.empty())
            throw std::runtime_error("unexpected argument " + args.positional[0]);
        if (cmd == "run") return cmd_run(args);
        if (cmd == "bench") return cmd_bench(args);
        if (cmd == "perplexity") return cmd_perplexity(args);
        if (cmd == "tokenize") return cmd_tokenize(args);
        if (cmd == "quantize") return cmd_quantize(args);
        throw std::runtime_error("unknown command " + cmd + " (try --help)");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
