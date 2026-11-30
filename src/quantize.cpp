#include "quantize.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

#include "gguf.h"

namespace {

// Matrices are quantized; norm vectors stay F32 because they are tiny and sensitive.
// The embedding table doubles as the output layer, where errors hit the scores
// directly, so 4-bit files keep it at 8 bits. llama.cpp makes the same choice.
DType target_type(const TensorInfo& t, DType type) {
    if (t.dims.size() < 2) return t.type;
    if (t.name == "token_embd.weight" || t.name == "output.weight") return DType::Q8_0;
    return type;
}

uint64_t align_up(uint64_t n, uint64_t a) { return (n + a - 1) / a * a; }

}  // namespace

void quantize_file(const std::string& input, const std::string& output, DType type) {
    const Gguf in(input);
    for (const auto& t : in.tensors())
        if (t.type != DType::F32 && t.type != DType::F16)
            throw std::runtime_error("input is already quantized; start from an f32 or f16 file");

    std::ofstream out(output, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + output);
    auto put = [&](const auto& v) { out.write(reinterpret_cast<const char*>(&v), sizeof v); };

    // Header and metadata are copied through, except for the file type tag.
    std::string meta(in.metadata_bytes());
    if (in.has("general.file_type")) {
        const uint32_t tag = type == DType::Q8_0 ? 7 : 2;  // llama.cpp's MOSTLY_Q8_0, MOSTLY_Q4_0
        std::memcpy(&meta[in.value_offset("general.file_type")], &tag, sizeof tag);
    }
    put(uint32_t(0x46554747));
    put(uint32_t(3));
    put(uint64_t(in.tensors().size()));
    put(in.metadata_count());
    out.write(meta.data(), std::streamsize(meta.size()));

    uint64_t offset = 0, before = 0, after = 0;
    for (const auto& t : in.tensors()) {
        const DType dst = target_type(t, type);
        put(uint64_t(t.name.size()));
        out.write(t.name.data(), std::streamsize(t.name.size()));
        put(uint32_t(t.dims.size()));
        for (const uint64_t d : t.dims) put(d);
        put(uint32_t(dst));
        put(offset);
        const uint64_t bytes = row_bytes(dst, t.cols()) * t.rows();
        offset += align_up(bytes, in.alignment());
        before += t.bytes(), after += bytes;
    }

    auto pad = [&] {
        while (uint64_t(out.tellp()) % in.alignment()) out.put(0);
    };
    pad();
    std::vector<float> row;
    std::vector<char> packed;
    for (const auto& t : in.tensors()) {
        const DType dst = target_type(t, type);
        const size_t src_stride = row_bytes(t.type, t.cols());
        row.resize(t.cols());
        packed.resize(row_bytes(dst, t.cols()));
        for (uint64_t r = 0; r < t.rows(); r++) {
            const uint8_t* src = t.data + r * src_stride;
            if (dst == t.type) {
                out.write(reinterpret_cast<const char*>(src), std::streamsize(src_stride));
                continue;
            }
            dequantize_row(t.type, src, row.data(), t.cols());
            if (dst == DType::Q8_0) quantize_row(row.data(), reinterpret_cast<BlockQ8*>(packed.data()), t.cols());
            else quantize_row(row.data(), reinterpret_cast<BlockQ4*>(packed.data()), t.cols());
            out.write(packed.data(), std::streamsize(packed.size()));
        }
        pad();
    }
    out.close();
    if (!out) throw std::runtime_error("failed writing " + output);
    std::printf("%s: %.0f MB -> %.0f MB\n", dtype_name(type), before / 1e6, after / 1e6);
}
