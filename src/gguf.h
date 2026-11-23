// Reader for GGUF, llama.cpp's model file format.
//
//   magic "GGUF" | version | tensor count | metadata count
//   metadata:  key, type, value
//   tensors:   name, dimensions, type, offset into the data section
//   padding to the alignment, then the raw tensor data
//
// The file is memory-mapped: opening a model reads only the header, and weights
// are paged in when first used.
#pragma once
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "quant.h"

struct TensorInfo {
    std::string name;
    std::vector<uint64_t> dims;  // dims[0] is the row length (innermost dimension)
    DType type;
    uint64_t offset;  // from the start of the data section
    const uint8_t* data;

    uint64_t cols() const { return dims[0]; }
    uint64_t rows() const;
    size_t bytes() const { return row_bytes(type, cols()) * rows(); }
};

class Gguf {
  public:
    explicit Gguf(const std::string& path);
    ~Gguf();
    Gguf(const Gguf&) = delete;
    Gguf& operator=(const Gguf&) = delete;

    // Metadata. The one-argument forms throw if the key is missing.
    bool has(const std::string& key) const { return meta_.count(key) > 0; }
    uint64_t get_uint(const std::string& key) const;
    uint64_t get_uint(const std::string& key, uint64_t fallback) const;
    double get_float(const std::string& key) const;
    double get_float(const std::string& key, double fallback) const;
    const std::string& get_string(const std::string& key) const;
    const std::vector<std::string>& get_strings(const std::string& key) const;
    const std::vector<int64_t>& get_ints(const std::string& key) const;

    const TensorInfo& tensor(const std::string& name) const;
    const TensorInfo* find_tensor(const std::string& name) const;
    const std::vector<TensorInfo>& tensors() const { return tensors_; }

    // Raw access for the quantizer, which copies the metadata through unchanged.
    std::string_view metadata_bytes() const;
    uint64_t metadata_count() const { return n_meta_; }
    size_t value_offset(const std::string& key) const;  // within metadata_bytes()
    uint64_t alignment() const { return alignment_; }

  private:
    struct Value {
        uint32_t type = 0;
        size_t offset = 0;
        uint64_t u = 0;
        double f = 0;
        std::string s;
        std::vector<std::string> strings;
        std::vector<int64_t> ints;
    };
    struct Cursor;
    void parse();
    static void read_scalar(Cursor& c, uint32_t type, Value& v);
    const Value& value(const std::string& key) const;

    const uint8_t* base_ = nullptr;
    size_t size_ = 0;
    size_t meta_begin_ = 0, meta_end_ = 0;
    uint64_t n_meta_ = 0, alignment_ = 32;
    std::unordered_map<std::string, Value> meta_;
    std::vector<TensorInfo> tensors_;
    std::unordered_map<std::string, size_t> index_;
};
