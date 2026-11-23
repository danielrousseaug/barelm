#include "gguf.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstring>
#include <stdexcept>

namespace {
enum : uint32_t { U8, I8, U16, I16, U32, I32, F32, BOOL, STRING, ARRAY, U64, I64, F64 };

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("gguf: " + what); }
}  // namespace

// Bounds-checked reads: a truncated or corrupt file throws instead of crashing.
struct Gguf::Cursor {
    const uint8_t* base;
    size_t size, pos = 0;

    void need(uint64_t n) const {
        if (n > size - pos) fail("unexpected end of file");
    }
    template <class T>
    T read() {
        need(sizeof(T));
        T v;
        std::memcpy(&v, base + pos, sizeof(T));
        pos += sizeof(T);
        return v;
    }
    std::string str() {
        const auto n = read<uint64_t>();
        need(n);
        std::string s(reinterpret_cast<const char*>(base + pos), n);
        pos += n;
        return s;
    }
};

uint64_t TensorInfo::rows() const {
    uint64_t r = 1;
    for (size_t i = 1; i < dims.size(); i++) r *= dims[i];
    return r;
}

Gguf::Gguf(const std::string& path) {
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) fail("cannot open " + path);
    struct stat st {};
    fstat(fd, &st);
    size_ = size_t(st.st_size);
    void* p = size_ ? mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0) : MAP_FAILED;
    close(fd);
    if (p == MAP_FAILED) fail("cannot map " + path);
    base_ = static_cast<const uint8_t*>(p);
    try {
        parse();
    } catch (...) {
        munmap(p, size_);
        throw;
    }
}

Gguf::~Gguf() { munmap(const_cast<uint8_t*>(base_), size_); }

void Gguf::read_scalar(Cursor& c, uint32_t type, Value& v) {
    auto integer = [&](auto x) { v.u = uint64_t(x), v.f = double(x); };
    switch (type) {
        case U8: case BOOL: return integer(c.read<uint8_t>());
        case I8: return integer(c.read<int8_t>());
        case U16: return integer(c.read<uint16_t>());
        case I16: return integer(c.read<int16_t>());
        case U32: return integer(c.read<uint32_t>());
        case I32: return integer(c.read<int32_t>());
        case U64: return integer(c.read<uint64_t>());
        case I64: return integer(c.read<int64_t>());
        case F32: v.f = c.read<float>(); return;
        case F64: v.f = c.read<double>(); return;
        case STRING: v.s = c.str(); return;
    }
    fail("bad metadata type " + std::to_string(type));
}

void Gguf::parse() {
    Cursor c{base_, size_};
    if (c.read<uint32_t>() != 0x46554747) fail("not a GGUF file");
    const auto version = c.read<uint32_t>();
    if (version != 2 && version != 3) fail("unsupported version " + std::to_string(version));
    const auto n_tensors = c.read<uint64_t>();
    n_meta_ = c.read<uint64_t>();

    meta_begin_ = c.pos;
    for (uint64_t i = 0; i < n_meta_; i++) {
        std::string key = c.str();
        Value v;
        v.type = c.read<uint32_t>();
        v.offset = c.pos - meta_begin_;
        if (v.type == ARRAY) {
            const auto elem = c.read<uint32_t>();
            const auto n = c.read<uint64_t>();
            c.need(n);  // every element is at least one byte
            Value e;
            for (uint64_t j = 0; j < n; j++) {
                read_scalar(c, elem, e);
                if (elem == STRING) v.strings.push_back(std::move(e.s));
                else if (elem != F32 && elem != F64) v.ints.push_back(int64_t(e.u));
            }
        } else {
            read_scalar(c, v.type, v);
        }
        meta_.emplace(std::move(key), std::move(v));
    }
    meta_end_ = c.pos;
    alignment_ = get_uint("general.alignment", 32);
    if (!alignment_ || alignment_ & (alignment_ - 1)) fail("alignment is not a power of two");

    for (uint64_t i = 0; i < n_tensors; i++) {
        TensorInfo t;
        t.name = c.str();
        const auto nd = c.read<uint32_t>();
        if (nd < 1 || nd > 4) fail("bad rank for " + t.name);
        uint64_t elements = 1;
        for (uint32_t d = 0; d < nd; d++) {
            t.dims.push_back(c.read<uint64_t>());
            if (!t.dims[d] || __builtin_mul_overflow(elements, t.dims[d], &elements) || elements > size_ * 8)
                fail("bad shape for " + t.name);
        }
        t.type = DType(c.read<uint32_t>());
        t.offset = c.read<uint64_t>();
        index_[t.name] = tensors_.size();
        tensors_.push_back(std::move(t));
    }

    const size_t data = (c.pos + alignment_ - 1) & ~(alignment_ - 1);
    for (auto& t : tensors_) {
        if (data > size_ || t.offset > size_ - data || t.bytes() > size_ - data - t.offset)
            fail(t.name + " extends past the end of the file");
        if (t.offset % alignment_) fail(t.name + " is misaligned");
        t.data = base_ + data + t.offset;
    }
}

const Gguf::Value& Gguf::value(const std::string& key) const {
    const auto it = meta_.find(key);
    if (it == meta_.end()) fail("missing metadata key " + key);
    return it->second;
}

uint64_t Gguf::get_uint(const std::string& k) const { return value(k).u; }
uint64_t Gguf::get_uint(const std::string& k, uint64_t d) const { return has(k) ? value(k).u : d; }
double Gguf::get_float(const std::string& k) const { return value(k).f; }
double Gguf::get_float(const std::string& k, double d) const { return has(k) ? value(k).f : d; }
const std::string& Gguf::get_string(const std::string& k) const { return value(k).s; }
const std::vector<std::string>& Gguf::get_strings(const std::string& k) const { return value(k).strings; }
const std::vector<int64_t>& Gguf::get_ints(const std::string& k) const { return value(k).ints; }

const TensorInfo* Gguf::find_tensor(const std::string& name) const {
    const auto it = index_.find(name);
    return it == index_.end() ? nullptr : &tensors_[it->second];
}

const TensorInfo& Gguf::tensor(const std::string& name) const {
    if (auto* t = find_tensor(name)) return *t;
    fail("missing tensor " + name);
}

std::string_view Gguf::metadata_bytes() const {
    return {reinterpret_cast<const char*>(base_ + meta_begin_), meta_end_ - meta_begin_};
}
size_t Gguf::value_offset(const std::string& key) const { return value(key).offset; }
