// Decodes blocks of the column codecs ALP and T64, as ClickHouse stores them.
// tensor_engine_cpu::codec is the reference and describes the format.
//
// codec_split walks over the headers of a block with one thread, and splits
// the block in parts. codec_decode decodes a part with a block of threads.
// Nothing is read or written outside of the block and its output, except for
// the rest of an aligned word, whatever the block holds.
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace {

constexpr uint8_t alp_method = 0x9c;
constexpr uint8_t t64_method = 0x93;
constexpr size_t vector_values = 1024;
constexpr size_t matrix_values = 64;
// A part has at least so many bytes of output, except for the last one of a
// block: PART_OUTPUT_BYTES in codec.rs.
constexpr size_t part_output_bytes = 4096;
constexpr size_t max_dictionary = 8;

__constant__ const double powers[19] = {1e0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,  1e8, 1e9,
                                        1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18};
__constant__ const double inverse_powers[19] = {1e0,   1e-1,  1e-2,  1e-3,  1e-4,  1e-5,  1e-6,
                                                1e-7,  1e-8,  1e-9,  1e-10, 1e-11, 1e-12, 1e-13,
                                                1e-14, 1e-15, 1e-16, 1e-17, 1e-18};

// codec::Block in codec.rs.
struct Block {
    const char *from;
    uint64_t bytes;
    char *to;
    uint64_t output_bytes;
    // Of the parts of all blocks, where those of this one start.
    uint64_t first_part;
    // What the values are read as.
    uint32_t width;
    uint32_t category; // 0 unsigned, 1 floating point, 2 signed
};

// T64_LAYOUTS in tensor-engine-core: for each type number of T64 the bytes of a
// value, and the highest bit if it has a sign. 0 if there is no such type.
struct Layouts {
    uint8_t of[64];
};

enum class Kind : uint8_t {
    None = 0, // the block has fewer parts, or is corrupted
    Raw,
    Decimal,
    Split,
    Range, // T64 without the high bits
    Mask,  // T64 without the bits of a mask
};

// PART_BYTES in codec.rs.
struct Part {
    const char *from;
    char *to;
    // Of Decimal, the base in first_common.
    uint64_t first_common, second_common;
    uint64_t first_mask, second_mask;
    // Of T64, set in the values of the second group. 0 if there is one group.
    uint64_t flag;
    // Of Split.
    const char *dictionary;
    uint32_t block;
    uint16_t values;
    uint16_t exceptions;
    Kind kind;
    uint8_t width;
    uint8_t bits;
    uint8_t exponent;
    uint8_t fraction;
    uint8_t entries;
    // Of T64, the lowest bytes that are stored as they are.
    uint8_t whole_bytes;
};
static_assert(sizeof(Part) == 80);

// Reads a little-endian value of any alignment, by the aligned words it is in.
template <typename T> __device__ T load(const char *from) {
    const auto address = reinterpret_cast<uintptr_t>(from);
    const auto *words = reinterpret_cast<const uint64_t *>(address & ~uintptr_t{7});
    const unsigned skipped = address & 7;
    uint64_t value = words[0] >> (skipped * CHAR_BIT);
    if (skipped + sizeof(T) > sizeof(uint64_t))
        value |= words[1] << ((sizeof(uint64_t) - skipped) * CHAR_BIT);
    return static_cast<T>(value);
}

__device__ uint8_t byte_at(const char *from) { return *reinterpret_cast<const uint8_t *>(from); }

__device__ uint64_t load(const char *from, unsigned width) {
    switch (width) {
    case 1: return byte_at(from);
    case 2: return load<uint16_t>(from);
    case 4: return load<uint32_t>(from);
    default: return load<uint64_t>(from);
    }
}

// The blocks before may have any size, so the output may be not aligned.
template <typename T> __device__ void store(char *to, uint64_t value) {
    if (reinterpret_cast<uintptr_t>(to) % sizeof(T) == 0)
        *reinterpret_cast<T *>(to) = static_cast<T>(value);
    else
        for (size_t i = 0; i < sizeof(T); ++i)
            to[i] = static_cast<char>(value >> (i * CHAR_BIT));
}

__device__ uint64_t low_bits(unsigned bits) {
    return bits == 0 ? 0 : ~uint64_t{0} >> (64 - bits);
}

__device__ size_t packed_bytes(size_t bits) { return vector_values / CHAR_BIT * bits; }

__device__ unsigned index_bits(unsigned entries) { return 32 - __clz(entries - 1); }

// See Packed::get.
template <typename T> __device__ uint64_t unpack(const char *packed, unsigned bits, size_t index) {
    constexpr unsigned word_bits = sizeof(T) * CHAR_BIT;
    constexpr size_t lanes = vector_values / word_bits;
    if (bits == 0)
        return 0;
    const size_t bit = index / lanes * bits;
    const size_t word = bit / word_bits;
    const unsigned shift = bit % word_bits;
    auto word_at = [&](size_t number) {
        return static_cast<uint64_t>(load<T>(packed + (number * lanes + index % lanes) * sizeof(T)));
    };
    uint64_t value = word_at(word) >> shift;
    if (shift + bits > word_bits)
        value |= word_at(word + 1) << (word_bits - shift);
    return value & low_bits(bits);
}

struct Reader {
    const char *from;
    const char *end;

    __device__ size_t left() const { return end - from; }

    template <typename T> __device__ T read() {
        const T value = load<T>(from);
        from += sizeof(T);
        return value;
    }
};

__device__ bool split_alp(Reader in, const Block &block, Part part, Part *parts) {
    if (in.left() < 4)
        return false;
    const auto meta = in.read<uint8_t>();
    part.width = in.read<uint8_t>();
    if ((meta & ~0x10) != 1 || (part.width != 4 && part.width != 8) ||
        in.read<uint16_t>() != vector_values || block.output_bytes % part.width != 0)
        return false;
    if (part.width != block.width || block.category != 1)
        return false;

    const bool is_split = meta & 0x10;
    if (is_split) {
        if (in.left() < 2)
            return false;
        const auto left_bits = in.read<uint8_t>();
        part.entries = in.read<uint8_t>();
        if (left_bits == 0 || left_bits > 16 || part.entries == 0 || part.entries > max_dictionary ||
            in.left() < part.entries * sizeof(uint16_t))
            return false;
        part.dictionary = in.from;
        for (unsigned i = 0; i < part.entries; ++i)
            if (in.read<uint16_t>() >> left_bits)
                return false;
        part.bits = part.width * CHAR_BIT - left_bits;
    }

    const unsigned exponents = part.width == 4 ? 10 : 19;
    for (size_t values = block.output_bytes / part.width; values != 0; values -= part.values) {
        part.values = values < vector_values ? values : vector_values;
        part.exceptions = 0;
        part.kind = Kind::Raw;
        size_t bytes = size_t{part.values} * part.width;
        if (is_split) {
            if (in.left() < 2)
                return false;
            const auto exceptions = in.read<uint16_t>();
            if (exceptions != 0xffff) {
                part.kind = Kind::Split;
                part.exceptions = exceptions;
                bytes = packed_bytes(index_bits(part.entries)) + packed_bytes(part.bits);
            }
        } else {
            if (in.left() < 1)
                return false;
            part.exponent = in.read<uint8_t>();
            if (part.exponent != 0xff) {
                if (in.left() < 12)
                    return false;
                part.kind = Kind::Decimal;
                part.fraction = in.read<uint8_t>();
                part.exceptions = in.read<uint16_t>();
                part.bits = in.read<uint8_t>();
                part.first_common = in.read<uint64_t>();
                if (part.exponent >= exponents || part.fraction >= exponents || part.bits > 64)
                    return false;
                bytes = packed_bytes(part.bits);
            }
        }
        bytes += part.exceptions * (sizeof(uint16_t) + part.width);
        if (in.left() < bytes)
            return false;
        part.from = in.from;
        in.from += bytes;
        *parts++ = part;
        if (part.to) part.to += size_t{part.values} * part.width;
    }
    return in.left() == 0;
}

__device__ bool split_t64(Reader in, const Block &block, const Layouts &layouts, Part part,
                          Part *parts) {
    if (in.left() < 1)
        return false;
    const auto cookie = in.read<uint8_t>();
    const uint8_t layout = layouts.of[cookie & 0x3f];
    const bool is_signed = layout & 0x80;
    part.width = layout & 0x7f;
    if (part.width == 0 || part.width != block.width || block.category == 1)
        return false;

    const size_t prefix = block.output_bytes % part.width;
    if (in.left() < prefix)
        return false;
    if (part.to) {
        for (size_t i = 0; i < prefix; ++i) *part.to++ = *in.from++;
    } else {
        in.from += prefix;
    }
    size_t values = (block.output_bytes - prefix) / part.width;
    if (values == 0)
        return in.left() == 0;

    const unsigned width_bits = part.width * CHAR_BIT;
    if (cookie & 0x40) {
        if (in.left() < 4u * part.width)
            return false;
        uint64_t header[4];
        for (auto &number : header) {
            number = load(in.from, part.width);
            in.from += part.width;
        }
        part.kind = Kind::Mask;
        part.first_mask = header[0];
        part.second_mask = header[1];
        part.first_common = header[2];
        part.second_common = header[3];
        const int first = __popcll(header[0]), second = __popcll(header[1]);
        part.bits = first > second ? first : second;
        if (is_signed && (header[1] | header[3]) && part.bits < width_bits)
            part.flag = uint64_t{1} << part.bits++;
    } else {
        if (in.left() < 16)
            return false;
        const auto min = in.read<uint64_t>();
        const auto max = in.read<uint64_t>();
        part.kind = Kind::Range;
        const bool crosses_zero =
            is_signed && static_cast<int64_t>(min) < 0 && static_cast<int64_t>(max) >= 0;
        const uint64_t differ = crosses_zero ? (max > ~min ? max : ~min) : min ^ max;
        part.bits = 64 - __clzll(differ) + crosses_zero;
        if (part.bits > width_bits)
            return false;
        const uint64_t high = ~low_bits(part.bits);
        part.first_common = min & high;
        if (crosses_zero && part.bits < 64) {
            part.flag = uint64_t{1} << (part.bits - 1);
            part.first_common = max & high;
            part.second_common = min & high;
        }
    }
    part.whole_bytes = cookie & 0x80 ? 0 : part.bits / CHAR_BIT;

    const size_t matrix_bytes = size_t{8} * part.bits;
    if (in.left() != (values + matrix_values - 1) / matrix_values * matrix_bytes)
        return false;
    const size_t part_values = part_output_bytes / part.width;
    for (; values != 0; values -= part.values) {
        part.values = values < part_values ? values : part_values;
        part.from = in.from;
        *parts++ = part;
        in.from += part_values / matrix_values * matrix_bytes;
        if (part.to) part.to += part_output_bytes;
    }
    return true;
}

__device__ bool split(const Block &block, const Layouts &layouts, uint32_t index, Part *parts) {
    Reader in{block.from, block.from + block.bytes};
    if (in.left() < 9)
        return false;
    const auto method = in.read<uint8_t>();
    if (in.read<uint32_t>() != block.bytes || in.read<uint32_t>() != block.output_bytes)
        return false;
    Part part{};
    part.block = index;
    part.to = block.to;
    switch (method) {
    case alp_method: return split_alp(in, block, part, parts);
    case t64_method: return split_t64(in, block, layouts, part, parts);
    default: return false;
    }
}

// Moves the lowest bits of `value` to the bits set in `mask`, in order.
__device__ uint64_t deposit(uint64_t value, uint64_t mask) {
    uint64_t result = 0;
    for (; mask != 0; mask &= mask - 1, value >>= 1)
        if (value & 1)
            result |= mask & -mask;
    return result;
}

__device__ uint64_t t64_value(const Part &part, size_t index) {
    const char *matrix = part.from + index / matrix_values * 8 * part.bits;
    const unsigned column = index % matrix_values;
    uint64_t stored = 0;
    for (unsigned i = 0; i < part.whole_bytes; ++i)
        stored |= uint64_t{byte_at(matrix + matrix_values * i + column)} << (CHAR_BIT * i);
    for (unsigned bit = CHAR_BIT * part.whole_bytes; bit < part.bits; ++bit)
        stored |= uint64_t{byte_at(matrix + 8 * bit + column / 8) >> (column % 8) & 1u} << bit;

    const bool is_second = stored & part.flag;
    const uint64_t common = is_second ? part.second_common : part.first_common;
    if (part.kind == Kind::Range)
        return stored | common;
    return deposit(stored & ~part.flag, is_second ? part.second_mask : part.first_mask) | common;
}

template <typename Float> __device__ uint64_t decimal_value(const Part &part, size_t index) {
    const uint64_t integer = unpack<uint64_t>(part.from, part.bits, index) + part.first_common;
    // Two products, as the encoder checks them, for the same bits.
    const double scaled = static_cast<double>(static_cast<int64_t>(integer)) * powers[part.fraction];
    const double decoded = scaled * inverse_powers[part.exponent];
    if constexpr (sizeof(Float) == sizeof(float))
        return __float_as_uint(static_cast<float>(decoded));
    else
        return __double_as_longlong(decoded);
}

// Stores value_at(index) for every value. False if one of them is corrupted.
template <typename T, typename Value> __device__ bool fill(const Part &part, Value value_at) {
    bool is_correct = true;
    for (size_t i = threadIdx.x; i < part.values; i += blockDim.x) {
        uint64_t value = 0;
        is_correct &= value_at(i, value);
        store<T>(part.to + i * sizeof(T), value);
    }
    return is_correct;
}

template <typename T, typename Float> __device__ bool decode_floats(const Part &part) {
    size_t bytes = 0;
    bool is_correct = true;
    if (part.kind == Kind::Raw) {
        return fill<T>(part, [&](size_t i, uint64_t &value) {
            value = load<T>(part.from + i * sizeof(T));
            return true;
        });
    } else if (part.kind == Kind::Decimal) {
        bytes = packed_bytes(part.bits);
        fill<T>(part, [&](size_t i, uint64_t &value) {
            value = decimal_value<Float>(part, i);
            return true;
        });
    } else {
        const unsigned bits = index_bits(part.entries);
        const char *right = part.from + packed_bytes(bits);
        bytes = packed_bytes(bits) + packed_bytes(part.bits);
        is_correct = fill<T>(part, [&](size_t i, uint64_t &value) {
            const uint64_t entry = unpack<uint16_t>(part.from, bits, i);
            if (entry >= part.entries)
                return false;
            value = uint64_t{load<uint16_t>(part.dictionary + entry * sizeof(uint16_t))} << part.bits;
            value |= unpack<T>(right, part.bits, i);
            return true;
        });
    }
    if (part.exceptions == 0)
        return is_correct;

    // The exceptions go over what was decoded in their place.
    __syncthreads();
    const char *exceptions = part.from + bytes;
    for (size_t i = threadIdx.x; i < part.exceptions; i += blockDim.x) {
        const char *exception = exceptions + i * (sizeof(uint16_t) + sizeof(T));
        const size_t position = load<uint16_t>(exception);
        if (position < part.values)
            store<T>(part.to + position * sizeof(T), load<T>(exception + sizeof(uint16_t)));
        else
            is_correct = false;
    }
    return is_correct;
}

template <typename T> __device__ void decode_integers(const Part &part) {
    fill<T>(part, [&](size_t i, uint64_t &value) {
        value = t64_value(part, i);
        return true;
    });
}

} // namespace

// A thread for each block. failures[i] is 1 if the block i is corrupted.
extern "C" __global__ void codec_split(const Block *blocks, uint32_t count, Part *parts,
                                       uint32_t *failures, Layouts layouts) {
    const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count)
        failures[index] = split(blocks[index], layouts, index, parts + blocks[index].first_part) ? 0 : 1;
}

// A block of threads for each part.
extern "C" __global__ void codec_decode(const Part *parts, uint32_t *failures) {
    const Part part = parts[blockIdx.x];
    if (!part.to) return;
    bool is_correct = true;
    switch (part.kind) {
    case Kind::None:
        break;
    case Kind::Raw:
    case Kind::Decimal:
    case Kind::Split:
        is_correct = part.width == 4 ? decode_floats<uint32_t, float>(part)
                                     : decode_floats<uint64_t, double>(part);
        break;
    case Kind::Range:
    case Kind::Mask:
        switch (part.width) {
        case 1: decode_integers<uint8_t>(part); break;
        case 2: decode_integers<uint16_t>(part); break;
        case 4: decode_integers<uint32_t>(part); break;
        default: decode_integers<uint64_t>(part);
        }
    }
    if (!is_correct)
        failures[part.block] = 1;
}

// The first two fields hold sortable keys until the final merge.
// Unsigned comparison keeps all 64 integer bits, including UInt64::MAX.
namespace {
struct Summary {
    uint64_t lo, hi, valid, nonzero;

    __device__ void add(uint64_t key, uint64_t count, uint64_t nz, uint64_t upper) {
        if (!count) return;
        if (!valid || key < lo) lo = key;
        if (!valid || upper > hi) hi = upper;
        valid += count;
        nonzero += nz;
    }

    __device__ void consume(uint64_t bits, const Block &b) {
        const uint64_t mask = low_bits(b.width * 8);
        const uint64_t sign = uint64_t{1} << (b.width * 8 - 1);
        bits &= mask;
        uint64_t key = bits, magnitude = bits;
        if (b.category == 1) {
            magnitude &= ~sign;
            if (magnitude > (b.width == 4 ? 0x7f800000ULL : 0x7ff0000000000000ULL)) return;
            key ^= bits & sign ? mask : sign;
        } else if (b.category == 2) {
            key ^= sign;
        }
        add(key, 1, magnitude != 0, key);
    }
};
static_assert(sizeof(Summary) == 32);

__device__ uint64_t original(uint64_t key, const Block &b) {
    const uint64_t sign = uint64_t{1} << (b.width * 8 - 1);
    if (b.category == 1) return key ^ (key & sign ? sign : low_bits(b.width * 8));
    return b.category == 2 ? key ^ sign : key;
}

__device__ Summary warp_reduce(Summary v) {
    for (int delta = 16; delta; delta /= 2) {
        Summary other{__shfl_down_sync(0xffffffff, v.lo, delta),
                      __shfl_down_sync(0xffffffff, v.hi, delta),
                      __shfl_down_sync(0xffffffff, v.valid, delta),
                      __shfl_down_sync(0xffffffff, v.nonzero, delta)};
        if ((threadIdx.x & 31) + delta < 32)
            v.add(other.lo, other.valid, other.nonzero, other.hi);
    }
    return v;
}
} // namespace

// A decoded column may end on any byte, with no padding.
template <typename T> __device__ uint64_t read_value(const char *ptr) {
    if (reinterpret_cast<uintptr_t>(ptr) % sizeof(T) == 0)
        return *reinterpret_cast<const T *>(ptr);
    uint64_t result = 0;
    for (unsigned i = 0; i < sizeof(T); ++i)
        result |= uint64_t(byte_at(ptr + i)) << (i * CHAR_BIT);
    return result;
}

__device__ uint64_t read_value(const char *ptr, unsigned width) {
    switch (width) {
    case 1: return byte_at(ptr);
    case 2: return read_value<uint16_t>(ptr);
    case 4: return read_value<uint32_t>(ptr);
    default: return read_value<uint64_t>(ptr);
    }
}

extern "C" __global__ void codec_reduce(const Block *blocks, const Part *parts,
                                         Summary *partials, uint32_t *failures) {
    Part p = parts[blockIdx.x];
    if (p.kind == Kind::None) {
        if (!threadIdx.x) partials[blockIdx.x] = {};
        return;
    }
    const Block &b = blocks[p.block];
    // ALP exceptions overwrite earlier values. Patch a single vector in
    // shared memory before any lane consumes it. T64 needs no staging.
    __shared__ uint64_t vector[vector_values];
    if (!p.to && b.category == 1) {
        p.to = reinterpret_cast<char *>(vector);
        const bool ok = p.width == 4 ? decode_floats<uint32_t, float>(p)
                                     : decode_floats<uint64_t, double>(p);
        if (!ok) atomicExch(failures + p.block, 1u);
        __syncthreads();
    }
    Summary local{};
    for (size_t i = threadIdx.x; i < p.values; i += blockDim.x) {
        const auto bits = p.to ? read_value(p.to + i * p.width, p.width) : t64_value(p, i);
        local.consume(bits, b);
    }
    __shared__ Summary warps[32];
    local = warp_reduce(local);
    if (!(threadIdx.x & 31)) warps[threadIdx.x / 32] = local;
    __syncthreads();
    if (threadIdx.x < 32) {
        const auto total = warp_reduce(threadIdx.x < blockDim.x / 32 ? warps[threadIdx.x] : Summary{});
        if (!threadIdx.x) partials[blockIdx.x] = total;
    }
}

// One warp per original column block, including empty and short blocks.
extern "C" __global__ void codec_merge(const Block *blocks, const Summary *partials,
                                        Summary *out) {
    const auto &b = blocks[blockIdx.x];
    Summary local{};
    const auto count = (b.output_bytes + part_output_bytes - 1) / part_output_bytes;
    for (size_t i = threadIdx.x; i < count; i += 32) {
        const auto &v = partials[b.first_part + i];
        local.add(v.lo, v.valid, v.nonzero, v.hi);
    }
    local = warp_reduce(local);
    if (!threadIdx.x) {
        if (local.valid) {
            local.lo = original(local.lo, b);
            local.hi = original(local.hi, b);
        }
        out[blockIdx.x] = local;
    }
}
