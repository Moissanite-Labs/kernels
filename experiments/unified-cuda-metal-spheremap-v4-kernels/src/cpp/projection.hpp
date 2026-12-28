#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace sphere {
using Bytes = std::vector<std::uint8_t>;
using Words = std::vector<std::uint16_t>;
using Floats = std::vector<float>;

namespace detail {
static_assert(sizeof(std::size_t) >= 8 && sizeof(unsigned) == 4,
              "The matrix dimensions use 32-bit unsigned and 64-bit offsets");
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559 &&
              sizeof(double) == 8 && std::numeric_limits<double>::is_iec559,
              "The projections require binary32 and binary64");

inline void check(bool ok) {
    if (!ok) throw std::invalid_argument("invalid projection packet, layout or input");
}

inline std::uint64_t get(const Bytes& b, std::size_t off, unsigned n) {
    std::uint64_t value = 0;
    for (unsigned i = 0; i < n; ++i)
        value |= std::uint64_t(b[off + i]) << (8 * i);
    return value;
}

inline void put(Bytes& b, std::size_t off, unsigned n, std::uint64_t value) {
    for (unsigned i = 0; i < n; ++i)
        b[off + i] = std::uint8_t(value >> (8 * i));
}

// IEEE CRC-32 of the header prefix and both planes, skipping the CRC field.
inline unsigned crc(const Bytes& b) {
    unsigned c = ~0u;
    for (std::size_t i = 0; i < b.size(); ++i) {
        if (i >= 20 && i < 24) continue;
        c ^= b[i];
        for (unsigned j = 0; j < 8; ++j)
            c = (c >> 1) ^ ((0u - (c & 1)) & 0xedb88320u);
    }
    return ~c;
}

inline unsigned fnv(const Bytes& b) {
    unsigned h = 2166136261u;
    for (std::size_t i = 0; i + 4 < b.size(); ++i)
        h = (h ^ b[i]) * 16777619u;
    return h;
}

inline unsigned w80_pairs(std::size_t n, unsigned bits) {
    check(n && n <= UINT32_MAX && (bits == 3 || bits == 4));
    const unsigned p = n < 10000 ? (bits == 3 ? 6 : 3) : 6 - bits;
    check(n % (2 * std::size_t(p)) == 0);
    return p;
}

inline double gain(unsigned m) {
    const int e = (m >> 9) & 31;
    return std::ldexp(double((m & 511) + (e ? 512 : 0)), std::max(1, e) - 24);
}

struct Tables {
    std::vector<double> scalar, polar;
    Tables(std::vector<double> positive, std::vector<unsigned> count,
           std::vector<double> radius) {
        for (auto i = positive.rbegin(); i != positive.rend(); ++i)
            scalar.push_back(-*i);
        scalar.insert(scalar.end(), positive.begin(), positive.end());
        constexpr double tau = 6.283185307179586476925286766559;
        for (unsigned j = 0; j < count.size(); ++j) {
            const double phase = j == 2 || j == 3 || j == 7 ? .5 : 0.;
            for (unsigned i = 0; i < count[j]; ++i) {
                const double angle = (i + phase) * (tau / count[j]);
                polar.push_back(radius[j] * std::cos(angle));
                polar.push_back(radius[j] * std::sin(angle));
            }
        }
    }
};

inline const Tables& tables(unsigned bits) {
    static const Tables three(
        {.24509418, .75600528, 1.34390928, 2.15194570},
        {4, 10, 15, 18, 17},
        {.29244301, .73213829, 1.22113134, 1.79710536, 2.58170160});
    static const Tables four(
        {.12841796875, .387939453125, .65673828125, .9423828125,
         1.255859375, 1.6181640625, 2.068359375, 2.732421875},
        {6, 13, 19, 25, 30, 33, 35, 36, 33, 26},
        {.20126356, .44618931, .68848744, .93723791, 1.19902336,
         1.47959842, 1.78969132, 2.14976136, 2.59785674, 3.23899265});
    return bits == 3 ? three : four;
}

// A W80 record is at most 25 bits. Read only bytes that exist, including
// when the last record ends in a partially filled byte.
inline unsigned record(const Bytes& b, std::size_t start_bit, unsigned width) {
    const std::size_t off = start_bit / 8;
    unsigned word = b[off] | (unsigned(b[off + 1]) << 8);
    if (off + 2 < b.size()) word |= unsigned(b[off + 2]) << 16;
    if (off + 3 < b.size()) word |= unsigned(b[off + 3]) << 24;
    return (word >> (start_bit & 7)) & ((1u << width) - 1);
}
} // namespace detail

// Only validated packets create a projection. A nonzero pairs() selects W80.
// Host adapters may upload the constant tables once per packed matrix.
class Packed {
    unsigned rows_, cols_, bits_, pairs_;
    Words meta_;
    Bytes data_;
    Floats scalar_, polar_, signs_;
    Packed(unsigned rows, unsigned cols, unsigned bits, unsigned pairs)
        : rows_(rows), cols_(cols), bits_(bits), pairs_(pairs) {}
    friend Packed parse_lut(const Bytes&);
    friend Packed parse_w80(const Bytes&, unsigned, unsigned);
public:
    unsigned rows() const { return rows_; }
    unsigned cols() const { return cols_; }
    unsigned bits() const { return bits_; }
    unsigned pairs() const { return pairs_; }
    const Words& meta() const { return meta_; }
    const Bytes& data() const { return data_; }
    const Floats& scalar() const { return scalar_; }
    const Floats& polar() const { return polar_; }
    const Floats& signs() const { return signs_; }
};

inline Packed parse_lut(const Bytes& b) {
    using namespace detail;
    check(b.size() >= 24 && get(b, 0, 4) == 0x41344d53 && (b[4] == 3 || b[4] == 4));
    check(!b[5] && get(b, 6, 2) == 64);
    const unsigned rows = get(b, 8, 4), cols = get(b, 12, 4);
    check(rows && cols && cols % 64 == 0);
    const std::size_t groups = std::size_t(rows) * cols / 64;
    check(b.size() == 24 + groups * (2 + 8 * std::size_t(b[4])) && get(b, 20, 4) == crc(b));
    Packed p(rows, cols, b[4], 0);
    p.meta_.resize(groups);
    for (std::size_t i = 0; i < groups; ++i) {
        p.meta_[i] = std::uint16_t(get(b, 24 + 2 * i, 2));
        check(((p.meta_[i] >> 9) & 31) != 31);
    }
    p.data_.assign(b.begin() + 24 + 2 * groups, b.end());
    const auto& lut = tables(p.bits_);
    p.scalar_.assign(lut.scalar.begin(), lut.scalar.end());
    p.polar_.assign(lut.polar.begin(), lut.polar.end());
    p.signs_.resize(cols);
    std::mt19937 rng(get(b, 16, 4));
    for (float& d : p.signs_) d = (rng() & 1) ? 1.f : -1.f;
    return p;
}

// The M1 header stores a flat element count. Supply the matrix shape from
// the tensor descriptor. A shared centre can straddle two consecutive rows.
inline Packed parse_w80(const Bytes& b, unsigned rows, unsigned cols) {
    using namespace detail;
    check(b.size() >= 340 && get(b, 0, 2) == 0x314d && b[3] == 0);
    const std::size_t n = std::size_t(rows) * cols;
    const unsigned pairs = w80_pairs(n, b[2]), width = 7 + 3 * pairs;
    const std::size_t bits = (n / (2 * std::size_t(pairs))) * width;
    check(get(b, 4, 4) == n && b.size() == 340 + (bits + 7) / 8);
    check(get(b, b.size() - 4, 4) == fnv(b));
    const auto raw = get(b, 8, 8);
    double scale;
    std::memcpy(&scale, &raw, sizeof(scale));
    check(std::isfinite(scale) && scale > 0);
    Packed p(rows, cols, b[2], pairs);
    for (unsigned j = 0; j < 160; ++j) {
        const unsigned v = get(b, 16 + 2 * std::size_t(j), 2);
        if (j & 1) check(v <= get(b, 14 + 2 * std::size_t(j), 2));
        const double x = (v / 65535.) * scale;
        check(x <= std::numeric_limits<float>::max());
        p.polar_.push_back(float(x));
    }
    p.data_.assign(b.begin() + 336, b.end() - 4);
    if (bits % 8) check((p.data_.back() >> (bits % 8)) == 0);
    for (std::size_t k = 0; k < bits; k += width)
        check((record(p.data_, k, width) & 127) < 80);
    return p;
}

// Packet constructors take code indices, not unquantised weights.
inline Bytes pack_lut(unsigned rows, unsigned cols, unsigned bits, unsigned seed,
                      const Words& meta, const Bytes& ids) {
    using namespace detail;
    check(rows && cols && cols % 64 == 0 && (bits == 3 || bits == 4));
    check(ids.size() == std::size_t(rows) * cols && meta.size() == ids.size() / 64);
    Bytes out(24 + meta.size() * (2 + 8 * std::size_t(bits)));
    put(out, 0, 4, 0x41344d53);
    out[4] = std::uint8_t(bits);
    out[6] = 64;
    put(out, 8, 4, rows);
    put(out, 12, 4, cols);
    put(out, 16, 4, seed);
    for (std::size_t i = 0; i < meta.size(); ++i) {
        check(((meta[i] >> 9) & 31) != 31);
        put(out, 24 + 2 * i, 2, meta[i]);
    }
    std::size_t pos = 24 + 2 * meta.size();
    for (std::size_t i = 0; i < ids.size(); i += 8) {
        unsigned word = 0;
        for (unsigned j = 0; j < 8; ++j) {
            check(ids[i + j] < (1u << bits));
            word |= unsigned(ids[i + j]) << (j * bits);
        }
        put(out, pos, bits, word);
        pos += bits;
    }
    put(out, 20, 4, crc(out));
    return out;
}

inline Bytes pack_w80(unsigned n, unsigned bits, double scale,
                      const std::array<std::uint16_t, 160>& book,
                      const std::vector<unsigned>& records) {
    using namespace detail;
    const unsigned pairs = w80_pairs(n, bits), width = 7 + 3 * pairs;
    check(std::isfinite(scale) && scale > 0 && records.size() == n / (2 * std::size_t(pairs)));
    Bytes out(340 + (records.size() * width + 7) / 8);
    put(out, 0, 2, 0x314d);
    out[2] = std::uint8_t(bits);
    put(out, 4, 4, n);
    std::uint64_t raw;
    std::memcpy(&raw, &scale, sizeof(scale));
    put(out, 8, 8, raw);
    for (unsigned j = 0; j < 160; ++j) {
        if (j & 1) check(book[j] <= book[j - 1]);
        check((book[j] / 65535.) * scale <= std::numeric_limits<float>::max());
        put(out, 16 + 2 * std::size_t(j), 2, book[j]);
    }
    std::size_t pos = 336 * 8;
    for (unsigned code : records) {
        check((code & 127) < 80 && code < (1u << width));
        for (unsigned j = 0; j < width; ++j, ++pos)
            out[pos / 8] |= std::uint8_t(((code >> j) & 1) << (pos & 7));
    }
    put(out, out.size() - 4, 4, fnv(out));
    return out;
}

// Synthetic matrices cover all four LUT modes and all W80 symmetry flags.
inline Bytes sample_bytes(unsigned rows, unsigned cols, unsigned bits, bool w80, unsigned seed) {
    std::mt19937 rng(seed);
    const std::size_t n = std::size_t(rows) * cols;
    detail::check(n && (bits == 3 || bits == 4));
    if (!w80) {
        detail::check(cols % 64 == 0);
        Words meta(n / 64);
        for (std::size_t g = 0; g < meta.size(); ++g) {
            const unsigned exp = 8 + rng() % 5;
            meta[g] = std::uint16_t((((seed + g) & 3) << 14) |
                                    (exp << 9) | (rng() & 511));
        }
        Bytes ids(n);
        for (auto& id : ids) id = std::uint8_t(rng() & ((1u << bits) - 1));
        return pack_lut(rows, cols, bits, seed, meta, ids);
    }
    const unsigned pairs = detail::w80_pairs(n, bits);
    std::array<std::uint16_t, 160> book{};
    for (unsigned j = 0; j < 160; j += 2) {
        book[j] = std::uint16_t(rng());
        book[j + 1] = std::uint16_t(rng());
        if (book[j] < book[j + 1]) std::swap(book[j], book[j + 1]);
    }
    std::vector<unsigned> records(n / (2 * std::size_t(pairs)));
    for (auto& code : records) {
        const unsigned index = rng() % 80;
        code = index | ((rng() & ((1u << (3 * pairs)) - 1)) << 7);
    }
    return pack_w80(unsigned(n), bits, .1875, book, records);
}

inline Packed sample(unsigned rows, unsigned cols, unsigned bits, bool w80, unsigned seed) {
    const auto bytes = sample_bytes(rows, cols, bits, w80, seed);
    return w80 ? parse_w80(bytes, rows, cols) : parse_lut(bytes);
}

namespace detail {
inline void input(const Packed& p, const Floats& x, unsigned batch) {
    check(batch && !p.data().empty() && x.size() == std::size_t(batch) * p.cols());
    for (float v : x) check(std::isfinite(v));
}

// Reference path reads one bit at a time. Neither the word unpacker nor
// the fused loop below is needed to compute its expected FP32 result.
inline Floats unpack(const Packed& p) {
    Floats w(std::size_t(p.rows()) * p.cols());
    std::size_t bit = 0;
    auto read = [&](unsigned count) {
        unsigned v = 0;
        for (unsigned j = 0; j < count; ++j, ++bit)
            v |= unsigned((p.data().at(bit / 8) >> (bit & 7)) & 1) << j;
        return v;
    };
    if (p.pairs()) {
        for (std::size_t i = 0; i < w.size();) {
            const unsigned centre = 2 * read(7);
            for (unsigned j = 0; j < p.pairs(); ++j) {
                float a = p.polar().at(centre), b = p.polar().at(centre + 1);
                if (read(1)) std::swap(a, b);
                w[i++] = read(1) ? -a : a;
                w[i++] = read(1) ? -b : b;
            }
        }
        return w;
    }
    for (std::size_t base = 0; base < w.size(); base += 64) {
        float* z = w.data() + base;
        const unsigned m = p.meta()[base / 64];
        if (m & 0x8000) {
            for (unsigned j = 0; j < 64; j += 2) {
                const auto pair = read(2 * p.bits());
                z[j] = p.polar().at(2 * std::size_t(pair));
                z[j + 1] = p.polar().at(2 * std::size_t(pair) + 1);
            }
        } else {
            for (unsigned j = 0; j < 64; ++j) z[j] = p.scalar().at(read(p.bits()));
        }
        if (m & 0x4000) {
            for (unsigned h = 1; h < 64; h *= 2) {
                for (unsigned j = 0; j < 64; ++j) {
                    if (j & h) continue;
                    const float a = z[j], b = z[j + h];
                    z[j] = a + b;
                    z[j + h] = a - b;
                }
            }
            for (unsigned j = 0; j < 64; ++j)
                z[j] *= .125f * p.signs()[base % p.cols() + j];
        }
        for (unsigned j = 0; j < 64; ++j) z[j] *= float(gain(m));
    }
    return w;
}
} // namespace detail

// Row major X[batch,K], packed W[rows,K], output Y = X * transpose(W).
inline Floats reference(const Packed& p, const Floats& x, unsigned batch) {
    detail::input(p, x, batch);
    const auto w = detail::unpack(p);
    Floats y(std::size_t(batch) * p.rows());
    for (std::size_t b = 0; b < batch; ++b) {
        for (std::size_t r = 0; r < p.rows(); ++r) {
            float s = 0;
            for (std::size_t j = 0; j < p.cols(); ++j)
                s = std::fma(w[r * p.cols() + j], x[b * p.cols() + j], s);
            y[b * p.rows() + r] = s;
        }
    }
    return y;
}

namespace detail {
template<unsigned Bits>
inline void lut_tile(const Packed& p, std::size_t g, std::size_t col, float* z) {
    const unsigned head = p.meta()[g];
    const auto* src = p.data().data() + g * (8 * Bits);
    for (unsigned i = 0; i < 64; i += 8, src += Bits) {
        unsigned u = unsigned(src[0]) | (unsigned(src[1]) << 8) | (unsigned(src[2]) << 16);
        if constexpr (Bits == 4) u |= unsigned(src[3]) << 24;
        if (head & 0x8000) {
            for (unsigned j = 0; j < 8; j += 2, u >>= 2 * Bits) {
                const unsigned off = 2 * (u & ((1u << (2 * Bits)) - 1));
                z[i + j] = p.polar()[off];
                z[i + j + 1] = p.polar()[off + 1];
            }
        } else {
            for (unsigned j = 0; j < 8; ++j, u >>= Bits)
                z[i + j] = p.scalar()[u & ((1u << Bits) - 1)];
        }
    }
    float s = float(gain(head));
    if (head & 0x4000) {
        for (unsigned h = 1; h < 64; h *= 2)
            for (unsigned start = 0; start < 64; start += 2 * h)
                for (unsigned j = start; j < start + h; ++j) {
                    const float a = z[j], b = z[j + h];
                    z[j] = a + b;
                    z[j + h] = a - b;
                }
        for (unsigned j = 0; j < 64; ++j)
            z[j] = ((z[j] * .125f) * p.signs()[col + j]) * s;
    } else {
        for (unsigned j = 0; j < 64; ++j) z[j] *= s;
    }
}

inline void w80_tile(const Packed& p, std::size_t pos, unsigned count, float* z) {
    const unsigned width = 7 + 3 * p.pairs(), block = 2 * p.pairs();
    unsigned dst = 0, first = pos % block;
    for (std::size_t g = pos / block; dst < count; ++g, first = 0) {
        const unsigned code = record(p.data(), g * width, width);
        const unsigned centre = 2 * (code & 127);
        for (unsigned j = first; j < block && dst < count; ++j) {
            const unsigned f = code >> (7 + 3 * (j / 2));
            const float q = p.polar()[centre + ((f ^ j) & 1)];
            z[dst++] = (f & (2u << (j & 1))) ? -q : q;
        }
    }
}
} // namespace detail

// Each 64-column tile is decoded once and immediately reused by all input
// vectors. All accumulators visit K in ascending order, even across tiles.
inline Floats project(const Packed& p, const Floats& x, unsigned batch) {
    detail::input(p, x, batch);
    Floats y(std::size_t(batch) * p.rows(), 0.f);
    alignas(64) float z[64];
    const std::size_t cols = p.cols();
    for (std::size_t r = 0; r < p.rows(); ++r) {
        for (std::size_t j = 0; j < cols; j += 64) {
            const std::size_t pos = r * cols + j;
            const unsigned count = unsigned(std::min<std::size_t>(cols - j, 64));
            if (p.pairs()) detail::w80_tile(p, pos, count, z);
            else if (p.bits() == 3) detail::lut_tile<3>(p, pos / 64, j, z);
            else detail::lut_tile<4>(p, pos / 64, j, z);
            for (std::size_t b = 0; b < batch; ++b) {
                float s = y[b * p.rows() + r];
                const float* v = x.data() + b * cols + j;
                for (unsigned k = 0; k < count; ++k) s = std::fma(z[k], v[k], s);
                y[b * p.rows() + r] = s;
            }
        }
    }
    return y;
}
} // namespace sphere
