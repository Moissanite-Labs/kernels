// C++17 replay of shader helpers. No device compilation, synchronization,
// matrix units or hardware rounding are simulated here.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include "../src/cpp/projection.hpp"

namespace emulation {
using uchar = std::uint8_t;
using ushort = std::uint16_t;
using uint = std::uint32_t;
using ulong = std::uint64_t;
using std::cos;
using std::exp;
using std::fma;
using std::ldexp;
using std::sin;
using std::sqrt;

struct float2 {
    float x, y;
    float2(float a, float b) : x(a), y(b) {}
};

void require(bool ok) {
    if (!ok) throw std::runtime_error("shader helper replay failed");
}

// One slot per collective in dynamic program order. Revisit each lane
// until every source equals the previous sweep's source bitwise. In that
// sweep every read sees all 32 inputs, including signed zero.
using Slot = std::array<float, 32>;
std::vector<Slot> tape;
std::size_t cursor;
ushort active;
bool changed;

Slot& contribute(float value) {
    if (cursor == tape.size()) {
        tape.push_back({});
        changed = true;
    }
    Slot& slot = tape[cursor++];
    if (std::memcmp(&slot[active], &value, sizeof(float))) changed = true;
    slot[active] = value;
    return slot;
}

float simd_shuffle(float x, ushort src) { return contribute(x).at(src); }
uint simd_shuffle(uint x, ushort src) {
    require(x < 3); // Labels are exactly representable as floats.
    return uint(simd_shuffle(float(x), src));
}
float simd_sum(float x) {
    auto values = contribute(x);
    for (int step = 16; step > 0; step /= 2)
        for (int i = 0; i < step; ++i) values[i] += values[i+step];
    return values[0];
}

template<class F>
void replay(F run) {
    tape.clear();
    for (int pass = 0; pass < 32; ++pass) {
        changed = false;
        for (active = 0; active < 32; ++active) {
            cursor = 0;
            run(active);
            require(cursor == tape.size());
        }
        if (!changed) return;
    }
    throw std::runtime_error("divergent collective sequence");
}

#define SPHERE_HOST_REPLAY
#define device
#define thread
#define threadgroup
#include "../src/metal/sphere.metal"
#undef threadgroup
#undef thread
#undef device
#undef SPHERE_HOST_REPLAY

void stage() {
    std::array<float, 72*8> tile;
    tile.fill(NAN);
    for (uint r = 0; r < 8; ++r) {
        for (uint first : {0u, 32u}) {
            uint touched = 0;
            for (uint i = 0; i < 32; ++i) {
                uint addr = sphere_address(r, first + i);
                require(addr < tile.size());
                touched |= 1u << (addr % 32);
            }
            require(touched == 0xffffffffu);
        }
        replay([&](ushort lane) {
            float code = float(64*r + 2*lane);
            sphere_stage(tile.data(), float2(code, code + 1), r, lane);
        });
    }
    for (uint c = 0; c < 64; ++c) for (uint r = 0; r < 8; ++r)
        require(tile.at(sphere_address(0, c/8*8) + 8*std::size_t(r) + c%8) == float(64*r + c));
}

template<class T>
std::vector<T> load(const std::string& path, std::size_t n) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    require(n && f && f.tellg() == std::streamoff(n * sizeof(T)));
    std::vector<T> result(n);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(result.data()), std::streamsize(n * sizeof(T)));
    require(bool(f));
    return result;
}

unsigned projection(const std::string& path) {
    auto p = load<uint>(path + "params", 8);
    const uint rows = p[0], cols = p[1], bits = p[2], batch = p[5];
    const bool wedge = p[3] != 0;
    require((bits == 3 || bits == 4) && rows >= 2 && cols && !(cols % 64));
    auto heads = load<ushort>(path + "meta", wedge ? 1 : std::size_t(p[4]) * rows * cols / 64);
    auto raw = load<uchar>(path + "raw", p[6]);
    auto levels = load<float>(path + "scalar", wedge ? 1 : 1u << bits);
    auto polar = load<float>(path + "polar", wedge ? 160 : 2u << (2*bits));
    auto signs = load<float>(path + "signs", wedge ? 1 : cols);
    auto x = load<float>(path + "x", std::size_t(batch) * cols);
    auto route = load<uint>(path + "route", batch);
    auto expected = load<float>(path + "expected", std::size_t(batch) * rows);
    std::vector<float> y(expected.size(), NAN);
    for (uint token = 0; token < batch; ++token) {
        require(route[token] < p[4]);
        for (uint r=0; r<rows; ++r) {
            uint idx = token * rows + r;
            replay([&](ushort lane) {
                sphere_project(p.data(), heads.data(), raw.data(), levels.data(), polar.data(),
                               signs.data(), x.data(), route.data(), y.data(), idx, lane);
            });
            require(std::isfinite(y[idx]) && !std::memcmp(&y[idx], &expected[idx], sizeof(float)));
        }
    }
    return batch * rows;
}

// Odd widths exercise pairs shared across rows, final singletons and
// both sides of the flat packet's 10,000-element layout threshold.
unsigned folded_edges() {
    constexpr uint rows = 12;
    uint checked = 0;
    for (uint cols : {67u, 869u}) for (uint bits : {3u, 4u}) {
        const auto p = sphere::sample(rows, cols, bits, true, cols + bits);
        const uint params[] = {rows, cols, bits, p.pairs(), 1, 1, uint(p.data().size()), 0};
        const uint route[] = {0};
        sphere::Floats x(cols), y(rows, NAN);
        for (uint j = 0; j < cols; ++j) x[j] = float(int(j % 13) - 6) / 8;
        const auto expected = sphere::reference(p, x, 1);
        for (uint r = 0; r < rows; ++r) {
            replay([&](ushort lane) {
                sphere_project(params, nullptr, p.data().data(), nullptr, p.polar().data(),
                               nullptr, x.data(), route, y.data(), r, lane);
            });
        }
        require(!std::memcmp(y.data(), expected.data(), sizeof(float)*rows));
        checked += rows;
    }
    return checked;
}

void attention(const std::string& path) {
    auto p = load<uint>(path + "params", 4);
    const uint n = p[0], d = p[1];
    require(n >= 3 && d && !(d & 1u) && d <= 64);
    auto q = load<float>(path + "q", std::size_t(n)*d);
    auto k = load<float>(path + "k", std::size_t(n)*d);
    auto v = load<float>(path + "v", std::size_t(n)*d);
    auto beta = load<float>(path + "beta", d/2);
    auto omega = load<float>(path + "omega", d/2);
    auto clocks = load<uint>(path + "clock", 14*std::size_t(n));
    auto expected = load<float>(path + "expected", std::size_t(n)*d);
    auto winner = load<uint>(path + "label", n);
    std::vector<float> y(std::size_t(n)*d, NAN);
    std::vector<uint> labels(n, 3);
    for (uint i = 0; i < n; ++i) {
        replay([&](ushort lane) {
            sphere_attend(p.data(), q.data(), k.data(), v.data(), beta.data(),
                          omega.data(), clocks.data(), y.data(), labels.data(), i, lane);
        });
    }
    require(labels == winner);
    float maximum = 0;
    for (uint i = 0; i < y.size(); ++i) {
        float err = std::abs(y[i] - expected[i]);
        require(err <= 2e-5f);
        maximum = std::max(maximum, err);
    }
    std::cout << " attention_rows=" << n << " labels_mismatched=0 max_abs=" << maximum << '\n';
}
} // namespace emulation

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const auto base = std::string(argv[1]) + "/";
    emulation::stage();
    unsigned total = emulation::folded_edges();
    for (const auto* dir : {"lut3/", "lut4/", "w803/", "w804/"})
        total += emulation::projection(base + dir);
    std::cout << "metal_helpers_cpu staging_waves=16 conflicts=0 projection_outputs=" << total << " bit_mismatches=0";
    emulation::attention(base + "attn/");
}
