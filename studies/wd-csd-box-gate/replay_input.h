// CPU reconstruction of kernels #57 (330d834), src/wdcsd_v5_1_metal.mm
// lines 906-948, 1148-1413, 2284-2287 and 2482-2485. Synthetic K8V4 only.
// Consume one cluster at a time. V advances the RNG but never enters screening.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace replay_input {
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

struct Random {
    std::uint64_t state;
    static constexpr std::uint64_t step = 0x9E3779B97F4A7C15ULL;

    std::uint64_t next() {
        std::uint64_t z = (state += step);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double uniform() { return (double(next() >> 11) + 0.5) * 0x1p-53; }
    double normal() {
        const double u = uniform();
        return std::sqrt(-2.0 * std::log(u)) * std::cos(6.28318530717958647692 * uniform());
    }
};

// Round finite synthetic values to BF16, ties to even.
inline float bf16(float x) {
    std::uint32_t u;
    std::memcpy(&u, &x, sizeof u);
    u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    std::memcpy(&x, &u, sizeof x);
    return x;
}

// Round up on the normal binary16 grid without a compiler-specific half type.
inline float box_scale(double maximum) {
    if (maximum == 0) return 0;
    const double target = std::max(0x1p-14, maximum / 255);
    const double step = std::ldexp(1.0, std::ilogb(target) - 10);
    double scale = std::ceil(target / step) * step;
    if (255 * scale < maximum) scale += step;
    if (!(scale <= 65504 && 255 * scale >= maximum))
        throw std::runtime_error("box scale out of range");
    return float(scale);
}
} // namespace replay_input

template<class F>
inline void replay(bool aniso, F consume) {
    constexpr int C = 4096, D = 128;
    const std::uint64_t seed = aniso ? 0xA1500004ULL : 0x54000004ULL;
    double gain[D];
    for (int d = 0; d < D; ++d) gain[d] = 1.2 - 0.5 * (d / 127.0);
    for (int h = 0; h < 8; ++h) {
        replay_input::Random rng{seed ^ ((h + 1) * 0xD1B54A32D192ED03ULL)};
        std::vector<float> z(C * D);
        for (float &x : z) x = float(rng.normal());
        auto topic = [&](int c, int d) {
            return 0.8f * z[c * D + d] + 0.6f * z[((c + C - 1) % C) * D + d];
        };
        float q[4][D];
        for (int g = 0; g < 4; ++g) {
            const int chosen = rng.next() % C;
            const double rho = 0.48 + (0.72 - 0.48) * (g / 3.0);
            const double noise = std::sqrt(1.0 - rho * rho);
            for (int d = 0; d < D; ++d) {
                const double x = rho * topic(chosen, d) + noise * rng.normal();
                q[g][d] = replay_input::bf16(float(x * (aniso && d < 4 ? 0.02 : gain[d])));
            }
        }
        for (int c = 0; c < C; ++c) {
            float keys[32][D], maximum = 0;
            for (auto &row : keys) {
                for (int d = 0; d < D; ++d) {
                    const double sd = aniso && d < 4 ? 7.8 : 0.12;
                    const double x = topic(c, d) + sd * rng.normal();
                    row[d] = replay_input::bf16(float(x * gain[d]));
                    maximum = std::max(maximum, std::abs(row[d]));
                    rng.state += 2 * replay_input::Random::step; // skip one V draw
                }
            }
            const float ks = std::max(maximum / 127.0f, 0x1p-120f);
            double sum[D] = {};
            for (auto &row : keys) {
                for (int d = 0; d < D; ++d) {
                    const int code = int(std::llround(double(row[d]) / ks));
                    row[d] = std::clamp(code, -127, 127) * ks;
                    sum[d] += row[d];
                }
            }
            float mu[D];
            for (int d = 0; d < D; ++d) mu[d] = replay_input::bf16(float(sum[d] / 32));
            double width[D] = {}, max_sq = 0;
            for (const auto &row : keys) {
                double ss = 0;
                for (int d = 0; d < D; ++d) {
                    const double delta = double(row[d]) - mu[d];
                    width[d] = std::max(width[d], std::abs(delta));
                    ss += delta * delta;
                }
                max_sq = std::max(max_sq, ss);
            }
            const double r = (1 + 0x1p-40) * std::sqrt(max_sq);
            float radius = float(r);
            if (radius < r) radius = std::nextafter(radius, std::numeric_limits<float>::infinity());
            const float bs = replay_input::box_scale(*std::max_element(width, width + D));
            unsigned char box[D];
            for (int d = 0; d < D; ++d) {
                int b = bs > 0 ? int(std::ceil(width[d] / bs)) : 0;
                if (b * bs < width[d]) ++b;
                if (b > 255 || b * bs < width[d]) throw std::runtime_error("box underflow");
                box[d] = static_cast<unsigned char>(b);
            }
            consume(h, c, q, keys, mu, radius, box, bs);
        }
    }
}
