// Sufficient test for skipping the box about the SAME center as the ball.
// Inputs must be validated against the stored keys before indexing.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace gate {
using Code = std::uint8_t;
constexpr Code fallback = 255;
static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == 4);
static_assert(std::numeric_limits<double>::is_iec559 && sizeof(double) == 8);

inline bool regular(float x) { return x >= 0x1p-50f && x <= 0x1p50f; }

// Index build. Widths = s*b. For #56 use s=BScale/2, b=BMax-BMin.
// For #57 use s=Box_scale, b=Box_u8. Max the codes over a shared tile.
inline Code threshold(const Code *b, int n, float s, float radius, bool rms = true) {
    if (n <= 0 || n > 128 || !regular(s) || !regular(radius)) return fallback;
    int sum = 0;
    for (int i = 0; i < n; ++i) sum += rms ? b[i] * b[i] : b[i];
    // Any t >= 1 is safe. RMS places more weight on larger codes.
    const int t = std::max(1, rms ? int(std::sqrt(double(sum) / n) + 0.5) : (sum + n / 2) / n);
    int ss = 0;
    for (int i = 0; i < n; ++i) {
        const int d = std::max(0, t - b[i]);
        ss += d * d;
    }
    // Upper bound (1025/1024) * 16 * (radius/s + sqrt(ss)) / t.
    // Post-check both ceilings. Products for the checks are exact in binary64.
    const double r = 1025.0 * radius;
    const double a = std::ceil(r / s);
    if (a > 254 * 64 * t || a * s < r) return fallback;
    const std::int64_t square = 1025LL * 1025 * ss;
    const auto u = static_cast<std::int64_t>(std::ceil(std::sqrt(double(square))));
    if (u * u < square) return fallback;
    const auto j = (static_cast<int>(a) + u + 64 * t - 1) / (64 * t);
    return Code(std::min<std::int64_t>(fallback, j));
}

// Compute once per head from the existing FP32 reductions. eligible must
// include an exponent check on every nonzero query component before any DAZ.
inline Code capacity(float l1, float norm, bool eligible) {
    if (!eligible || !std::isfinite(l1) || !std::isfinite(norm) || norm <= 0) return 0;
    const float z = 16.0f * l1 / norm;
    return z > 0 && z < fallback ? Code(z) : 0;
}

// Sequential FP32 reference. Device screens can reuse their existing norms.
struct Query {
    float norm, l1;
    Code capacity;
};

inline Query reduce(const float *q, int n) {
    if (n <= 0 || n > 128) return {0, 0, 0};
    float l1 = 0, sq = 0;
    bool eligible = true;
    for (int i = 0; i < n; ++i) {
        const float x = std::abs(q[i]);
        std::uint32_t bits;
        std::memcpy(&bits, q + i, sizeof bits);
        eligible &= !(bits & 0x7fffffffU) || regular(x);
        l1 += x;
        sq += x * x;
    }
    const float norm = std::sqrt(sq + 1e-34f);
    return {norm, l1, capacity(l1, norm, eligible)};
}

// Called only with validated, version-matched metadata.
inline bool skip(Code j, Code available) {
    return j != 0 && available != fallback && available >= j;
}

// Scalar reference for a lazy reduction. At a shared prefetch use the maximum
// threshold over clusters and the minimum capacity over participating heads.
template<class Box>
inline float choose_half(Code j, Code available, float ball, Box box) {
    if (!std::isfinite(ball) || ball < 0) return std::numeric_limits<float>::quiet_NaN();
    if (skip(j, available)) return ball;
    const float width = box();
    if (!std::isfinite(width) || width < 0) return std::numeric_limits<float>::quiet_NaN();
    return std::min(ball, width);
}
} // namespace gate
