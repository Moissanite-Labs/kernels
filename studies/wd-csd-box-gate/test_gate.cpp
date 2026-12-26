// Check boundary behavior and expose the actual C++ gate to the exact oracle.
#include "gate.h"
#include "replay_input.h"

#include <iostream>

namespace {
void check(bool ok) {
    if (!ok) throw std::logic_error("gate boundary failure");
}

void boundaries() {
    using replay_input::box_scale;
    check(box_scale(0) == 0 && box_scale(0x1p-40) == 0x1p-14f);
    for (int e = -14; e <= 15; ++e) {
        for (int i = 1024; i < 2048; ++i) {
            const double lo = std::ldexp(i, e - 10), hi = std::ldexp(i + 1, e - 10);
            check(box_scale(255 * lo) == lo);
            if (hi > 65504) continue;
            check(box_scale(std::nextafter(255 * lo, INFINITY)) == hi);
            check(box_scale(255 * (lo + hi) / 2) == hi);
        }
    }
    bool overflow = false;
    try { box_scale(std::nextafter(255.0 * 65504, INFINITY)); }
    catch (const std::runtime_error &) { overflow = true; }
    check(overflow);
    check(!gate::skip(0, 1) && !gate::skip(1, 0) && !gate::skip(255, 255));
    const gate::Code b[] = {1, 1};
    for (float x : {0x1p-149f, 0x1p-51f, 0x1p51f, NAN, INFINITY}) {
        const float q[] = {1, x};
        check(gate::reduce(q, 2).capacity == 0);
        check(gate::threshold(b, 2, x, 1) == gate::fallback);
        check(gate::threshold(b, 2, 1, x) == gate::fallback);
    }
    check(gate::threshold(b, 2, 0, 1) == gate::fallback);
    check(gate::threshold(b, 2, 1, 0) == gate::fallback);
    check(gate::threshold(b, 2, 0x1p-50f, 0x1p50f) == gate::fallback);

    // One mixed 3-head group. A sparse head or a single difficult cluster
    // must prevent a shared skip even if the other entries pass.
    gate::Code uniform[64], skew[64] = {};
    float dense[64], sparse[64] = {1};
    std::fill_n(uniform, 64, 1);
    std::fill_n(dense, 64, 1.0f);
    skew[63] = 96;
    const auto easy = gate::threshold(uniform, 64, 1, 2);
    const auto hard = gate::threshold(skew, 64, 1, 96);
    const auto high = gate::reduce(dense, 64).capacity;
    const auto low = gate::reduce(sparse, 64).capacity;
    int loads = 0;
    auto read = [&] { ++loads; return 1.0f; };
    check(gate::choose_half(easy, high, 16, read) == 16 && loads == 0);
    check(gate::choose_half(easy, std::min({high, high, low}), 2, read) == 1 && loads == 1);
    check(!gate::skip(std::max(easy, hard), high));
    check(std::isnan(gate::choose_half(easy, high, NAN, read)));
    check(std::isnan(gate::choose_half(easy, low, 2, [] { return NAN; })));
    check(gate::reduce(dense, 129).capacity == 0);
}
} // namespace

int main() {
    boundaries();
    int n;
    while (std::cin >> n) {
        check(n > 0 && n <= 128);
        float q[128], radius, s;
        gate::Code b[128];
        std::cin >> radius >> s;
        float dot = 0;
        for (int i = 0; i < n; ++i) {
            int code = -1;
            std::cin >> code >> q[i];
            check(std::cin && code >= 0 && code <= 255);
            b[i] = gate::Code(code);
            dot += code * std::abs(q[i]);
        }
        const auto stats = gate::reduce(q, n);
        const auto j = gate::threshold(b, n, s, radius);
        const bool skip = gate::skip(j, stats.capacity);
        if (skip) check(stats.norm * radius <= dot * s);
        std::cout << int(j) << ' ' << int(stats.capacity) << ' ' << skip << '\n';
    }
    check(std::cin.eof());
}
