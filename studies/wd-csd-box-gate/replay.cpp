// CPU reconstruction of the synthetic K8V4 controls in #57.
#include "gate.h"
#include "replay_input.h"

#include <array>
#include <iostream>
#include <iterator>

namespace {
constexpr int D = 128, G = 4, tile = 16;
constexpr float scale = 1.0606601238250732f; // binary32(12/sqrt(128))
enum Arm { ball, box, hybrid, adaptive, arms };

void check(bool ok, const char *message) {
    if (!ok) throw std::logic_error(message);
}

using gate::Query;

struct Screen {
    float mid, adot, radial, projected;
    double low, high; // FP64 extrema over the 32 stored keys
};

Screen screen(const float *q, const float keys[][D], const float *mu,
              const Query &stats, float radius, const gate::Code *b, float s) {
    float mid = 0, adot = 0, projected = 0;
    for (int i = 0; i < D; ++i) {
        const float p = mu[i] * q[i];
        mid += p;
        adot += std::abs(p);
        projected += std::abs(q[i]) * b[i];
    }
    double low = INFINITY, high = -INFINITY;
    for (int k = 0; k < 32; ++k) {
        double score = 0;
        for (int i = 0; i < D; ++i) score += double(q[i]) * keys[k][i];
        low = std::min(low, score * scale);
        high = std::max(high, score * scale);
    }
    return {mid * scale, adot * scale, stats.norm * radius, projected * s, low, high};
}

struct Summary {
    std::array<int, arms> count{};
    int mean_eligible = 0, mean_skips = 0;
    int skipped = 0, split_skips = 0, group_skips = 0, eligible = 0, wins = 0;
};

template<int C>
struct Row {
    std::array<Screen, C> data;
    Query stats;

    void audit(const gate::Code *codes, int *counts, bool mode_b) const {
        float anchor[arms] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        int pivot[arms] = {};
        float upper[arms][C];
        for (int c = 0; c < C; ++c) {
            const auto &x = data[c];
            const float both = std::min(x.radial, x.projected);
            // Full arms have already evaluated the box for an independent comparison.
            const float selected = gate::choose_half(codes[c / tile], stats.capacity,
                                                      x.radial, [&] { return x.projected; });
            check(selected == both, "width");
            const float half[arms] = {x.radial, x.projected, both, selected};
            for (int a = 0; a < arms; ++a) {
                const float w = half[a] * scale;
                const float pad = 0x1p-12f * (1 + (x.adot + w));
                upper[a][c] = (x.mid + w) + pad;
                float lower = (x.mid - w) - pad;
                check(upper[a][c] >= x.high && lower <= x.low, "interval");
                if (mode_b) {
                    const float err = (1.0f / 255) * x.adot + 0x1p-126f * (stats.l1 * scale);
                    lower = std::max(lower, (x.mid - err) - pad);
                }
                check(lower <= x.high, "anchor");
                if (lower > anchor[a]) {
                    anchor[a] = lower;
                    pivot[a] = c;
                }
            }
        }
        check(anchor[adaptive] == anchor[hybrid] && pivot[adaptive] == pivot[hybrid], "pivot");
        for (int c = 0; c < C; ++c) {
            check(upper[adaptive][c] == upper[hybrid][c], "hybrid upper");
            for (int a = 0; a < arms; ++a) {
                const bool keep = upper[a][c] >= anchor[a] - 20.0f;
                counts[a] += keep;
                if (!keep) check(data[c].high < double(anchor[a]) - 20.0, "drop");
            }
        }
    }
};

template<int C>
void run(bool aniso, std::uint64_t seed) {
    Summary result;
    constexpr int stride = C / ((C == 4096 ? 32 : 64) * tile); // choose_s_scr
    std::array<int, arms> mode_a{};
    std::vector<Row<C>> rows(G);
    gate::Code codes[C / tile]{};
    gate::Code capacity = 0, mean_code = 0;
    int clusters = 0;
    replay<C>(aniso, seed, [&](int h, int c, const float q[][D], const float keys[][D],
                       const float *mu, float radius, const gate::Code *b, float s) {
        check(h * C + c == clusters++, "input order");
        if (c == 0) {
            capacity = gate::fallback;
            for (int g = 0; g < G; ++g) {
                rows[g].stats = gate::reduce(q[g], D);
                capacity = std::min(capacity, rows[g].stats.capacity);
            }
        }
        const auto j = gate::threshold(b, D, s, radius);
        const auto baseline = gate::threshold(b, D, s, radius, false);
        mean_code = c % tile == 0 ? baseline : std::max(mean_code, baseline);
        if ((c + 1) % tile == 0) result.mean_skips += gate::skip(mean_code, capacity);
        auto &code = codes[c / tile];
        code = c % tile == 0 ? j : std::max(j, code);
        for (int g = 0; g < G; ++g) {
            auto &row = rows[g];
            const auto x = screen(q[g], keys, mu, row.stats, radius, b, s);
            row.data[c] = x;
            result.wins += x.radial <= x.projected;
            if (gate::skip(baseline, row.stats.capacity)) {
                ++result.mean_eligible;
                check(x.radial <= x.projected, "mean threshold");
            }
            if (gate::skip(j, row.stats.capacity)) {
                ++result.eligible;
                check(x.radial <= x.projected, "unsound dominance");
            }
        }
        if (c + 1 != C) return;
        for (int i = 0; i < C / tile; i += stride)
            result.split_skips += gate::skip(*std::max_element(codes + i, codes + i + stride), capacity);
        result.group_skips += gate::skip(*std::max_element(std::begin(codes), std::end(codes)), capacity);
        for (auto &t : codes) {
            if (gate::skip(t, capacity)) ++result.skipped;
            else t = gate::fallback; // any head misses => all heads use hybrid
        }
        for (const auto &row : rows) {
            row.audit(codes, result.count.data(), true);
            row.audit(codes, mode_a.data(), false);
        }
    });
    check(clusters == 8 * C, "incomplete replay");
    std::cout << (aniso ? "anisotropic65" : "isotropic")
              << " N=" << C * 32 << " mean_certified=" << result.mean_eligible << " mean_tiles=" << result.mean_skips
              << "\n  ball_wins=" << result.wins << " certified=" << result.eligible
              << "/" << C * 32 << " tiles=" << result.skipped << "/" << C * 8 / tile
              << " splits=" << result.split_skips << "/" << C * 8 / tile / stride << " groups=" << result.group_skips << "/8\n";
    char mode = 'A';
    for (const auto &counts : {mode_a, result.count}) {
        std::cout << "  Mode " << mode++ << " active (ball box hybrid adaptive)";
        for (auto count : counts) std::cout << " " << count;
        std::cout << "\n";
    }
    if (C == 16384) {
        check(result.count[ball] == 3530 && result.count[hybrid] == 3530, "512K receipt drift");
        check(result.skipped == 8192 && result.group_skips == 8, "512K gate coverage changed");
        return;
    }
    const std::array<int, arms> isotropic{5142, 18225, 5142, 5142};
    const std::array<int, arms> anisotropic{131072, 26026, 26026, 26026};
    check(result.count == (aniso ? anisotropic : isotropic), "Mode B receipt drift");
    check(result.eligible == (aniso ? 0 : 131072) && result.skipped == (aniso ? 0 : 2048)
          && result.group_skips == (aniso ? 0 : 8), "gate coverage changed");
}
} // namespace

int main(int argc, char **argv) {
    if (argc == 2 && std::strcmp(argv[1], "--holdout") == 0) {
        run<16384>(false, 0x54000006ULL);
        return 0;
    }
    check(argc == 1, "expected no arguments or --holdout");
    run<4096>(false, 0x54000004ULL);
    run<4096>(true, 0xA1500004ULL);
}
