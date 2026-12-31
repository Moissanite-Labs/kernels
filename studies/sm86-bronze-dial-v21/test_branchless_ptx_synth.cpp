// Host tests. Usage: test programs_from_tapes.csv   (order, wait literals and times, recovered from v2 artifacts by validate.py)
#include "branchless_ptx_synth.hpp"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace bronze;
static long checks = 0;
static void need(bool ok, const std::string& m) { ++checks; if (!ok) throw std::runtime_error(m); }

// Compile-time facts.
static_assert(b_sat(3227, 641) == 6 && b_sat(3227, 646) == 5);      // the knee sits next to an integer
static_assert(Lag<64, 8>::depth == 6 && Lag<64, 8>::report.peak_live == 6 && Lag<64, 8>::report.waits == 64);
static_assert(Lag<64, 4>::depth == 4 && Lag<3, 8>::depth == 3 && Lag<1, 1>::report.waits == 1);
static_assert(Lag<64, 16, 2048, 8>::smem_bytes == 16384);
static_assert(Lowered<"RRWRWW", 2>::report.waits == 3);
static_assert(verify(lower<8>("RW", 2, 1), 1, 1).fail == Fail::None);
static_assert(!lower<8>("WR", 2, 1).ok && !lower<8>("RRWW", 4, 1).ok);

// v2.1: depth from tile size, checked against the definition of the knee and against BronzeDialQueueTheoremV21.lean.
static_assert(saturation_depth(2048, Sm86Latency, Sm86Drain) == 6 && saturation_depth(1024, Sm86Latency, Sm86Drain) == 11 && saturation_depth(512, Sm86Latency, Sm86Drain) == 21);
static_assert(optimal_depth(2048, Sm86Latency, Sm86Drain) == 6 && optimal_depth(1024, Sm86Latency, Sm86Drain) == 8 && optimal_depth(512, Sm86Latency, Sm86Drain) == 8);
static_assert(optimal_depth(2048, 323, 32) == 6 && optimal_depth(512, 323, 32) == 8 && saturation_depth(512, 323, 32) == 21);
static_assert(saturation_depth(0, 323, 32) == 0 && saturation_depth(2048, 0, 32) == 0 && saturation_depth(2048, 323, -1) == 0 && saturation_depth(2'000'000, 323, 32) == 0);
static_assert(AutoLag<64, 16, 2048>::depth == 6 && AutoLag<64, 16, 512>::depth == 8 && AutoLag<64, 4, 512>::depth == 4);
constexpr bool knee_is_least() {
    for (int s = 64; s <= 4096; s += 64) for (int l = 1; l <= 600; l += 23) for (int r = 1; r <= 128; r += 7) {
        const long k = saturation_depth(s, l, r);
        if (k * s < long(l) * r || (k - 1) * s >= long(l) * r) return false;
    }
    return true;
}
static_assert(knee_is_least());
// v2.1: bank layouts of the 32x32 tile, all 32 row warps and all 32 column warps, both ways of reading.
constexpr int passes(int kind, unsigned fixed) {           // largest number of lanes on one bank
    int count[Banks]{}, worst = 0;
    for (unsigned lane = 0; lane < Banks; ++lane) {
        const unsigned row = kind & 1 ? lane : fixed, col = kind & 1 ? fixed : lane;
        const unsigned bank = (kind & 2 ? row * Banks + col : swizzled_smem_word(row, col)) % Banks;
        if (++count[bank] > worst) worst = count[bank];
    }
    return worst;
}
constexpr bool tile_banks_ok() {
    for (unsigned f = 0; f < Banks; ++f) if (passes(0, f) != 1 || passes(1, f) != 1 || passes(2, f) != 1 || passes(3, f) != 32) return false;
    bool seen[Banks * Banks]{};
    for (unsigned r = 0; r < Banks; ++r) for (unsigned c = 0; c < Banks; ++c) {
        const unsigned w = swizzled_smem_word(r, c);
        if (w >= Banks * Banks || seen[w] || w / Banks != r) return false;        // a bijection that keeps the row
        if (swizzled_smem_col(r, swizzled_smem_col(r, c)) != c || swizzled_smem_col(r, c) != swizzled_smem_col(c, r)) return false;
        seen[w] = true;
    }
    return true;
}
static_assert(tile_banks_ok());
constexpr int stride_passes(unsigned s) {
    int count[Banks]{}, worst = 0;
    for (unsigned lane = 0; lane < Banks; ++lane) if (int& c = count[swizzled_smem_col(s * lane / Banks, s * lane % Banks)]; ++c > worst) worst = c;
    return worst;
}
static_assert(stride_passes(1) == 1 && stride_passes(2) == 1 && stride_passes(4) == 1 && stride_passes(8) == 1 && stride_passes(16) == 1 && stride_passes(32) == 1);
static_assert(stride_passes(64) == 2 && stride_passes(1024) == 32 && stride_passes(31) == 31 && stride_passes(33) == 32);

// Adversarial machine: a copy lands only when a wait forces it. Slots hold tile tags.
struct Ring {
    std::vector<int> slot; std::vector<std::pair<int, int>> flight; int next = 0; std::string ptx;
    explicit Ring(int b) : slot(std::size_t(b), -1) {}
    template <int I, int S> void read() { rd(I, S); }
    template <int K> void wait() { static_assert(K >= 0 && K < 8); wt(K); }
    template <int S> void sink() { sk(S); }
    void rd(int i, int s) {
        for (auto& f : flight) need(f.second != s, "copy into a slot with a copy in flight");
        need(slot.at(std::size_t(s)) == -1, "overwrote a live tile");
        flight.push_back({i, s}); ptx += "cp.async.commit_group;";
    }
    void wt(int k) {
        while (int(flight.size()) > k) { slot.at(std::size_t(flight[0].second)) = flight[0].first; flight.erase(flight.begin()); }
        ptx += "cp.async.wait_group " + std::to_string(k) + ";";
    }
    void sk(int s) { need(slot.at(std::size_t(s)) == next, "sink saw the wrong tile"); slot[std::size_t(s)] = -1; ++next; }
    void end(int n) { need(next == n && flight.empty(), "unfinished"); }
};
template <std::size_t C> void replay(const Program<C>& p, int n, int b) {
    Ring m(b);
    for (std::size_t i = 0; i < p.size; ++i) {
        const Op x = p.op[i];
        if (x.kind == Kind::Read) m.rd(x.tile, x.arg); else if (x.kind == Kind::Wait) m.wt(x.arg); else m.sk(x.arg);
    }
    m.end(n);
}
template <std::size_t C> std::pair<std::string, std::string> text(const Program<C>& p) {
    std::pair<std::string, std::string> s;
    for (std::size_t i = 0; i < p.size; ++i)
        if (p.op[i].kind == Kind::Wait) s.second += char('0' + p.op[i].arg);
        else s.first += p.op[i].kind == Kind::Read ? 'R' : 'W';
    return s;
}
template <class S> void templated() {
    Ring m(S::slots);
    emit<S>(m);
    m.end(S::tiles);
    need(m.ptx.find("switch") == std::string::npos && std::size_t(std::count(m.ptx.begin(), m.ptx.end(), ';')) == std::size_t(2 * S::tiles), "literal stream");
}
template <int B, int... N> void grid(std::integer_sequence<int, N...>) { (templated<Lag<N + 1, B>>(), ...); }

int main(int argc, char** argv) try {
    need(argc == 2, "usage: test programs_from_tapes.csv");
    grid<1>(std::make_integer_sequence<int, 64>{}); grid<2>(std::make_integer_sequence<int, 64>{});
    grid<3>(std::make_integer_sequence<int, 64>{}); grid<4>(std::make_integer_sequence<int, 64>{});
    grid<5>(std::make_integer_sequence<int, 64>{}); grid<6>(std::make_integer_sequence<int, 64>{});
    grid<8>(std::make_integer_sequence<int, 64>{});
    templated<AutoLag<64, 16, 512>>(); templated<AutoLag<64, 16, 1024>>(); templated<AutoLag<64, 16, 2048>>();
    // Every recorded program: our lowering must equal the order and literals that ran on the GPU.
    std::ifstream f(argv[1]); std::string line; std::getline(f, line);
    using Big = Program<1024>;
    int total = 0, lagrows = 0, interleaved = 0; std::map<int, long> t; std::map<std::string, int> arms;
    struct Lagged { int n, b, d, id; }; std::vector<Lagged> cells;
    while (std::getline(f, line)) {
        std::vector<std::string> v; std::stringstream s(line); for (std::string x; std::getline(s, x, ',');) v.push_back(x);
        need(v.size() == 13, "columns");
        const int n = std::stoi(v[2]), b = std::stoi(v[3]), param = std::stoi(v[5]);
        const bool fence = v[1] == "fence" || (v[1] == "sweep" && v[4] != "linear") || (v[1] == "depth" && param == 1);
        const Big p = lower<1024>(v[10].c_str(), v[10].size(), b, fence);
        const auto rep = verify(p, n, b);
        need(rep.fail == Fail::None, "rejected " + line);
        need(text(p) == std::make_pair(v[10], v[11]), "differs from the measured kernel " + line);
        std::string merged;
        for (std::size_t i = 0; i < p.size; ++i) merged += p.op[i].kind == Kind::Read ? 'R' : p.op[i].kind == Kind::Sink ? 'W' : char('0' + p.op[i].arg);
        interleaved += merged == v[12];
        replay(p, n, b); ++total; ++arms[v[1]];
        if (v[1] == "static" && v[4] == "lag" && param <= MaxGroups) {
            const Big q = lag<1024>(n, b, param);
            need(q.ok && text(q) == std::make_pair(v[10], v[11]), "lag synthesis differs " + line);
            need(q.size == p.size && std::equal(p.op, p.op + p.size, q.op), "op mismatch"); ++lagrows;
        }
        if (v[1] == "static") { t[std::stoi(v[0])] = std::stol(v[9]); cells.push_back({n, b, v[4] == "lag" ? param : 0, std::stoi(v[0])}); }
    }
    need(total == 1518, "row count");
    // Mutations must be caught.
    int killed = 0, tried = 0;
    for (int d = 1; d <= 8; ++d) {
        const auto good = lag<1024>(24, d, d);
        for (std::size_t i = 0; i < good.size; ++i) {
            auto m = good;
            if (m.op[i].kind == Kind::Wait) ++m.op[i].arg;                               // looser wait
            else { for (std::size_t j = i; j + 1 < m.size; ++j) m.op[j] = m.op[j + 1]; --m.size; }   // drop an op
            ++tried; killed += verify(m, 24, d).fail != Fail::None;
        }
    }
    need(killed == tried, "a mutant survived");
    // Closed form equals the recurrence, is monotone in B, and is flat from b_sat on.
    for (int L = 1; L <= 40; ++L) for (int g = 1; g <= 12; ++g) for (int b = 1; b <= 12; ++b) {
        std::vector<std::int64_t> t;
        for (int i = 0; i < 60; ++i) {
            std::int64_t x = i ? t[std::size_t(i - 1)] + g : 0;
            if (i >= b) x = std::max<std::int64_t>(x, t[std::size_t(i - b)] + L);
            t.push_back(x);
            need(finish(i, b, L, g) == x && finish(i, b + 1, L, g) <= x, "closed form");
            if (b >= b_sat(L, g)) need(x == std::int64_t(g) * i, "plateau");
        }
        if (b < b_sat(L, g)) need(finish(b, b, L, g) > std::int64_t(g) * b, "knee is exact");
    }
    // Silicon regret: measured time of the synthesized depth against the best measured order in its (N,B) cell.
    std::map<std::pair<int, int>, long> best, ours;
    for (auto& c : cells) { auto k = std::make_pair(c.n, c.b); long x = t.at(c.id); if (!best.count(k) || x < best[k]) best[k] = x; if (c.d == std::min({c.b, MeasuredBSat, c.n})) ours[k] = x; }
    double worst = 0; std::pair<int, int> at{}; int exact = 0;
    for (auto& [k, x] : ours) { double r = double(x) / double(best.at(k)) - 1; exact += x == best.at(k); if (r > worst) { worst = r; at = k; } }
    std::cout << "recorded programs matched " << total << "/1518 (merged op order equal in " << interleaved << ")  lag schedules synthesized byte-equal " << lagrows
              << "\ntemplated schedules emitted and replayed 451  32x32 bank layouts 64/64 warps conflict-free  mutants killed " << killed << '/' << tried
              << "\nsilicon regret of depth min(B,6): cells " << ours.size() << " of " << best.size() << ", best measured order in " << exact
              << ", worst " << 100 * worst << "% at N=" << at.first << " B=" << at.second << "\nchecks " << checks << " PASS\n";
    return 0;
} catch (const std::exception& e) { std::cerr << "FAIL " << e.what() << '\n'; return 1; }
