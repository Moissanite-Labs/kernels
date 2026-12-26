// Deterministic lattice fit of Law S2. Usage: fit_s2 DATA FREE START...   (FREE: 6 digits, 1 = fitted. START: six comma-separated eighths.)
// DATA lines: set  measured  n_tokens, then the tokens. Job lines come from stdin: "set theta" -> fits that set; "eval theta" -> predictions.
#include "law_s2.hpp"
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
struct Row { double t; s2::Tape tape; };
using Set = std::vector<const Row*>;
static double loss(const Set& d, const s2::Theta& th) {
    double s = 0;
    for (const Row* r : d) { const double e = double(s2::law(r->tape, th)) / (double(s2::U) * r->t) - 1; s += std::fabs(e) + 20 * e * e; }
    return s / double(d.size());
}
static std::pair<s2::Theta, double> search(const Set& d, s2::Theta best, const std::string& free) {
    std::vector<s2::Theta> moves;
    for (std::size_t i = 0; i < 6; ++i) for (long a : {-1L, 1L}) if (free[i] == '1') {
        s2::Theta m{}; m[i] = a; moves.push_back(m);
        for (std::size_t j = i + 1; j < 6; ++j) if (free[j] == '1') for (long b : {-1L, 1L}) { auto q = m; q[j] = b; moves.push_back(q); }
    }
    double val = loss(d, best);
    std::set<s2::Theta> seen{best};
    for (long step : {32L, 8L, 2L, 1L}) for (bool moved = true; moved;) {
        moved = false;
        for (const auto& m : moves) {
            auto q = best; bool ok = true;
            for (std::size_t i = 0; i < 6; ++i) { q[i] += step * m[i]; ok = ok && q[i] >= 0; }
            if (!ok || !seen.insert(q).second) continue;
            const double v = loss(d, q);
            if (v < val) { best = q; val = v; moved = true; }
        }
    }
    return {best, val};
}
int main(int argc, char** argv) {
    if (argc != 2) return 2;
    std::ifstream f(argv[1]); std::map<std::string, std::vector<Row>> data; std::string name; double t; int m;
    while (f >> name >> t >> m) { Row r{t, {}}; for (int i = 0; i < m; ++i) { s2::Ins x{}; f >> x.c >> x.stall >> x.wb >> x.rb >> x.mask >> x.k; r.tape.push_back(x); } data[name].push_back(std::move(r)); }
    struct Job { std::string free; std::vector<std::string> sets; s2::Theta th; std::string out; };
    std::vector<Job> jobs; std::string line;
    while (std::getline(std::cin, line)) { std::istringstream s(line); Job j; std::string sets; s >> j.free >> sets; for (auto& x : j.th) s >> x; std::istringstream q(sets); for (std::string x; std::getline(q, x, ',');) j.sets.push_back(x); jobs.push_back(j); }
    std::size_t next = 0; std::mutex mu; std::vector<std::thread> pool;
    for (int w = 0; w < 6; ++w) pool.emplace_back([&] {
        for (;;) {
            std::size_t i; { std::lock_guard<std::mutex> g(mu); if (next == jobs.size()) return; i = next++; }
            Job& j = jobs[i]; Set d; for (const auto& s : j.sets) for (const auto& r : data.at(s)) d.push_back(&r);
            std::ostringstream o; o.precision(17);
            if (j.free == "eval") { for (const Row* r : d) o << s2::law(r->tape, j.th) << ' '; }
            else { const auto [th, v] = search(d, j.th, j.free); for (long x : th) o << x << ' '; o << v; }
            j.out = o.str();
        }
    });
    for (auto& p : pool) p.join();
    for (const auto& j : jobs) std::cout << j.out << '\n';
}
