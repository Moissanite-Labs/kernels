// Law S2 in C++: a second implementation of law_s2.py. validate.py requires both to agree on every kernel, to the eighth of a cycle.
#pragma once
#include <algorithm>
#include <array>
#include <vector>
namespace s2 {
struct Ins { char c; int stall, wb, rb, mask, k; };
using Tape = std::vector<Ins>;
using Theta = std::array<long, 6>;                        // occ, lds, lat, gap, pd, w in 1/8 cycle
inline constexpr long U = 8;
inline long law(const Tape& tape, const Theta& th) {
    const auto [occ, lds, lat, gap, pd, w] = th;
    long t = 0, head = 0, gfree = 0, lfree = 0, land = 0;
    std::array<long, 8> rel{};
    static thread_local std::vector<long> sent, fin;
    static thread_local std::vector<std::size_t> groups;
    sent.clear(); fin.clear(); groups.clear();
    std::size_t done = 0, retired = 0;
    int run = 0;
    for (const Ins& x : tape) {
        for (int b = 0; b < 6; ++b) if (x.mask >> b & 1) t = std::max(t, rel[std::size_t(b)]);
        if (x.c == 'Q') {
            const long j = long(groups.size()) - x.k;
            if (j > long(retired)) {
                const std::size_t end = groups[std::size_t(j) - 1];
                while (done < end) land = std::max(land, fin[done++]);
                t = std::max(t, land);
                retired = std::size_t(j);
            }
        } else if (x.c == 'G') {
            const long s = std::max({t, gfree, head});
            gfree = s + gap; head = s; run = 0;
            sent.push_back(s); fin.push_back(s + lat);
            rel[std::size_t(x.rb)] = std::max(rel[std::size_t(x.rb)], s);
        } else if (x.c == 'S') {
            const long s = std::max({t, lfree, head});
            run = done == fin.size() ? run + 1 : 0;
            const long hold = run > 4 ? occ + w : occ;
            lfree = s + hold; head = s;
            rel[std::size_t(x.wb)] = std::max(rel[std::size_t(x.wb)], s + hold + lds);
            long push = pd, prev = s;
            for (std::size_t i = done; i < fin.size() && push > 0; ++i) {
                const long f = fin[i];
                if (f > s && sent[i] <= s) {
                    push -= std::max(0L, f - prev - gap);
                    prev = f;
                    if (push > 0) fin[i] = f + push;
                }
            }
        } else if (x.c == 'C') groups.push_back(fin.size());
        else if (x.c == 'E') return t;
        t += std::max(x.stall, 1) * U;
    }
    return -1;
}
}  // namespace s2
