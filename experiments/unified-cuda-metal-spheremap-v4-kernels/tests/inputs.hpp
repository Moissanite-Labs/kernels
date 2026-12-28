#pragma once
#include "../src/cpp/attention.hpp"
#include <random>

inline loxo::Head make_head(unsigned n, unsigned d, bool gated, unsigned seed) {
    loxo::Head a{n,d,64.f,gated,{},{},{},{},{},{}};
    std::mt19937 gen(seed);
    auto rnd = [&] {return float(int(gen()%65537)-32768)/32768.f;};
    for (auto* x : {&a.q,&a.k,&a.v})
        for (std::size_t i=0; i<std::size_t(n)*d; ++i) x->push_back(rnd());
    for (unsigned i=0; i<d/2; ++i) {
        a.beta.push_back(i==0 ? 0.f : rnd()*0.75f);
        a.omega.push_back(12*rnd());
    }
    for (unsigned i=0; i<n; ++i) {
        for (unsigned r=0; r<4; ++r) {
            unsigned u=1+gen()%16381, v=1+gen()%(16383-u);
            if (i%17==0) u=v=6000;
            a.clock.insert(a.clock.end(), {u,v,16384-u-v});
        }
        for (unsigned k=0; k<2; ++k) a.clock.push_back(1+gen()%2);
    }
    return a;
}
