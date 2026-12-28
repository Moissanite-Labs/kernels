#pragma once
#include "../src/cpp/projection.hpp"
#include "inputs.hpp"
#include <cstring>

// The three expert matrices share one codebook and one column sign vector.
// The dense reference evaluates every expert before selecting the answer.
struct Trial {
    static constexpr unsigned experts=3, batch=8;
    const unsigned rows, cols, seed;
    const sphere::Packed p;
    const loxo::Words route{2,0,1,1,2,0,0,2};
    sphere::Floats x, expected;

    Trial(unsigned bits,bool fold,unsigned m=256,unsigned k=768)
        : rows(m), cols(k), seed(98765+bits+fold*11),
          p(sphere::sample(std::size_t(rows)*experts,cols,bits,fold,seed)), x(std::size_t(batch)*cols) {
        std::mt19937 gen(seed+101);
        for (auto& a : x) a=float(int(gen()%65537)-32768)/32768.f;
        auto y=sphere::reference(p,x,batch);
        const auto fused=sphere::project(p,x,batch);
        if (std::memcmp(y.data(),fused.data(),y.size()*sizeof(float)))
            throw std::runtime_error("fixture projection mismatch");
        for (unsigned t=0; t<batch; ++t) {
            auto start=y.begin()+(std::size_t(t)*experts+route[t])*rows;
            expected.insert(expected.end(),start,start+rows);
        }
    }
};
