#pragma once
#include "clock.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace loxo {
using Floats = std::vector<float>;
using Words = std::vector<std::uint32_t>;

inline void require(bool condition) {
    if (!condition) throw std::invalid_argument("invalid signed attention input");
}

struct Head {
    unsigned n, d;
    float unit;
    bool gated;
    Floats q, k, v, beta, omega;
    Words clock;
    void validate() const {
        require(n && d && !(d&1) && unit > 0 && std::isfinite(unit));
        require(!gated || n >= 3);
        const auto size = std::size_t(n)*d;
        require(q.size()==size && k.size()==size && v.size()==size);
        require(beta.size()==d/2 && omega.size()==d/2);
        for (const auto* values : {&q,&k,&v,&beta,&omega})
            for (float x : *values) require(std::isfinite(x));
        for (float b : beta) require(double(b)*b*(n-1)/unit <= 60);
        if (gated) {
            require(clock.size() == 14ull*n);
            for (std::size_t i = 0; i < clock.size(); i+=14) {
                for (unsigned r = 0; r < 12; r+=3) {
                    std::uint64_t sum = 0;
                    for (unsigned j=0; j<3; ++j) {
                        require(clock[i+r+j] > 0);
                        sum += clock[i+r+j];
                    }
                    require(sum == 16384);
                }
                for (unsigned j : {12u,13u}) require(clock[i+j]==1 || clock[i+j]==2);
            }
        }
    }
};

struct Result { std::vector<double> y; Words label, steps; };

// Only keys undergo transport. ClockGate picks a residue class per query.
// Online rescaling keeps working memory independent of context length.
inline Result attention(const Head& a) {
    a.validate();
    Result out{std::vector<double>(a.q.size()), Words(a.n), Words(a.n)};
    std::vector<double> numerator(a.d);
    for (std::size_t i=0; i<a.n; ++i) {
        auto gate = a.gated ? clock_gate(&a.clock[i*14]) : Decision{0,0};
        out.label[i] = gate.label;
        out.steps[i] = gate.steps;
        std::fill(numerator.begin(), numerator.end(), 0.);
        double maximum = -std::numeric_limits<double>::infinity(), mass = 0;
        for (std::size_t j=gate.label; j<a.n; j+=a.gated ? 3 : 1) {
            const double t = (double(i)-double(j))/a.unit;
            double dot = 0;
            for (unsigned p=0; p<a.d/2; ++p) {
                const double b = a.beta[p], theta = a.omega[p]*t;
                const double scale = std::exp(-b*b*t);
                const double c = scale*std::cos(theta), s = scale*std::sin(theta);
                const auto x = i*a.d+std::size_t(2)*p, y = j*a.d+std::size_t(2)*p;
                dot += a.q[x]*(c*a.k[y] - s*a.k[y+1])
                     + a.q[x+1]*(s*a.k[y] + c*a.k[y+1]);
            }
            const double score = dot/std::sqrt(double(a.d));
            require(std::isfinite(score));
            const double m = std::max(maximum, score);
            const double r = std::exp(maximum-m), w = std::exp(score-m);
            mass = mass*r+w;
            for (unsigned p=0; p<a.d; ++p)
                numerator[p] = numerator[p]*r+w*a.v[j*a.d+p];
            maximum = m;
        }
        for (unsigned p=0; p<a.d; ++p) out.y[i*a.d+p] = numerator[p]/mass;
    }
    return out;
}
} // namespace loxo
