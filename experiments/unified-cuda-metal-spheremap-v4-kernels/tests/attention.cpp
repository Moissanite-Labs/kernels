#include "inputs.hpp"
#include <complex>
#include <iostream>
#include <numeric>

namespace {
using namespace loxo;

// Independent integer recurrence with no early stop.
unsigned winner(const std::uint32_t* c) {
    std::uint64_t p[6], q[6], den=1;
    std::copy_n(c,6,p);
    for (unsigned t=0; t<22; ++t,den*=4) {
        for (unsigned k=0; k<6; ++k) {
            const auto j=k%3;
            q[k]=c[k+6]*den+p[j]+p[3+j]+p[c[12+k/3]==1 ? 3+j : j];
        }
        std::copy_n(q,6,p);
    }
    return unsigned(std::max_element(p,p+3)-p);
}

// Complex arithmetic, materialised scores, two-pass normalisation.
std::vector<double> oracle(const Head& a, const Words& labels) {
    using C = std::complex<double>;
    std::vector<double> out(a.v.size());
    for (std::size_t i=0; i<a.n; ++i) {
        const unsigned w=a.gated ? winner(&a.clock[14*i]) : 0;
        require(labels[i]==w);
        std::vector<double> logits(a.n,-std::numeric_limits<double>::infinity());
        for (std::size_t j=0; j<a.n; ++j) if (!a.gated || j%3==w) {
            C sum{};
            for (unsigned h=0; h<a.d; h+=2) {
                auto u=i*a.d+h, v=j*a.d+h;
                const double b=a.beta[h/2];
                const C exponent(-b*b,a.omega[h/2]);
                sum += C(a.q[u],-a.q[u+1])*C(a.k[v],a.k[v+1])*
                       std::exp(exponent*((double(i)-j)/a.unit));
            }
            logits[j]=sum.real()/std::sqrt(a.d);
        }
        const double m=*std::max_element(logits.begin(),logits.end());
        for (double& v : logits) v=std::exp(v-m);
        const double z=std::accumulate(logits.begin(),logits.end(),0.);
        for (std::size_t j=0; j<a.n; ++j)
            for (unsigned k=0; k<a.d; ++k) out[i*a.d+k] += (logits[j]/z)*a.v[j*a.d+k];
    }
    return out;
}
} // namespace

int main() {
    using namespace loxo;
    double max_abs=0, max_rel=0;
    unsigned early=0, final=0, rejects=0;
    std::size_t outputs=0;
    constexpr unsigned cases=300;
    for (unsigned t=0; t<cases; ++t) {
        auto a=make_head(t==0 ? 1 : 3+(t*7)%39,2*(1+t%32),t%2,t+934);
        if (t%5==0) for (auto& q : a.q) q*=3000; // Overflow without max shift.
        if (t%9==0) std::fill(a.q.begin(),a.q.end(),0);
        if (t%7==0) a.unit=4;
        if (t%13==0) std::fill(a.beta.begin(),a.beta.end(),0);
        if (t%31==0) std::fill(a.v.begin(),a.v.end(),0);
        auto actual=attention(a);
        auto expected=oracle(a,actual.label);
        outputs+=actual.y.size();
        double loss=0, norm=0;
        for (unsigned i=0; i<a.n; ++i) if (a.gated) {
            if (actual.steps[i]<22) ++early;
            else ++final;
        }
        for (std::size_t k=0; k<expected.size(); ++k) {
            double diff=actual.y[k]-expected[k];
            require(std::isfinite(diff));
            max_abs=std::max(max_abs,std::abs(diff));
            loss+=diff*diff;
            norm+=expected[k]*expected[k];
        }
        if (norm==0) require(loss==0);
        else max_rel=std::max(max_rel,std::sqrt(loss/norm));
    }
    for (unsigned t=0; t<9; ++t) {
        auto a=make_head(5,6,true,123);
        switch (t) {
        case 0: a.clock[0]=0; break;
        case 1: a.clock[5]++; break;
        case 2: a.clock[13]=3; break;
        case 3: a.clock.pop_back(); break;
        case 4: a.v.pop_back(); break;
        case 5: a.unit=0; break;
        case 6: a.omega[0]=std::numeric_limits<float>::infinity(); break;
        case 7: a.beta[0]=500; break;
        case 8: a.d=5; break;
        }
        try { attention(a); } catch (const std::invalid_argument&) { ++rejects; }
    }
    require(max_abs<1e-7 && max_rel<1e-7 && rejects==9 && early && final);
    std::cout << "attention cases=" << cases << " outputs=" << outputs
              << " max_abs=" << max_abs << " max_relative_l2=" << max_rel
              << " early=" << early << " full=" << final << " rejects=" << rejects << '\n';
}
