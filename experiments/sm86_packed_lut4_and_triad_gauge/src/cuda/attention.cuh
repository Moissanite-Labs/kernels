#pragma once
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>
#include "../cpp/clock.hpp"

namespace packed {
// A warp handles one query with up to 32 interleaved planes. All 32 lanes
// join every shuffle. Signed subtraction must precede division by unit.
struct Head {
    const float *q, *k, *v, *beta, *omega;
    const unsigned* clock;
    float* y;
    unsigned* label;
    unsigned n, d;
    float unit;
    bool gated;
};

__global__ void attention(Head a) {
    const unsigned i=blockIdx.x, lane=threadIdx.x; const std::size_t c=2ull*lane;
    const bool live=c<a.d;
    const auto dst=std::size_t(i)*a.d+c;
    unsigned w=0;
    if (lane==0) {
        if (a.gated) w=loxo::clock_gate(a.clock+14ull*i).label;
        a.label[i]=w;
    }
    w=__shfl_sync(0xffffffffu,w,0);
    float maximum=-CUDART_INF_F, mass=0, u=0, v=0;
    for (unsigned j=w; j<a.n; j+=a.gated ? 3 : 1) {
        const float t=float(static_cast<std::int64_t>(i)-static_cast<std::int64_t>(j))/a.unit;
        const auto src=std::size_t(j)*a.d+c;
        float score=0;
        if (live) {
            const float b=a.beta[lane], gain=expf(-b*b*t);
            float s, r;
            sincosf(t*a.omega[lane],&s,&r);
            const float x=a.k[src], y=a.k[src+1];
            score=gain*(a.q[dst]*(r*x-s*y)+a.q[dst+1]*(s*x+r*y));
        }
        for (unsigned delta=16; delta; delta>>=1)
            score+=__shfl_down_sync(0xffffffffu,score,delta);
        score=__shfl_sync(0xffffffffu,score,0)*rsqrtf(float(a.d));
        const float next=fmaxf(maximum,score);
        const float alpha=expf(maximum-next), beta=expf(score-next);
        maximum=next;
        mass=mass*alpha+beta;
        if (live) {
            u=u*alpha+beta*a.v[src];
            v=v*alpha+beta*a.v[src+1];
        }
    }
    if (live) {
        a.y[dst]=u/mass;
        a.y[dst+1]=v/mass;
    }
}
} // namespace packed
