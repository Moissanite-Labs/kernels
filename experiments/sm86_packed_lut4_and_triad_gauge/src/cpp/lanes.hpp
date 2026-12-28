#pragma once
#include <cmath>
#include <cstddef>
#include "layout.hpp"

// Shared by the CPU transaction test and the device compiler.
#ifdef __CUDACC__
#define LANE_FN __device__ __forceinline__
#define LANE_UNROLL _Pragma("unroll")
#else
#define LANE_FN inline
#define LANE_UNROLL
#endif
namespace lanes {
struct Tables {
    const unsigned short* meta;
    const unsigned char* bytes;
    const float *scalar, *polar, *signs;
};
LANE_FN float multiply_add(float a, float b, float c) {
#ifdef __CUDA_ARCH__
    return __fmaf_rn(a,b,c);
#else
    return std::fma(a,b,c);
#endif
}
struct Register {
    const float* table;
    float value;
    LANE_FN float operator()(unsigned digit) const {
#ifdef __CUDA_ARCH__
        return __shfl_sync(0xffffffffu,value,digit);
#else
        return table[digit];
#endif
    }
};

// Each lane decodes a row. All lanes execute the same shuffles, including
// tail rows and polar groups. One tile contains up to four groups per row.
template<unsigned Bits>
LANE_FN float group(const Tables& p, Register lut, const unsigned* tile,
                    unsigned t, unsigned row, unsigned g, unsigned header,
                    const float* x, const float* signs, float sum) {
    static_assert(Bits==3 || Bits==4,"width");
    constexpr unsigned words=2*Bits;
    unsigned data[words+1];
    LANE_UNROLL
    for (unsigned j=0; j<words; ++j)
        data[j]=tile[staging::address(4*words,row,std::size_t(words)*g+j,t)];
    data[words]=0;
    float z[64];
    LANE_UNROLL
    for (unsigned k=0; k<64; k+=2) {
        const std::size_t i=std::size_t(k)*Bits/32, offset=std::size_t(k)*Bits%32;
        unsigned pair=data[i]>>offset;
        if (offset+2*Bits>32) pair|=data[i+1]<<((32-offset)&31);
        pair&=(1u<<(2*Bits))-1;
        const float a=lut(pair&((1u<<Bits)-1)), b=lut(pair>>Bits);
        z[k]=(header&32768) ? p.polar[2ull*pair] : a;
        z[k+1]=(header&32768) ? p.polar[2ull*pair+1] : b;
    }
    if (header&16384) {
        LANE_UNROLL
        for (unsigned h=1; h<64; h*=2) {
            LANE_UNROLL
            for (unsigned j=0; j<64; ++j) if (!(j&h)) {
                const float a=z[j], b=z[j+h];
                z[j]=a+b;
                z[j+h]=a-b;
            }
        }
    }
    const int e=(header>>9)&31;
    const float mantissa=float((header&511)+(e ? 512 : 0));
    const float scale=ldexpf(mantissa,(e ? e : 1)-24);
    LANE_UNROLL
    for (unsigned k=0; k<64; ++k) {
        float w=(header&16384) ? (z[k]*.125f)*signs[k] : z[k];
        sum=multiply_add(w*scale,x[k],sum);
    }
    return sum;
}

// Flat pair groups may cross rows or expert boundaries. A record with six
// pairs occupies 25 bits, so four bounded byte loads always suffice.
LANE_FN float folded(const unsigned char* raw, std::size_t bytes, const float* book,
                     unsigned pairs, std::size_t pos, unsigned cols, const float* x) {
    float sum=0;
    const unsigned width=7+3*pairs, block=2*pairs;
    for (unsigned k=0; k<cols;) {
        const std::size_t bit=((pos+k)/block)*width, off=bit/8;
        unsigned rec=0;
        LANE_UNROLL
        for (unsigned j=0; j<4; ++j)
            if (off+j<bytes) rec|=unsigned(raw[off+j])<<(8*j);
        rec>>=bit%8;
        const std::size_t id=2ull*(rec&127);
        for (unsigned j=(pos+k)%block; j<block && k<cols; ++j,++k) {
            const unsigned flags=rec>>(7+3*(j/2));
            float w=book[id+((flags^j)&1)];
            if (flags&(2u<<(j&1))) w=-w;
            sum=multiply_add(w,x[k],sum);
        }
    }
    return sum;
}
} // namespace lanes
#undef LANE_FN
#undef LANE_UNROLL
