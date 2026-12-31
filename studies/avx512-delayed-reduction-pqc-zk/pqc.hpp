#pragma once
#include "inline_policy.hpp"
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <immintrin.h>
#include <stdexcept>

// Forward NTT only. Inputs and outputs are disjoint sequences of 256
// canonical uint32_t coefficients per polynomial. No Montgomery domain
// conversion is required at either API boundary.
namespace pqc {
struct Plan {
private:
    using V = __m512i;
    using U = std::uint32_t;
    using W = std::uint64_t;
    static constexpr U K = 3329, D = 8380417;
    static constexpr W R = W{1} << 52;
    U p;
    U roots[256]{};

    struct KyberKey { V w, winv; };
    // Packed across adjacent coefficients. Each small stage transposes
    // pairs of registers so that each lane has an independent butterfly.
    KyberKey ky[24]{};
    struct Perm { V lo, hi; };
    Perm kp[5]{};

    // Two breadth-first levels in one register group. z is the parent,
    // u, v are its left and right children. mu denotes a Shoup reciprocal.
    struct DilithiumKey { V z, zmu, u, v, zu, nzv, umu, vmu; };
    DilithiumKey dk[21]{};

    void plan_kyber() {
        // Track original dword positions inside a pair of registers.
        // Keep each new permutation live until the final output shuffle.
        U pos[32];
        for (U l=0;l<32;++l) pos[l]=l;
        for (unsigned level = 0; level < 7; ++level) {
            unsigned stride = 128u >> level;
            unsigned blocks = stride >= 32 ? 1u << level : 4u;
            unsigned base = stride >= 32 ? 1u << level : 8 + (level-3)*4;
            if (stride < 32) {
                alignas(64) U lo[16], hi[16], tmp[32], rev[32];
                for (U l=0;l<16;++l) {
                    lo[l]=l+(l/(stride/2))*(stride/2);
                    hi[l]=lo[l]+stride/2;
                    tmp[l]=pos[lo[l]];
                    tmp[l+16]=pos[hi[l]];
                }
                kp[level-3]={_mm512_load_si512(lo),_mm512_load_si512(hi)};
                for (U l=0;l<32;++l) { pos[l]=tmp[l]; rev[tmp[l]]=l; }
                if (stride==2)
                    kp[4]={_mm512_load_si512(rev),_mm512_load_si512(rev+16)};
            }
            for (unsigned b = 0; b < blocks; ++b) {
                alignas(64) std::uint16_t w[32], winv[32];
                for (unsigned lane = 0; lane < 32; ++lane) {
                    U k = (1u << level) + (stride >= 32 ? b : (32*b+pos[lane/2])/stride);
                    int c = int((roots[k] << 16) % K);
                    if (c > int(K/2)) c -= int(K);
                    w[lane] = std::uint16_t(c);
                    winv[lane] = std::uint16_t(w[lane]*62209u);
                }
                ky[base+b] = {_mm512_load_si512(w), _mm512_load_si512(winv)};
            }
        }
    }
    static W shoup(W w) { return W((__uint128_t(w) << 52) / D); }
    void plan_dilithium() {
        unsigned id = 0;
        for (unsigned stride : {64u,16u,4u,1u}) {
            unsigned blocks = stride >= 8 ? 64/stride : 8;
            for (unsigned b = 0; b < blocks; ++b) {
                alignas(64) W keys[8][8];
                for (unsigned lane = 0; lane < 8; ++lane) {
                    unsigned k = 64/stride + (stride >= 8 ? b : (8*b+lane)/stride);
                    W z=roots[k], u=roots[2*k], v=roots[2*k+1];
                    keys[0][lane]=z; keys[1][lane]=shoup(z);
                    keys[2][lane]=u; keys[3][lane]=v;
                    keys[4][lane]=z*u%D; keys[5][lane]=(D-z)*v%D;
                    keys[6][lane]=shoup(u); keys[7][lane]=shoup(v);
                }
                dk[id++] = {_mm512_load_si512(keys[0]), _mm512_load_si512(keys[1]),
                            _mm512_load_si512(keys[2]), _mm512_load_si512(keys[3]),
                            _mm512_load_si512(keys[4]), _mm512_load_si512(keys[5]),
                            _mm512_load_si512(keys[6]), _mm512_load_si512(keys[7])};
            }
        }
    }

    static inline V kcanon(V x) {
        const V q = _mm512_set1_epi16(K);
        V h = _mm512_srai_epi16(_mm512_mulhi_epi16(x, _mm512_set1_epi16(20159)),10);
        V r = _mm512_sub_epi16(x,_mm512_mullo_epi16(h,q));
        return _mm512_min_epu16(r,_mm512_sub_epi16(r,q));
    }
    template<bool Lazy>
    static inline void kbutterfly(V &a, V &b, const KyberKey &k) {
        const V q = _mm512_set1_epi16(K);
        V y = _mm512_mullo_epi16(b,k.winv);
        V t = _mm512_sub_epi16(_mm512_mulhi_epi16(b,k.w),_mm512_mulhi_epi16(y,q));
        if constexpr (!Lazy)
            t = _mm512_add_epi16(t,_mm512_and_si512(q,_mm512_srai_epi16(t,15)));
        V s = _mm512_add_epi16(a,t), d = _mm512_sub_epi16(a,t);
        if constexpr (!Lazy) {
            s = _mm512_min_epu16(s,_mm512_sub_epi16(s,q));
            d = _mm512_min_epu16(d,_mm512_add_epi16(d,q));
        }
        a=s; b=d;
    }
    template<bool Lazy>
    inline void kyber(const U *src, U *dst) const {
        V x[8];
        for (unsigned i=0;i<8;i++) {
            __m256i a = _mm512_cvtepi32_epi16(_mm512_loadu_si512(src+32*i));
            __m256i b = _mm512_cvtepi32_epi16(_mm512_loadu_si512(src+32*i+16));
            x[i] = _mm512_inserti64x4(_mm512_castsi256_si512(a),b,1);
        }
        for (unsigned stride=4;stride;stride>>=1)
            for (unsigned i=0;i<8;i+=2*stride)
                for (unsigned j=i;j<i+stride;j++)
                    kbutterfly<Lazy>(x[j],x[j+stride],ky[(8+i)/(2*stride)]);
        for (unsigned stage=0;stage<4;stage++) {
            const auto &m = kp[stage];
            for (unsigned i=0;i<8;i+=2) {
                V a = _mm512_permutex2var_epi32(x[i],m.lo,x[i+1]);
                V b = _mm512_permutex2var_epi32(x[i],m.hi,x[i+1]);
                kbutterfly<Lazy>(a,b,ky[8+4*stage+i/2]);
                x[i]=a;
                x[i+1]=b;
            }
        }
        for (unsigned i=0;i<8;i+=2) {
            V a=x[i], b=x[i+1];
            x[i]=_mm512_permutex2var_epi32(a,kp[4].lo,b);
            x[i+1]=_mm512_permutex2var_epi32(a,kp[4].hi,b);
        }
        for (unsigned i=0;i<8;i++) {
            V r=x[i];
            if constexpr (Lazy) r=kcanon(r);
            _mm512_storeu_si512(dst+32*i, _mm512_cvtepu16_epi32(_mm512_castsi512_si256(r)));
            _mm512_storeu_si512(dst+32*i+16, _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(r,1)));
        }
    }

    // IFMA52 splits unsigned products at bit 52. Low products below are
    // exact, not just low limbs. Only high-half quotient estimates use the
    // upper limb of a wider product.
    static inline V dmul(V x,V w,V wmu) {
        const V zero=_mm512_setzero_si512(), q=_mm512_set1_epi64(D);
        V h=_mm512_madd52hi_epu64(zero,x,wmu);
        return _mm512_sub_epi64(_mm512_madd52lo_epu64(zero,x,w),
                                _mm512_madd52lo_epu64(zero,h,q));
    }
    static inline V dbarrett(V x) {
        const V zero=_mm512_setzero_si512(), q=_mm512_set1_epi64(D);
        V h=_mm512_madd52hi_epu64(zero,x,_mm512_set1_epi64(R/D));
        return _mm512_sub_epi64(x,_mm512_madd52lo_epu64(zero,h,q));
    }
    static inline V dcanon(V r) {
        return _mm512_min_epu64(r,_mm512_sub_epi64(r,_mm512_set1_epi64(D)));
    }
    static inline V ddot(V x,V w,V y,V v) {
        V z = _mm512_madd52lo_epu64(_mm512_setzero_si512(),x,w);
        return dbarrett(_mm512_madd52lo_epu64(z,y,v));
    }
    LEAF_INLINE static inline void dbutterfly(V &a,V &b,V w,V wmu) {
        // With canonical b and nonzero w, t=q is impossible.
        V t=dmul(b,w,wmu);
        V s=dcanon(_mm512_add_epi64(a,t));
        V d=_mm512_sub_epi64(a,t);
        b=_mm512_min_epu64(d,_mm512_add_epi64(d,_mm512_set1_epi64(D)));
        a=s;
    }
    template<bool Lazy>
    LEAF_INLINE static inline void dgroup(V &a,V &b,V &c,V &d,const DilithiumKey &k) {
        if constexpr (Lazy) {
            V t=dmul(c,k.z,k.zmu);
            V u=ddot(b,k.u,d,k.zu);
            V v=ddot(b,k.v,d,k.nzv);
            V lo=_mm512_add_epi64(a,t);
            V hi=_mm512_sub_epi64(_mm512_add_epi64(a,_mm512_set1_epi64(D)),t);
            V bias=_mm512_set1_epi64(2*D);
            a=_mm512_add_epi64(lo,u);
            b=_mm512_sub_epi64(_mm512_add_epi64(lo,bias),u);
            c=_mm512_add_epi64(hi,v);
            d=_mm512_sub_epi64(_mm512_add_epi64(hi,bias),v);
        } else {
            dbutterfly(a,c,k.z,k.zmu);
            dbutterfly(b,d,k.z,k.zmu);
            dbutterfly(a,b,k.u,k.umu);
            dbutterfly(c,d,k.v,k.vmu);
        }
    }
    // Transpose two independent 4x4 arrays, one per 256-bit half.
    static inline void transpose4(V &a,V &b,V &c,V &d) {
        V lo=_mm512_setr_epi64(0,1,8,9,4,5,12,13), hi=_mm512_setr_epi64(2,3,10,11,6,7,14,15);
        V ac=_mm512_unpacklo_epi64(a,b), bd=_mm512_unpackhi_epi64(a,b);
        V eg=_mm512_unpacklo_epi64(c,d), fh=_mm512_unpackhi_epi64(c,d);
        a=_mm512_permutex2var_epi64(ac,lo,eg);
        b=_mm512_permutex2var_epi64(bd,lo,fh);
        c=_mm512_permutex2var_epi64(ac,hi,eg);
        d=_mm512_permutex2var_epi64(bd,hi,fh);
    }
    template<bool Lazy>
    static inline void dstore(U *dst,V r) {
        if constexpr (Lazy) r=dcanon(dbarrett(r));
        _mm256_storeu_si256(reinterpret_cast<__m256i_u*>(dst),_mm512_cvtepi64_epi32(r));
    }
    template<bool Lazy>
    inline void dilithium(const U *src,U *dst) const {
        V x[32];
        for (unsigned i=0;i<32;i++)
            x[i]=_mm512_cvtepu32_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i_u*>(src+8*i)));
        for (unsigned j=0;j<8;j++)
            dgroup<Lazy>(x[j],x[j+8],x[j+16],x[j+24],dk[0]);
        for (unsigned i=0;i<32;i+=8)
            for (unsigned j=i;j<i+2;j++)
                dgroup<Lazy>(x[j],x[j+2],x[j+4],x[j+6],dk[1+i/8]);
        for (unsigned i=0;i<32;i+=4) {
            V a=_mm512_shuffle_i64x2(x[i],x[i+2],0x44);
            V b=_mm512_shuffle_i64x2(x[i],x[i+2],0xee);
            V c=_mm512_shuffle_i64x2(x[i+1],x[i+3],0x44);
            V d=_mm512_shuffle_i64x2(x[i+1],x[i+3],0xee);
            dgroup<Lazy>(a,b,c,d,dk[5+i/4]);
            transpose4(a,b,c,d);
            dgroup<Lazy>(a,b,c,d,dk[13+i/4]);
            transpose4(a,b,c,d);
            dstore<Lazy>(dst+8*i,    _mm512_shuffle_i64x2(a,b,0x44));
            dstore<Lazy>(dst+8*i+8,  _mm512_shuffle_i64x2(c,d,0x44));
            dstore<Lazy>(dst+8*i+16, _mm512_shuffle_i64x2(a,b,0xee));
            dstore<Lazy>(dst+8*i+24, _mm512_shuffle_i64x2(c,d,0xee));
        }
    }

    void scalar(const U *src,U *dst) const {
        for (unsigned j=0;j<256;++j) dst[j]=src[j];
        unsigned k=1;
        for (unsigned step=128;step>=(p==K?2u:1u);step>>=1)
            for (unsigned i=0;i<256;i+=2*step) {
                U z=roots[k++];
                for (unsigned j=i;j<i+step;++j) {
                    U x=dst[j], y=U(W(dst[j+step])*z%p);
                    dst[j]=(x+y)%p;
                    dst[j+step]=(x+p-y)%p;
                }
            }
    }
public:
    explicit Plan(U prime) : p(prime) {
        if (p!=K && p!=D) throw std::invalid_argument("unsupported NTT modulus");
        unsigned layers=p==K?7:8, generator=p==K?17:1753;
        for (unsigned k=1;k<(1u<<layers);++k) {
            unsigned e=0;
            for (unsigned b=0;b<layers;++b) e=2*e+((k>>b)&1);
            W a=1,w=generator;
            for (;e;e>>=1) {
                if (e&1u) a=a*w%p;
                w=w*w%p;
            }
            roots[k]=U(a);
        }
        if (p==K) plan_kyber();
        else plan_dilithium();
    }
    void run(int variant,const U *src,U *dst,std::size_t count) const {
        if (variant<0 || variant>2) throw std::invalid_argument("invalid NTT variant");
        for (;count;--count,src+=256,dst+=256) {
            if (variant==0) scalar(src,dst);
            else if (p==K) {
                if (variant==1) kyber<false>(src,dst);
                else kyber<true>(src,dst);
            } else {
                if (variant==1) dilithium<false>(src,dst);
                else dilithium<true>(src,dst);
            }
        }
    }
};
} // namespace pqc
