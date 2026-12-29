#pragma once
#include "inline_policy.hpp"
#include <cstddef>
#include <cstdint>
#include <immintrin.h>

// Eight independent products per vector. Inputs and outputs are canonical SoA.
namespace wide {
using u64 = std::uint64_t;
using u128 = __uint128_t;
using Z = __m512i;
constexpr u64 gold = 0xffffffff00000001ULL;
constexpr u64 mers = 0x7fffffffULL;
constexpr u64 eps = 0xffffffffULL;
using std::size_t;

template<int D, bool G>
inline void oracle(const u64 *a, const u64 *b, u64 *c, size_t n) {
    constexpr u64 p = G ? gold : mers;
    for (size_t k=0; k<n; ++k) {
        u64 r[D] = {};
        for (int i=0; i<D; ++i) for (int j=0; j<D; ++j) {
            u64 t = u128(a[k+i*n])*b[k+j*n] % p;
            if constexpr (G) {
                int l = (i+j)%D;
                r[l] = (r[l] + u128(t)*(i+j >= D ? 7 : 1)) % p;
            } else {
                // i^2=-1, Y^2=2+i. Reduce Y first, then i.
                int it = (i&1)+(j&1), yt = (i>>1)+(j>>1);
                for (int s=0; s <= int(yt==2); ++s) {
                    int l = 2*(yt&1)+((it+s)&1);
                    u64 term = t*(yt==2 && s==0 ? 2 : 1);
                    r[l] = (r[l] + ((it+s)>=2 ? 2*p-term : term)) % p;
                }
            }
        }
        for (int i=0; i<D; ++i) c[k+i*n] = r[i];
    }
}

inline Z z(u64 a) { return _mm512_set1_epi64(static_cast<long long>(a)); }
inline Z add(Z a,Z b) { return _mm512_add_epi64(a,b); }
inline Z sub(Z a,Z b) { return _mm512_sub_epi64(a,b); }
inline Z mul(Z a,Z b) { return _mm512_mul_epu32(a,b); }
inline Z smul(Z a,Z b) { return _mm512_mul_epi32(a,b); }
inline Z high(Z a) { return _mm512_srli_epi64(a,32); }
inline Z low(Z a) { return _mm512_and_si512(a,z(eps)); }
inline Z ga(Z x,Z y) {
    Z t=add(x,y);
    auto fix=_mm512_cmplt_epu64_mask(t,x)|_mm512_cmpge_epu64_mask(t,z(gold));
    return _mm512_mask_add_epi64(t,fix,t,z(eps));
}
inline Z gs(Z x,Z y) {
    Z t=sub(x,y);
    return _mm512_mask_sub_epi64(t,_mm512_cmplt_epu64_mask(x,y),t,z(eps));
}
LEAF_INLINE inline Z g7(Z x) {
    Z t=ga(_mm512_slli_epi64(x,3),mul(_mm512_srli_epi64(x,61),z(eps)));
    return gs(t,x);
}
LEAF_INLINE inline Z gm(Z x,Z y) {
    Z xh=high(x), yh=high(y);
    Z aa=mul(x,y);
    Z bb=add(mul(xh,y),high(aa));
    Z cc=add(mul(x,yh),low(bb));
    Z hi=add(mul(xh,yh),add(high(bb),high(cc)));
    Z lo=_mm512_or_si512(low(aa),_mm512_slli_epi64(cc,32));
    return ga(gs(lo,high(hi)),mul(hi,z(eps)));
}

// Accumulate base-2^52 coefficients, with no carry propagation until the fold.
struct Acc {
    Z l=z(0), m=z(0), h=z(0);
    inline void mac(Z x,Z y,Z xh,Z yh) {
        l=_mm512_madd52lo_epu64(l,x,y);
        m=_mm512_madd52hi_epu64(m,x,y);
        m=_mm512_madd52lo_epu64(m,xh,y);
        m=_mm512_madd52lo_epu64(m,x,yh);
        h=_mm512_madd52hi_epu64(h,xh,y);
        h=_mm512_madd52hi_epu64(h,x,yh);
        h=_mm512_madd52lo_epu64(h,xh,yh);
    }
    inline void scale7() {
        l=sub(_mm512_slli_epi64(l,3),l);
        m=sub(_mm512_slli_epi64(m,3),m);
        h=sub(_mm512_slli_epi64(h,3),h);
    }
    inline Z finish() const {
        // 2^104 = -256 mod gold. Bias 2^48 keeps v unsigned.
        Z q=_mm512_srli_epi64(m,12);
        Z r=sub(q,z(1ULL<<16));
        Z v=sub(add(l,z((1ULL<<48)-(1ULL<<16))),add(low(r),_mm512_slli_epi64(h,8)));
        v=sub(v,_mm512_srai_epi64(r,32));
        Z a=_mm512_slli_epi64(r,32), b=_mm512_slli_epi64(m,52);
        Z w=add(a,b);
        v=_mm512_mask_add_epi64(v,_mm512_cmplt_epu64_mask(w,a),v,z(eps));
        return ga(w,v);
    }
};

template<int D, int K>
inline Z dot(const Z *x,const Z *y,const Z *xh,const Z *yh) {
    Acc a;
    if constexpr (K<D-1) {
        for(int j=K+1;j<D;++j) a.mac(x[j],y[K+D-j],xh[j],yh[K+D-j]);
        a.scale7();
    }
    for(int j=0;j<=K;++j) a.mac(x[j],y[K-j],xh[j],yh[K-j]);
    return a.finish();
}
template<int D>
inline void delayed_gold(const Z *x,const Z *y,Z *r) {
    Z xh[D],yh[D];
    for(int j=0;j<D;++j) {
        xh[j]=_mm512_srli_epi64(x[j],52);
        yh[j]=_mm512_srli_epi64(y[j],52);
    }
    r[0]=dot<D,0>(x,y,xh,yh);
    if constexpr(D>=2) r[1]=dot<D,1>(x,y,xh,yh);
    if constexpr(D>=3) r[2]=dot<D,2>(x,y,xh,yh);
    if constexpr(D>=4) r[3]=dot<D,3>(x,y,xh,yh);
}
template<int D, int K>
LEAF_INLINE inline Z standard_component(const Z *x,const Z *y) {
    Z a=gm(x[0],y[K]);
    for(int j=1;j<=K;++j) a=ga(a,gm(x[j],y[K-j]));
    if constexpr(K<D-1) {
        Z b=gm(x[K+1],y[D-1]);
        for(int j=K+2;j<D;++j) b=ga(b,gm(x[j],y[K+D-j]));
        a=ga(a,g7(b));
    }
    return a;
}
template<int D>
LEAF_INLINE inline void standard_gold(const Z *x,const Z *y,Z *r) {
    r[0]=standard_component<D,0>(x,y);
    if constexpr(D>=2) r[1]=standard_component<D,1>(x,y);
    if constexpr(D>=3) r[2]=standard_component<D,2>(x,y);
    if constexpr(D>=4) r[3]=standard_component<D,3>(x,y);
}

inline Z mfix(Z x) { return _mm512_min_epu64(x,sub(x,z(mers))); }
inline Z ma(Z x,Z y) { return mfix(add(x,y)); }
inline Z ms(Z x,Z y) { return mfix(sub(add(x,z(mers)),y)); }
inline Z fold(Z a) { return add(_mm512_and_si512(a,z(mers)),_mm512_srli_epi64(a,31)); }
inline Z mm(Z x,Z y) { return mfix(fold(mul(x,y))); }
inline Z center(Z x) {
    return _mm512_mask_sub_epi64(x,_mm512_cmpgt_epu64_mask(x,z(mers/2)),x,z(mers));
}
inline Z mf(Z t) { return mfix(fold(fold(t))); }
// The quadratic accumulators are below 2*p^2, so one fold is below 3*p.
// Two unsigned minima cover all three quotient intervals.
inline Z mq(Z t) { return mfix(mfix(fold(t))); }
inline Z mfinal(Z t) { return mf(add(t,z(mers<<32))); }

template<int D>
inline void delayed_mers(const Z *x,const Z *y,Z *r) {
    if constexpr(D==1) r[0]=mm(x[0],y[0]);
    if constexpr(D==2) {
        r[0]=mq(sub(add(mul(x[0],y[0]),z(mers*(mers-1))),mul(x[1],y[1])));
        r[1]=mq(add(mul(x[0],y[1]),mul(x[1],y[0])));
    }
    if constexpr(D==4) {
        Z a=center(x[0]),b=center(x[1]),c=center(x[2]),d=center(x[3]);
        Z e=center(y[0]),f=center(y[1]),g=center(y[2]),h=center(y[3]);
        Z u=sub(smul(c,g),smul(d,h)),v=add(smul(c,h),smul(d,g));
        r[0]=mfinal(add(sub(smul(a,e),smul(b,f)),sub(add(u,u),v)));
        r[1]=mfinal(add(add(smul(a,f),smul(b,e)),add(add(v,v),u)));
        r[2]=mfinal(sub(add(smul(a,g),smul(c,e)),add(smul(b,h),smul(d,f))));
        r[3]=mfinal(add(add(smul(a,h),smul(c,f)),add(smul(b,g),smul(d,e))));
    }
}
struct Pair { Z l,h; };
inline Pair pa(Pair a,Pair b) { return {ma(a.l,b.l),ma(a.h,b.h)}; }
inline Pair ps(Pair a,Pair b) { return {ms(a.l,b.l),ms(a.h,b.h)}; }
template<bool K>
inline Pair pm(Pair a,Pair b) {
    Z u=mm(a.l,b.l),v=mm(a.h,b.h);
    if constexpr (K) return {ms(u,v),ms(ms(mm(ma(a.l,a.h),ma(b.l,b.h)),u),v)};
    else return {ms(u,v),ma(mm(a.l,b.h),mm(a.h,b.l))};
}
template<int D,bool K>
inline void standard_mers(const Z *x,const Z *y,Z *r) {
    if constexpr(D==1) r[0]=mm(x[0],y[0]);
    else {
        Pair a{x[0],x[1]}, b{y[0],y[1]};
        Pair u=pm<K>(a,b);
        if constexpr (D==4) {
            Pair c{x[2],x[3]}, d{y[2],y[3]};
            Pair v=pm<K>(c,d), w;
            if constexpr (K) w=ps(ps(pm<K>(pa(a,c),pa(b,d)),u),v);
            else w=pa(pm<K>(a,d),pm<K>(c,b));
            u=pa(u,{ms(ma(v.l,v.l),v.h),ma(ma(v.h,v.h),v.l)});
            r[2]=w.l; r[3]=w.h;
        }
        r[0]=u.l; r[1]=u.h;
    }
}
inline Pair gp(Pair x,Pair y) {return {ga(x.l,y.l),ga(x.h,y.h)};}
inline Pair gd(Pair x,Pair y) {return {gs(x.l,y.l),gs(x.h,y.h)};}
LEAF_INLINE inline Pair gk(Pair x,Pair y) {
    Z u=gm(x.l,y.l),v=gm(x.h,y.h);
    return {ga(u,g7(v)),gs(gs(gm(ga(x.l,x.h),ga(y.l,y.h)),u),v)};
}
template<int D>
LEAF_INLINE inline void kara_gold(const Z *x,const Z *y,Z *r) {
    if constexpr (D==1) r[0]=gm(x[0],y[0]);
    if constexpr (D==2) {
        Pair a=gk({x[0],x[1]},{y[0],y[1]});
        r[0]=a.l; r[1]=a.h;
    }
    if constexpr(D==3) {
        Z t[3];
        for(int i=0;i<3;++i) t[i]=gm(x[i],y[i]);
        auto cross=[&](int i,int j){
            return gs(gs(gm(ga(x[i],x[j]),ga(y[i],y[j])),t[i]),t[j]);
        };
        r[0]=ga(t[0],g7(cross(1,2)));
        r[1]=ga(cross(0,1),g7(t[2]));
        r[2]=ga(cross(0,2),t[1]);
    }
    if constexpr(D==4) {
        Pair a{x[0],x[2]}, b{y[0],y[2]}, c{x[1],x[3]}, d{y[1],y[3]};
        Pair u=gk(a,b),v=gk(c,d),w=gd(gd(gk(gp(a,c),gp(b,d)),u),v);
        u=gp(u,{g7(v.h),v.l});
        r[0]=u.l; r[1]=w.l; r[2]=u.h; r[3]=w.h;
    }
}
template<int D,bool G,int V>
[[gnu::noinline]] inline void kernel(const u64 *a,const u64 *b,u64 *out,size_t n) {
    for(size_t k=0;k<n;k+=8) {
        Z x[D],y[D],r[D];
        for(int j=0;j<D;++j) {
            x[j]=_mm512_loadu_si512(a+k+n*j);
            y[j]=_mm512_loadu_si512(b+k+n*j);
        }
        if constexpr(G && V==1) standard_gold<D>(x,y,r);
        if constexpr(G && V==2) delayed_gold<D>(x,y,r);
        if constexpr(G && V==3) kara_gold<D>(x,y,r);
        if constexpr(!G && V==2) delayed_mers<D>(x,y,r);
        if constexpr(!G && V!=2) standard_mers<D,V==3>(x,y,r);
        for(int j=0;j<D;++j) _mm512_storeu_si512(out+k+n*j,r[j]);
    }
}
template<int D,bool G>
inline void dispatch(int v,const u64 *a,const u64 *b,u64 *out,size_t n) {
    if (v==0) return oracle<D,G>(a,b,out,n);
    if (v==1) return kernel<D,G,1>(a,b,out,n);
    if (v==2) return kernel<D,G,2>(a,b,out,n);
    if (v==3) return kernel<D,G,3>(a,b,out,n);
    __builtin_trap();
}
inline void run(u64 prime,int degree,int variant,const u64 *a,const u64 *b,u64 *out,size_t count) {
    if (prime==gold) {
        switch(degree) {
        case 1: return dispatch<1,true>(variant,a,b,out,count);
        case 2: return dispatch<2,true>(variant,a,b,out,count);
        case 3: return dispatch<3,true>(variant,a,b,out,count);
        case 4: return dispatch<4,true>(variant,a,b,out,count);
        }
    }
    if (prime==mers) {
        switch(degree) {
        case 1: return dispatch<1,false>(variant,a,b,out,count);
        case 2: return dispatch<2,false>(variant,a,b,out,count);
        case 4: return dispatch<4,false>(variant,a,b,out,count);
        }
    }
    __builtin_trap();
}
} // namespace wide
