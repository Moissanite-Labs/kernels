#ifndef AVX512_DELAYED_NTT_HPP
#define AVX512_DELAYED_NTT_HPP

#include <immintrin.h>
#include <cstdint>
#include <cstddef>
#include <stdexcept>
#include <vector>
#include <bit>

namespace ntt {
using U = std::uint32_t;
using L = std::uint64_t;
using V = __m512i;
using std::size_t;
constexpr U BB = 2013265921, KB = 2130706433, M = 2147483647;
struct Word { U a,b; };
struct Pair { V a,b; };
struct Four { Pair a,b,c,d; };

// Each packed qword contains one coefficient or a full 64-bit dot.
// Coefficients held as signed low limbs are multiplied with VPMULDQ.
inline V v(long long x) { return _mm512_set1_epi64(x); }
inline V load(const U* x) { return _mm512_cvtepi32_epi64(_mm256_loadu_si256((const __m256i*)x)); }
inline void save(U* x,V y) { _mm256_storeu_si256((__m256i*)x,_mm512_cvtepi64_epi32(y)); }
inline V add(V x,V y) { return _mm512_add_epi64(x,y); }
inline V sub(V x,V y) { return _mm512_sub_epi64(x,y); }
inline V prod(V x,V y) { return _mm512_mul_epi32(x,y); }
inline V uprod(V x,V y) { return _mm512_mul_epu32(x,y); }
inline V negate(V x) { return sub(v(0),x); }
inline V under(V t,V p) { return _mm512_mask_add_epi64(t,_mm512_cmplt_epi64_mask(t,v(0)),t,p); }
inline V over(V t,V p) { return _mm512_min_epu64(t,sub(t,p)); }
inline V center(V t,V p,V h) { return _mm512_mask_sub_epi64(t,_mm512_cmpgt_epi64_mask(t,h),t,p); }
inline V sym(V t,V p,V h) {
    t = _mm512_mask_add_epi64(t,_mm512_cmplt_epi64_mask(t,negate(h)),t,p);
    return center(t,p,h);
}
inline Pair plus(Pair x,Pair y) { return {add(x.a,y.a),add(x.b,y.b)}; }
inline Pair minus(Pair x,Pair y) { return {sub(x.a,y.a),sub(x.b,y.b)}; }
inline Pair rot(Pair x) { return {negate(x.b),x.a}; }
inline Pair times(Pair x,Pair y) {
    return {sub(prod(x.a,y.a),prod(x.b,y.b)),add(prod(x.a,y.b),prod(x.b,y.a))};
}
inline Four merge4(Pair a,Pair b,Pair c,Pair d) {
    Pair f=plus(a,b),g=minus(a,b),u=plus(c,d),w=rot(minus(c,d));
    return {plus(f,u),plus(g,w),minus(f,u),minus(g,w)};
}
inline V fold(V t) { return add(_mm512_and_si512(t,v(M)),_mm512_srai_epi64(t,31)); }
inline Pair shrink(Pair x) { return {fold(x.a),fold(x.b)}; }
inline Pair gamma8(Pair x) {
    return {_mm512_slli_epi64(sub(x.a,x.b),15),_mm512_slli_epi64(add(x.a,x.b),15)};
}
inline Pair finish(Pair x) {
    x=shrink(shrink(x));
    return {sym(x.a,v(M),v(M/2)),sym(x.b,v(M),v(M/2))};
}

// Subtractive REDC uses inv = p^{-1} mod 2^32. Split high halves
// BEFORE subtracting, so the implicit T-u*p need never fit int64_t.
template<bool Wide> inline V delayed(V t,V p,V h,V inv) {
    V u=prod(t,inv),q=_mm512_srai_epi64(t,32);
    if constexpr(Wide) {
        V z=sub(q,_mm512_srai_epi64(prod(u,p),32));
        return sym(z,p,h);
    } else {
        V z=sub(q,_mm512_srli_epi64(uprod(u,p),32));
        return _mm512_mask_add_epi64(z,_mm512_cmplt_epi64_mask(z,negate(h)),z,p);
    }
}
inline V standard(V x,V w,V p,V inv) {
    V t=prod(x,w);
    return under(_mm512_srai_epi64(sub(t,uprod(prod(t,inv),p)),32),p);
}
inline V mprod(V x,V y) { return over(fold(prod(x,y)),v(M)); }
inline Pair mstandard(Pair x,Pair w) {
    return {under(sub(mprod(x.a,w.a),mprod(x.b,w.b)),v(M)),
            over(add(mprod(x.a,w.b),mprod(x.b,w.a)),v(M))};
}

struct Layer {
    size_t s;
    int r;
    std::vector<U> re,im;
    Layer(size_t stride,int radix):s(stride),r(radix){}
    V real(size_t j,int k) const { return load(re.data()+j+s*k); }
    Pair complex(size_t j,int k) const { return {real(j,k),load(im.data()+j+s*k)}; }
};

struct Plan {
    U p,inv;
    size_t n;
    std::vector<U> rev,re,im;
    std::vector<Word> roots,temp;
    std::vector<Layer> layers[4];

    static Word mul(Word x,Word y,U m) {
        return {U((L(x.a)*y.a+L(m)*m-L(x.b)*y.b)%m),
                U((L(x.a)*y.b+L(x.b)*y.a)%m)};
    }
    static Word power(Word g,L e,U m) {
        Word z{1,0};
        while(e) { if(e&1) z=mul(z,g,m); g=mul(g,g,m); e>>=1; }
        return z;
    }
    Plan(U prime,size_t N): p(prime),inv(1),n(N) {
        if ((prime!=BB && prime!=KB && prime!=M) || !std::has_single_bit(n)
            || n<16 || n>(1u<<18))
            throw std::invalid_argument("NTT plan requires a supported prime and log2 N in [4,18]");
        for(int j=0;j<5;j++) inv*=2-p*inv;
        Word g=p==M?Word{2,1}:Word{p==BB?31u:3u,0};
        Word root=power(g,(p==M?L(p)*p-1:L(p)-1)/n,p);
        roots.resize(n);
        temp.resize(n);
        rev.resize(n);
        re.resize(n);
        im.resize(n);
        roots[0]={1,0};
        for(size_t j=1;j<n;j++) {
            roots[j]=mul(roots[j-1],root,p);
            rev[j]=(rev[j>>1]>>1) | U((j&1)*(n>>1));
        }
        if(roots[n/2].a!=p-1 || roots[n/2].b!=0)
            throw std::logic_error("invalid NTT root");
        for(int mode=1;mode<=3;mode++) {
            for(size_t s=1;s<n;) {
                int r=s<8 || mode==1?2:(mode==3 && 8*s<=n?8:(4*s<=n?4:2));
                bool signed_table=mode>1 && s>=8;
                Layer &t=layers[mode].emplace_back(s,r);
                auto column=[&](size_t k,size_t offset=0) {
                    auto repr=[&](U a) {
                        if(p!=M) a=U((L(a)<<32)%p);
                        return signed_table && a>p/2 ? U(a-p) : a;
                    };
                    for(size_t j=0;j<(s<8?8:s);j++) {
                        Word w=roots[(((j%s)+s*offset)*k*(n/(s*r)))%n];
                        t.re.push_back(repr(w.a));
                        if(p==M) t.im.push_back(repr(w.b));
                    }
                };
                if(r==2) column(1);
                else {
                    size_t d=r/4;
                    column(2*d); column(d); column(3*d);
                    if(p!=M) {
                        column(d,1); column(3*d,1);
                    }
                    if(r==8) {
                        for(size_t k=0;k<(p==M?1u:4u);k++) {
                            column(1,k); column(5,k); column(3,k); column(7,k);
                        }
                    }
                }
                s*=r;
            }
        }
    }

    // Independent scalar radix-2, ordinary residues, no Montgomery tables.
    void scalar(const U *in,U *out) {
        for(size_t j=0;j<n;j++) {
            size_t k=rev[j];
            temp[j]=p==M ? Word{in[2*k],in[2*k+1]} : Word{in[k],0};
        }
        for(size_t s=1;s<n;s*=2) {
            for(size_t i=0;i<n;i+=2*s) for(size_t j=0;j<s;j++) {
                Word a=temp[i+j], b=mul(temp[i+j+s],roots[(n/(2*s))*j],p);
                temp[i+j]={(a.a+b.a)%p,(a.b+b.b)%p};
                temp[i+j+s]={(a.a+p-b.a)%p,(a.b+p-b.b)%p};
            }
        }
        for(size_t j=0;j<n;j++) {
            if(p==M) { out[2*j]=temp[j].a; out[2*j+1]=temp[j].b; }
            else out[j]=temp[j].a;
        }
    }

    // Group two blocks of 8 bit-reversed values. At each short stage a
    // fixed permutation pairs operands, then restores contiguous order.
    template<int S,bool C> inline void short_stage(Pair& x,Pair& y,const Layer& t) const {
        constexpr auto lhs=[](int j){return j+(j&(-S));};
        constexpr auto idx=[](int j){return (j%S)+(j/(2*S))*S+(j&S?8:0);};
        V a=_mm512_setr_epi64(lhs(0),lhs(1),lhs(2),lhs(3),lhs(4),lhs(5),lhs(6),lhs(7));
        V b=add(a,v(S));
        V lo=_mm512_setr_epi64(idx(0),idx(1),idx(2),idx(3),idx(4),idx(5),idx(6),idx(7));
        V hi=add(lo,v(4));
        auto perm=[](V u,V k,V w) { return _mm512_permutex2var_epi64(u,k,w); };
        Pair l{perm(x.a,a,y.a),v(0)},r{perm(x.a,b,y.a),v(0)};
        if constexpr(C) {
            l.b=perm(x.b,a,y.b);
            r.b=perm(x.b,b,y.b);
        }
        if constexpr(S!=1) {
            if constexpr(C) r=mstandard(r,t.complex(0,0));
            else r.a=standard(r.a,t.real(0,0),v(p),v(inv));
        }
        auto butterfly=[&](V u,V w,V& d,V& e) {
            V z=over(add(u,w),v(p)), f=under(sub(u,w),v(p));
            d=perm(z,lo,f);
            e=perm(z,hi,f);
        };
        butterfly(l.a,r.a,x.a,y.a);
        if constexpr(C) butterfly(l.b,r.b,x.b,y.b);
    }
    template<bool C,bool Fast> void gather(const U* in,U* a,U* b,int mode) const {
        const auto& steps=layers[mode];
        for(size_t j=0;j<n;j+=16) {
            auto get=[&](size_t k)->Pair {
                __m256i ix=_mm256_loadu_si256((const __m256i*)(rev.data()+k));
                if constexpr(C) {
                    V z=_mm512_i32gather_epi64(ix,in,8);
                    return {_mm512_and_si512(z,v(0xffffffff)),_mm512_srli_epi64(z,32)};
                } else return {_mm512_cvtepu32_epi64(_mm256_i32gather_epi32((const int*)in,ix,4)),v(0)};
            };
            Pair x=get(j),y=get(j+8);
            short_stage<1,C>(x,y,steps[0]);
            short_stage<2,C>(x,y,steps[1]);
            short_stage<4,C>(x,y,steps[2]);
            auto store=[&](U* q,V z) { save(q,Fast?center(z,v(p),v(p/2)):z); };
            store(a+j,x.a); store(a+j+8,y.a);
            if constexpr(C) { store(b+j,x.b); store(b+j+8,y.b); }
        }
    }

    template<bool C> void baseline(const Layer& t,U* a,U* b) const {
        size_t s=t.s;
        for(size_t i=0;i<n;i+=s*2) for(size_t j=0;j<s;j+=8) {
            U* d=a+i+j;
            V x=load(d),y=load(d+s);
            if constexpr(C) {
                U* e=b+i+j;
                Pair z=mstandard({y,load(e+s)},t.complex(j,0));
                V f=load(e);
                save(e,over(add(f,z.b),v(p)));
                save(e+s,under(sub(f,z.b),v(p)));
                y=z.a;
            } else y=standard(y,t.real(j,0),v(p),v(inv));
            save(d,over(add(x,y),v(p)));
            save(d+s,under(sub(x,y),v(p)));
        }
    }
    template<int R,bool Last> void prime_stage(const Layer& t,U* a) const {
        size_t s=t.s;
        V one=v((L(1)<<32)%p);
        for(size_t i=0;i<n;i+=s*R) for(size_t j=0;j<s;j+=8) {
            U* d=a+i+j;
            auto term=[&](int k,int col) { return prod(load(d+s*k),t.real(j,col)); };
            auto emit=[&](int k,V z) {
                if constexpr(Last && R<=4) {
                    // |z| <= 4H^2, so signed correction is safe without
                    // splitting high halves and returns a value in (-p,p).
                    V q=sub(z,prod(prod(z,v(inv)),v(p)));
                    save(d+k*s,under(_mm512_srai_epi64(q,32),v(p)));
                } else {
                    z=delayed<R==8>(z,v(p),v(p/2),v(inv));
                    save(d+k*s,Last?under(z,v(p)):z);
                }
            };
            V y=term(1,0);
            if constexpr(R==2) {
                V x=load(d);
                y=delayed<false>(y,v(p),v(p/2),v(inv));
                save(d,under(add(x,y),v(p)));
                save(d+s,under(sub(x,y),v(p)));
            } else {
                V x=prod(load(d),one);
                V plusxy=add(x,y),minusxy=sub(x,y);
                V z=add(term(2,1),term(3,2));
                V w=add(term(2,3),term(3,4));
                V e0=add(plusxy,z), e1=add(minusxy,w);
                V e2=sub(plusxy,z), e3=sub(minusxy,w);
                if constexpr(R==4) { emit(0,e0); emit(1,e1); emit(2,e2); emit(3,e3); }
                else {
                    V f=load(d+4*s),g=load(d+5*s),h=load(d+6*s),k=load(d+7*s);
                    auto combine=[&](int l,V e) {
                        int c=5+4*l;
                        V o=add(add(prod(f,t.real(j,c)),prod(g,t.real(j,c+1))),
                                add(prod(h,t.real(j,c+2)),prod(k,t.real(j,c+3))));
                        emit(l,add(e,o)); emit(l+4,sub(e,o));
                    };
                    combine(0,e0); combine(1,e1); combine(2,e2); combine(3,e3);
                }
            }
        }
    }
    template<int R> void complex_stage(const Layer& t,U* a,U* b) const {
        size_t s=t.s;
        for(size_t i=0;i<n;i+=s*R) for(size_t j=0;j<s;j+=8) {
            auto get=[&](int k)->Pair { return {load(a+i+j+k*s),load(b+i+j+k*s)}; };
            auto term=[&](int k) { return times(get(k),t.complex(j,k-1)); };
            auto emit=[&](int k,Pair z) {
                z=finish(z);
                save(a+i+j+k*s,z.a); save(b+i+j+k*s,z.b);
            };
            if constexpr(R==2) {
                Pair f=get(0),g=term(1);
                emit(0,plus(f,g)); emit(1,minus(f,g));
            } else {
                Four e=merge4(get(0),term(1),term(2),term(3));
                if constexpr(R==4) { emit(0,e.a); emit(1,e.b); emit(2,e.c); emit(3,e.d); }
                else {
                    Four o=merge4(term(4),term(5),term(6),term(7));
                    auto combine=[&](int l,Pair even,Pair odd) {
                        even=shrink(even); odd=shrink(odd);
                        if(l&1) odd=gamma8(odd);
                        if(l&2) odd=rot(odd);
                        emit(l,plus(even,odd)); emit(l+4,minus(even,odd));
                    };
                    combine(0,e.a,o.a); combine(1,e.b,o.b); combine(2,e.c,o.c); combine(3,e.d,o.d);
                }
            }
        }
    }
    template<bool C,bool Fast> void simd(int mode,const U* in,U* out) {
        U *a=C?re.data():out,*b=im.data();
        gather<C,Fast>(in,a,b,mode);
        auto& seq=layers[mode];
        for(size_t k=3;k<seq.size();k++) {
            const Layer& t=seq[k];
            if constexpr(!Fast) baseline<C>(t,a,b);
            else if constexpr(C) {
                if(t.r==8) complex_stage<8>(t,a,b);
                else if(t.r==4) complex_stage<4>(t,a,b);
                else complex_stage<2>(t,a,b);
            } else {
                auto stage=[&]<int R>() {
                    if(k+1==seq.size()) prime_stage<R,true>(t,a);
                    else prime_stage<R,false>(t,a);
                };
                if(t.r==8) stage.template operator()<8>();
                else if(t.r==4) stage.template operator()<4>();
                else prime_stage<2,true>(t,a); // only a trailing layer
            }
        }
        if constexpr(C) {
            for(size_t j=0;j<n;j+=8) {
                V x=load(a+j),y=load(b+j);
                if constexpr(Fast) { x=under(x,v(M)); y=under(y,v(M)); }
                _mm512_storeu_si512(out+2*j,_mm512_or_si512(x,_mm512_slli_epi64(y,32)));
            }
        }
    }
    void run(int variant,const U* in,U* out) {
        if(variant==0) scalar(in,out);
        else if(variant<1 || variant>3) throw std::invalid_argument("invalid NTT variant");
        else if(p==M) {
            if(variant==1) simd<true,false>(variant,in,out);
            else simd<true,true>(variant,in,out);
        } else if(variant==1) simd<false,false>(variant,in,out);
        else simd<false,true>(variant,in,out);
    }
};
} // namespace ntt
#endif
