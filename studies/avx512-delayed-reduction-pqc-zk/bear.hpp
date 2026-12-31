#pragma once
#include "inline_policy.hpp"
#include <immintrin.h>
#include <cstdint>
#include <cstddef>
#include <array>
#include <algorithm>

// Each int32_t holds the centered residue of x*2^32. Eight elements per SIMD group.
namespace bear {
using V = __m512i;
using I = int32_t;
using U = uint32_t;
using L = uint64_t;
inline V vec(int64_t t) { return _mm512_set1_epi64(t); }
inline V load(const I *x) { return _mm512_cvtepi32_epi64(_mm256_loadu_si256((const __m256i*)x)); }
inline void save(I *x,V a) { _mm256_storeu_si256((__m256i*)x,_mm512_cvtepi64_epi32(a)); }
inline V prod(V a,V b) { return _mm512_mul_epi32(a,b); }
inline V plus(V a,V b) { return _mm512_add_epi64(a,b); }
inline V minus(V a,V b) { return _mm512_sub_epi64(a,b); }
inline V sar(V a,int s) { return _mm512_srai_epi64(a,s); }

template<U P> struct F {
    static constexpr I H=(P-1)/2, B=P==2013265921 ? 11:3;
    static constexpr L R=L{1}<<32;
    static constexpr I pack(U a) {
        L r=(a*R)%P;
        return r>H? I(int64_t(r)-P): I(r);
    }
    static constexpr U power(L a,U e) {
        L b=1;
        for(;e;e>>=1,a=a*a%P) if(e&1) b=b*a%P;
        return b;
    }
    static constexpr U unpack(I v) { return (int64_t(v)+P)*power(R%P,P-2)%P; }
    static inline V norm(V a) {
        auto hi=_mm512_cmpgt_epi64_mask(a,vec(H)), lo=_mm512_cmplt_epi64_mask(a,vec(-H));
        return _mm512_mask_add_epi64(_mm512_mask_sub_epi64(a,hi,a,vec(P)),lo,a,vec(P));
    }
    static inline V add(V a,V b) { return norm(plus(a,b)); }
    static inline V sub(V a,V b) { return norm(minus(a,b)); }
    static inline V red(V t) {
        V m=prod(t,vec(2-int64_t(P)));
        return norm(sar(minus(t,prod(m,vec(P))),32));
    }
    // Seven terms can overflow the pre-shift subtraction. Cancel equal low limbs first.
    static inline V red7(V t) {
        V m=prod(t,vec(2-int64_t(P)));
        return norm(minus(sar(t,32),sar(prod(m,vec(P)),32)));
    }
    static inline V mul(V a,V b) { return red(prod(a,b)); }
    static inline V scale(V b) {
        // Nearest quotient for a nearby dyadic slope. Leave the error in the dot product.
        V q=sar(plus(prod(b,vec(B==11?12:3)),vec(1<<30)),31);
        return minus(prod(b,vec(B)),prod(q,vec(P)));
    }
    static inline V dot(V x0,V x1,V x2,V x3,V y0,V y1,V y2,V y3) {
        return red(plus(plus(prod(x0,y0),prod(x1,y1)),plus(prod(x2,y2),prod(x3,y3))));
    }
    // Three-product quadratic in Z^2=B.
    LEAF_INLINE static inline void quad(V a,V b,V c,V d,V& u,V& v) {
        V ac=mul(a,c),bd=mul(b,d);
        v=sub(sub(mul(add(a,b),add(c,d)),ac),bd);
        u=add(ac,mul(bd,vec(pack(B))));
    }
    // Lagrange weights reduced modulo X^4-B. Last column is infinity.
    using Matrix=std::array<std::array<I,7>,4>;
    static constexpr Matrix weights() {
        Matrix w{};
        constexpr int s[]={0,1,-1,2,-2,3};
        for(int i=0;i<7;++i) {
            L c[7]={1}, den=1;
            for(int j=0;j<6;++j) if(i!=j) {
                for(int k=6;k>=0;--k) c[k]=((k?c[k-1]:0)+c[k]*(L(P)-s[j]))%P;
                if(i!=6) den=den*(L(P)+s[i]-s[j])%P;
            }
            for(int k=0;k<4;++k) w[k][i]=pack((c[k]+(k<3?B*c[k+4]:0))%P*power(den,P-2)%P);
        }
        return w;
    }
    static inline void evaluate(const V *a,V *e) {
        e[0]=a[0]; e[6]=a[3];
        V t=add(a[0],a[2]),u=add(a[1],a[3]);
        e[1]=add(t,u); e[2]=sub(t,u);
        t=add(a[2],a[2]); u=add(a[3],a[3]);
        t=add(a[0],add(t,t)); u=add(a[1],add(u,u)); u=add(u,u);
        e[3]=add(t,u); e[4]=sub(t,u);
        e[5]=dot(a[0],a[1],a[2],a[3],vec(pack(1)),vec(pack(3)),vec(pack(9)),vec(pack(27)));
    }
    template<int D,int K> [[gnu::noinline]] static void ext(const I* a,const I* b,I *out,size_t n) {
        for(size_t i=0;i<n;i+=8) {
            V x[D],y[D],z[D];
            for(int k=0;k<D;k++) { x[k]=load(a+i+k*n); y[k]=load(b+i+k*n); }
            if constexpr(K==1) {
                // Reduced schoolbook, sharing the scalar twists.
                V t[D]; for(int k=1;k<D;k++) t[k]=mul(y[k],vec(pack(B)));
                for(int k=0;k<D;k++) {
                    z[k]=mul(x[0],y[k]);
                    for(int j=1;j<D;j++) z[k]=add(z[k],mul(x[j],j<=k?y[k-j]:t[D+k-j]));
                }
            } else if constexpr(K==2) {
                V t[D]; for(int k=1;k<D;k++) t[k]=scale(y[k]);
                for(int k=0;k<D;k++) {
                    V s=prod(x[0],y[k]);
                    for(int j=1;j<D;j++) s=plus(s,prod(x[j],j<=k?y[k-j]:t[D+k-j]));
                    z[k]=red(s);
                }
            } else if constexpr(D==2) {
                quad(x[0],x[1],y[0],y[1],z[0],z[1]);
            } else if constexpr(K==3) {
                V e,f,g,h,j,k;
                quad(x[0],x[2],y[0],y[2],e,f);
                quad(x[1],x[3],y[1],y[3],g,h);
                quad(add(x[0],x[1]),add(x[2],x[3]),add(y[0],y[1]),add(y[2],y[3]),j,k);
                z[0]=add(e,mul(h,vec(pack(B)))); z[2]=add(f,g);
                z[1]=sub(sub(j,e),g); z[3]=sub(sub(k,f),h);
            } else {
                constexpr auto w=weights();
                V e[7],f[7]; evaluate(x,e); evaluate(y,f);
                for(int j=0;j<7;++j) e[j]=mul(e[j],f[j]);
                for(int k=0;k<4;++k) {
                    V s=vec(0);
                    for(int j=0;j<7;++j) s=plus(s,prod(e[j],vec(w[k][j])));
                    z[k]=red7(s);
                }
            }
            for(int k=0;k<D;k++) save(out+i+k*n,z[k]);
        }
    }
    template<int K> [[gnu::noinline]] static void dots(const I *x,const I *y,I *z,size_t n) {
        for(size_t i=0;i<n;i+=8) {
            V a=load(x+i),b=load(x+i+n),c=load(x+i+2*n),d=load(x+i+3*n);
            V e=load(y+i),f=load(y+i+n),g=load(y+i+2*n),h=load(y+i+3*n);
            V v=K==1 ? add(add(mul(a,e),mul(b,f)),add(mul(c,g),mul(d,h))) : dot(a,b,c,d,e,f,g,h);
            save(z+i,v);
        }
    }
    static inline V inverse(V x) {
        V a=x;
        for(int k=29;k>=0;k--) {
            a=mul(a,a);
            if(((P-2)>>k)&1) a=mul(a,x);
        }
        return a;
    }
    template<int K> [[gnu::noinline]] static void inverses(const I *a,I *z,size_t n) {
        if constexpr(K==1) {
            for(size_t i=0;i<n;i+=8) save(z+i,inverse(load(a+i)));
        } else {
            // Single-vector control or four independent SIMD prefix chains.
            constexpr int chains=K==3?1:4;
            constexpr size_t stride=8*chains;
            const V one=vec(pack(1));
            for(size_t i=0;i<n;i+=1024) {
                V acc[chains]; for(auto &v:acc) v=one;
                const size_t m=std::min(n-i,size_t(1024));
                for(size_t j=0;j<m;j+=stride) for(int l=0;l<chains;l++) {
                    size_t o=i+j+l*8;
                    V x=load(a+o);
                    save(z+o,acc[l]);
                    acc[l]=mul(acc[l],_mm512_mask_mov_epi64(x,_mm512_cmpeq_epi64_mask(x,vec(0)),one));
                }
                for(auto& v:acc) v=inverse(v);
                for(size_t j=m;j>0;j-=stride) for(int l=0;l<chains;l++) {
                    size_t o=i+j-stride+l*8;
                    V x=load(a+o);
                    auto zero=_mm512_cmpeq_epi64_mask(x,vec(0));
                    save(z+o,_mm512_mask_mov_epi64(mul(acc[l],load(z+o)),zero,vec(0)));
                    acc[l]=mul(acc[l],_mm512_mask_mov_epi64(x,zero,one));
                }
            }
        }
    }
    static void fri_plan(I *table,size_t n) {
        constexpr U gen=P==2013265921?31:3;
        const L step=power(gen,P-1-(P-1)/(4*n));
        L x=1;
        for(size_t i=0;i<n;i++,x=x*step%P) {
            table[i]=pack(x); table[n+i]=pack(x*x%P); table[2*n+i]=pack(x*x%P*x%P);
        }
    }
    // Arbitrary challenge after domain setup. Sum the four inverse-DFT coefficients.
    template<int K> [[gnu::noinline]] static void fri(const I *a,const I *table,I *out,size_t n,U challenge) {
        constexpr U gen=P==2013265921?31:3;
        const V j=vec(pack(power(gen,3*((P-1)/4))));
        L w=power(4,P-2);
        const V c0=vec(pack(w));
        w=w*challenge%P; const V c1=vec(pack(w));
        w=w*challenge%P; const V c2=vec(pack(w));
        w=w*challenge%P; const V c3=vec(pack(w));
        for(size_t i=0;i<n;i+=8) {
            V u=load(a+i),v=load(a+n+i),r=load(a+2*n+i),s=load(a+3*n+i);
            V x=add(u,r),y=add(v,s),z=sub(u,r),t=mul(j,sub(v,s));
            V e=add(x,y),f=add(z,t),g=sub(x,y),h=sub(z,t);
            V w1=mul(c1,load(table+i)),w2=mul(c2,load(table+i+n)),w3=mul(c3,load(table+i+2*n));
            save(out+i,K==1?add(add(mul(e,c0),mul(f,w1)),add(mul(g,w2),mul(h,w3)))
                           :dot(e,f,g,h,c0,w1,w2,w3));
        }
    }
    // Natural-order samples on the subgroup of size 4*n. Each orbit is a column.
    static void fri_weights(I* w,size_t n,U alpha) {
        constexpr U gen=P==2013265921?31:3;
        const L step=power(gen,P-1-(P-1)/(4*n));
        const L j=power(step,n), inv4=power(4,P-2);
        L r=alpha;
        for(size_t i=0;i<n;++i,r=r*step%P) {
            L t=r;
            for(int k=0;k<4;++k,t=t*j%P) w[i+k*n]=pack((1+t)*(1+t*t%P)%P*inv4%P);
        }
    }
};
}
