#include "counters.hpp"
#include "bear.hpp"
#include "wide.hpp"
#include "pqc.hpp"
#include "ntt.hpp"
#include <x86intrin.h>
#include <sched.h>
#include <time.h>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <random>
#include <string>
#include <vector>
#include <cstring>
#include <bit>

namespace {
using U=uint32_t;
using L=uint64_t;
using I=int32_t;
using std::vector;
using std::string;
constexpr L BB=2013265921, KB=2130706433, M=2147483647, G=0xffffffff00000001ULL;
constexpr int DOT=5,INV=6,FRI=7,NTT=8,PQC=9,FULL=10;
constexpr U alpha=123456789;
constexpr int rounds=13;
std::mt19937_64 rng(0x5EED5EED);
bool bench=false;
volatile L sink=0;
void demand(bool ok,const char *s) { if(!ok) throw std::runtime_error(s); }
template<class T> void fill(vector<T>& a,L p) {
    if(bench) for(auto& t:a) t=T(rng()%p);
    else demand(fread(a.data(),sizeof(T),a.size(),stdin)==a.size(),"truncated data");
}
inline L stamp() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW,&ts);
    return L(ts.tv_sec)*1000000000+ts.tv_nsec;
}
inline L tick() {
    _mm_lfence(); L x=__rdtsc(); _mm_lfence(); return x;
}
struct Time { L ns, ticks; };
template<class T,class Fun>
void compare(const string& name,size_t n,size_t ops,vector<T>& out,vector<string> names,Fun f) {
    f(0);
    const auto oracle=out;
    for(unsigned k=1;k<names.size();k++) {
        std::fill(out.begin(),out.end(),T(-1));
        f(k);
        if(oracle!=out) {
            size_t i=std::mismatch(out.begin(),out.end(),oracle.begin()).first-out.begin();
            fprintf(stderr,"%s %zu %s mismatch at %zu, got %llu, expected %llu\n",name.c_str(),n,
                    names[k].c_str(),i,(unsigned long long)out[i],(unsigned long long)oracle[i]);
            throw std::runtime_error("differential test failed");
        }
    }
    if(!bench) return;
    auto sample=[&](int k,int r) {
        L a=stamp(), b=tick();
        for(int j=0;j<r;j++) {
            f(k);
            asm volatile("":::"memory");
        }
        L c=tick(), d=stamp();
        sink=sink^L(out[(a%(out.size()))]);
        return Time{d-a,c-b};
    };
    vector<int> reps(names.size()), order;
    for(size_t k=0;k<names.size();k++) {
        order.push_back(k);
        sample(k,2);
        reps[k]=std::clamp<int>(1800000/std::max<L>(sample(k,1).ns,1),1,32768);
        sample(k,reps[k]);
    }
    for(int j=0;j<rounds;++j) {
        Counters pmu(j%2);
        std::shuffle(order.begin(),order.end(),rng);
        for(int k:order) {
            auto before=pmu.read_all();
            auto r=sample(k,reps[k]);
            auto delta=pmu.read_all();
            for(int i=1;i<8;++i) delta[i]-=before[i];
            demand(delta[1]==delta[2]&&delta[3]>0,"multiplexing or unavailable PMU");
            printf("%s,%zu,%zu,%s,%d,%d,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu\n",name.c_str(),n,ops,names[k].c_str(),j,reps[k],r.ns,r.ticks,delta[1],delta[3],delta[4],delta[5],delta[6],delta[7]);
        }
    }
    fflush(stdout);
}
template<class T> void emit(const vector<T>& y) {
    if(!bench) demand(fwrite(y.data(),sizeof(T),y.size(),stdout)==y.size(),"output error");
}

// This reference uses signed 128-bit unreduced convolution, including beta,
// and a single exact remainder per coordinate. Inputs are Montgomery residues.
template<U P> void scalar(int op,const I* a,const I* b,I* z,size_t n) {
    using F=bear::F<P>;
    using W=__int128;
    constexpr L ri=F::power(F::R%P,P-2);
    for(size_t i=0;i<n;i++) {
        if(op==INV) {
            z[i]=F::pack(F::power(F::unpack(a[i]),P-2));
            continue;
        }
        const int d=op<5 ? op:4;
        for(int k=0;k<(op<5?d:1);k++) {
            W t=0;
            for(int j=0;j<d;j++) {
                int s=op<5 ? (d+k-j)%d:j;
                t+=W(a[i+j*n])*b[i+s*n]*(op<5&&j>k ? F::B:1);
            }
            int64_t r=int64_t(t*ri%P);
            z[i+k*n]=I(r>F::H?r-P:r< -F::H?r+P:r);
        }
    }
}
template<U P> void bear_case(int op,size_t n) {
    using F=bear::F<P>;
    const size_t na=(op<=4?op:op==INV?1:4)*n;
    vector<I> x(na),y(op==INV?0:na),out(op<=4?na:n);
    auto get=[&](vector<I>& a) {
        vector<U> raw(a.size()); fill(raw,P);
        std::transform(raw.begin(),raw.end(),a.begin(),F::pack);
    };
    get(x);
    if(op==FRI||op==FULL) F::fri_weights(y.data(),n,alpha);
    else if(op!=INV) get(y);
    vector<string> kinds={"scalar","standard","delayed"};
    vector<I> domain(op==FULL?3*n:0);
    if(op==FULL) F::fri_plan(domain.data(),n);
    if(op==INV) { kinds[2]="batch"; kinds.push_back("chain"); }
    if(op==2||op==4) kinds.push_back("kara");
    if(op==4) kinds.push_back("rank7");
    string nm=P==BB?"BB":"KB";
    nm+=op<=4?std::to_string(op):op==DOT?"-dot":op==INV?"-inv":op==FRI?"-fold":"-full";
    compare(nm,op==FRI||op==FULL?4*n:n,n,out,kinds,[&](int v) {
        auto a=x.data(),b=y.data(),c=out.data();
        if(op==FULL&&v) return v==1?F::template fri<1>(a,domain.data(),c,n,alpha)
                                  :F::template fri<2>(a,domain.data(),c,n,alpha);
        if(op==FULL) F::fri_weights(b,n,alpha);
        if(!v) return scalar<P>(op,a,b,c,n);
        if(op==INV&&v==3) return F::template inverses<3>(a,c,n);
        if(op==INV) return v==1? F::template inverses<1>(a,c,n):F::template inverses<2>(a,c,n);
        if(op>=5) return v==1? F::template dots<1>(a,b,c,n):F::template dots<2>(a,b,c,n);
        if(op==2) {
            if(v==1) return F::template ext<2,1>(a,b,c,n);
            if(v==2) return F::template ext<2,2>(a,b,c,n);
            return F::template ext<2,3>(a,b,c,n);
        }
        if(v==1) return F::template ext<4,1>(a,b,c,n);
        if(v==2) return F::template ext<4,2>(a,b,c,n);
        if(v==3) return F::template ext<4,3>(a,b,c,n);
        return F::template ext<4,4>(a,b,c,n);
    });
    if(!bench) {
        vector<U> result(out.size());
        std::transform(out.begin(),out.end(),result.begin(),F::unpack);
        emit(result);
    }
}
void job(L p,int op,size_t n) {
    demand(n>0&&n<=(1<<20)&&n%32==0,"bad batch");
    if(op==PQC) {
        demand((p==3329||p==8380417)&&n<=4096,"bad PQC parameters");
        pqc::Plan plan(p);
        vector<U> a(256*n),c(a.size()); fill(a,p);
        compare(p==3329?"Kyber":"Dilithium",256,n,c,{"scalar","standard","delayed"},
                [&](int k){plan.run(k,a.data(),c.data(),n);});
        emit(c);
    } else if(op==NTT) {
        demand((p==BB||p==KB||p==M)&&std::has_single_bit(n)&&n>=4096&&n<=262144,"bad NTT");
        ntt::Plan plan(p,n);
        vector<U> a((p==M?2:1)*n),c(a.size()); fill(a,p);
        compare(p==BB?"BB-NTT":p==KB?"KB-NTT":"M2-NTT",n,n,c,{"scalar","standard","r4","r8"},
                [&](int k){plan.run(k,a.data(),c.data());});
        emit(c);
    } else if(p==G||p==M) {
        demand(op>=1&&op<=4&&(op!=3||p==G),"bad extension");
        vector<L> a(op*n),b(a.size()),c(a.size());
        fill(a,p); fill(b,p);
        vector<string> kinds={"scalar","standard","delayed"};
        if(op>1) kinds.push_back("kara");
        compare((p==G?"G":"M")+std::to_string(op),n,n,c,kinds,
            [&](int k){wide::run(p,op,k,a.data(),b.data(),c.data(),n);});
        emit(c);
    } else {
        demand((p==BB||p==KB)&&(op==2||op==4||op==DOT||op==INV||
               ((op==FRI||op==FULL)&&std::has_single_bit(n))),"bad bear operation");
        if(p==BB) bear_case<BB>(op,n); else bear_case<KB>(op,n);
    }
}
void suite() {
    cpu_set_t mask;
    demand(sched_getaffinity(0,sizeof(mask),&mask)==0&&CPU_COUNT(&mask)==1,"pin to one CPU with taskset");
    fprintf(stderr,"cpu=%d compiler=%s rounds=%d\n",sched_getcpu(),__VERSION__,rounds);
    puts("kernel,n,ops,variant,round,reps,ns,tsc,pmu_enabled_running_ns,cycles,instructions,p0_or_p23,p1_or_l1replace,p5_or_l2fill");
    for(L p:{BB,KB}) for(int op:{2,4,DOT,INV}) job(p,op,8192);
    for(L p:{G,M}) for(int op:{1,2,3,4}) if(op!=3||p==G) job(p,op,8192);
    for(L p:{BB,KB}) for(int op:{FRI,FULL}) for(int e:{12,16,18}) job(p,op,1<<(e-2));
    for(L p:{BB,KB,M}) for(int e:{12,16,18}) job(p,NTT,1<<e);
    for(L p:{3329,8380417}) job(p,PQC,128);
    // Vary the working set while keeping the arithmetic identical.
    for(int e:{8,10,15,18,20}) job(BB,4,1<<e);
    fprintf(stderr,"finished on cpu=%d sink=%lu\n",sched_getcpu(),L(sink));
}
}
int main(int argc,char**argv) {
    try {
        demand(argc==2,"use --bench or --wire");
        bench=!strcmp(argv[1],"--bench");
        if(bench) suite();
        else {
            demand(!strcmp(argv[1],"--wire"),"unknown mode");
            L h[3];
            while(true) {
                size_t n=fread(h,1,sizeof(h),stdin);
                if(!n&&feof(stdin)) break;
                demand(n==sizeof(h),"truncated header");
                job(h[0],int(h[1]),h[2]);
                demand(fflush(stdout)==0,"flush error");
            }
        }
        return 0;
    } catch(const std::exception& err) { fprintf(stderr,"%s\n",err.what());return 1; }
}
