#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>
namespace dial44 {
using Tick = int64_t;
enum class Layout { linear, xors, raw, coprime, even };
inline const char* name(Layout l){
    constexpr const char *labels[]={"linear","xor","raw","coprime","even"};
    return labels[static_cast<unsigned>(l)];
}
inline void check(bool b){if(!b)throw std::invalid_argument("dial44 parameter or invariant");}
// U[0]=0, U[1]=1. Bound inputs so the recurrence fits in int64_t.
inline Tick grid(int m,int n){
    check(m>=1&&m<=3&&n>=1&&n<=32);
    Tick a=0,b=1;
    for(int i=1;i<n;i++){Tick t=m*b+a;a=b;b=t;}
    return std::gcd(b,a-1);
}
inline int phase(int tile,Tick g){return int((tile%g)*32/g);}
// floor(32*t/phi^2) = 48*t - ceil(sqrt(1280*t^2)).
inline int golden(int t){
    Tick low=0,high=48LL*t;
    while(low<high){
        Tick k=(low+high)/2;
        if(k*k>=1280LL*t*t)high=k;else low=k+1;
    }
    return int(48LL*t-low);
}
struct Config {
    int rows=32,cols=32,pack=8,tiles=8,stride=13,metallic=1,age=14;
    int latency=6,write=1,lut=2,mma=4;
    Layout layout=Layout::coprime;
    bool sharedPort=false;
    int width()const{return cols/pack;}
    int words()const{return rows*width();}
    void validate()const{
        check(rows>0&&rows<=1024&&cols>0&&cols<=1024&&(pack==1||pack==8)&&cols%pack==0);
        int w=width();
        check(w>0&&(w<32?32%w==0:w%32==0)&&words()%32==0);
        check(tiles>=1&&tiles<=100000&&stride>=1&&stride<32&&stride%2);
        check(latency>=0&&latency<=1000000&&lut>=0&&mma>=1&&write>=1&&
              write<=1024&&lut<=1024&&mma<=1024);
        (void)grid(metallic,age);
    }
};
// Coordinates count 32-bit words. Panels stay contiguous even when packed.
inline int address(const Config& c,int x,int ph){
    int tag=x/std::max(32,c.width()),lane=x%32;
    switch(c.layout){
        case Layout::linear:return x;
        case Layout::xors:return x^(tag&31);
        case Layout::raw:lane+=golden(tag);break;
        case Layout::coprime:lane+=c.stride*tag;break;
        case Layout::even:lane+=12*tag;break;
    }
    return (x&~31)+((lane+ph)&31);
}
inline std::vector<uint32_t> packTile(const Config& c,const uint32_t *rowMajor,int tile){
    c.validate();check(tile>=0&&rowMajor);
    std::vector<uint32_t> dst(c.words());
    int ph=phase(tile,grid(c.metallic,c.age));
    for(int x=0;x<c.words();x++)dst[address(c,x,ph)]=rowMajor[x];
    return dst;
}
struct Access { int waves=0,replays=0,peak=0; };
// Each bank services one distinct 32-bit word per cycle. A read of one
// word by multiple lanes is a broadcast. Duplicate stores are rejected.
inline int rounds(const int *addr,int size,bool store=false){
    check(size>=1&&size<=32);
    int occupancy[32]={},cost=0;
    for(int i=0;i<size;i++){
        bool duplicate=false;
        for(int j=0;j<i;j++)if(addr[j]==addr[i])duplicate=true;
        if(duplicate){check(!store);continue;}
        cost=std::max(cost,++occupancy[addr[i]&31]);
    }
    return cost;
}
struct Tile {
    int id,slot,ph;
    Tick issue,ready,start,end;
    Access read,store;
    int blocked=0; // copy service cycles lost to simultaneous reads
    Tick bubble=0;
};
struct Plan {
    std::vector<Tile> tiles;
    Tick finish=0,bubbles=0,readReplays=0,writeReplays=0,blocked=0;
    int peak=0;
};
inline Plan compile(const Config& c){
    c.validate();
    Plan plan;Tick g=grid(c.metallic,c.age);
    Tick issue=0,lastEnd=0;
    for(int t=0;t<c.tiles;t++){
        Tile e{t,t%2,phase(t,g),issue,0,0,0,{},{}};
        // Prepacked panels, one transaction per 32 consecutive physical words.
        int a[32];
        for(int x=0;x<c.words();x+=32){
            for(int l=0;l<32;l++)a[l]=address(c,x+l,e.ph);
            int w=rounds(a,32,true);
            e.store.waves++;e.store.replays+=w-1;e.store.peak=std::max(e.store.peak,w);
        }
        Tick service=Tick(e.store.waves+e.store.replays)*c.write;
        e.ready=e.issue+c.latency+service;
        if(t&&c.sharedPort){
            // Copy needs all banks. Reads of the prior tile have priority.
            // Jump over arithmetic spans, pause DMA at each busy interval.
            auto& prev=plan.tiles.back();
            Tick readAt=prev.start;
            for(int r=0;r<c.rows;r+=32)for(int j=0;j<c.width();j++){
                int n=std::min(32,c.rows-r);
                for(int l=0;l<n;l++)a[l]=address(c,(r+l)*c.width()+j,prev.ph);
                int w=rounds(a,n);
                if(readAt<e.ready){
                    int overlap=int(std::max<Tick>(0,readAt+w-std::max(readAt,e.issue+c.latency)));
                    e.blocked+=overlap;e.ready+=overlap;
                }
                readAt+=w+c.lut+c.mma;
            }
            check(readAt==prev.end);
        }
        e.start=std::max(e.ready,lastEnd);e.end=e.start;
        e.bubble=t?e.start-lastEnd:0;
        for(int r=0;r<c.rows;r+=32)for(int j=0;j<c.width();j++){
            int n=std::min(32,c.rows-r);
            for(int l=0;l<n;l++)a[l]=address(c,(r+l)*c.width()+j,e.ph);
            int w=rounds(a,n);
            e.read.waves++;e.read.replays+=w-1;e.read.peak=std::max(e.read.peak,w);
            e.end+=w+c.lut+c.mma;
        }
        if(t>=2)check(plan.tiles[t-2].end<=e.issue);
        check(e.ready<=e.start);
        plan.tiles.push_back(e);
        plan.bubbles+=e.bubble;plan.readReplays+=e.read.replays;
        plan.writeReplays+=e.store.replays;plan.blocked+=e.blocked;
        plan.peak=std::max(plan.peak,e.read.peak);
        issue=e.start;lastEnd=e.end;
    }
    plan.finish=lastEnd;return plan;
}
}
