#pragma once
#include <stdint.h>
namespace exact44 {
// Four low-nibble-first columns, packed along each row of B.
// Inputs are integer codes only. Apply Weft's per-column scales separately.
struct Table {
    int64_t v[9];
    explicit Table(int64_t x): v{0,x} {
        v[2]=x+x;
        v[3]=v[2]+x;
        v[4]=v[2]+v[2];
        v[5]=v[4]+x;
        v[6]=v[3]+v[3];
        v[7]=v[4]+v[3];
        v[8]=v[4]+v[4];
    }
    int64_t get(unsigned q) const { return q>=8?v[q-8]:-v[8-q]; }
};
inline unsigned nibble(const uint8_t* b,unsigned i){return (b[i>>1]>>((i&1)*4))&15;}
inline void lut4(const int32_t* a,const uint8_t* b,int64_t* c){
    for(int i=0;i<4;i++){
        Table t0(a[i*4]),t1(a[i*4+1]),t2(a[i*4+2]),t3(a[i*4+3]);
        for(int j=0;j<4;j++)
            c[4*i+j]=(t0.get(nibble(b,j))+t1.get(nibble(b,4+j)))+
                      (t2.get(nibble(b,8+j))+t3.get(nibble(b,12+j)));
    }
}
// Exactly one Weft axis-0 4x4 factor. Scales precede the 8 code bytes.
// Reject reserved nibble 0 before modifying any output.
inline bool weft4(const int32_t* a,const uint8_t* raw,unsigned bytes,int64_t* c){
    if(bytes!=24||!a||!raw||!c)return false;
    for(unsigned i=0;i<4;i++)if((raw[4*i+3]&127)==127&&(raw[4*i+2]&128))return false;
    for(unsigned i=0;i<16;i++)if(!nibble(raw+16,i))return false;
    lut4(a,raw+16,c);
    return true;
}
}
