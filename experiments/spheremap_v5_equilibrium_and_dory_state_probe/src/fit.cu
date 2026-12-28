#include <cmath>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstddef>
using sz=std::size_t;
static_assert(sizeof(sz)==8);
constexpr unsigned fullmask=0xffffffffu;

__device__ float total(float x) {
    #pragma unroll
    for(unsigned i=1;i<32;i<<=1) x+=__shfl_xor_sync(fullmask,x,i);
    return x;
}
__device__ float2 walsh(float2 t,sz lane) {
    float a=t.x+t.y,b=t.x-t.y;
    #pragma unroll
    for(unsigned i=1;i<32;i<<=1) {
        float l=__shfl_xor_sync(fullmask,a,i),r=__shfl_xor_sync(fullmask,b,i);
        a=l+((lane&i)?-a:a); b=r+((lane&i)?-b:b);
    }
    return make_float2(a*.125f,b*.125f);
}
__device__ unsigned closest(float x,const float* t) {
    unsigned i=0;
    #pragma unroll
    for(unsigned h=8;h;h/=2)
        if(x>.5f*(t[i+h-1]+t[i+h])) i+=h;
    return i;
}
// One warp per 64 weights. kind 0 uniform, 1 normal, 2 adaptive, 3 rotated.
__global__ void encode(const float2* src,const float2* sign,const float* book,
                      unsigned char* bytes,unsigned short* headers,sz groups,sz k,sz kind) {
    sz lane=threadIdx.x&31u, group=static_cast<size_t>(blockIdx.x)*4+threadIdx.x/32;
    if(group>=groups) return;
    sz j=static_cast<size_t>(group)*32+lane;
    float2 p=src[j],s=sign[j%(k/2)];
    if(kind<2) {
        float a=fmaxf(fabsf(p.x),fabsf(p.y));
        #pragma unroll
        for(unsigned i=1;i<32;i<<=1) a=fmaxf(a,__shfl_xor_sync(fullmask,a,i));
        half scale=__float2half(kind?a:a/7.f);
        float inv=1.f/fmaxf(float(scale),1.e-30f);
        unsigned l=closest(p.x*inv,book),r=closest(p.y*inv,book);
        if(!kind) { l=min(14u,l); r=min(14u,r); }
        bytes[j]=l|(r<<4);
        if(!lane) headers[group]=__half_as_ushort(scale);
        return;
    }
    float2 rotated=walsh(make_float2(p.x*s.x,p.y*s.y),lane);
    float rms=sqrtf(total(p.x*p.x+p.y*p.y)/64.f),best=INFINITY;
    unsigned data=0,header=0;
    for(unsigned mode=kind==3?1:0;mode<(kind==3?2:4);++mode) {
        float2 u=(mode&1)?rotated:p;
        float scale=rms;
        for(unsigned step=0;step<4;++step) {
            unsigned h=__half_as_ushort(__float2half_rn(scale));
            if(kind==2) {
                if(h&1u) h+=(float(__ushort_as_half(h))<=scale)?1u:unsigned(-1);
                h=min(h,31742u);
            }
            scale=float(__ushort_as_half(h));
            float inv=1.f/fmaxf(scale,1.e-30f);
            float2 q;
            unsigned id=0;
            if(mode<2) {
                unsigned x=closest(u.x*inv,book),y=closest(u.y*inv,book);
                id=x|(y<<4);
                q=make_float2(book[x],book[y]);
            } else {
                const float2* table=reinterpret_cast<const float2*>(book+16);
                float loss=INFINITY;
                #pragma unroll 8
                for(sz i=0;i<256;++i) {
                    float2 v=table[i];
                    float a=u.x-scale*v.x,b=u.y-scale*v.y;
                    float e=a*a+b*b;
                    id=e<loss?i:id; loss=fminf(loss,e);
                }
                q=table[id];
            }
            if(step<3) {
                scale=fmaxf(0.f,total(u.x*q.x+u.y*q.y)/total(q.x*q.x+q.y*q.y));
            } else {
                float a=u.x-scale*q.x,b=u.y-scale*q.y;
                float err=total(a*a+b*b);
                if(err<best) {
                    data=id; header=kind==3?h:((mode<<14)|(h>>1)); best=err;
                }
            }
        }
    }
    bytes[j]=data;
    if(!lane) headers[group]=header;
}
extern "C" int fit(const float2* w,const float2* sign,const float* book,unsigned char* bytes,
                   unsigned short* meta,sz n,sz k,sz kind,cudaStream_t stream) {
    if(!n || !k || k%64 || n>65536 || k>65536 || kind>3) return -1;
    sz groups=static_cast<size_t>(n)*k/64;
    encode<<<static_cast<unsigned int>((groups+3)/4),128,0,stream>>>(w,sign,book,bytes,meta,groups,k,kind);
    return int(cudaGetLastError());
}
