#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

// The reference uses four warps per reduction. Materialise its two FP32
// operands once per lane, retaining the reference butterfly rounding.
__global__ void transform(const __nv_bfloat16* x,const half* signs,float2* dst,unsigned k) {
    const unsigned i=blockIdx.x*128+threadIdx.x,lane=i%32;
    const unsigned j=(2*i)%k;
    float a=float(x[2*i])*float(signs[j]),b=float(x[2*i+1])*float(signs[j+1]);
    float u=a+b,v=a-b;
    #pragma unroll
    for(unsigned bit=1;bit<=16;bit*=2) {
        float p=__shfl_xor_sync(0xffffffffu,u,bit);
        float r=__shfl_xor_sync(0xffffffffu,v,bit);
        u=p+((lane&bit)?-u:u);
        v=r+((lane&bit)?-v:v);
    }
    dst[i]=make_float2(u*.125f,v*.125f);
}
extern "C" int rotate_inputs(const __nv_bfloat16* x,const half* signs,float2* dst,
                             unsigned k,unsigned width,cudaStream_t stream) {
    if(!x||!signs||!dst||!width||width>8||!k||k%1024||k>65536) return -1;
    transform<<<k*width/256,128,0,stream>>>(x,signs,dst,k);
    return static_cast<int>(cudaGetLastError());
}
