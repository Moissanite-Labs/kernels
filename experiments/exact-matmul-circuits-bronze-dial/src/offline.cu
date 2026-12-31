#include "dial.cuh"
#define INSTANTIATE(R,N) template __global__ void cuda44::gemm<R,N,13>(const signed char*,const unsigned*,const signed char*,const unsigned*,unsigned,int*);
INSTANTIATE(16,16)
INSTANTIATE(32,32)
INSTANTIATE(64,32)
INSTANTIATE(64,64)
INSTANTIATE(128,64)
template __global__ void cuda44::imma<0>(const unsigned*,const unsigned*,const signed char*,const unsigned*,unsigned,int*);
