// Matched lag-B ablation. Reuse the acquisition harness without changing the gate binary.
#define main calibration_main
#include "sm86_calibrator.cu"
#undef main

__device__ __forceinline__ void push(U address,const uint4* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16; cp.async.commit_group;"
        :: "r"(address), "l"(src) : "memory");
}
__device__ __forceinline__ U pull(U address,U acc) {
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "r"(address) : "memory");
    return acc*33u+v.x+v.y+v.z+v.w;
}
// The steady-state wait is the only source change. Identical drain in all arms.
template<int B,int Mode> __global__ void rolling(const uint4 *src,Result *out,int dynamic_k) {
    __shared__ uint4 ring[256];
    int lane=threadIdx.x;
    U base=U(__cvta_generic_to_shared(ring+lane));
    U acc=1;
    __syncwarp();
    Tick t=clock64();
    #pragma unroll
    for (int j=0;j<B;++j) push(base+j*512,src+32*j+lane);
    int slot=0;
    #pragma unroll 1
    for (int i=0;i<64-B;++i) {
        if constexpr (Mode==0) wait_for(0);
        if constexpr (Mode==1) wait_for(B-1);
        if constexpr (Mode==2) wait_for(dynamic_k);
        acc=pull(base+slot*512,acc);
        push(base+slot*512,src+32*(i+B)+lane);
        if (++slot==B) slot=0;
    }
    wait_for(0);
    #pragma unroll
    for (int j=0;j<B;++j) {
        acc=pull(base+slot*512,acc);
        if (++slot==B) slot=0;
    }
    Tick s=finish(acc);
    out->check[lane]=acc;
    if (!lane) out->ticks=s-t;
}

template<int B> void launch(int mode,const uint4 *src,Result *out) {
    if (mode==0) rolling<B,0><<<1,32>>>(src,out,0);
    if (mode==1) rolling<B,1><<<1,32>>>(src,out,B-1);
    if (mode==2) rolling<B,2><<<1,32>>>(src,out,B-1);
}

int main() try {
    require(getenv("SM86_CALIBRATION_ACQUIRE") &&
            string(getenv("SM86_CALIBRATION_ACQUIRE"))=="1","set SM86_CALIBRATION_ACQUIRE=1 for acquisition");
    cudaDeviceProp p{};
    CUDA(cudaGetDeviceProperties(&p,0));
    require(p.major==8 && p.minor==6 && string(p.name)=="NVIDIA GeForce RTX 3080 Laptop GPU","wrong GPU");
    int khz;
    CUDA(cudaDeviceGetAttribute(&khz,cudaDevAttrClockRate,0));
    vector<uint4> data(64*32);
    for (U i=0;i<data.size();++i) data[i]=make_uint4(4*i+1,4*i+2,4*i+3,4*i+4);
    uint4 *src;
    Result *out,result;
    CUDA(cudaMalloc(&src,64*512));
    CUDA(cudaMalloc(&out,sizeof(Result)));
    CUDA(cudaMemcpy(src,data.data(),64*512,cudaMemcpyHostToDevice));
    vector<Trial> tests;
    for (int b=1;b<=8;++b) for (int m=0;m<3;++m) tests.push_back({b,m,{}});
    measure(tests,[&](const Trial &q) {
        #define CASE(B) case B: launch<B>(q.mode,src,out); break
        switch (q.id) {
            CASE(1); CASE(2); CASE(3); CASE(4); CASE(5); CASE(6); CASE(7); CASE(8);
        }
        #undef CASE
        CUDA(cudaGetLastError());
        CUDA(cudaMemcpy(&result,out,sizeof(Result),cudaMemcpyDeviceToHost));
        for (int l=0;l<32;++l) {
            U acc=1;
            for (int i=0;i<64;++i) acc=acc*33u+16u*(32*i+l)+10u;
            require(result.check[l]==acc,"rolling checksum");
        }
        return result.ticks;
    });
    write_data("wait_control",tests,{"full","immediate","switch"},512,p,khz,"cycles");
    // Repeat the original kernels through the eight-group boundary at fixed N.
    tests.clear();
    Bits masks[17]{};
    for (int b=1;b<=16;++b) {
        for (int i=0;i<64;++i) {
            int j=i+min(i+b,64);
            masks[b].x[j/64] |= 1ULL<<(j%64);
        }
        for (int m=0;m<2;++m) tests.push_back({b,m,{}});
    }
    measure(tests,[&](const Trial &q) {
        if (q.mode==0) copy_kernel<0><<<1,32>>>(src,out,masks[q.id],64,q.id);
        else copy_kernel<1><<<1,32>>>(src,out,masks[q.id],64,q.id);
        CUDA(cudaGetLastError());
        CUDA(cudaMemcpy(&result,out,sizeof(Result),cudaMemcpyDeviceToHost));
        for (int l=0;l<32;++l) {
            U acc=1;
            for (int i=0;i<64;++i) acc=acc*33u+16u*(32*i+l)+10u;
            require(result.check[l]==acc,"depth checksum");
        }
        return result.ticks;
    });
    write_data("depth",tests,{"counter","fence"},512,p,khz,"cycles");
    CUDA(cudaFree(src));
    CUDA(cudaFree(out));
    CUDA(cudaDeviceReset());
    return 0;
} catch (const exception &e) {
    cerr << e.what() << endl;
    return 2;
}
