#include "warp.cuh"
#include "registry.inc"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace std;
constexpr int Warm=100, Reps=31, Seed=860222, MaxVectors=120*128;
void require(bool ok,const string& msg) { if (!ok) throw runtime_error(msg); }
#define CUDA(cmd) do { cudaError_t e=(cmd); if(e!=cudaSuccess) throw runtime_error(string(#cmd)+" "+cudaGetErrorString(e)); } while(0)

int main() try {
    auto guard=getenv("SM86_CALIBRATION_ACQUIRE");
    require(guard && string(guard)=="1","set SM86_CALIBRATION_ACQUIRE=1 for acquisition");
    cudaDeviceProp p{};
    CUDA(cudaGetDeviceProperties(&p,0));
    require(p.major==8 && p.minor==6 && p.warpSize==32 &&
            string(p.name)=="NVIDIA GeForce RTX 3080 Laptop GPU","wrong device");
    int clock_khz,driver,runtime;
    CUDA(cudaDeviceGetAttribute(&clock_khz,cudaDevAttrClockRate,0));
    CUDA(cudaDriverGetVersion(&driver));
    CUDA(cudaRuntimeGetVersion(&runtime));
    cout << p.name << " sm_86 SMs=" << p.multiProcessorCount << " clock_khz=" << clock_khz
         << " L2_bytes=" << p.l2CacheSize << " driver=" << driver << " runtime=" << runtime << endl;
    vector<Entry> kernels(Count);
    register_all(kernels.data());
    mt19937 data_rng(32145), rng(Seed);
    vector<uint4> data(MaxVectors);
    for(auto& v:data) {
        v.x=data_rng(); v.y=data_rng(); v.z=data_rng(); v.w=data_rng();
    }
    uint4* src;
    Result* out;
    CUDA(cudaMalloc(&src,data.size()*sizeof(uint4)));
    CUDA(cudaMalloc(&out,Count*sizeof(Result)));
    CUDA(cudaMemcpy(src,data.data(),data.size()*sizeof(uint4),cudaMemcpyHostToDevice));
    vector<Result> expected(Count), results(Count);
    vector<int> perm(Count);
    iota(perm.begin(),perm.end(),0);
    for(int id:perm) {
        auto k=kernels[id];
        require(k.fn && k.n>=1 && k.n<=120 && (k.read==1 || k.read==4)
                && (k.sink==1 || k.sink==k.read),"invalid kernel metadata");
        for(int j=0;j<4;++j) for(int l=0;l<32;++l) {
            U a=j+1;
            if(j<k.sink) for(int i=0;i<k.n;++i) a=33u*a+data[(i*k.read+j)*32+l].x;
            expected[id].check[j][l]=a;
        }
    }
    auto launch=[&](int id,int pos) {
        Result* dst=out+pos;
        void* args[]={&src,&dst};
        CUDA(cudaLaunchKernel(kernels[id].fn,dim3(1),dim3(32),args,0,nullptr));
    };
    auto validate=[&](int id,int pos) {
        require(results[pos].cycles>=100 && results[pos].cycles<(1ULL<<40),"invalid clock interval");
        require(!memcmp(results[pos].check,expected[id].check,sizeof(Result::check)),
                "register sink mismatch kernel "+to_string(id));
    };
    ofstream file("samples.csv");
    file.exceptions(ios::badbit|ios::failbit);
    file << "phase,round,position,kernel,cycles\n";
    // Each unique specialization gets 100 discarded launches. Validate every launch.
    for(int round=-Warm;round<Reps;++round) {
        shuffle(perm.begin(),perm.end(),rng);
        for(int pos=0;pos<Count;++pos) launch(perm[pos],pos);
        CUDA(cudaMemcpy(results.data(),out,Count*sizeof(Result),cudaMemcpyDeviceToHost));
        for(int pos=0;pos<Count;++pos) {
            validate(perm[pos],pos);
            if(round>=0) file << "shuffle," << round << ',' << pos << ',' << perm[pos]
                              << ',' << results[pos].cycles << '\n';
        }
        if(round==-1 || round==Reps-1) cout << "shuffled rounds complete=" << round+Warm+1 << endl;
    }
    // Diagnostic only. Keep the code and data hot by repeating a single specialization.
    shuffle(perm.begin(),perm.end(),rng);
    for(int id:perm) {
        for(int i=0;i<Warm+Reps;++i) launch(id,i);
        CUDA(cudaMemcpy(results.data(),out,(Warm+Reps)*sizeof(Result),cudaMemcpyDeviceToHost));
        for(int i=0;i<Warm+Reps;++i) {
            validate(id,i);
            if(i>=Warm) file << "repeat," << i-Warm << ',' << i << ',' << id << ',' << results[i].cycles << '\n';
        }
    }
    file.close();
    cout << "validated=" << 2*Count*(Warm+Reps) << " kernels=" << Count
         << " warmups=" << Warm << " rounds=" << Reps << " seed=" << Seed << endl;
    CUDA(cudaFree(out));
    CUDA(cudaFree(src));
    CUDA(cudaDeviceReset());
    return 0;
} catch(const exception& e) {
    cerr << e.what() << endl;
    return 2;
}
