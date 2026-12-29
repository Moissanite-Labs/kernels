// Build with nvcc -std=c++20 -arch=sm_86 -O3 sm86_calibrator.cu -o sm86_calibrator
// Read the ordered transfer programs from programs.txt.
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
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
using U = unsigned;
using Tick = unsigned long long;
constexpr int Warm = 100, Reps = 31, MaxN = 120, MaxB = 16;
constexpr size_t Bytes = 1u << 20;
constexpr U Seed = 860222;

void require(bool good, const string &why) {
    if (!good) throw runtime_error(why);
}
#define CUDA(x) do { cudaError_t e_ = (x); require(e_ == cudaSuccess, string(#x)+" "+cudaGetErrorString(e_)); } while (0)

struct Program {
    int id, n, b;
    string tag, ops;
};
vector<Program> read_plans() {
    ifstream input("programs.txt");
    vector<Program> plans;
    Program p;
    while (input >> p.id >> p.n >> p.b >> p.tag >> p.ops) {
        require(p.id == int(plans.size()) && p.n >= 1 && p.n <= MaxN && p.b >= 1 &&
                p.b <= MaxB && int(p.ops.size()) == 2*p.n, "invalid program header");
        int live = 0;
        for (char d : p.ops) {
            require(d == 'R' || d == 'W', "invalid operation");
            live += d == 'R' ? 1 : -1;
            require(live >= 0 && live <= p.b, "data or reuse violation");
        }
        require(live == 0, "undrained program");
        plans.push_back(p);
    }
    require(input.eof() && plans.size() == 507, "missing programs");
    return plans;
}

struct Trial {
    int id, mode;
    vector<Tick> samples;
};
template<class Run> void measure(vector<Trial>& tests, Run run) {
    mt19937 rng(Seed);
    vector<int> perm(tests.size());
    iota(perm.begin(), perm.end(), 0);
    for (int j=0; j<Warm; ++j) run(tests[rng()%tests.size()]);
    for (int rep=0; rep<Reps; ++rep) {
        shuffle(perm.begin(), perm.end(), rng);
        for (int j : perm) {
            auto &t = tests[j];
            Tick elapsed = run(t);
            require(elapsed > 0, "nonpositive measurement");
            t.samples.push_back(elapsed);
        }
        if ((rep+1)%5 == 0) cerr << "round " << rep+1 << "/" << Reps << endl;
    }
}
void write_data(string name, const vector<Trial> &tests, vector<string> modes, int bytes,
                const cudaDeviceProp &prop, int khz, string unit) {
    ofstream f("sm86_"+name+"_probes.json");
    f.exceptions(ios::failbit | ios::badbit);
    f << "{\"gpu\":\"" << prop.name << "\",\"sm\":86,\"sms\":" << prop.multiProcessorCount
      << ",\"global_bytes\":" << prop.totalGlobalMem << ",\"clock_khz\":" << khz
      << ",\"asyncEngineCount\":" << prop.asyncEngineCount << ",\"warp\":" << prop.warpSize
      << ",\"warmups\":" << Warm << ",\"rounds\":" << Reps << ",\"seed\":" << Seed
      << ",\"unit\":\"" << unit << "\",\"tile_bytes\":" << bytes << ",\"trials\":[\n";
    bool first=true;
    for (const auto &t : tests) {
        if (!first) f << ",\n";
        first=false;
        f << "{\"id\":" << t.id << ",\"mode\":\"" << modes.at(t.mode) << "\",\"samples\":[";
        for (int i=0; i<Reps; ++i) f << (i?",":"") << t.samples.at(i);
        f << "]}";
    }
    f << "\n]}\n";
    f.close();
}

// R = one 16-byte copy per lane per group. W = synchronous consumption of
// all 512 bytes into a per-lane checksum. Constant arguments hold all op bits.
struct Bits { Tick x[4]{}; };
struct Result { Tick ticks; U check[32]; };
__device__ __forceinline__ void wait_for(int k) {
    #define WAIT(i) case i: asm volatile("cp.async.wait_group " #i ";" ::: "memory"); break
    switch (k) {
        WAIT(0); WAIT(1); WAIT(2); WAIT(3); WAIT(4); WAIT(5); WAIT(6); WAIT(7);
    }
    #undef WAIT
}
__device__ __forceinline__ Tick finish(U value) {
    // Force the final dependent instruction to retire before reading the clock.
    Tick t;
    asm volatile("{ .reg .pred p; setp.ne.u32 p,%1,0; @!p trap; mov.u64 %0, %%clock64; }"
                 : "=l"(t) : "r"(value) : "memory");
    return t;
}
template<int Mode> __global__ void copy_kernel(const uint4 *src, Result *out, Bits bits, int n, int b) {
    __shared__ uint4 ring[MaxB*32];
    const int lane=threadIdx.x;
    const U base = U(__cvta_generic_to_shared(ring+lane));
    int r=0, w=0, rd=0, wr=0, retired=0;
    U sum=1;
    if constexpr (Mode == 2) {
        for (int i=0; i<b; ++i) ring[i*32+lane] = make_uint4(1,1,1,1);
    }
    __syncwarp();
    Tick start=clock64();
    #pragma unroll 1
    for (int j=0; j<2*n; ++j) {
        Tick mask = j<64 ? bits.x[0] : j<128 ? bits.x[1] : j<192 ? bits.x[2] : bits.x[3];
        if (!((mask >> (j & 63)) & 1)) {
            if constexpr (Mode != 2) {
                // Backpressure on the ninth group. Keep B and the program unchanged.
                if (r-retired == 8) { wait_for(7); ++retired; }
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16; cp.async.commit_group;"
                    :: "r"(base+rd*512), "l"(src+r*32+lane) : "memory");
            }
            ++r;
            if (++rd == b) rd=0;
        } else {
            if constexpr (Mode != 2) {
                if (w >= retired) {
                    int k = Mode == 1 ? 0 : r-w-1;
                    wait_for(k);
                    retired=r-k;
                }
            }
            uint4 q;
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                : "=r"(q.x),"=r"(q.y),"=r"(q.z),"=r"(q.w) : "r"(base+wr*512) : "memory");
            sum = 33u*sum + q.x + q.y + q.z + q.w;
            ++w;
            if (++wr == b) wr=0;
        }
    }
    Tick stop=finish(sum);
    out->check[lane]=sum;
    if (!lane) out->ticks=stop-start;
}

void run_cp(const vector<Program> &plans, const cudaDeviceProp &prop, int khz) {
    uint4 *src;
    Result *out, result;
    vector<uint4> data(MaxN*32);
    for (U i=0;i<data.size();++i) data[i]=make_uint4(4*i+1,4*i+2,4*i+3,4*i+4);
    CUDA(cudaMalloc(&src, data.size()*sizeof(uint4)));
    CUDA(cudaMemcpy(src,data.data(),data.size()*sizeof(uint4),cudaMemcpyHostToDevice));
    CUDA(cudaMalloc(&out,sizeof(Result)));
    vector<Trial> tests;
    vector<Bits> masks(plans.size());
    for (auto &p : plans) {
        for (int j=0;j<2*p.n;++j) if (p.ops[j]=='W') masks[p.id].x[j/64] |= 1ULL<<(j%64);
        for (int mode=0;mode<3;++mode) tests.push_back({p.id, mode, {}});
    }
    measure(tests,[&](const Trial& t) {
        const auto &p=plans.at(t.id);
        #define LAUNCH(m) copy_kernel<m><<<1,32>>>(src,out,masks[t.id],p.n,p.b)
        if (t.mode==0) LAUNCH(0);
        else if (t.mode==1) LAUNCH(1);
        else LAUNCH(2);
        #undef LAUNCH
        CUDA(cudaGetLastError());
        CUDA(cudaMemcpy(&result,out,sizeof(Result),cudaMemcpyDeviceToHost));
        for (int l=0;l<32;++l) {
            U acc=1;
            for (int i=0;i<p.n;++i) acc=33u*acc+(t.mode==2 ? 4u : 16u*(i*32+l)+10u);
            require(result.check[l]==acc,"cp.async checksum id="+to_string(p.id));
        }
        return result.ticks;
    });
    write_data("cp_async",tests,{"counter","fence","resident"},512,prop,khz,"cycles");
    CUDA(cudaFree(src));
    CUDA(cudaFree(out));
}

// Two disjoint slabs form a dependent pointer chase. Same 32 bank indices
// every iteration, unique words even when all lanes hit the same bank.
__global__ void bank_walk(int stride, bool fold, Result *out) {
    __shared__ U slab[8192];
    U l=threadIdx.x;
    U word=(l+(stride==31 || stride==62))*stride;
    if (fold) word ^= (word>>5) ^ (word>>10);
    U pos=U(__cvta_generic_to_shared(slab+word));
    slab[word]=pos+16384;
    slab[word+4096]=pos;
    __syncwarp();
    U ptr=pos;
    Tick start=clock64();
    #pragma unroll 32
    for (int j=0;j<1024;++j)
        asm volatile("ld.shared.u32 %0,[%0];" : "+r"(ptr) :: "memory");
    Tick stop=finish(ptr+1);
    out->check[l]=ptr==pos;
    if (!l) out->ticks=stop-start;
}
void run_bank(const cudaDeviceProp &prop,int khz) {
    Result *out, result;
    CUDA(cudaMalloc(&out,sizeof(Result)));
    vector<Trial> tests;
    for (int s : {1,31,32,33,34,62,63,66,67})
        for (int m=0;m<2;++m) tests.push_back({s,m,{}});
    measure(tests,[&](const Trial &t) {
        bank_walk<<<1,32>>>(t.id,t.mode==1,out);
        CUDA(cudaGetLastError());
        CUDA(cudaMemcpy(&result,out,sizeof(Result),cudaMemcpyDeviceToHost));
        for (U v : result.check) require(v==1,"pointer chase");
        return result.ticks;
    });
    write_data("bank_stride",tests,{"native","xor"},4,prop,khz,"cycles_per_1024");
    CUDA(cudaFree(out));
}

// Capture each schedule once. In the dual graph each stream is FIFO.
// A direction switch also waits until the preceding op in the other
// direction can start (its predecessor has retired). Independent ready
// operations can race. CUDA does not expose an issue-only memcpy event.
struct Pcie {
    cudaStream_t in, out;
    cudaEvent_t begin, end, done[2][MaxN];
    unsigned char *host, *dest, *ring;
    Pcie() {
        CUDA(cudaStreamCreateWithFlags(&in,cudaStreamNonBlocking));
        CUDA(cudaStreamCreateWithFlags(&out,cudaStreamNonBlocking));
        CUDA(cudaEventCreate(&begin));
        CUDA(cudaEventCreate(&end));
        for (auto &row:done) for (auto &event:row)
            CUDA(cudaEventCreateWithFlags(&event,cudaEventDisableTiming));
        CUDA(cudaMallocHost(&host,MaxN*Bytes));
        CUDA(cudaMallocHost(&dest,MaxN*Bytes));
        CUDA(cudaMalloc(&ring,MaxB*Bytes));
        mt19937 rng(Seed);
        for (size_t i=0;i<MaxN*Bytes;i+=4) {
            U x=rng();
            memcpy(host+i,&x,4);
        }
        memset(dest,0,MaxN*Bytes);
    }
    void release() {
        CUDA(cudaFree(ring));
        CUDA(cudaFreeHost(dest));
        CUDA(cudaFreeHost(host));
        CUDA(cudaEventDestroy(begin));
        CUDA(cudaEventDestroy(end));
        for (auto &row:done) for (auto event:row) CUDA(cudaEventDestroy(event));
        CUDA(cudaStreamDestroy(in));
        CUDA(cudaStreamDestroy(out));
    }
    cudaGraphExec_t capture(const Program &p, int mode) {
        const bool dual=mode==0;
        cudaStream_t ws=dual ? out : in;
        CUDA(cudaStreamBeginCapture(in,cudaStreamCaptureModeGlobal));
        int r=0,w=0;
        for (char op:p.ops) {
            if (op=='R') {
                int needed=max(r-p.b+1,w-1);
                if (dual && needed>0) CUDA(cudaStreamWaitEvent(in,done[1][needed-1],0));
                CUDA(cudaMemcpyAsync(ring+(r%p.b)*Bytes,host+r*Bytes,Bytes,cudaMemcpyHostToDevice,in));
                if (dual) CUDA(cudaEventRecord(done[0][r],in));
                ++r;
            } else {
                int needed=max(w+1,r-1);
                if (dual) CUDA(cudaStreamWaitEvent(ws,done[0][needed-1],0));
                if (mode==2) {
                    // Same-direction control. Overwrite the slot with a different input.
                    CUDA(cudaMemcpyAsync(ring+(w%p.b)*Bytes,host+(MaxN-1-w)*Bytes,Bytes,cudaMemcpyHostToDevice,ws));
                } else {
                    CUDA(cudaMemcpyAsync(dest+w*Bytes,ring+(w%p.b)*Bytes,Bytes,cudaMemcpyDeviceToHost,ws));
                }
                if (dual) CUDA(cudaEventRecord(done[1][w],ws));
                ++w;
            }
        }
        if (dual) CUDA(cudaStreamWaitEvent(in,done[1][w-1],0));
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        CUDA(cudaStreamEndCapture(in,&graph));
        CUDA(cudaGraphInstantiate(&exec,graph,0));
        CUDA(cudaGraphDestroy(graph));
        CUDA(cudaGraphUpload(exec,in));
        CUDA(cudaStreamSynchronize(in));
        return exec;
    }
    Tick time_graph(cudaGraphExec_t exec) {
        CUDA(cudaEventRecord(begin,in));
        CUDA(cudaGraphLaunch(exec,in));
        CUDA(cudaEventRecord(end,in));
        CUDA(cudaEventSynchronize(end));
        float ms=0;
        CUDA(cudaEventElapsedTime(&ms,begin,end));
        return llround(double(ms)*1e6);
    }
    void check(cudaGraphExec_t exec, const Program &p, int mode) {
        memset(dest,0,p.n*Bytes);
        CUDA(cudaMemsetAsync(ring,0,MaxB*Bytes,in));
        time_graph(exec);
        if (mode==2) {
            int k=min(p.b,p.n);
            CUDA(cudaMemcpy(dest,ring,k*Bytes,cudaMemcpyDeviceToHost));
            for (int i=p.n-k;i<p.n;++i)
                require(memcmp(dest+(i%p.b)*Bytes,host+(MaxN-1-i)*Bytes,Bytes)==0,"H2D mismatch");
        } else {
            require(memcmp(dest,host,p.n*Bytes)==0,"duplex mismatch "+to_string(p.id));
        }
    }
};

void run_pcie(const vector<Program> &plans, const cudaDeviceProp &prop,int khz,int mode) {
    require(mode!=0 || prop.asyncEngineCount>=2,"no dual capability");
    Pcie device;
    vector<Trial> tests;
    vector<cudaGraphExec_t> graphs(plans.size());
    for (auto &p : plans) {
        if (p.id>=222 && p.n!=64) continue;
        graphs[p.id]=device.capture(p,mode);
        device.check(graphs[p.id],p,mode);
        tests.push_back({p.id,mode,{}});
    }
    cerr << "verified " << tests.size() << " uploaded graphs" << endl;
    measure(tests,[&](const Trial& t){return device.time_graph(graphs[t.id]);});
    vector<string> names={"dual","serial","h2d"};
    write_data("pcie_"+names[mode],tests,names,Bytes,prop,khz,"ns");
    for (auto g : graphs) if (g) CUDA(cudaGraphExecDestroy(g));
    device.release();
}
int main(int argc, char **argv) try {
    require(argc==2 && getenv("SM86_CALIBRATION_ACQUIRE") &&
            string(getenv("SM86_CALIBRATION_ACQUIRE"))=="1", "set SM86_CALIBRATION_ACQUIRE=1 and pass cp, dual, serial or h2d");
    auto plans=read_plans();
    cudaDeviceProp prop{};
    CUDA(cudaGetDeviceProperties(&prop,0));
    require(prop.major==8 && prop.minor==6 && prop.warpSize==32 &&
            string(prop.name)=="NVIDIA GeForce RTX 3080 Laptop GPU","wrong GPU");
    int khz;
    CUDA(cudaDeviceGetAttribute(&khz,cudaDevAttrClockRate,0));
    cerr << prop.name << " SMs=" << prop.multiProcessorCount << " asyncEngineCount=" << prop.asyncEngineCount
         << " clock_khz=" << khz << " bytes=" << prop.totalGlobalMem << endl;
    string mode=argv[1];
    if (mode=="cp") {
        run_cp(plans,prop,khz);
        run_bank(prop,khz);
    } else if (mode=="dual" || mode=="serial" || mode=="h2d") {
        run_pcie(plans,prop,khz,mode=="dual"?0:mode=="serial"?1:2);
    } else throw runtime_error("unknown mode");
    CUDA(cudaDeviceReset());
    return 0;
} catch (const exception &e) {
    cerr << e.what() << endl;
    return 2;
}
