#include "projection.cuh"
#include "attention.cuh"
#include "../../tests/benchmark.hpp"
#include <cstdlib>
#include <cstdint>
#include <chrono>
#include <iostream>
#include <string>

namespace {
using Callback=void(*)(const char*,int,double,double,double,std::size_t);
Callback report;
double e32, e64;
void diff(float out,float single,double wide) {
    e32=std::max(e32,std::abs(double(out)-single));
    e64=std::max(e64,std::abs(double(out)-wide));
}
void check(cudaError_t code) {
    if (code!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}

template<typename T> class Buffer {
    T* ptr;
    std::size_t n;
public:
    explicit Buffer(std::size_t count) : ptr(nullptr), n(count) {
        if (n) check(cudaMalloc(&ptr,n*sizeof(T)));
    }
    explicit Buffer(const std::vector<T>& a) : Buffer(a.size()) {
        if (n) check(cudaMemcpy(ptr,a.data(),n*sizeof(T),cudaMemcpyHostToDevice));
    }
    ~Buffer() { if (ptr) cudaFree(ptr); }
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
    T* get() const { return ptr; }
    std::vector<T> read() const {
        std::vector<T> result(n);
        check(cudaMemcpy(result.data(),ptr,n*sizeof(T),cudaMemcpyDeviceToHost));
        return result;
    }
};

template<class Run, class Verify> void measure(const std::string& name, std::size_t bytes, Run run, Verify verify) {
    e32=e64=0; constexpr int reps=256;
    for (int i=0; i<50; ++i) run();
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    verify();
    cudaEvent_t begin, end;
    check(cudaEventCreate(&begin));
    check(cudaEventCreate(&end));
    std::vector<double> us;
    auto start=std::chrono::steady_clock::now();
    report(name.c_str(),0,0,0,0,0);
    do {
        check(cudaEventRecord(begin));
        for (int i=0; i<reps; ++i) run();
        check(cudaGetLastError());
        check(cudaEventRecord(end));
        check(cudaEventSynchronize(end));
        float ms=0;
        check(cudaEventElapsedTime(&ms,begin,end));
        us.push_back(double(ms)*1000/reps);
    } while (std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<1.25);
    std::sort(us.begin(),us.end());
    const std::size_t launches=us.size()*std::size_t(reps);
    report(name.c_str(),launches<=std::size_t(INT32_MAX)?static_cast<int>(launches):INT32_MAX,
           us[us.size()/2],e32,e64,bytes);
    verify();
    check(cudaEventDestroy(begin));
    check(cudaEventDestroy(end));
}

void projection(unsigned bits,bool fold,unsigned rows,unsigned cols) {
    const Trial f(bits,fold,rows,cols);
    const auto& p=f.p;
    Buffer<unsigned short> meta(p.meta());
    Buffer<unsigned char> raw(p.data());
    Buffer<float> scalar(p.scalar()), polar(p.polar()), signs(p.signs()), x(f.x), y(f.expected.size());
    Buffer<unsigned> route(f.route);
    const packed::Projection a{{meta.get(),raw.get(),scalar.get(),polar.get(),signs.get()},
        x.get(),route.get(),y.get(),f.rows,f.cols,p.pairs(),p.data().size()};
    const auto w=sphere::detail::unpack(p);
    for (unsigned batch : {1u,Trial::batch}) {
        check(cudaMemset(y.get(),0xff,f.expected.size()*sizeof(float)));
        const dim3 grid(static_cast<unsigned>((std::size_t(rows)+31)/32),batch);
        const auto desc=std::string(fold ? "W80-" : "LUT-")+std::to_string(bits)+
            " M="+std::to_string(rows)+" K="+std::to_string(cols)+" batch="+std::to_string(batch);
        const auto bytes=(p.data().size()+2*p.meta().size())*batch/Trial::experts+
            4ull*batch*(std::size_t(rows)+cols+1);
        measure(desc,bytes,[&] {
            if (fold) packed::w80<<<grid,32>>>(a);
            else if (bits==3) packed::lut<3><<<grid,32>>>(a);
            else packed::lut<4><<<grid,32>>>(a);
        },[&] {
            const auto out=y.read();
            for (std::size_t i=0; i<std::size_t(rows)*batch; ++i) {
                const auto b=i/rows, r=std::size_t(f.route[b])*rows+i%rows;
                double ref=0;
                for (std::size_t k=0;k<cols;++k) ref+=double(w[r*cols+k])*f.x[b*cols+k];
                diff(out[i],f.expected[i],ref);
            }
            for (std::size_t i=0; i<std::size_t(rows)*batch; ++i)
                if (!std::isfinite(out[i]) || std::memcmp(&out[i],&f.expected[i],sizeof(float)))
                    throw std::runtime_error(desc+" FP32 mismatch at "+std::to_string(i));
        });
    }
}

void attention(bool gated) {
    const auto a=make_head(96,64,gated,179);
    const auto expected=loxo::attention(a);
    Buffer<float> q(a.q), k(a.k), v(a.v), beta(a.beta), omega(a.omega), y(a.q.size());
    Buffer<unsigned> clock(a.clock), label(a.n);
    check(cudaMemset(y.get(),0xff,a.q.size()*sizeof(float)));
    check(cudaMemset(label.get(),0xff,a.n*sizeof(unsigned)));
    const packed::Head h{q.get(),k.get(),v.get(),beta.get(),omega.get(),clock.get(),
                         y.get(),label.get(),a.n,a.d,a.unit,gated};
    measure(gated ? "gated" : "dense",4ull*(4*a.q.size()+a.beta.size()+a.omega.size()+
        (gated?a.clock.size():0)+a.n),[&] {
        packed::attention<<<a.n,32>>>(h);
    },[&] {
        const auto out=y.read();
        for (std::size_t j=0;j<out.size();++j) diff(out[j],float(expected.y[j]),expected.y[j]);
        if (label.read()!=expected.label) throw std::runtime_error("clock label mismatch");
        for (std::size_t j=0; j<out.size(); ++j)
            if (!std::isfinite(out[j]) || std::abs(out[j]-expected.y[j])>2e-5f)
                throw std::runtime_error("attention mismatch at "+std::to_string(j));
    });
}
} // namespace

extern "C" int original(Callback cb) try {
    report=cb;
    const auto* allow=std::getenv("ALLOW_DEVICE");
    if (!allow || std::string(allow)!="1") throw std::runtime_error("device opt-in missing");
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop,0));
    if (prop.warpSize!=32 || prop.major<8) throw std::runtime_error("unsupported architecture");
    std::cout<<prop.name<<" SM "<<prop.major<<prop.minor<<" warmup=50 launches=256 per round\n";
    for (bool fold : {false,true}) for (unsigned b : {3u,4u}) {
        projection(b,fold,256,768);
        projection(b,fold,257,704); // Row and group tails, W80 centres span rows.
    }
    attention(true);
    attention(false);
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
