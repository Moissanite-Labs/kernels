#include "projection.cuh"
#include "attention.cuh"
#include "../../tests/benchmark.hpp"
#include <cstdlib>
#include <iostream>
#include <string>

namespace {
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

template<class Run, class Verify> void measure(const std::string& name, Run run, Verify verify) {
    constexpr int reps=96;
    for (int i=0; i<8; ++i) run();
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    verify();
    cudaEvent_t begin, end;
    check(cudaEventCreate(&begin));
    check(cudaEventCreate(&end));
    float us[7];
    for (float& r : us) {
        check(cudaEventRecord(begin));
        for (int i=0; i<reps; ++i) run();
        check(cudaGetLastError());
        check(cudaEventRecord(end));
        check(cudaEventSynchronize(end));
        float ms=0;
        check(cudaEventElapsedTime(&ms,begin,end));
        r=ms*1000/reps;
    }
    verify();
    check(cudaEventDestroy(begin));
    check(cudaEventDestroy(end));
    std::sort(us,us+7);
    std::cout << name << " pass median_us=" << us[3] << '\n';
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
    for (unsigned batch : {1u,Trial::batch}) {
        check(cudaMemset(y.get(),0xff,f.expected.size()*sizeof(float)));
        const dim3 grid((rows+31)/32,batch);
        const auto desc=std::string(fold ? "W80-" : "LUT-")+std::to_string(bits)+
            " M="+std::to_string(rows)+" K="+std::to_string(cols)+" batch="+std::to_string(batch);
        measure(desc,[&] {
            if (fold) packed::w80<<<grid,32>>>(a);
            else if (bits==3) packed::lut<3><<<grid,32>>>(a);
            else packed::lut<4><<<grid,32>>>(a);
        },[&] {
            const auto out=y.read();
            for (unsigned i=0; i<rows*batch; ++i)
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
    measure(gated ? "gated" : "dense",[&] {
        packed::attention<<<a.n,32>>>(h);
    },[&] {
        const auto out=y.read();
        if (label.read()!=expected.label) throw std::runtime_error("clock label mismatch");
        for (std::size_t j=0; j<out.size(); ++j)
            if (!std::isfinite(out[j]) || std::abs(out[j]-expected.y[j])>2e-5f)
                throw std::runtime_error("attention mismatch at "+std::to_string(j));
    });
}
} // namespace

int main() try {
    const auto* allow=std::getenv("ALLOW_DEVICE");
    if (!allow || std::string(allow)!="1") throw std::runtime_error("device opt-in missing");
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop,0));
    if (prop.warpSize!=32 || prop.major<8) throw std::runtime_error("unsupported architecture");
    std::cout<<prop.name<<" SM "<<prop.major<<prop.minor<<" warmup=8 rounds=7 launches=96\n";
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
