#include "../src/cpp/lanes.hpp"
#include "../src/cpp/projection.hpp"
#include <iostream>
#include <cstring>

// CPU model of row-panel copies, alternating slots and column reads.
// The group and W80 inner loops are the same source used by the device.
namespace {
template<unsigned B>
void process(const sphere::Packed& p, const float* x, float* y) {
    const lanes::Tables a{p.meta().data(),p.data().data(),p.scalar().data(),
                          p.polar().data(),p.signs().data()};
    constexpr unsigned width=8*B, size=32*width;
    unsigned slots[2][size]{};
    const unsigned ng=p.cols()/64, pitch=ng*2*B, tiles=(ng+3)/4;
    for (unsigned base=0; base<p.rows(); base+=32) {
        const unsigned count=std::min(32u,p.rows()-base);
        auto load=[&](unsigned t) {
            for (unsigned row=0; row<count; ++row)
                for (unsigned c=0; c<std::min(width,pitch-t*width); ++c) {
                    auto& v=slots[t%2][staging::address(width,row,c,t)];
                    std::memcpy(&v,a.bytes+4*(std::size_t(base+row)*pitch+std::size_t(t)*width+c),4);
                }
        };
        load(0);
        for (unsigned t=0; t<tiles; ++t) {
            if (t+1<tiles) load(t+1);
            for (unsigned lane=0; lane<32; ++lane) {
                unsigned row=lane<count ? lane : 0;
                const lanes::Register reg{a.scalar,a.scalar[lane% (1<<B)]};
                float sum=y[base+row];
                for (unsigned g=0; g<4 && 4*t+g<ng; ++g) {
                    unsigned k=4*t+g;
                    sum=lanes::group<B>(a,reg,slots[t%2],t,row,g,a.meta[std::size_t(base+row)*ng+k],
                                        x+64*std::size_t(k),a.signs+64*std::size_t(k),sum);
                }
                if (lane<count) y[base+row]=sum;
            }
        }
    }
}

unsigned cases=0, outputs=0;
void trial(unsigned rows,unsigned cols,unsigned bits,bool w80) {
    const auto p=sphere::sample(rows,cols,bits,w80,367+cases++);
    sphere::Floats x(cols), y(rows);
    for (unsigned i=0; i<cols; ++i) x[i]=(int(i*73%97)-48)/43.f;
    if (!p.pairs()) {
        if (bits==3) process<3>(p,x.data(),y.data());
        else process<4>(p,x.data(),y.data());
    } else {
        for (unsigned i=0; i<rows; ++i)
            y[i]=lanes::folded(p.data().data(),p.data().size(),p.polar().data(),
                               p.pairs(),std::size_t(i)*cols,cols,x.data());
    }
    auto ref=sphere::reference(p,x,1);
    if (std::memcmp(ref.data(),y.data(),rows*sizeof(float))) throw std::runtime_error("lane mismatch");
    outputs+=rows;
}
}

int main() {
    for (unsigned b : {3,4}) {
        for (unsigned rows : {1,15,31,32,33,65})
            for (unsigned groups : {1,2,3,4,5,6,7,8,9,12,17,117})
                trial(rows,64*groups,b,false);
        for (unsigned rows : {12,36,120})
            for (unsigned cols : {1,5,19,64,83,117,769,1024})
                trial(rows,cols,b,true);
    }
    std::cout<<"cpu_lane_model cases="<<cases<<" outputs="<<outputs<<" bit_mismatches=0\n";
}
