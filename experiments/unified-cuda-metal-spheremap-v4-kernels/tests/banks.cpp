#include "../src/cpp/layout.hpp"
#include <algorithm>
#include <array>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {
void check(bool ok) {
    if (!ok) throw std::runtime_error("bank simulation failed");
}

struct Wave {
    // Count distinct word addresses served per bank. Duplicate reads are
    // broadcasts. Two lanes writing the same word indicate a layout error.
    unsigned words[32]{}, count=0;
    void issue(unsigned address, bool store) {
        check(count<32);
        if (std::find(words,words+count,address)!=words+count) {
            check(!store);
            return;
        }
        words[count++]=address;
    }
    unsigned conflicts() const {
        unsigned loads[32]{};
        for (unsigned i=0; i<count; ++i) ++loads[words[i]%32];
        return count ? *std::max_element(loads,loads+32)-1 : 0;
    }
};

void simulate(unsigned width) {
    const bool power = !(width & (width-1));
    unsigned stores=0, reads=0, replay=0, baseline=0;
    const unsigned size=32*width;
    // Two phase periods cover every combination of slot and phase.
    for (unsigned t=0; t<58; ++t) {
        std::vector<unsigned> memory(2*std::size_t(size),~0u);
        auto index=[&](unsigned r,unsigned c) {
            const auto p=staging::address(width,r,c,t);
            check(p<size);
            return p+(t%2)*size;
        };
        for (unsigned row=0; row<32; ++row)
            for (unsigned start=0; start<width; start+=32) {
                Wave w;
                for (unsigned col=start; col<std::min(width,start+32); ++col) {
                    const unsigned addr=index(row,col);
                    check(memory[addr]==~0u);
                    memory[addr]=row*width+col;
                    w.issue(addr,true);
                }
                replay+=w.conflicts();
                ++stores;
            }
        for (unsigned c=0; c<width; ++c) {
            Wave w, plain;
            for (unsigned r=0; r<32; ++r) {
                const unsigned addr=index(r,c);
                check(memory[addr]==r*width+c);
                w.issue(addr,false);
                plain.issue(r*width+c,false);
            }
            replay+=w.conflicts();
            check(plain.conflicts()==std::gcd(32u,width)-1);
            baseline+=plain.conflicts();
            ++reads;
        }
    }
    check(!replay && baseline);
    std::cout<<width<<','<<(power ? "xor" : "lucas")<<','<<stores<<','<<reads<<','
             <<replay<<','<<baseline<<'\n';
}
}

int main() {
    unsigned u=0,v=1;
    for (unsigned i=0; i<13; ++i) { const unsigned next=u+v; u=v; v=next; }
    const unsigned g=std::gcd(v,u-1);
    check(g==29);
    for (unsigned i=0; i<58; ++i) check(staging::phase(i)==(i%g)*32/g);
    Wave test;
    test.issue(0,false);
    test.issue(0,false);
    check(test.conflicts()==0);
    test.issue(32,false);
    check(test.conflicts()==1);
    bool rejected=false;
    try { test.issue(32,true); } catch (const std::runtime_error&) { rejected=true; }
    check(rejected);
    std::cout<<"stride_words,layout,store_waves,read_waves,extra_bank_cycles,linear_read_extra_cycles\n";
    for (unsigned width : {32,64,24,48,96,144}) simulate(width);
}
