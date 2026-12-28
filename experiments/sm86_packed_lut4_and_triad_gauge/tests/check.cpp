#include "benchmark.hpp"
#include "../src/cpp/layout.hpp"
#include <iostream>
int main() {
    for (unsigned bits : {3u,4u}) {
        for (bool folded : {false,true}) {
            Trial small(bits,folded,256,768), tail(bits,folded,257,704);
            if (small.expected.empty() || tail.expected.empty()) return 1;
        }
        for (unsigned phase=0;phase<29;++phase) {
            const unsigned pitch=8*bits;
            for (unsigned col=0;col<pitch;++col) {
                std::uint32_t mask=0;
                for (unsigned row=0;row<32;++row) {
                    const auto pos=staging::address(pitch,row,col,phase);
                    if(pos>=32ull*pitch || (mask & (1u<<(pos%32)))) return 2;
                    mask|=1u<<(pos%32);
                }
            }
        }
    }
    std::cout<<"Projection parity and bank checks passed\n";
}
