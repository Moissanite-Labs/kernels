#include <iostream>
#include "lut4.hpp"
// One row-major integer A followed by a raw Weft axis=0 factor per request.
int main(){
    int32_t a[16];uint8_t raw[24];int64_t c[16];
    while(std::cin.read(reinterpret_cast<char*>(a),sizeof a)){
        if(!std::cin.read(reinterpret_cast<char*>(raw),24))return 2;
        if(!exact44::weft4(a,raw,24,c))return 3;
        std::cout.write(reinterpret_cast<char*>(c),sizeof c);
    }
    return std::cin.gcount()||!std::cout?1:0;
}
