#pragma once
#include <cstdint>
#include <stdexcept>
namespace dial44 {
// A model-side admission filter for separate, restartable GEMM jobs.
// Advance only at job boundaries. Never skip a K tile of an admitted GEMM.
class Admission {
    std::uint64_t held=0;
    std::uint32_t defer,period;
public:
    Admission(std::uint32_t numerator,std::uint32_t denominator)
        : defer(numerator),period(denominator){
        if(!period||defer>period)throw std::invalid_argument("deferred fraction");
    }
    bool admit(){
        held+=defer;
        if(held<period)return true;
        held-=period;return false;
    }
    std::uint64_t remainder()const{return held;}
};
}
