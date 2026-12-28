#pragma once
#include <cstdint>
namespace loxo {
struct Decision { unsigned label, steps; };
// Each row starts with 2^14 units and quadruples in mass at every step.
// At step 22, 2^58 units still fit. The host validates all rows and keys.
#ifdef __CUDACC__
__host__ __device__
#endif
inline Decision clock_gate(const std::uint32_t* in) {
    using U = std::uint64_t;
    U state[6];
    for (unsigned j = 0; j < 6; ++j) state[j] = in[j];
    for (unsigned step = 1; ; ++step) {
        U next[6], rate = 0;
        for (unsigned row = 0; row < 2; ++row) {
            const U key = in[12+row];
            U change = 0;
            for (unsigned j = 0; j < 3; ++j) {
                const unsigned t = 3*row+j;
                next[t] = (U(in[6+t]) << (2*step-2)) + key*state[j] + (3-key)*state[j+3];
                const U old = 4*state[t];
                change += old > next[t] ? old-next[t] : next[t]-old;
            }
            if (change > rate) rate = change;
        }
        unsigned w = 0;
        for (unsigned j = 1; j < 3; ++j) if (next[j] > next[w]) w = j;
        const U a = next[(w+1)%3], b = next[(w+2)%3];
        if (step == 22 || next[w] - (a > b ? a : b) > 3*rate)
            return {w, step};
        for (unsigned j = 0; j < 6; ++j) state[j] = next[j];
    }
}
} // namespace loxo
