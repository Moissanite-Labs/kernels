// Serial FP32 accumulation on Apple GPUs, one SIMD group of 32 lanes per tile.
// Lane i starts from seeds[i]. Term k is broadcast from lane k, so all lanes add the same terms in the same order.
// Build with math mode safe. The pragmas below also turn off reassociation and contraction inside this file.
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)

// One rounded addition per term.
kernel void serial32_add(device const int *terms [[buffer(0)]],
                         device const uint *seeds [[buffer(1)]],
                         device uint *out [[buffer(2)]],
                         uint tid [[thread_position_in_grid]]) {
    float x = as_type<float>(seeds[tid]);
    const float t = float(terms[tid]);
    for (ushort k = 0; k < 32; ++k) {
        const float q = simd_shuffle(t, k);
        x = x + q;
    }
    out[tid] = as_type<uint>(x);
}

// The same order written as a fused multiply-add with factor one, as in a dot product with ones.
kernel void serial32_fma(device const int *terms [[buffer(0)]],
                         device const uint *seeds [[buffer(1)]],
                         device uint *out [[buffer(2)]],
                         uint tid [[thread_position_in_grid]]) {
    float x = as_type<float>(seeds[tid]);
    const float t = float(terms[tid]);
    for (ushort k = 0; k < 32; ++k) {
        const float q = simd_shuffle(t, k);
        x = fma(q, 1.0f, x);
    }
    out[tid] = as_type<uint>(x);
}

// Matrix arm. Each tile is an (8 x 40) times (40 x 8) product built from five 8 x 8 blocks in increasing k.
// Left row r is (1, term 0, term 1, ..., 0). Right row 0 holds eight seeds and every other right entry is one.
// The seed therefore enters first and each later term is added in order, if the hardware adds in increasing k.
kernel void serial_mma8(device const float *left [[buffer(0)]],
                        device const float *right [[buffer(1)]],
                        device float *out [[buffer(2)]],
                        uint tile [[threadgroup_position_in_grid]]) {
    device const float *l = left + tile * 320;
    device const float *r = right + tile * 320;
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (ushort b = 0; b < 5; ++b) {
        simdgroup_float8x8 x, y;
        simdgroup_load(x, l + b * 8, 40);
        simdgroup_load(y, r + b * 64, 8);
        simdgroup_multiply_accumulate(acc, x, y, acc);
    }
    simdgroup_store(acc, out + tile * 64, 8);
}
