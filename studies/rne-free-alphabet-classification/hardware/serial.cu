// Serial FP32 accumulation for NVIDIA GPUs (sm_86, sm_120a), one warp of 32 lanes per tile.
// Not compiled or run for this study. It is here so that a peer with a CUDA device can repeat the test.
//
// Build:  nvcc -O2 -ftz=false -fmad=false -prec-div=true --gpu-architecture sm_86 ...
// Launch: serial32_add<<<tiles, 32>>>(terms, seeds, out), then the same for serial32_fma.
//   terms: 32 signed integers per tile in execution order, padded on the right with 0.
//   seeds: 32 raw binary32 words per tile. Repeat the last seed in unused lanes and ignore those outputs.
//   out:   32 raw binary32 words per tile. Compare bits, never values.
// The inputs and expected words are in data/k2_m1max_fp32_witness.json.

extern "C" __global__ void serial32_add(const int *terms, const unsigned *seeds, unsigned *out) {
    const unsigned tid = blockIdx.x * 32u + threadIdx.x;
    float x = __uint_as_float(seeds[tid]);
    const float t = __int2float_rn(terms[tid]);
    #pragma unroll
    for (int k = 0; k < 32; ++k) {
        const float q = __shfl_sync(0xffffffffu, t, k);
        x = __fadd_rn(x, q);
    }
    out[tid] = __float_as_uint(x);
}

extern "C" __global__ void serial32_fma(const int *terms, const unsigned *seeds, unsigned *out) {
    const unsigned tid = blockIdx.x * 32u + threadIdx.x;
    float x = __uint_as_float(seeds[tid]);
    const float t = __int2float_rn(terms[tid]);
    #pragma unroll
    for (int k = 0; k < 32; ++k) {
        const float q = __shfl_sync(0xffffffffu, t, k);
        x = __fmaf_rn(q, 1.0f, x);
    }
    out[tid] = __float_as_uint(x);
}
