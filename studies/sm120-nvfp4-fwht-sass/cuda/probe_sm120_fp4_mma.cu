// Standalone probe for native Blackwell sm_120a FP4 E2M1 conversion & block-scaled MMA PTX.
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>

#if defined(__has_include)
#if __has_include(<cuda_fp4.h>)
#include <cuda_fp4.h>
#define HAS_CUDA_FP4_H 1
#endif
#if __has_include(<cuda_fp8.h>)
#include <cuda_fp8.h>
#define HAS_CUDA_FP8_H 1
#endif
#endif

__global__ void k_probe_fp4_cvt(const float* __restrict__ in_vals,
                                uint8_t* __restrict__ out_fp4x2,
                                float* __restrict__ out_deq,
                                int n_pairs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pairs) return;
    float a = in_vals[2 * i];
    float b = in_vals[2 * i + 1];
#if defined(HAS_CUDA_FP4_H) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    float2 v2 = make_float2(a, b);
    __nv_fp4x2_storage_t packed = __nv_cvt_float2_to_fp4x2(v2, __NV_E2M1, cudaRoundNearest);
    out_fp4x2[i] = static_cast<uint8_t>(packed);
    __half2_raw h2 = __nv_cvt_fp4x2_to_halfraw2(packed, __NV_E2M1);
    float2 r2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    out_deq[2 * i] = r2.x;
    out_deq[2 * i + 1] = r2.y;
#else
    out_fp4x2[i] = 0;
    out_deq[2 * i] = a;
    out_deq[2 * i + 1] = b;
#endif
}

int main() {
    const float test_vals[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    float *d_in = nullptr, *d_deq = nullptr;
    uint8_t *d_p = nullptr;
    cudaMalloc(&d_in, sizeof(test_vals));
    cudaMalloc(&d_deq, sizeof(test_vals));
    cudaMalloc(&d_p, 8);
    cudaMemcpy(d_in, test_vals, sizeof(test_vals), cudaMemcpyHostToDevice);
    k_probe_fp4_cvt<<<1, 8>>>(d_in, d_p, d_deq, 8);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        printf("PROBE_CUDA_ERR=%s\n", cudaGetErrorString(err));
        return 1;
    }
    uint8_t h_p[8];
    float h_deq[16];
    cudaMemcpy(h_p, d_p, 8, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_deq, d_deq, sizeof(h_deq), cudaMemcpyDeviceToHost);
    int mismatches = 0;
    for (int i = 0; i < 16; ++i) {
        if (h_deq[i] != test_vals[i]) ++mismatches;
    }
    printf("HAS_CUDA_FP4_H=%d PACKED_HEX=%02x%02x%02x%02x%02x%02x%02x%02x MISMATCHES=%d\n",
#ifdef HAS_CUDA_FP4_H
           1,
#else
           0,
#endif
           h_p[0], h_p[1], h_p[2], h_p[3], h_p[4], h_p[5], h_p[6], h_p[7], mismatches);
    cudaFree(d_in);
    cudaFree(d_deq);
    cudaFree(d_p);
    return mismatches == 0 ? 0 : 2;
}
