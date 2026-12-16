// Blackwell sm_120 Fused Mean-Centered FWHT-16 + NVFP4 (E2M1/E4M3) Microscaling Benchmark
// Implements 3 register-resident 16-lane sub-warp kernels:
//   1. naive_nvfp4_quant_kernel     : Direct block-16 E2M1 quantization + E4M3 scale
//   2. fwht_unc_nvfp4_quant_kernel  : Un-centered 4-stage Sylvester FWHT-16 + E2M1
//   3. mcfwht_nvfp4_quant_kernel    : Mean-Centered FWHT-16 (c = val - mean) + E2M1 + FP16 DC
//
// Compile on Blackwell (sm_120a):
//   nvcc -arch=sm_120a -O3 --ptxas-options=-v nvfp4_mcfwht_sm120.cu -lnvidia-ml -o nvfp4_mcfwht_sm120

#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <nvml.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CUDA_CHECK(call)                                                        \
  do {                                                                          \
    cudaError_t err__ = (call);                                                 \
    if (err__ != cudaSuccess) {                                                 \
      fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,             \
              cudaGetErrorString(err__));                                       \
      std::exit(1);                                                             \
    }                                                                           \
  } while (0)

__device__ __forceinline__ uint8_t pack_e2m1x2_hw(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  __nv_fp4x2_storage_t p =
      __nv_cvt_float2_to_fp4x2(make_float2(a, b), __NV_E2M1, cudaRoundNearest);
  return static_cast<uint8_t>(p);
#else
  auto enc1 = [](float v) -> uint8_t {
    uint8_t sign = (v < 0.0f) ? 8u : 0u;
    float av = fabsf(v);
    uint8_t mag = 0u;
    if (av < 0.25f) mag = 0u;
    else if (av < 0.75f) mag = 1u;
    else if (av < 1.25f) mag = 2u;
    else if (av < 1.75f) mag = 3u;
    else if (av < 2.50f) mag = 4u;
    else if (av < 3.50f) mag = 5u;
    else if (av < 5.00f) mag = 6u;
    else mag = 7u;
    return sign | mag;
  };
  return static_cast<uint8_t>((enc1(a) & 0xFu) | ((enc1(b) & 0xFu) << 4));
#endif
}

__device__ __forceinline__ float decode_e2m1_nibble(uint8_t nib) {
  constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  float v = kMag[nib & 7u];
  return (nib & 8u) ? -v : v;
}

__device__ __forceinline__ float subwarp16_sum(float v, unsigned mask) {
  v += __shfl_xor_sync(mask, v, 1, 16);
  v += __shfl_xor_sync(mask, v, 2, 16);
  v += __shfl_xor_sync(mask, v, 4, 16);
  v += __shfl_xor_sync(mask, v, 8, 16);
  return v;
}

__device__ __forceinline__ float subwarp16_amax(float v, unsigned mask) {
  float a = fabsf(v);
  a = fmaxf(a, __shfl_xor_sync(mask, a, 1, 16));
  a = fmaxf(a, __shfl_xor_sync(mask, a, 2, 16));
  a = fmaxf(a, __shfl_xor_sync(mask, a, 4, 16));
  a = fmaxf(a, __shfl_xor_sync(mask, a, 8, 16));
  return a;
}

__device__ __forceinline__ float subwarp16_fwht_orth(float v, int lane16, unsigned mask) {
  // 4-stage orthonormal Sylvester FWHT-16 (scale 1/4 = 0.25f), zero shared memory.
  #pragma unroll
  for (int delta = 1; delta < 16; delta <<= 1) {
    float other = __shfl_xor_sync(mask, v, delta, 16);
    float sgn = (lane16 & delta) ? -1.0f : 1.0f;
    v = (lane16 & delta) ? (other - v) : (v + other);
    (void)sgn;
  }
  return v * 0.25f;
}

template <int kMode>
__global__ void nvfp4_block16_quant_kernel(
    const float* __restrict__ x_in,
    uint8_t* __restrict__ q_packed,     // [num_blocks * 8] bytes (2 nibbles/byte)
    __nv_fp8_e4m3* __restrict__ scales, // [num_blocks] E4M3 scales
    __half* __restrict__ dc_means,      // [num_blocks] FP16 DC side channel (kMode == 2)
    int num_blocks) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int blk = tid >> 4;
  if (blk >= num_blocks) return;
  const int lane16 = tid & 15;
  const unsigned mask = 0xFFFFFFFFu;

  float val = x_in[tid];
  float mean = 0.0f;

  if constexpr (kMode == 1) {
    // Un-centered FWHT-16
    val = subwarp16_fwht_orth(val, lane16, mask);
  } else if constexpr (kMode == 2) {
    // Mean-Centered FWHT-16: exact c = val - mean (zero DC leakage into Hadamard peak)
    mean = subwarp16_sum(val, mask) * 0.0625f;
    float c = val - mean;
    val = subwarp16_fwht_orth(c, lane16, mask);
    if (lane16 == 0) {
      dc_means[blk] = __float2half(mean);
    }
  }

  float amax = subwarp16_amax(val, mask);
  float raw_scale = fmaxf(amax / 6.0f, 1e-6f);
  __nv_fp8_e4m3 s_e4m3 = __nv_fp8_e4m3(raw_scale);
  float s_quant = static_cast<float>(s_e4m3);
  if (s_quant < 1e-6f) s_quant = 1e-6f;
  float u = val / s_quant;

  // Pair even/odd lanes to pack 2x E2M1 nibbles into 1 byte using native PTX on sm_120
  float u_odd = __shfl_down_sync(mask, u, 1, 16);
  if ((lane16 & 1) == 0) {
    q_packed[blk * 8 + (lane16 >> 1)] = pack_e2m1x2_hw(u, u_odd);
  }
  if (lane16 == 0) {
    scales[blk] = s_e4m3;
  }
}

template <int kMode>
__global__ void nvfp4_block16_dequant_kernel(
    const uint8_t* __restrict__ q_packed,
    const __nv_fp8_e4m3* __restrict__ scales,
    const __half* __restrict__ dc_means,
    float* __restrict__ x_out,
    int num_blocks) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int blk = tid >> 4;
  if (blk >= num_blocks) return;
  const int lane16 = tid & 15;
  const unsigned mask = 0xFFFFFFFFu;

  uint8_t byte_val = q_packed[blk * 8 + (lane16 >> 1)];
  uint8_t nib = (lane16 & 1) ? ((byte_val >> 4) & 0xFu) : (byte_val & 0xFu);
  float s = static_cast<float>(scales[blk]);
  float val = decode_e2m1_nibble(nib) * s;

  if constexpr (kMode == 1) {
    val = subwarp16_fwht_orth(val, lane16, mask);
  } else if constexpr (kMode == 2) {
    val = subwarp16_fwht_orth(val, lane16, mask) + __half2float(dc_means[blk]);
  }
  x_out[tid] = val;
}

static double run_witness_w5_mse(int mode) {
  const int num_blocks = 1024;
  const int N = num_blocks * 16;
  std::vector<float> h_in(N, 1.0f);
  for (int b = 0; b < num_blocks; ++b) {
    h_in[b * 16 + 0] = 1.125f;
    h_in[b * 16 + 1] = 0.875f;
  }
  float *d_in = nullptr, *d_out = nullptr;
  uint8_t* d_q = nullptr;
  __nv_fp8_e4m3* d_s = nullptr;
  __half* d_dc = nullptr;
  CUDA_CHECK(cudaMalloc(&d_in, N * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_q, num_blocks * 8));
  CUDA_CHECK(cudaMalloc(&d_s, num_blocks * sizeof(__nv_fp8_e4m3)));
  CUDA_CHECK(cudaMalloc(&d_dc, num_blocks * sizeof(__half)));
  CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), N * sizeof(float), cudaMemcpyHostToDevice));

  dim3 block(256);
  dim3 grid((N + block.x - 1) / block.x);
  if (mode == 0) {
    nvfp4_block16_quant_kernel<0><<<grid, block>>>(d_in, d_q, d_s, d_dc, num_blocks);
    nvfp4_block16_dequant_kernel<0><<<grid, block>>>(d_q, d_s, d_dc, d_out, num_blocks);
  } else if (mode == 1) {
    nvfp4_block16_quant_kernel<1><<<grid, block>>>(d_in, d_q, d_s, d_dc, num_blocks);
    nvfp4_block16_dequant_kernel<1><<<grid, block>>>(d_q, d_s, d_dc, d_out, num_blocks);
  } else {
    nvfp4_block16_quant_kernel<2><<<grid, block>>>(d_in, d_q, d_s, d_dc, num_blocks);
    nvfp4_block16_dequant_kernel<2><<<grid, block>>>(d_q, d_s, d_dc, d_out, num_blocks);
  }
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<float> h_out(N);
  CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, N * sizeof(float), cudaMemcpyDeviceToHost));
  double se = 0.0;
  for (int i = 0; i < N; ++i) {
    double diff = static_cast<double>(h_in[i]) - static_cast<double>(h_out[i]);
    se += diff * diff;
  }
  cudaFree(d_in); cudaFree(d_out); cudaFree(d_q); cudaFree(d_s); cudaFree(d_dc);
  return se / static_cast<double>(num_blocks);  // per-block L2 squared error
}

static float bench_bandwidth_gbps(int mode, int N, int iters, float* out_ms) {
  const int num_blocks = N / 16;
  std::vector<float> h_in(N);
  for (int i = 0; i < N; ++i) h_in[i] = 1.0f + 0.1f * sinf(static_cast<float>(i));
  float* d_in = nullptr;
  uint8_t* d_q = nullptr;
  __nv_fp8_e4m3* d_s = nullptr;
  __half* d_dc = nullptr;
  CUDA_CHECK(cudaMalloc(&d_in, static_cast<size_t>(N) * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_q, static_cast<size_t>(num_blocks) * 8));
  CUDA_CHECK(cudaMalloc(&d_s, static_cast<size_t>(num_blocks) * sizeof(__nv_fp8_e4m3)));
  CUDA_CHECK(cudaMalloc(&d_dc, static_cast<size_t>(num_blocks) * sizeof(__half)));
  CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), static_cast<size_t>(N) * sizeof(float), cudaMemcpyHostToDevice));

  dim3 block(256);
  dim3 grid((N + block.x - 1) / block.x);
  auto launch = [&]() {
    if (mode == 0) nvfp4_block16_quant_kernel<0><<<grid, block>>>(d_in, d_q, d_s, d_dc, num_blocks);
    else if (mode == 1) nvfp4_block16_quant_kernel<1><<<grid, block>>>(d_in, d_q, d_s, d_dc, num_blocks);
    else nvfp4_block16_quant_kernel<2><<<grid, block>>>(d_in, d_q, d_s, d_dc, num_blocks);
  };
  for (int w = 0; w < 20; ++w) launch();
  CUDA_CHECK(cudaDeviceSynchronize());

  cudaEvent_t ev0, ev1;
  CUDA_CHECK(cudaEventCreate(&ev0));
  CUDA_CHECK(cudaEventCreate(&ev1));
  CUDA_CHECK(cudaEventRecord(ev0));
  for (int it = 0; it < iters; ++it) launch();
  CUDA_CHECK(cudaEventRecord(ev1));
  CUDA_CHECK(cudaEventSynchronize(ev1));
  float ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
  ms /= static_cast<float>(iters);
  *out_ms = ms;

  double bytes_moved = static_cast<double>(N) * 4.0 + static_cast<double>(num_blocks) * (8.0 + 1.0 + (mode == 2 ? 2.0 : 0.0));
  double gbps = (bytes_moved / 1e9) / (static_cast<double>(ms) * 1e-3);
  cudaEventDestroy(ev0); cudaEventDestroy(ev1);
  cudaFree(d_in); cudaFree(d_q); cudaFree(d_s); cudaFree(d_dc);
  return static_cast<float>(gbps);
}

int main() {
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

  double pwr_w = 0.0;
  if (nvmlInit_v2() == NVML_SUCCESS) {
    nvmlDevice_t dev{};
    unsigned int mw = 0;
    if (nvmlDeviceGetHandleByIndex_v2(0, &dev) == NVML_SUCCESS &&
        nvmlDeviceGetPowerUsage(dev, &mw) == NVML_SUCCESS) {
      pwr_w = static_cast<double>(mw) / 1000.0;
    }
    nvmlShutdown();
  }

  const double w5_naive = run_witness_w5_mse(0);
  const double w5_unc = run_witness_w5_mse(1);
  const double w5_mc = run_witness_w5_mse(2);

  const int N_big = 16384 * 4096;  // 67.1M floats (268.4 MB read)
  float ms_naive = 0.f, ms_unc = 0.f, ms_mc = 0.f;
  const float bw_naive = bench_bandwidth_gbps(0, N_big, 100, &ms_naive);
  const float bw_unc = bench_bandwidth_gbps(1, N_big, 100, &ms_unc);
  const float bw_mc = bench_bandwidth_gbps(2, N_big, 100, &ms_mc);
  const float mc_overhead_pct = (ms_mc / ms_naive - 1.0f) * 100.0f;

  printf("{\n");
  printf("  \"device_name\": \"%s\",\n", prop.name);
  printf("  \"compute_capability\": \"%d.%d\",\n", prop.major, prop.minor);
  printf("  \"nvml_instant_power_w\": %.3f,\n", pwr_w);
  printf("  \"w5_block_l2sq_naive\": %.8f,\n", w5_naive);
  printf("  \"w5_block_l2sq_fwht_uncentered\": %.8f,\n", w5_unc);
  printf("  \"w5_block_l2sq_fwht_meancentered\": %.8f,\n", w5_mc);
  printf("  \"w5_mc_gain_over_unc\": %.3f,\n", w5_unc / fmax(w5_mc, 1e-12));
  printf("  \"bench_16384x4096_ms\": {\"naive\": %.4f, \"fwht_unc\": %.4f, \"mc_fwht\": %.4f},\n",
         ms_naive, ms_unc, ms_mc);
  printf("  \"bench_16384x4096_gbps\": {\"naive\": %.2f, \"fwht_unc\": %.2f, \"mc_fwht\": %.2f},\n",
         bw_naive, bw_unc, bw_mc);
  printf("  \"mc_fwht_overhead_pct_vs_naive\": %.3f\n", mc_overhead_pct);
  printf("}\n");
  return 0;
}
