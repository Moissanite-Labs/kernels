#include "lop3_mu4_kernel.cu"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

static void check_cuda(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

// The standalone smoke process owns these buffers for its full lifetime.
template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(size_t count) {
        check_cuda(cudaMalloc(&ptr, count * sizeof(T)));
    }
    ~DeviceBuffer() { cudaFree(ptr); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    void upload(const T* src, size_t count) {
        check_cuda(cudaMemcpy(ptr, src, count * sizeof(T), cudaMemcpyHostToDevice));
    }
    void download(T* dst, size_t count) {
        check_cuda(cudaMemcpy(dst, ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
    }
    T* ptr = nullptr;
};

static void read_quad(std::istream& file, std::array<int, 10>& r) {
    for (int& value : r) file >> value;
}

static bool same_quad(const Quad4& r, const std::array<int, 10>& expected) {
    const std::array<int, 10> actual = {r.n0, r.n1, r.n2, r.n3, r.i, r.q,
                                        r.total, r.power, r.missing, r.unexpected};
    return actual == expected;
}

static void smoke_relu2(const std::array<unsigned, 4>& gold) {
    constexpr int M = 2, K = 159, N = 2, stride = 4, threads = 64, blocks = 3;
    constexpr int warps = threads * blocks / 32;
    std::array<__nv_bfloat16, M * K> up;
    for (auto& x : up) x = __float2bfloat16_rn(0.0f);
    up[0] = up[64] = __float2bfloat16_rn(8192.0f);
    up[32] = __float2bfloat16_rn(1.0f);
    up[K + 1] = __float2bfloat16_rn(3.0f);
    up[K + 35] = __float2bfloat16_rn(-2.0f);
    up[2 * K - 1] = __float2bfloat16_rn(2.0f);
    std::array<int8_t, K * N> w8{};
    w8[0] = w8[32 * N] = 1;
    w8[64 * N] = -1;
    w8[N] = -2;
    w8[N + 1] = w8[(K - 1) * N + 1] = 1;
    std::array<uint8_t, K> w4;
    for (int k = 0; k < K; ++k) w4[k] = uint8_t((w8[k*N] + 8) | ((w8[k*N+1] + 8) << 4));
    const std::array<__half, 4> scales = {
        __float2half(1.0f), __float2half(1.0f), __float2half(1.0f), __float2half(0.5f)
    };

    DeviceBuffer<__nv_bfloat16> d_up(M*K), d_out(M*N);
    DeviceBuffer<int8_t> d_w8(K*N);
    DeviceBuffer<uint8_t> d_w4(K);
    DeviceBuffer<__half> d_scales(scales.size());
    DeviceBuffer<int32_t> counts(warps), offsets(warps), active_idx(K), nnz(1);
    DeviceBuffer<float> vals(K*stride);
    d_up.upload(up.data(), up.size());
    d_w4.upload(w4.data(), w4.size());
    d_w8.upload(w8.data(), w8.size());
    d_scales.upload(scales.data(), scales.size());
    for (int repeat = 0; repeat < 20; ++repeat) {
        relu2_count_warps_bf16<<<blocks, threads>>>(d_up.ptr, counts.ptr, M, K, true);
        relu2_prefix_warps<<<1, 1>>>(counts.ptr, offsets.ptr, nnz.ptr, warps);
        relu2_scatter_bf16<<<blocks, threads>>>(d_up.ptr, offsets.ptr, active_idx.ptr, vals.ptr, M, K, stride, true);
        check_cuda(cudaGetLastError());
        int32_t count = 0;
        std::array<int32_t, 5> idx;
        nnz.download(&count, 1);
        active_idx.download(idx.data(), idx.size());
        if (count != int(idx.size()) || idx != std::array<int32_t, 5>{0, 1, 32, 64, K - 1}) {
            throw std::runtime_error("relu2 compaction mismatch");
        }
        for (bool use_w8 : {false, true}) {
            const void* weights = use_w8 ? static_cast<const void*>(d_w8.ptr) : d_w4.ptr;
            relu2_down_fixed_bf16<<<1, 32>>>(active_idx.ptr, vals.ptr, nnz.ptr, weights,
                                            d_scales.ptr, d_out.ptr, M, N, stride, use_w8);
            check_cuda(cudaGetLastError());
            std::array<__nv_bfloat16, M*N> output;
            d_out.download(output.data(), output.size());
            for (size_t j = 0; j < output.size(); ++j) {
                if (__bfloat16_as_ushort(output[j]) != gold[j]) {
                    throw std::runtime_error("relu2 BF16 mismatch at " + std::to_string(j));
                }
            }
        }
    }
}


constexpr unsigned threads = 128;
constexpr int warmups = 20, repeats = 100;
constexpr uint32_t plane_seed = 341;

__device__ __forceinline__ int unpack_four(uint32_t word) {
    return (word & 1) | ((word & 2) << 7) | ((word & 4) << 14) | ((word & 8) << 21);
}

// Fuse unpack and four signed INT8 dot products. The inputs and all ten
// output fields are identical to the LOP3 path, with no global unpack buffer.
__global__ void unpack_dp4a(const PhasePlanes* in, Quad4* out, size_t count) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    const PhasePlanes w = in[idx];
    const uint32_t mask = w.pulses & w.observed & w.expected;
    constexpr int ones = 0x01010101;
    int4 bins = make_int4(0, 0, 0, 0);
    #pragma unroll
    for (int shift = 0; shift < 32; shift += 4) {
        const int m = unpack_four(mask >> shift);
        const int a = unpack_four(w.a >> shift);
        const int b = unpack_four(w.b >> shift);
        bins.x = __dp4a(m & ~a & ~b, ones, bins.x);
        bins.y = __dp4a(m & ~a & b, ones, bins.y);
        bins.z = __dp4a(m & a & b, ones, bins.z);
        bins.w = __dp4a(m & a & ~b, ones, bins.w);
    }
    out[idx] = summarize(w, bins);
}

// The companion algorithm reserves each warp's compact slots with an atomic
// counter. This specialization uses the benchmark's single BF16 activation row.
__global__ void compact_atomic(const __nv_bfloat16* up, int K, int32_t* active_idx,
                               float* vals, int32_t* nnz) {
    const int k = int(blockIdx.x * blockDim.x + threadIdx.x);
    const int lane = threadIdx.x & 31;
    const float x = k < K ? relu2_value(up, 0, k, K, true) : 0.0f;
    const unsigned mask = __ballot_sync(0xffffffffu, x != 0.0f);
    if (!mask) return;
    const int base = __shfl_sync(0xffffffffu, lane == 0 ? atomicAdd(nnz, __popc(mask)) : 0, 0);
    if (x != 0.0f) {
        const int slot = base + __popc(mask & ((1u << lane) - 1u));
        active_idx[slot] = k;
        vals[slot] = x;
    }
}

// Reproduce the companion's W8/W4 warp assignment and ascending final sum
// for M=1. The benchmark uses a whole number of column tiles.
template<bool W8>
__global__ void down_warp_partials(const int32_t* active_idx, const float* vals,
                                   const int32_t* nnz, const void* weights,
                                   const __half* scales, __nv_bfloat16* out, int N) {
    constexpr int warps = W8 ? 8 : 16;
    constexpr int per_lane = W8 ? 1 : 2;
    constexpr int columns = 32 * per_lane;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col = int(blockIdx.x) * columns + lane * per_lane;
    float acc[per_lane]{};
    for (int c = warp; c < *nnz; c += warps) {
        const int k = active_idx[c];
        #pragma unroll
        for (int j = 0; j < per_lane; ++j) {
            const size_t offset = size_t(k) * N + col + j;
            int code;
            if constexpr (W8) {
                code = static_cast<const int8_t*>(weights)[offset];
            } else {
                const uint8_t pair = static_cast<const uint8_t*>(weights)[offset / 2];
                code = ((pair >> (4 * j)) & 15) - 8;
            }
            const float scale = __half2float(scales[size_t(k / 128) * N + col + j]);
            acc[j] = __fmaf_rn(__fmul_rn(float(code), scale), vals[c], acc[j]);
        }
    }
    __shared__ float partial[warps][columns];
    #pragma unroll
    for (int j = 0; j < per_lane; ++j) partial[warp][lane * per_lane + j] = acc[j];
    __syncthreads();
    if (warp < per_lane) {
        const int local = threadIdx.x;
        float sum = partial[0][local];
        #pragma unroll
        for (int w = 1; w < warps; ++w) sum = __fadd_rn(sum, partial[w][local]);
        out[blockIdx.x * columns + local] = __float2bfloat16_rn(sum);
    }
}

static unsigned blocks_for(size_t count) {
    return unsigned((count + threads - 1) / threads);
}

static void stage(const char* name) {
    std::cout << "{\"stage\":\"" << name << "\"}" << std::endl;
}

class Events {
public:
    Events() {
        check_cuda(cudaEventCreate(&start_));
        const auto status = cudaEventCreate(&end_);
        if (status != cudaSuccess) {
            cudaEventDestroy(start_);
            check_cuda(status);
        }
    }
    ~Events() {
        cudaEventDestroy(end_);
        cudaEventDestroy(start_);
    }
    template<typename Launch>
    float measure(Launch launch) {
        check_cuda(cudaEventRecord(start_));
        launch();
        check_cuda(cudaGetLastError());
        check_cuda(cudaEventRecord(end_));
        check_cuda(cudaEventSynchronize(end_));
        float elapsed_ms = 0.0f;
        check_cuda(cudaEventElapsedTime(&elapsed_ms, start_, end_));
        return 1000.0f * elapsed_ms;
    }
private:
    cudaEvent_t start_, end_;
};

template<size_t Arms, typename Launch>
auto paired_times(Launch launch) {
    Events events;
    std::array<std::array<float, repeats>, Arms> samples{};
    for (int i = -warmups; i < repeats; ++i) {
        for (size_t j = 0; j < Arms; ++j) {
            const size_t arm = (j + size_t(i + warmups)) % Arms;
            const float time = events.measure([&] { launch(arm); });
            if (i >= 0) samples[arm][i] = time;
        }
    }
    return samples;
}

template<typename Array>
static void print_array(const Array& values) {
    const char* comma = "";
    std::cout << '[';
    for (const auto& value : values) {
        std::cout << comma << value;
        comma = ",";
    }
    std::cout << ']';
}

static bool same4(int4 a, int4 b) {
    return a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w;
}

struct TieCase {
    int first, middle, last;
    unsigned bits, winner;
};

static std::vector<TieCase> parity(const char* fixture) {
    stage("parity");
    std::ifstream file(fixture);
    size_t original = 0, adversarial = 0;
    file >> original >> adversarial;
    if (!file || !original || !adversarial || original > 1000000 || adversarial > 1000000) {
        throw std::runtime_error("invalid matrix fixture length");
    }
    const size_t count = original + adversarial;
    std::vector<PhasePlanes> in(count);
    std::vector<std::array<int, 10>> expected(count), bytes_expected(256);
    for (size_t idx = 0; idx < count; ++idx) {
        auto& w = in[idx];
        file >> w.pulses >> w.a >> w.b >> w.observed >> w.expected;
        read_quad(file, expected[idx]);
    }
    std::array<uint8_t, 256> bytes;
    std::array<ByteQuad, 256> table;
    for (size_t b = 0; b < bytes.size(); ++b) {
        bytes[b] = uint8_t(b);
        auto& x = bytes_expected[b];
        read_quad(file, x);
        table[b] = {uint8_t(x[0]), uint8_t(x[1]), uint8_t(x[2]), uint8_t(x[3]), uint8_t(x[7])};
    }
    std::array<unsigned, 4> gold;
    for (auto& value : gold) file >> value;
    size_t cases = 0;
    file >> cases;
    if (!file || cases != 128) throw std::runtime_error("invalid number of tie cases");
    std::vector<TieCase> ties(cases);
    for (auto& test : ties) file >> test.first >> test.middle >> test.last >> test.bits >> test.winner;
    if (!file || (file >> std::ws).peek() != EOF) throw std::runtime_error("malformed fixture");

    DeviceBuffer<PhasePlanes> planes(count);
    DeviceBuffer<Quad4> out(count);
    DeviceBuffer<ByteQuad> d_table(table.size());
    DeviceBuffer<uint8_t> d_bytes(bytes.size());
    DeviceBuffer<int4> ordinary(count), totals(blocks_for(count));
    std::vector<Quad4> result(count);
    std::vector<int4> ordinary_result(count), block_result(blocks_for(count));
    size_t plane_mismatches = 0, baseline_mismatches = 0, byte_mismatches = 0, shadow_mismatches = 0;
    planes.upload(in.data(), count);
    for (bool baseline : {false, true}) {
        if (baseline) unpack_dp4a<<<blocks_for(count), threads>>>(planes.ptr, out.ptr, count);
        else lop3_mu4_planes<<<blocks_for(count), threads>>>(planes.ptr, out.ptr, count);
        check_cuda(cudaGetLastError());
        out.download(result.data(), count);
        for (size_t idx = 0; idx < count; ++idx) {
            (baseline ? baseline_mismatches : plane_mismatches) += !same_quad(result[idx], expected[idx]);
        }
    }
    d_bytes.upload(bytes.data(), bytes.size());
    d_table.upload(table.data(), table.size());
    lop3_mu4_bytes<<<2, threads>>>(d_bytes.ptr, d_table.ptr, out.ptr, bytes.size());
    check_cuda(cudaGetLastError());
    out.download(result.data(), bytes.size());
    for (size_t idx = 0; idx < bytes.size(); ++idx) {
        byte_mismatches += !same_quad(result[idx], bytes_expected[idx]);
    }
    for (bool shadow : {false, true}) {
        if (shadow) {
            observe_planes<true><<<blocks_for(count), threads>>>(planes.ptr, ordinary.ptr, totals.ptr, count);
        } else {
            observe_planes<false><<<blocks_for(count), threads>>>(planes.ptr, ordinary.ptr, nullptr, count);
        }
        check_cuda(cudaGetLastError());
        ordinary.download(ordinary_result.data(), count);
        for (size_t idx = 0; idx < count; ++idx) {
            const auto& x = expected[idx];
            shadow_mismatches += !same4(ordinary_result[idx], make_int4(x[6], x[8], x[9], 0));
        }
    }
    totals.download(block_result.data(), block_result.size());
    for (size_t b = 0; b < block_result.size(); ++b) {
        int4 sum{};
        for (size_t idx = b * threads; idx < std::min(count, (b + 1) * threads); ++idx) {
            sum.x += expected[idx][0];
            sum.y += expected[idx][1];
            sum.z += expected[idx][2];
            sum.w += expected[idx][3];
        }
        shadow_mismatches += !same4(block_result[b], sum);
    }
    smoke_relu2(gold);
    const size_t mismatches = plane_mismatches + baseline_mismatches + byte_mismatches + shadow_mismatches;
    std::cout << "{\"parity\":{\"plane_fixtures\":" << original
              << ",\"adversarial_plane_fixtures\":" << adversarial
              << ",\"byte_fixtures\":" << bytes.size()
              << ",\"companion_smoke_bf16_checks\":160,\"companion_smoke_compaction_checks\":20"
              << ",\"lop3_mismatches\":" << plane_mismatches << ",\"dp4a_mismatches\":" << baseline_mismatches
              << ",\"byte_mismatches\":" << byte_mismatches << ",\"shadow_mismatches\":" << shadow_mismatches
              << ",\"mismatches\":" << mismatches << "}}" << std::endl;
    if (mismatches) throw std::runtime_error("GPU fixture parity failed");
    return ties;
}

static void bench_planes() {
    stage("quadrature_and_shadow");
    for (const size_t count : {size_t(1) << 10, size_t(1) << 16, size_t(1) << 20}) {
        std::mt19937 rng(plane_seed);
        std::vector<PhasePlanes> in(count);
        for (auto& w : in) {
            w = {uint32_t(rng()), uint32_t(rng()), uint32_t(rng()), uint32_t(rng()), uint32_t(rng())};
        }
        const unsigned blocks = blocks_for(count);
        DeviceBuffer<PhasePlanes> planes(count);
        DeviceBuffer<Quad4> out(count);
        DeviceBuffer<int4> ordinary(count), totals(blocks);
        planes.upload(in.data(), count);
        const auto quad = paired_times<2>([&](size_t arm) {
            if (arm == 0) lop3_mu4_planes<<<blocks, threads>>>(planes.ptr, out.ptr, count);
            else unpack_dp4a<<<blocks, threads>>>(planes.ptr, out.ptr, count);
        });
        const auto shadow = paired_times<2>([&](size_t arm) {
            if (arm == 0) {
                observe_planes<false><<<blocks, threads>>>(planes.ptr, ordinary.ptr, nullptr, count);
            } else {
                observe_planes<true><<<blocks, threads>>>(planes.ptr, ordinary.ptr, totals.ptr, count);
            }
        });
        std::cout << "{\"windows\":" << count << ",\"lop3_us\":";
        print_array(quad[0]);
        std::cout << ",\"dp4a_us\":";
        print_array(quad[1]);
        std::cout << ",\"shadow_off_us\":";
        print_array(shadow[0]);
        std::cout << ",\"shadow_on_us\":";
        print_array(shadow[1]);
        std::cout << '}' << std::endl;
    }
}

struct TieStats {
    unsigned wrong_winner_launches = 0;
    unsigned changed_winner_launches = 0;
    unsigned wrong_winner_pairs = 0;
    unsigned wrong_bf16_values = 0;
    std::array<int, repeats> wrong_pairs_by_launch{};
};

static void bench_ties(const std::vector<TieCase>& cases) {
    stage("relu2_ties");
    constexpr int K = 8191, N = 256;
    constexpr auto blocks = (K + threads - 1) / threads;
    if (cases.size() * 2 != N) throw std::runtime_error("tie cases do not match output width");
    std::vector<__nv_bfloat16> up(K);
    for (int k = 0; k < K; ++k) {
        up[k] = __float2bfloat16_rn(k % 32 == 0 ? 8192.0f : k % 32 == 1 ? 1.0f : 0.0f);
    }
    std::vector<int8_t> w8(K * N);
    for (size_t j = 0; j < cases.size(); ++j) {
        const auto& t = cases[j];
        if (t.first < 0 || t.first >= t.middle || t.middle >= t.last || t.last >= K ||
            t.first % 32 || t.middle % 32 != 1 || t.last % 32 || t.bits || t.winner) {
            throw std::runtime_error("invalid zero-margin tie case");
        }
        const size_t col = 2 * j + 1;
        w8[size_t(t.first) * N + col] = 1;
        w8[size_t(t.middle) * N + col] = 1;
        w8[size_t(t.last) * N + col] = -1;
    }
    std::vector<uint8_t> w4(w8.size() / 2);
    for (size_t idx = 0; idx < w4.size(); ++idx) {
        w4[idx] = uint8_t((w8[2 * idx] + 8) | ((w8[2 * idx + 1] + 8) << 4));
    }
    std::vector<__half> scales(((K + 127) / 128) * N, __float2half(1.0f));
    DeviceBuffer<__nv_bfloat16> d_up(K), out(N);
    DeviceBuffer<int8_t> d_w8(w8.size());
    DeviceBuffer<uint8_t> d_w4(w4.size());
    DeviceBuffer<__half> d_scales(scales.size());
    DeviceBuffer<int32_t> counts(blocks * threads / 32), offsets(blocks * threads / 32), active_idx(K), nnz(1);
    DeviceBuffer<float> vals(K);
    d_up.upload(up.data(), up.size());
    d_w8.upload(w8.data(), w8.size());
    d_w4.upload(w4.data(), w4.size());
    d_scales.upload(scales.data(), scales.size());
    for (const bool use_w8 : {true, false}) {
        const void* weights = use_w8 ? static_cast<const void*>(d_w8.ptr) : d_w4.ptr;
        auto launch = [&](size_t arm) {
            if (arm == 0) {
                relu2_count_warps_bf16<<<blocks, threads>>>(d_up.ptr, counts.ptr, 1, K, true);
                relu2_prefix_warps<<<1, 1>>>(counts.ptr, offsets.ptr, nnz.ptr, blocks * threads / 32);
                relu2_scatter_bf16<<<blocks, threads>>>(d_up.ptr, offsets.ptr, active_idx.ptr, vals.ptr, 1, K, 1, true);
            } else {
                check_cuda(cudaMemsetAsync(nnz.ptr, 0, sizeof(int32_t)));
                compact_atomic<<<blocks, threads>>>(d_up.ptr, K, active_idx.ptr, vals.ptr, nnz.ptr);
            }
            if (arm < 2) {
                relu2_down_fixed_bf16<<<2, threads>>>(active_idx.ptr, vals.ptr, nnz.ptr,
                                                     weights, d_scales.ptr, out.ptr, 1, N, 1, use_w8);
            } else if (use_w8) {
                down_warp_partials<true><<<N / 32, 256>>>(active_idx.ptr, vals.ptr, nnz.ptr,
                                                         weights, d_scales.ptr, out.ptr, N);
            } else {
                down_warp_partials<false><<<N / 64, 512>>>(active_idx.ptr, vals.ptr, nnz.ptr,
                                                           weights, d_scales.ptr, out.ptr, N);
            }
        };
        const auto times = paired_times<3>(launch);
        std::array<TieStats, 3> stats{};
        std::array<std::array<bool, N / 2>, 3> first{}, current{};
        std::array<__nv_bfloat16, N> output;
        for (int rep = 0; rep < repeats; ++rep) {
            for (size_t j = 0; j < stats.size(); ++j) {
                const size_t arm = (rep + j) % stats.size();
                launch(arm);
                check_cuda(cudaGetLastError());
                out.download(output.data(), output.size());
                unsigned wrong = 0;
                for (size_t pair = 0; pair < cases.size(); ++pair) {
                    const auto ref_bits = __bfloat16_as_ushort(output[2 * pair]);
                    const auto got_bits = __bfloat16_as_ushort(output[2 * pair + 1]);
                    stats[arm].wrong_bf16_values += (ref_bits != 0) + (got_bits != cases[pair].bits);
                    const bool winner = __bfloat162float(output[2 * pair + 1]) >
                                        __bfloat162float(output[2 * pair]);
                    current[arm][pair] = winner;
                    wrong += unsigned(winner) != cases[pair].winner;
                }
                if (rep == 0) first[arm] = current[arm];
                stats[arm].wrong_winner_launches += wrong != 0;
                stats[arm].changed_winner_launches += current[arm] != first[arm];
                stats[arm].wrong_winner_pairs += wrong;
                stats[arm].wrong_pairs_by_launch[rep] = int(wrong);
            }
        }
        const std::array<const char*, 3> labels = {"fixed", "atomic_serial", "atomic_warp_partials"};
        for (size_t arm = 0; arm < labels.size(); ++arm) {
            const auto& s = stats[arm];
            std::cout << "{\"weight_layout\":\"" << (use_w8 ? "W8" : "W4")
                      << "\",\"arm\":\"" << labels[arm] << "\",\"tie_cases\":" << cases.size()
                      << ",\"launches\":" << repeats << ",\"wrong_winner_launches\":" << s.wrong_winner_launches
                      << ",\"changed_winner_launches_vs_first\":" << s.changed_winner_launches
                      << ",\"wrong_winner_pairs\":" << s.wrong_winner_pairs
                      << ",\"wrong_bf16_values\":" << s.wrong_bf16_values
                      << ",\"wrong_pairs_by_launch\":";
            print_array(s.wrong_pairs_by_launch);
            std::cout << ",\"latency_us\":";
            print_array(times[arm]);
            std::cout << '}' << std::endl;
        }
    }
}

int main(int argc, char** argv) {
    try {
        if (argc != 2 || !std::getenv("ALETHEIA_RESOURCE_GUARD_ACTIVE")) {
            throw std::runtime_error("launch the benchmark through the host resource guard");
        }
        cudaDeviceProp gpu{};
        check_cuda(cudaGetDeviceProperties(&gpu, 0));
        if (gpu.major != 8 || gpu.minor != 6 || !std::strstr(gpu.name, "RTX 3080")) {
            throw std::runtime_error("an RTX 3080 with SM 8.6 is required");
        }
        std::cout << std::fixed << std::setprecision(6);
        const auto ties = parity(argv[1]);
        bench_planes();
        bench_ties(ties);
        check_cuda(cudaDeviceReset());
        return 0;
    } catch (const std::exception& err) {
        std::cerr << err.what() << '\n';
        return 1;
    }
}
