// SPDX-License-Identifier: Apache-2.0
#include "scan.cuh"
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

namespace {
using s5::Word;
constexpr int rows = 32, methods = 5;
constexpr int warmups = 5, repeats = 25;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw cudaGetErrorString(status);
}

template<class T>
struct Buffer {
    T* ptr = nullptr;
    explicit Buffer(size_t n) {
        if (n) check(cudaMalloc(&ptr, n * sizeof(T)));
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { cudaFree(ptr); }
};

// Time-major layout lets the 32 serial streams load adjacent words.
template<bool Events, bool PairOnly>
__global__ void serial(const Word* in, const Word* table, Word* stack, Word* out, int length) {
    int lane = threadIdx.x, depth = 0;
    Word state = s5::identity;
    #pragma unroll 8
    for (int i = lane; i < length * rows; i += rows) {
        Word v = in[i];
        if constexpr (!Events) {
            state = s5::compose(v, state);
        } else if (v < 8) {
            stack[rows * depth++ + lane] = PairOnly ? table[8 + v] : state;
            state = PairOnly ? table[v] : s5::compose(table[v], state);
        } else {
            state = stack[rows * --depth + lane];
        }
        out[PairOnly ? lane * length + i / rows : i] = state;
    }
}

// Match and scan an entire balanced row in one block. Equal depths stay in
// time order because only the depth bits of (depth, position) are sorted.
template<int Threads>
__global__ void fused_events(const Word* events, const Word* table, Word* out, int length) {
    using Sum = cub::BlockScan<int, Threads>;
    using Sort = cub::BlockRadixSort<unsigned, Threads, 4>;
    __shared__ union {
        typename Sum::TempStorage sum;
        typename Sort::TempStorage sort;
        Word words[Threads * 4];
    } shared;
    int row = blockIdx.x * length, start = threadIdx.x * 4;
    int delta[4], depth[4];
    unsigned key[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        delta[i] = start + i >= length ? 0 : (events[row + start + i] < 8 ? 1 : -1);
    Sum(shared.sum).InclusiveSum(delta, depth);
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        unsigned level = delta[i] ? depth[i] + (delta[i] < 0) : 2047;
        key[i] = (level << 16) | (start + i);
    }
    Sort(shared.sort).Sort(key, 16, 27);
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 4; i += 2) {
        int open = key[i] & 65535, close = key[i + 1] & 65535;
        if (open < length) {
            Word v = events[row + open];
            shared.words[open] = table[v];
            shared.words[close] = table[8 + v];
        }
    }
    __syncthreads();
    Word x[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        x[i] = start + i < length ? shared.words[start + i] : s5::identity;
    s5::scan_items<Threads>(x);
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        if (start + i < length) out[row + start + i] = x[i];
}

// Balanced rows have net depth zero, so one inclusive sum gives all depths.
__global__ void steps(const Word* events, int* depth, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) depth[i] = events[i] < 8 ? 1 : -1;
}

__global__ void keys(const Word* events, int* depth, int* index, int length, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        depth[i] += (i / length) * length + (events[i] >= 8);
        index[i] = i;
    }
}

// A stable sort by (row, depth) puts each opening beside its matching close.
__global__ void scatter(const Word* events, const Word* table, const int* order,
                        Word* words, int count) {
    int i = 2 * (blockIdx.x * blockDim.x + threadIdx.x);
    if (i < count) {
        int open = order[i], close = order[i + 1];
        Word v = events[open];
        words[open] = table[v];
        words[close] = table[8 + v];
    }
}

// A second serial implementation uses a 120 by 120 multiplication table.
struct Lookup {
    unsigned char rank[32768]{};
    Word code[120];
    unsigned char product[120][120];

    Lookup() {
        int p[] = {0, 1, 2, 3, 4}, k = 0;
        do {
            Word v = 0;
            for (int j = 0; j < 5; ++j) v |= p[j] << (3 * j);
            rank[v] = k;
            code[k++] = v;
        } while (std::next_permutation(p, p + 5));
        for (int i = 0; i < 120; ++i)
            for (int j = 0; j < 120; ++j)
                product[i][j] = rank[s5::compose(code[i], code[j])];
    }

};

template<bool Events, bool UseTable>
void replay(const Word* input, const Word* table, Word* stack, Word* out, int length,
            const Lookup& lookup) {
    Word state = UseTable ? 0 : s5::identity;
    int depth = 0;
    for (int i = 0; i < length; ++i) {
        Word v = input[i];
        if (Events && v >= 8) {
            state = stack[--depth];
        } else {
            if (Events) {
                stack[depth++] = state;
                v = table[v];
            }
            state = UseTable ? lookup.product[lookup.rank[v]][state] : s5::compose(v, state);
        }
        out[i] = UseTable ? lookup.code[state] : state;
    }
}

void run(const Word* input, const Word* expected, const Word* table, int length,
         long long* times) {
    if (length < 1 || length > 65536) throw "length out of range";
    bool events = table != nullptr;
    int n = rows * length, blocks = (n + 255) / 256, tiles = (length + 255) / 256;
    std::vector<Word> transposed(n), host(n), stack(length);
    for (int r = 0; r < rows; ++r) {
        int depth = 0;
        for (int t = 0; t < length; ++t) {
            Word v = input[r * length + t];
            transposed[t * rows + r] = v;
            if (events) {
                depth += v < 8 ? 1 : -1;
                if (depth < 0) throw "unmatched close";
            } else if (v >= 32768) throw "invalid word";
        }
        if (depth) throw "unmatched open";
    }

    Buffer<Word> x(n), xt(n), y(n), scratch(rows * tiles), tab(16);
    int m = events ? n : 0;
    Buffer<Word> saved(m), paired(m);
    Buffer<int> depth(m), index(m), sorted(m), order(m);
    check(cudaMemcpy(x.ptr, input, n * sizeof(Word), cudaMemcpyHostToDevice));
    check(cudaMemcpy(xt.ptr, transposed.data(), n * sizeof(Word), cudaMemcpyHostToDevice));
    size_t sum_bytes = 0, sort_bytes = 0;
    auto match = [&](void* temp) {
        check(cub::DeviceScan::InclusiveSum(temp, sum_bytes, depth.ptr, depth.ptr, n));
        if (temp) keys<<<blocks, 256>>>(x.ptr, depth.ptr, index.ptr, length, n);
        check(cub::DeviceRadixSort::SortPairs(temp, sort_bytes, depth.ptr, sorted.ptr,
                                              index.ptr, order.ptr, n));
    };
    if (events) {
        check(cudaMemcpy(tab.ptr, table, 16 * sizeof(Word), cudaMemcpyHostToDevice));
        match(nullptr);
    }
    Buffer<char> temp(std::max(sum_bytes, sort_bytes));
    static const Lookup lookup;
    // Rotate three device methods and two single-threaded CPU methods.
    auto execute = [&](int method) {
        if (method >= 3) {
            auto cpu = events ? (method == 3 ? replay<true, false> : replay<true, true>)
                              : (method == 3 ? replay<false, false> : replay<false, true>);
            for (int i = 0; i < n; i += length)
                cpu(input + i, table, stack.data(), host.data() + i, length, lookup);
            return;
        }
        if (method == 1) {
            if (events)
                serial<true, false><<<1, rows>>>(xt.ptr, tab.ptr, saved.ptr, y.ptr, length);
            else
                serial<false, false><<<1, rows>>>(xt.ptr, nullptr, nullptr, y.ptr, length);
        } else if (events && method == 0 && length <= 2048) {
            if (length <= 1024)
                fused_events<256><<<rows, 256>>>(x.ptr, tab.ptr, y.ptr, length);
            else
                fused_events<512><<<rows, 512>>>(x.ptr, tab.ptr, y.ptr, length);
        } else if (!events && method == 2) {
            // Force all three passes even for short rows to isolate the dispatch gain.
            dim3 grid(tiles, rows);
            s5::local_prefix<<<grid, 256>>>(x.ptr, y.ptr, scratch.ptr, length);
            s5::local_prefix<<<dim3(1, rows), 256>>>(scratch.ptr, scratch.ptr, nullptr, tiles);
            s5::propagate<<<grid, 256>>>(y.ptr, scratch.ptr, length);
        } else {
            if (events && method == 2) {
                serial<true, true><<<1, rows>>>(xt.ptr, tab.ptr, saved.ptr, paired.ptr, length);
            } else if (events) {
                steps<<<blocks, 256>>>(x.ptr, depth.ptr, n);
                match(temp.ptr);
                scatter<<<(blocks + 1) / 2, 256>>>(x.ptr, tab.ptr, order.ptr, paired.ptr, n);
            }
            check(s5::scan(events ? paired.ptr : x.ptr, y.ptr, scratch.ptr, rows, length));
        }
        check(cudaGetLastError());
        check(cudaDeviceSynchronize());
    };

    for (int method = 0; method < methods; ++method) {
        check(cudaMemset(y.ptr, 0xff, n * sizeof(Word)));
        std::fill(host.begin(), host.end(), Word(0xffff));
        execute(method);
        if (method < 3)
            check(cudaMemcpy(host.data(), y.ptr, n * sizeof(Word), cudaMemcpyDeviceToHost));
        for (int i = 0; i < n; ++i) {
            int j = method == 1 ? (i % length) * rows + i / length : i;
            if (host[j] != expected[i]) {
                std::fprintf(stderr, "method %d, row %d, prefix %d: got %u, expected %u\n",
                             method, i / length, i % length, host[j], expected[i]);
                throw "incorrect prefix";
            }
        }
    }
    if (!times) return;
    using namespace std::chrono;
    for (int round = 0; round < warmups + repeats; ++round) {
        for (int j = 0; j < methods; ++j) {
            int method = (j + round) % methods;
            check(cudaDeviceSynchronize());
            auto start = steady_clock::now();
            execute(method);
            auto ns = duration_cast<nanoseconds>(steady_clock::now() - start).count();
            if (round >= warmups) times[method * repeats + round - warmups] = ns;
        }
    }
}
}  // namespace

extern "C" int evaluate(const Word* input, const Word* expected, const Word* table,
                        int length, long long* times) {
    try {
        run(input, expected, table, length, times);
        return 0;
    } catch (const char* reason) {
        std::fprintf(stderr, "%s\n", reason);
    } catch (...) {
        std::fprintf(stderr, "host allocation failed\n");
    }
    return 1;
}
