// One SIMD group of 32 lanes per threadgroup. Runtime kernels and CPU
// replay compile the same helper section as the native entry points.
#ifndef SPHERE_HOST_REPLAY
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
#endif

inline uint sphere_field(device const uchar *data, ulong bit, uint width) {
    const ulong i = bit >> 3;
    const uint shift = uint(bit & 7);
    uint value = uint(data[i]);
    if (shift + width > 8) value |= uint(data[i + 1]) << 8;
    return (value >> shift) & ((1u << width) - 1u);
}

inline float2 sphere_folded(device const uchar *raw, device const float *polar,
                            uint pairs, ulong index) {
    const ulong start = (index / pairs) * (7 + 3 * pairs);
    const uint cell = sphere_field(raw, start, 7);
    const uint op = sphere_field(raw, start + 7 + (index % pairs) * 3, 3);
    const uint first = 2 * cell + (op & 1);
    const float x = polar[first], y = polar[first ^ 1];
    return float2((op & 2) ? -x : x, (op & 4) ? -y : y);
}

// params = [rows per expert, K, bits, pairs per prototype, experts,
//           batch, payload bytes, seed]. Each call decodes a 64-weight tile.
// A W80 pair can straddle two rows. Only the last in-row value contributes.
inline float2 sphere_pair(device const uint *params, device const ushort *meta,
                         device const uchar *raw, device const float *levels,
                         device const float *polar, device const float *signs,
                         uint row, uint k, ushort lane) {
    const uint cols = params[1], bits = params[2], pairs = params[3];
    if (pairs != 0) {
        const uint col = k + 2u * lane;
        if (col >= cols) return float2(0.0f, 0.0f);
        const ulong pos = ulong(row) * cols + col;
        const float2 pair = sphere_folded(raw, polar, pairs, pos / 2);
        if (!(pos & 1)) return pair;
        const float right = col + 1 < cols ? sphere_folded(raw, polar, pairs, pos / 2 + 1).x : 0.0f;
        return float2(pair.y, right);
    }

    const ulong group = (ulong(row) * cols + k) / 64;
    const uint m = meta[group], mode = m >> 14;
    const uint e = (m >> 9) & 31;
    const uint mant = (m & 511) + (e != 0 ? 512 : 0);
    const float gain = ldexp(float(mant), int(e ? e : 1) - 24);
    const uint code = sphere_field(raw, (64 * group + 2 * lane) * bits, 2 * bits);
    float a, b;
    if (mode & 2) {
        a = polar[2 * code];
        b = polar[2 * code + 1];
    } else {
        const uint mask = (1u << bits) - 1u;
        const float inRegister = levels[lane & mask];
        a = simd_shuffle(inRegister, ushort(code & mask));
        b = simd_shuffle(inRegister, ushort(code >> bits));
    }
    if (mode & 1) {
        // Stage h=1 is local to the pair. Stages h=2..32 exchange pairs.
        const float old = a;
        a = old + b;
        b = old - b;
        for (ushort delta = 1; delta < 32; delta *= 2) {
            const float x = simd_shuffle(a, ushort(lane ^ delta));
            const float y = simd_shuffle(b, ushort(lane ^ delta));
            a = (lane & delta) ? x - a : a + x;
            b = (lane & delta) ? y - b : b + y;
        }
        a = (a * 0.125f) * signs[k + 2 * lane];
        b = (b * 0.125f) * signs[k + 2 * lane + 1];
    }
    return float2(a * gain, b * gain);
}

// Ascending column order preserves the reference's FMA rounding.
// Routes index the shared expert planes directly.
inline void sphere_project(device const uint *params, device const ushort *meta,
                           device const uchar *raw, device const float *levels,
                           device const float *polar, device const float *signs,
                           device const float *x, device const uint *route,
                           device float *out, uint task, ushort lane) {
    const uint rows = params[0], cols = params[1], token = task / rows;
    const uint row = route[token] * rows + task % rows;
    float sum = 0.0f;
    for (uint k = 0; k < cols; k += 64) {
        const float2 w = sphere_pair(params, meta, raw, levels, polar, signs, row, k, lane);
        const bool valid = k + 2u * lane < cols;
        const ulong offset = ulong(token) * cols + k + 2 * lane;
        const float a = valid ? x[offset] : 0.0f;
        const float b = k + 2u * lane + 1 < cols ? x[offset + 1] : 0.0f;
        for (ushort src = 0; src < 32 && k + 2u * src < cols; ++src) {
            const float wx = simd_shuffle(w.x, src);
            const float ax = simd_shuffle(a, src);
            const float wy = simd_shuffle(w.y, src);
            const float bx = simd_shuffle(b, src);
            sum = fma(wx, ax, sum);
            if (k + 2u * src + 1 < cols) sum = fma(wy, bx, sum);
        }
    }
    if (lane == 0) out[task] = sum;
}

// Six initial masses, six anchors and two integer keys. Each triple sums
// to 2^14 and each key is 1 or 2. At step 22 each mass is at most 2^58.
inline uint sphere_clock(device const uint *record) {
    ulong prev[6], next[6];
    for (uint j = 0; j < 6; ++j) prev[j] = record[j];
    uint winner = 0;
    for (uint step = 0; step < 22; ++step) {
        ulong rate = 0;
        for (uint r = 0; r < 2; ++r) {
            const ulong key = record[12 + r];
            ulong change = 0;
            for (uint j = 0; j < 3; ++j) {
                const uint z = 3 * r + j;
                const ulong u = (ulong(record[6 + z]) << (2 * step)) +
                    key * prev[j] + (3 - key) * prev[3 + j];
                const ulong old = 4 * prev[z];
                next[z] = u;
                change += (u > old ? u - old : old - u);
            }
            if (change > rate) rate = change;
        }
        winner = next[1] > next[0] ? 1 : 0;
        if (next[2] > next[winner]) winner = 2;
        const ulong a = next[(winner + 1) % 3], b = next[(winner + 2) % 3];
        if (next[winner] - (a > b ? a : b) > 3 * rate) break;
        for (uint j = 0; j < 6; ++j) prev[j] = next[j];
    }
    return winner;
}

// Compensate rounding in the running denominator. Rescale its error by
// the same factor when a new maximum arrives.
inline float sphere_mass(float mass, float decay, float weight, thread float &lost) {
    const float base = mass * decay;
    const float added = fma(-lost, decay, weight);
    const float sum = base + added;
    lost = (sum - base) - added;
    return sum;
}

// Interleaved XY planes, even d <= 64. Transport keys with signed lag.
// Values stay in the original frame. Store no score matrix.
inline void sphere_attend(device const uint *params, device const float *q,
                          device const float *k, device const float *v,
                          device const float *beta, device const float *omega,
                          device const uint *clocks, device float *out,
                          device uint *labels, uint row, ushort lane) {
    const uint n = params[0], d = params[1], col = 2 * lane;
    const float unit = float(params[2]);
    const bool gated = params[3] != 0;
    uint winner = gated && lane == 0 ? sphere_clock(clocks + 14 * row) : 0;
    winner = simd_shuffle(winner, ushort(0));
    if (lane == 0) labels[row] = winner;
    const ulong dst = ulong(row) * d + col;
    float peak = 0.0f, mass = 0.0f, lost = 0.0f, sx = 0.0f, sy = 0.0f;
    for (uint j = gated ? winner : 0; j < n; j += gated ? 3 : 1) {
        const ulong src = ulong(j) * d + col;
        float product = 0.0f;
        if (col < d) {
            const float t = float(int(row) - int(j)) / unit;
            const float radius = exp(-beta[lane] * beta[lane] * t);
            const float c = cos(omega[lane] * t), s = sin(omega[lane] * t);
            const float a = k[src], b = k[src + 1];
            product = radius * (q[dst] * (c*a - s*b) + q[dst + 1] * (s*a + c*b));
        }
        const float score = simd_sum(product) / sqrt(float(d));
        const float next = mass == 0.0f || score > peak ? score : peak;
        const float decay = mass == 0.0f ? 0.0f : exp(peak - next);
        const float weight = exp(score - next);
        mass = sphere_mass(mass, decay, weight, lost);
        peak = next;
        if (col < d) {
            sx = fma(weight, v[src], sx * decay);
            sy = fma(weight, v[src + 1], sy * decay);
        }
    }
    if (col < d) {
        out[dst] = mass > 0.0f ? sx / mass : 0.0f;
        out[dst + 1] = mass > 0.0f ? sy / mass : 0.0f;
    }
}

// Pad the 8x8 subtiles by 8 words. A scalar store by lane i at
// col=i or col=i+32 visits bank (i+8*row) mod 32 in the word model.
inline uint sphere_address(uint row, uint col) {
    return 72 * (col / 8) + 8 * row + col % 8;
}

inline void sphere_stage(threadgroup float *weights, float2 w, uint row, ushort lane) {
    for (uint start = 0; start < 64; start += 32) {
        const uint col = start + lane;
        const float even = simd_shuffle(w.x, ushort(col / 2));
        const float odd = simd_shuffle(w.y, ushort(col / 2));
        weights[sphere_address(row, col)] = (col & 1) ? odd : even;
    }
}

// Native entry points.
#ifndef SPHERE_HOST_REPLAY
#include <metal_simdgroup_matrix>

kernel void project_ordered(device const uint *params [[buffer(0)]],
                            device const ushort *meta [[buffer(1)]],
                            device const uchar *raw [[buffer(2)]],
                            device const float *levels [[buffer(3)]],
                            device const float *polar [[buffer(4)]],
                            device const float *signs [[buffer(5)]],
                            device const float *x [[buffer(6)]],
                            device const uint *route [[buffer(7)]],
                            device float *out [[buffer(8)]],
                            uint task [[threadgroup_position_in_grid]],
                            ushort lane [[thread_index_in_simdgroup]]) {
    sphere_project(params, meta, raw, levels, polar, signs, x, route, out, task, lane);
}

// Optional throughput variant. One SIMD group computes an 8x8 tile for
// one expert. Dispatch (rows/8, batch/8, experts). K is divisible by 64.
// Matrix multiplication can choose a different reduction order.
kernel void project_matrix(device const uint *params [[buffer(0)]],
                           device const ushort *meta [[buffer(1)]],
                           device const uchar *raw [[buffer(2)]],
                           device const float *levels [[buffer(3)]],
                           device const float *polar [[buffer(4)]],
                           device const float *signs [[buffer(5)]],
                           device const float *x [[buffer(6)]],
                           device const uint *route [[buffer(7)]],
                           device float *out [[buffer(8)]],
                           uint3 tile [[threadgroup_position_in_grid]],
                           ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = params[0], cols = params[1], expert = tile.z;
    const uint r0 = 8 * tile.x, token = 8 * tile.y;
    bool use = false;
    for (uint i = 0; i < 8; ++i) use = use || route[token + i] == expert;
    if (!use) return;
    threadgroup float weights[8 * 72];
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k = 0; k < cols; k += 64) {
        for (uint r = 0; r < 8; ++r) {
            const uint row = expert * rows + r0 + r;
            const float2 w = sphere_pair(params, meta, raw, levels, polar, signs, row, k, lane);
            sphere_stage(weights, w, r, lane);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint step = 0; step < 64; step += 8) {
            simdgroup_float8x8 a, b;
            simdgroup_load(a, weights + sphere_address(0, step), 8);
            simdgroup_load(b, x + ulong(token) * cols + k + step, cols, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, a, b, acc);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(acc, weights, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < 64; i += 32) {
        const uint batch = token + i % 8;
        if (route[batch] == expert) out[ulong(batch) * rows + r0 + i / 8] = weights[i];
    }
}

kernel void attend_signed(device const uint *params [[buffer(0)]],
                          device const float *q [[buffer(1)]],
                          device const float *k [[buffer(2)]],
                          device const float *v [[buffer(3)]],
                          device const float *beta [[buffer(4)]],
                          device const float *omega [[buffer(5)]],
                          device const uint *clocks [[buffer(6)]],
                          device float *out [[buffer(7)]],
                          device uint *labels [[buffer(8)]],
                          uint row [[threadgroup_position_in_grid]],
                          ushort lane [[thread_index_in_simdgroup]]) {
    sphere_attend(params, q, k, v, beta, omega, clocks, out, labels, row, lane);
}
#endif
