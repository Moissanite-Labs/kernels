// Eight warps convert 256 samples by 16 adjacent pixels. The 784-byte
// row stride and tile width both preserve uint4 alignment.
__global__ void pack_vector(const uint4* __restrict__ img, uint32_t* __restrict__ dst,
                            const int* __restrict__ map, int n, int dim) {
    __shared__ uint32_t words[48][8];
    int lane = threadIdx.x, warp = threadIdx.y;
    int sample = blockIdx.x * 256 + warp * 32 + lane;
    int tile = blockIdx.y;
    uint4 v = sample < n ? img[sample * 49 + tile] : make_uint4(0, 0, 0, 0);
    uint32_t chunk[4] = {v.x, v.y, v.z, v.w};
    #pragma unroll
    for (int p = 0; p < 16; ++p) {
        uint32_t byte = (chunk[p / 4] >> (8 * (p & 3))) & 255u;
        uint32_t lo = __ballot_sync(0xffffffffu, byte > 20);
        uint32_t mid = __ballot_sync(0xffffffffu, byte > 89);
        uint32_t hi = __ballot_sync(0xffffffffu, byte > 173);
        if (lane == 0) {
            words[p][warp] = lo;
            words[p + 16][warp] = mid;
            words[p + 32][warp] = hi;
        }
    }
    __syncthreads();
    // Four sectors per warp, one contiguous sector per active feature.
    for (int i = warp * 4 + lane / 8; i < 48; i += 32) {
        int f = map[(i / 16) * 784 + tile * 16 + (i & 15)];
        if (f >= 0) {
            size_t base = ((size_t)(blockIdx.x / 4) * dim + f) * 32;
            dst[base + (blockIdx.x & 3) * 8 + (lane & 7)] = words[i][lane & 7];
        }
    }
}
