// Eight independent warps stage rows in shared memory. Each group of eight
// lanes reads eight adjacent four-byte words. Transpose with a padded stride.
__global__ void pack_tiled(const uint32_t* __restrict__ img, uint32_t* __restrict__ dst,
                           const int* __restrict__ map, int n, int dim) {
    __shared__ uint32_t tile[8][32][9];
    __shared__ uint32_t words[96][8];
    int lane = threadIdx.x, warp = threadIdx.y;
    int group = blockIdx.x * 8 + warp;
    int p0 = blockIdx.y * 32;
    int col = lane & 7;
    #pragma unroll
    for (int r = 0; r < 32; r += 4) {
        int row = r + (lane >> 3);
        int sample = group * 32 + row;
        int pixel = p0 + 4 * col;
        tile[warp][row][col] = (sample < n && pixel < 784)
            ? img[sample * 196 + pixel / 4] : 0;
    }
    __syncwarp();
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint32_t packed = tile[warp][lane][j];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t v = (packed >> (8*i)) & 255u;
            uint32_t a = __ballot_sync(0xffffffffu, v > 20);
            uint32_t b = __ballot_sync(0xffffffffu, v > 89);
            uint32_t c = __ballot_sync(0xffffffffu, v > 173);
            if (lane == 0) {
                words[4*j+i][warp] = a;
                words[4*j+i+32][warp] = b;
                words[4*j+i+64][warp] = c;
            }
        }
    }
    __syncthreads();
    #pragma unroll
    for (int i = warp * 4 + (lane >> 3); i < 96; i += 32) {
        int pixel = p0 + (i & 31);
        if (pixel < 784) {
            int f = map[(i >> 5) * 784 + pixel];
            if (f >= 0) {
                size_t base = ((size_t)(blockIdx.x / 4) * dim + f) * 32;
                dst[base + (blockIdx.x & 3) * 8 + col] = words[i][col];
            }
        }
    }
}
