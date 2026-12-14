/* Standalone C11 Zero-Shared-Code Exact __int128 & Strict IEEE-754 No-FMA CPU Oracle.
 * Compiled with: gcc -O2 -std=c11 -ffp-contract=off -Wall -Wextra -Werror
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static inline int8_t sgn_i128(__int128 x) { return (x > 0) ? 1 : ((x < 0) ? -1 : 0); }
static inline int8_t sgn_f32(float x) { return (x > 0.0f) ? 1 : ((x < 0.0f) ? -1 : 0); }
static inline int8_t sgn_f64(double x) { return (x > 0.0) ? 1 : ((x < 0.0) ? -1 : 0); }

/* Volatile barriers prevent any FMA contraction on CPU even if compiler flags vary */
static inline float strict_mul_f32(float a, float b) { volatile float r = a * b; return r; }
static inline float strict_sub_f32(float a, float b) { volatile float r = a - b; return r; }
static inline float strict_add_f32(float a, float b) { volatile float r = a + b; return r; }
static inline float strict_div_f32(float a, float b) { volatile float r = a / b; return r; }
static inline double strict_mul_f64(double a, double b) { volatile double r = a * b; return r; }
static inline double strict_sub_f64(double a, double b) { volatile double r = a - b; return r; }

int main(int argc, char** argv) {
    const char* exact_path = (argc > 1) ? argv[1] : "signs_exact_i128.bin";
    const char* cpu_ieee_path = (argc > 2) ? argv[2] : "signs_cpu_ieee_nofma.bin";

    const int N_SCHUR32 = 2000;
    const int N_SCHUR64 = 2000;
    const int N_KURA = 1500;
    const int N_ORB = 1500;
    const int N_FWHT = 3000;
    const int N_DOT = 2000;
    const int N_TOTAL = N_SCHUR32 + N_SCHUR64 + N_KURA + N_ORB + N_FWHT + N_DOT;

    int8_t* ex_signs = (int8_t*)malloc((size_t)N_TOTAL);
    int8_t* cpu_signs = (int8_t*)malloc((size_t)N_TOTAL);
    if (!ex_signs || !cpu_signs) return 1;

    int idx = 0;

    /* 1a: FP32 Schur */
    for (int i = 0; i < N_SCHUR32; ++i) {
        int64_t q = 16384 + (int64_t)(i * 3 + 1);
        int64_t a, b, c, d;
        if (i < 1800) {
            int64_t delta = i % 3;
            if ((i & 1) == 0) { a = q; d = q + delta; b = q - 1; c = q + delta + 1; }
            else { a = q - 1; d = q + delta + 1; b = q; c = q + delta; }
        } else {
            int64_t r = 4096 + (int64_t)(i - 1800) * 5 + 1;
            a = 2 * r; d = 3 * r + 3; b = 3 * r; c = 2 * r + 2;
        }
        __int128 det = (__int128)a * d - (__int128)b * c;
        float g = strict_sub_f32(strict_mul_f32((float)a, (float)d), strict_mul_f32((float)b, (float)c));
        ex_signs[idx] = sgn_i128(det);
        cpu_signs[idx] = sgn_f32(g);
        ++idx;
    }

    /* 1b: FP64 Schur */
    for (int i = 0; i < N_SCHUR64; ++i) {
        int64_t q = (1LL << 28) + (int64_t)(i * 7 + 1);
        int64_t a, b, c, d;
        if (i < 1800) {
            int64_t delta = i % 3;
            if ((i & 1) == 0) { a = q; d = q + delta; b = q - 1; c = q + delta + 1; }
            else { a = q - 1; d = q + delta + 1; b = q; c = q + delta; }
        } else {
            int64_t r = (1LL << 27) + (int64_t)(i - 1800) * 11 + 3;
            a = 2 * r; d = 3 * r + 3; b = 3 * r; c = 2 * r + 2;
        }
        __int128 det = (__int128)a * d - (__int128)b * c;
        double g = strict_sub_f64(strict_mul_f64((double)a, (double)d), strict_mul_f64((double)b, (double)c));
        ex_signs[idx] = sgn_i128(det);
        cpu_signs[idx] = sgn_f64(g);
        ++idx;
    }

    /* 2a: Kuramoto */
    for (int i = 0; i < N_KURA; ++i) {
        int64_t q = 16384 + (int64_t)(i * 5 + 1);
        int64_t k_v, w1_v, w2_v, c0_v;
        if ((i & 1) == 0) { k_v = q + 1; w1_v = q + 17; w2_v = 17; c0_v = 2 * q; }
        else { k_v = q; w1_v = q + 18; w2_v = 17; c0_v = -2 * q; }
        int64_t dw = w1_v - w2_v;
        __int128 ex = (__int128)k_v * k_v - (__int128)dw * dw - (__int128)c0_v;
        float dwf = strict_sub_f32((float)w1_v, (float)w2_v);
        float g = strict_sub_f32(strict_sub_f32(strict_mul_f32((float)k_v, (float)k_v), strict_mul_f32(dwf, dwf)), (float)c0_v);
        ex_signs[idx] = sgn_i128(ex);
        cpu_signs[idx] = sgn_f32(g);
        ++idx;
    }

    /* 2b: Orbital */
    const int64_t odd_ms[7] = {3, 5, 7, 9, 11, 13, 15};
    for (int i = 0; i < N_ORB; ++i) {
        int64_t m = odd_ms[i % 7];
        int64_t r = (m * m + 1) / 2;
        int64_t t = 12 + (i / 7) % 120;
        int64_t q = 2 * t;
        int64_t L_v, mu_v, e0_v;
        if ((i & 1) == 0) { L_v = r * q + 1; mu_v = q; e0_v = 2 * t * t; }
        else { L_v = r * q + m; mu_v = m * q + 1; e0_v = 2 * t * t; }
        __int128 num = (__int128)L_v * L_v - (__int128)2 * mu_v * r - (__int128)2 * e0_v * r * r;
        float inv_r = strict_div_f32(1.0f, (float)r);
        float t1 = strict_mul_f32(strict_mul_f32((float)L_v, (float)L_v), strict_mul_f32(strict_mul_f32(0.5f, inv_r), inv_r));
        float t2 = strict_mul_f32((float)mu_v, inv_r);
        float g = strict_sub_f32(strict_sub_f32(t1, t2), (float)e0_v);
        ex_signs[idx] = sgn_i128(num);
        cpu_signs[idx] = sgn_f32(g);
        ++idx;
    }

    /* 3: FWHT_16 uncentered */
    for (int c = 0; c < N_FWHT; ++c) {
        int64_t C = (1LL << 23) + (int64_t)(c % 512) * 16;
        int tidx = 1 + (c % 15);
        int64_t sgn = ((c & 1) == 0) ? 1 : -1;
        int64_t ex[16];
        float uf[16];
        for (int i = 0; i < 16; ++i) ex[i] = C;
        ex[0] += sgn;
        for (int i = 0; i < 16; ++i) uf[i] = (float)ex[i];

        for (int len = 1; len < 16; len <<= 1) {
            for (int i = 0; i < 16; i += (len << 1)) {
                for (int j = 0; j < len; ++j) {
                    int64_t a = ex[i + j], b = ex[i + j + len];
                    ex[i + j] = a + b;
                    ex[i + j + len] = a - b;
                    float fa = uf[i + j], fb = uf[i + j + len];
                    uf[i + j] = strict_add_f32(fa, fb);
                    uf[i + j + len] = strict_sub_f32(fa, fb);
                }
            }
        }
        ex_signs[idx] = (ex[tidx] > 0) ? 1 : ((ex[tidx] < 0) ? -1 : 0);
        cpu_signs[idx] = sgn_f32(strict_mul_f32(uf[tidx], 0.25f));
        ++idx;
    }

    /* 4: Dot margin */
    for (int c = 0; c < N_DOT; ++c) {
        int64_t q = 16384 + (int64_t)(c * 3 + 1);
        int64_t sgn = ((c & 1) == 0) ? 1 : -1;
        int64_t margin = sgn * (1 + (c % 2));
        __int128 acc = 0;
        float d1 = 0.0f, d2 = 0.0f;
        for (int i = 0; i < 16; ++i) {
            int64_t x, w1, w2;
            if (i == 0) { x = q; w1 = q; w2 = q - 1; }
            else if (i == 1) { x = q + 1; w1 = -q; w2 = -(q - 1); }
            else if (i == 2) { x = 1; w1 = margin + 1; w2 = 0; }
            else { int64_t base = (int64_t)((c + i * 17) % 31) - 15; x = base; w1 = base + 3; w2 = base + 3; }
            acc += (__int128)x * w1 - (__int128)x * w2;
            d1 = strict_add_f32(d1, strict_mul_f32((float)x, (float)w1));
            d2 = strict_add_f32(d2, strict_mul_f32((float)x, (float)w2));
        }
        ex_signs[idx] = sgn_i128(acc);
        cpu_signs[idx] = sgn_f32(strict_sub_f32(d1, d2));
        ++idx;
    }

    FILE* f1 = fopen(exact_path, "wb");
    FILE* f2 = fopen(cpu_ieee_path, "wb");
    if (!f1 || !f2) return 2;
    fwrite(ex_signs, 1, (size_t)N_TOTAL, f1);
    fwrite(cpu_signs, 1, (size_t)N_TOTAL, f2);
    fclose(f1);
    fclose(f2);
    free(ex_signs);
    free(cpu_signs);
    printf("CPU_ORACLE_PASS=1 total=%d\n", idx);
    return 0;
}
