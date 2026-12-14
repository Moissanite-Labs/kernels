// SPDX-License-Identifier: Apache-2.0
#include "csrc/variational_phi2_kv.h"

#include <float.h>
#include <stdio.h>

#define CHECK(expr) do { \
    if (!(expr)) { \
        fprintf(stderr, "%s:%d failed %s\n", __FILE__, __LINE__, #expr); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

enum { N = 257, D = 128 };
static float input[N*D], actual[N*D], prefix[N*D];

static int compare(const void *a, const void *b) {
    long double x = *(const long double *)a, y = *(const long double *)b;
    return (x > y) - (x < y);
}

/* Quadratic reference. Solve each binary cut recurrence separately and
 * integrate in long double, independent of ranks and interval moments. */
static void reference(const long double *x, long double *y, size_t n,
                      double t, enum mv_filter mode) {
    long double p = 1/(1 + t/(mode == MV_MED3 ? 1.L : 2.L));
    if (mode == MV_EMA) {
        y[0] = x[0];
        for (size_t i = 1; i < n; ++i) y[i] = y[i-1] + p*(x[i]-y[i-1]);
        return;
    }
    long double cuts[N];
    memcpy(cuts, x, n*sizeof(*x));
    qsort(cuts, n, sizeof(*cuts), compare);
    for (size_t i = 0; i < n; ++i) y[i] = cuts[0];
    for (size_t j = 1; j < n; ++j) {
        if (cuts[j] == cuts[j-1]) continue;
        long double h = x[0] >= cuts[j];
        for (size_t i = 0; i < n; ++i) {
            if (i) h += p*((x[i] >= cuts[j])-h);
            long double g = 1-h;
            long double w = mode == MV_MED3 ? h*h*h + 3*h*h*g :
                            (h < g ? 2*h*h : 1-2*g*g);
            y[i] += (cuts[j]-cuts[j-1])*w;
        }
    }
}

static void smooth_case(size_t n, size_t d, unsigned m, size_t pair,
                        double t, enum mv_filter mode) {
    for (size_t i = 0; i < n*d; ++i) {
        /* Include plateaus, duplicate ranks and both signs. */
        input[i] = i/d % 9 == 0 ? -1 : (float)((int)((i*271+i*i*3)%37)-18)/8;
        actual[i] = NAN;
    }
    CHECK(mv_smooth(input, actual, n, d, t, mode, m, pair) == 0);
    for (size_t c = 0; c < d; ++c) {
        if (m && c/pair%2) continue;
        long double x[N], y[N], re[N] = {0}, im[N] = {0};
        for (unsigned r = 0; r < (m ? m : 1); ++r) {
            long double a = m ? acosl(-1.L)*r/m : 0;
            long double u = cosl(a), v = sinl(a);
            for (size_t i = 0; i < n; ++i) {
                x[i] = u*input[i*d+c];
                if (m) x[i] += v*input[i*d+c+pair];
            }
            reference(x, y, n, t, mode);
            for (size_t i = 0; i < n; ++i) {
                re[i] += u*y[i];
                im[i] += v*y[i];
            }
        }
        for (size_t i = 0; i < n; ++i) {
            CHECK(fabsl(actual[i*d+c] - re[i]*(m ? 2.L/m : 1)) < 5e-7L);
            if (m) CHECK(fabsl(actual[i*d+c+pair] - im[i]*2/m) < 5e-7L);
        }
    }
    /* Removing the future must leave the prefix unchanged, including
     * when the short-block and tree implementations meet at 16/17. */
    if (n > 1) {
        size_t keep = n > 17 ? n/2 : n-1;
        CHECK(mv_smooth(input, prefix, keep, d, t, mode, m, pair) == 0);
        for (size_t i = 0; i < keep*d; ++i) CHECK(fabsf(actual[i]-prefix[i]) < 5e-7f);
    }
}

/* Descending values visit every prefix-minimum rank. With unit gaps,
 * the j-th cut above each new minimum has survival (1-p)^j. */
static void check_suffix(enum mv_filter mode) {
    for (int i = 0; i < 256; ++i) input[i] = (float)(256-i);
    double t = mode == MV_MED3 ? 255 : 510;
    CHECK(mv_smooth(input, actual, 256, 1, t, mode, 0, 0) == 0);
    long double h = 1, sum = 0;
    for (int i = 0; i < 256; ++i) {
        CHECK(fabsl(actual[i]-(input[i]+sum)) < 2e-5L);
        h *= 255.L/256;
        long double g = 1-h;
        if (mode == MV_EMA) sum += h;
        else if (mode == MV_MED3) sum += h*h*h + 3*h*h*g;
        else sum += h < g ? 2*h*h : 1-2*g*g;
    }
    /* A large unseen negative tail used to erase the leading token. */
    for (int i = 0; i < 16; ++i) input[i] = (float)(i+1);
    input[16] = -1e30f;
    CHECK(mv_smooth(input, actual, 17, 1, 1, mode, 0, 0) == 0);
    CHECK(mv_smooth(input, prefix, 16, 1, 1, mode, 0, 0) == 0);
    for (int i = 0; i < 16; ++i) CHECK(fabsf(actual[i]-prefix[i]) < 2e-6f);
}

static void check_smoothing(void) {
    const size_t sizes[] = {1, 16, 17, 128, 129, 257};
    for (enum mv_filter mode = MV_PHI2; mode <= MV_EMA; ++mode) {
        check_suffix(mode);
        for (size_t i = 0; i < sizeof sizes/sizeof *sizes; ++i) {
            smooth_case(sizes[i], 4, 0, 0, 2, mode);
            smooth_case(sizes[i], 4, 4, 1, 0.25, mode);
            smooth_case(sizes[i], 4, 8, 2, 7, mode);
        }
        smooth_case(17, 128, 4, 32, 0, mode);
        smooth_case(33, 128, 8, 32, 1, mode);
    }
    CHECK(mv_smooth(input, input, 1, 2, 1, MV_PHI2, 0, 0) != 0);
    CHECK(mv_smooth(input, actual, 0, 2, 1, MV_PHI2, 0, 0) != 0);
    CHECK(mv_smooth(input, actual, 1, 2, -1, MV_PHI2, 0, 0) != 0);
    CHECK(mv_smooth(input, actual, 1, 2, NAN, MV_PHI2, 0, 0) != 0);
    CHECK(mv_smooth(input, actual, 1, 2, 1, MV_PHI2, 6, 1) != 0);
    CHECK(mv_smooth(input, actual, 1, 6, 1, MV_PHI2, 4, 2) != 0);
    CHECK(mv_smooth(input, actual, 1, 2, 1, MV_PHI2, 8, 0) != 0);
}

static float decode_scale(unsigned c) {
    if (c < 8) return (float)c/512;
    return (1 + (float)(c%8)/8)*ldexpf(1, (int)(c/8)-7);
}

static void check_scales(void) {
    for (unsigned c = 0; c <= 126; ++c) {
        float x = decode_scale(c);
        CHECK(mv_e4m3(x) == c && mv_unscale(c) == x);
        if (c == 126) break;
        float mid = (x + decode_scale(c+1))/2;
        CHECK(mv_e4m3(mid) == c + c%2);
        CHECK(mv_e4m3(nextafterf(mid, 0)) == c);
        CHECK(mv_e4m3(nextafterf(mid, INFINITY)) == c+1);
    }
    CHECK(mv_e4m3(500) == 126);
}

static float level(unsigned code, unsigned bits) {
    static const float fp4[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    if (bits == 4) return code >= 8 ? -fp4[code-8] : fp4[code];
    if (bits == 8) return (float)code-128;
    return 2*(float)code - (float)((1u<<bits)-1);
}

/* Read each bit separately, including the 3-bit straddling cases. */
static void check_payload(unsigned bits) {
    enum { GROUPS = 12, WIDTH = 16*GROUPS };
    float x[WIDTH], restored[WIDTH], scales[GROUPS], global;
    uint8_t guard[2+GROUPS*17], *payload = guard+1;
    size_t stride = 1+2*bits;
    if (bits <= 3) {
        for (unsigned j = 1; j < (1u<<bits); ++j) {
            float mid = level(j, bits)-1;
            float below = nextafterf(mid, -INFINITY);
            CHECK(mv_nearest(below, bits) == j-1);
            CHECK(mv_nearest(mid, bits) == j);
            CHECK(mv_nearest(nextafterf(mid, INFINITY), bits) == j);
        }
    }
    memset(guard, 0xa5, sizeof guard);
    for (unsigned i = 0; i < WIDTH; ++i)
        x[i] = i < 16 ? 0 : ldexpf((float)((int)(i*23%41)-20), (int)(i/16)-7);
    CHECK(mv_pack(x, WIDTH, bits, payload, scales, &global) == 0);
    CHECK(guard[0] == 0xa5 && guard[1+GROUPS*stride] == 0xa5);
    CHECK(mv_unpack(payload, WIDTH, bits, global, restored) == 0);
    float max_scale = 0;
    for (unsigned g = 0; g < GROUPS; ++g) {
        const uint8_t *bytes = payload+g*stride;
        CHECK(bytes[0] <= 126);
        float peak = 0;
        for (unsigned j = 0; j < 16; ++j) peak = fmaxf(peak, fabsf(x[g*16+j]));
        double dot = 0, norm = 0;
        for (unsigned j = 0; j < 16; ++j) {
            unsigned code = 0;
            for (unsigned k = 0; k < bits; ++k) {
                unsigned bit = j*bits+k;
                code |= ((bytes[1+bit/8] >> (bit%8)) & 1u) << k;
            }
            float q = level(code, bits);
            float top = bits == 4 ? 6 : level((1u<<bits)-1, bits);
            float v = x[g*16+j], ideal = peak ? v/peak*top : 0;
            for (unsigned alt = 0; alt < (1u<<bits); ++alt)
                CHECK(fabsf(ideal-q) <= fabsf(ideal-level(alt, bits)));
            dot += (double)v*q;
            norm += (double)q*q;
            CHECK(restored[g*16+j] == global*decode_scale(bytes[0])*q);
        }
        CHECK(scales[g] == (float)(norm ? dot/norm : 0));
        max_scale = fmaxf(max_scale, scales[g]);
        float target = scales[g]/global;
        for (unsigned c = 0; c <= 126; ++c)
            CHECK(fabsf(target-decode_scale(bytes[0])) <= fabsf(target-decode_scale(c)));
    }
    CHECK(global == max_scale/448);
    memset(x, 0, sizeof x);
    CHECK(mv_pack(x, WIDTH, bits, payload, scales, &global) == 0 && global == 0);
    CHECK(mv_unpack(payload, WIDTH, bits, global, restored) == 0);
    for (unsigned i = 0; i < WIDTH; ++i) CHECK(restored[i] == 0);
    CHECK(mv_unpack(payload, WIDTH, bits, NAN, restored) != 0);
    CHECK(mv_unpack(payload, WIDTH, bits, INFINITY, restored) != 0);
    CHECK(mv_unpack(payload, WIDTH, bits, -1, restored) != 0);
    for (unsigned c = 127; c < 256; ++c) {
        payload[(GROUPS-1)*stride] = (uint8_t)c;
        CHECK(mv_unpack(payload, WIDTH, bits, 1, restored) != 0);
    }
    x[12] = NAN;
    CHECK(mv_pack(x, WIDTH, bits, payload, scales, &global) != 0);
    CHECK(mv_unpack(payload, WIDTH-1, bits, global, restored) != 0);
    CHECK(mv_unpack(payload, WIDTH, 1, global, restored) != 0);
}

static void check_pade(void) {
    const double pi = acos(-1);
    double c, s, worst = 0;
    for (int i = -32768; i <= 32768; ++i) {
        double phi = i*pi/32;
        mv_pade(phi, &c, &s);
        CHECK(fabs(c*c+s*s-1) < 2e-15);
        mv_half_turn(phi, &c, &s);
        CHECK(fabs(c*c+s*s-1) < 2e-15);
        worst = fmax(worst, fabs(remainder(atan2(s,c)-phi, 2*pi)));
    }
    CHECK(fabs(worst-0.011374967873548192) < 1e-11);
    const double huge[] = {1e80, -1e300, DBL_MAX};
    for (unsigned i = 0; i < sizeof huge/sizeof *huge; ++i) {
        mv_pade(huge[i], &c, &s);
        CHECK(fabs(c-1) < 2e-15 && fabs(s*huge[i]+12) < 5e-14);
    }
    mv_pade(.5, &c, &s);
    double error = .5-atan2(s,c);
    CHECK(fabs(error-4.275707835504905e-5) < 1e-14);
    mv_pade(.25, &c, &s);
    CHECK(error/(.25-atan2(s,c)) > 31 && error/(.25-atan2(s,c)) < 32);
    mv_pade(pi, &c, &s);
    CHECK(fabs(pi-atan2(s,c)) > .22);
    mv_half_turn(pi, &c, &s);
    CHECK(c == -1 && s == 0);
}

int main(void) {
    check_smoothing();
    check_scales();
    check_payload(2);
    check_payload(3);
    check_payload(4);
    check_payload(8);
    check_pade();
    puts("PASS causal Choquet, complex frames, group-16 packed scales and Pade");
    return 0;
}
