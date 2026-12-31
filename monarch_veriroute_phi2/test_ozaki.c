#include "csrc/ozaki_exact_dot.h"
#include <stdio.h>

#define CHECK(test) do { \
    if (!(test)) { \
        fprintf(stderr, "line %d failed: %s\n", __LINE__, #test); \
        return 1; \
    } \
} while (0)

static int test_crt(void)
{
    CHECK(ozaki_kmax(3, 127, 127) == 59);
    CHECK(ozaki_kmax(8, 127, 127) == UINT64_C(961910292885));
    CHECK(ozaki_kmax(8, 128, 128) == UINT64_C(946939154904));
    CHECK(ozaki_kmax(3, 127, 0) == UINT64_MAX);
    int64_t dot;
    int8_t x[60];
    memset(x, 127, sizeof x);
    CHECK(ozaki_crt_dot(x, x, 59, 3, &dot) == OZAKI_OK && dot == 951611);
    CHECK(ozaki_crt_dot(x, x, 60, 3, &dot) == OZAKI_RANGE && dot == 951611);
    uint8_t r[8];
    for (unsigned i = 0; i < 3; ++i) r[i] = ozaki_residue(x, x, 60, ozaki_moduli[i]);
    CHECK(ozaki_garner(r, 3) == -953135);
    CHECK(ozaki_crt_dot(x, x, 60, 8, &dot) == OZAKI_OK && dot == 967740);
    CHECK(ozaki_crt_dot(x, x, 60, 4, &dot) == OZAKI_INVALID);
    CHECK(ozaki_crt_dot(NULL, NULL, 0, 8, &dot) == OZAKI_OK && dot == 0);
    CHECK(ozaki_crt_dot(NULL, x, 60, 8, &dot) == OZAKI_INVALID);
    const int64_t half = INT64_C(31029302227895125) / 2;
    for (int j = 0; j <= 1; ++j) {
        for (int i = 0; i < 8; ++i) r[i] = (uint8_t)((half + j) % ozaki_moduli[i]);
        CHECK(ozaki_garner(r, 8) == (j ? -half : half));
    }
    /* Check every signed byte pair, full and partial SIMD tiles and
     * int32 overflow in a naive, non-modular implementation. */
    static int8_t a[131105], b[131105];
    int64_t expected = 0;
    for (size_t i = 0; i < sizeof a; ++i) {
        a[i] = (int8_t)((int)(i % 256) - 128);
        b[i] = (int8_t)((int)(i / 256 % 256) - 128);
        expected += a[i] * b[i];
        if ((i & 31) == 31) {
            int64_t tile = 0;
            for (size_t j = i - 31; j <= i; ++j) tile += a[j] * b[j];
            CHECK(ozaki_crt_dot(a + i - 31, b + i - 31, 32, 3, &dot) == OZAKI_OK && dot == tile);
        }
    }
    CHECK(ozaki_crt_dot(a, b, sizeof a, 8, &dot) == OZAKI_OK && dot == expected);
    memset(a, 0x80, sizeof a);
    CHECK(ozaki_crt_dot(a, a, sizeof a, 8, &dot) == OZAKI_OK);
    CHECK(dot == (int64_t)sizeof a * 128 * 128 && dot > INT32_MAX);
    memset(b, 127, sizeof b);
    CHECK(ozaki_crt_dot(a, b, sizeof a, 8, &dot) == OZAKI_OK);
    CHECK(dot == -(int64_t)sizeof a * 128 * 127);
    return 0;
}

static int test_fp(void)
{
    const double ones[] = {1, 1, 1};
    const double huge[] = {DBL_MAX, DBL_TRUE_MIN, -DBL_MAX};
    const double factors[] = {DBL_MAX, 1, DBL_MAX};
    CHECK(ozaki_exact_dot(NULL, NULL, 0) == 0);
    CHECK(isnan(ozaki_exact_dot(NULL, ones, 1)));
    CHECK(isnan(ozaki_exact_dot_f32(NULL, NULL, 1)));
    CHECK(ozaki_exact_dot((double[]){1e16, 3, -1e16}, ones, 3) == 3);
    CHECK(ozaki_exact_dot(huge, factors, 3) == DBL_TRUE_MIN);
    CHECK(ozaki_exact_dot(huge, huge, 1) == INFINITY);
    const double ulp = DBL_EPSILON;
    CHECK(ozaki_exact_dot((double[]){1 + ulp, -1}, (double[]){1 + ulp, 1 + 2 * ulp}, 2)
          == ulp * ulp);
    CHECK(ozaki_exact_dot((double[]){1, 0x1p-53}, ones, 2) == 1);
    CHECK(ozaki_exact_dot((double[]){1, 0x1p-53, DBL_TRUE_MIN}, ones, 3) == 1 + ulp);
    CHECK(ozaki_exact_dot((double[]){1 + ulp, 0x1p-53}, ones, 2) == 1 + 2 * ulp);
    CHECK(ozaki_exact_dot((double[]){DBL_MAX, 0x1p970}, ones, 2) == INFINITY);
    CHECK(ozaki_exact_dot((double[]){DBL_MAX, 0x1p969}, ones, 2) == DBL_MAX);
    CHECK(ozaki_exact_dot((double[]){DBL_MIN, -DBL_TRUE_MIN}, (double[]){1, .5}, 2) == DBL_MIN);
    double z = ozaki_exact_dot((double[]){-DBL_TRUE_MIN}, (double[]){.5}, 1);
    CHECK(z == 0 && signbit(z));
    CHECK(ozaki_exact_dot((double[]){DBL_TRUE_MIN}, (double[]){1.5}, 1) == 2 * DBL_TRUE_MIN);
    CHECK(ozaki_exact_dot((double[]){-INFINITY, 1}, ones, 2) == -INFINITY);
    CHECK(isnan(ozaki_exact_dot((double[]){INFINITY, -INFINITY}, ones, 2)));
    CHECK(isnan(ozaki_exact_dot((double[]){NAN}, ones, 1)));
    CHECK(isnan(ozaki_exact_dot((double[]){0}, (double[]){INFINITY}, 1)));
    float f[] = {FLT_MAX, FLT_TRUE_MIN, -FLT_MAX};
    CHECK(ozaki_exact_dot_f32(f, (float[]){FLT_MAX, FLT_TRUE_MIN, FLT_MAX}, 3) == 0x1p-298);
    CHECK(ozaki_exact_dot_f32(f, f, 1) == (double)FLT_MAX * FLT_MAX);
    return 0;
}

/* Hexadecimal interchange for test_ozaki.py. */
static int vectors(void)
{
    int width;
    size_t n;
    while (scanf("%d%zu", &width, &n) == 2) {
        CHECK(n <= 256 && (width == 32 || width == 64));
        double a[256], b[256];
        float x[256], y[256];
        for (size_t i = 0; i < n; ++i) {
            if (width == 32) CHECK(scanf("%a%a", &x[i], &y[i]) == 2);
            else CHECK(scanf("%la%la", &a[i], &b[i]) == 2);
        }
        double dot = width == 32 ? ozaki_exact_dot_f32(x, y, n) : ozaki_exact_dot(a, b, n);
        printf("%a\n", dot);
    }
    return ferror(stdin) || !feof(stdin);
}

int main(int argc, char **argv)
{
    if (argc == 2 && !strcmp(argv[1], "--vectors")) return vectors();
    CHECK(argc == 1);
    CHECK(test_crt() == 0);
    CHECK(test_fp() == 0);
    puts("Ozaki CRT and exact binary64 dot tests passed");
    return 0;
}
