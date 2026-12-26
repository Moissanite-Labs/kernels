/* SPDX-License-Identifier: Apache-2.0 */
/* Causal five-dimensional compact WY for independent heads.
 * Compile twice with -O3 -march=native, adding -DO5_FP32 for the float build.
 * Structure of arrays, with head stride n padded to o5_lanes().
 * The caller supplies finite nonzero normals in padded lanes.
 * Buffers do not alias. One block accepts 0..5 reflectors in causal order.
 */
#include <math.h>
#include <stddef.h>

#ifdef O5_FP32
typedef float real;
#else
typedef double real;
#endif

#if defined(__AVX2__) && defined(__FMA__) && !defined(O5_SCALAR)
#include <immintrin.h>
#ifdef O5_FP32
typedef __m256 vec;
enum { LANES = 8 };
#define LOAD _mm256_loadu_ps
#define STORE _mm256_storeu_ps
#define SPLAT _mm256_set1_ps
#define ADD _mm256_add_ps
#define MUL _mm256_mul_ps
#define DIV _mm256_div_ps
#define MAX _mm256_max_ps
#define ANDNOT _mm256_andnot_ps
#define FMA _mm256_fmadd_ps
#define FNMA _mm256_fnmadd_ps
#else
typedef __m256d vec;
enum { LANES = 4 };
#define LOAD _mm256_loadu_pd
#define STORE _mm256_storeu_pd
#define SPLAT _mm256_set1_pd
#define ADD _mm256_add_pd
#define MUL _mm256_mul_pd
#define DIV _mm256_div_pd
#define MAX _mm256_max_pd
#define ANDNOT _mm256_andnot_pd
#define FMA _mm256_fmadd_pd
#define FNMA _mm256_fnmadd_pd
#endif
#else
typedef real vec;
enum { LANES = 1 };
#define LOAD(p) (*(p))
#define STORE(p, x) (*(p) = (x))
#define SPLAT(x) ((real)(x))
#define ADD(a, b) ((a) + (b))
#define MUL(a, b) ((a) * (b))
#define DIV(a, b) ((a) / (b))
#ifdef O5_FP32
#define MAX fmaxf
#define FMA fmaf
#define FNMA(a, b, c) fmaf(-(a), (b), (c))
#else
#define MAX fmax
#define FMA fma
#define FNMA(a, b, c) fma(-(a), (b), (c))
#endif
#endif

static inline vec magnitude(vec x)
{
#ifdef ANDNOT
    return ANDNOT(SPLAT(-0.0), x);
#else
    return (real)fabs(x);
#endif
}

int o5_lanes(void)
{
    return LANES;
}

enum { D = 5, MAX_K = 5 };

static inline size_t triangle(int i, int j)
{
    return (size_t)i * (i + 1) / 2 + j;
}

static inline vec dot5(const vec *x, const vec *y)
{
    vec value = MUL(x[0], y[0]);
    for (int j = 1; j < D; ++j)
        value = FMA(x[j], y[j], value);
    return value;
}

/* Let the rows of K be rescaled normals and beta_i = 2/(k_i^T k_i).
 * T = (I + strict_tril(diag(beta) K K^T))^-1 diag(beta).
 * Store the strict lower triangle of the unit triangular factor and
 * beta on its diagonal slot. Apply T by forward substitution to avoid
 * explicitly inverting a factor whose rows can nearly cancel. This yields H_(k-1)...H_0 = I - K^T T K.
 */
int o5_prepare(int k, size_t n, const real *normals, real *v, real *t)
{
    if (k < 0 || k > MAX_K || n == 0 || n % LANES)
        return -1;
    for (size_t j = 0; j < n; j += LANES) {
        vec vectors[MAX_K][D];
        for (int i = 0; i < k; ++i) {
            vec scale = SPLAT(0);
            for (int d = 0; d < D; ++d) {
                vec x = LOAD(normals + (i * D + d) * n + j);
                vectors[i][d] = x;
                scale = MAX(scale, magnitude(x));
                real check[LANES];
                STORE(check, x);
                for (int lane = 0; lane < LANES; ++lane)
                    if (!isfinite(check[lane]))
                        return -2;
            }
            real check[LANES];
            STORE(check, scale);
            for (int lane = 0; lane < LANES; ++lane)
                if (!(check[lane] > 0) || !isfinite(check[lane]))
                    return -2;
            for (int d = 0; d < D; ++d) {
                vectors[i][d] = DIV(vectors[i][d], scale);
                STORE(v + (i * D + d) * n + j, vectors[i][d]);
            }
            const vec beta = DIV(SPLAT(2), dot5(vectors[i], vectors[i]));
            for (int jcol = 0; jcol < i; ++jcol) {
                const vec u = MUL(beta, dot5(vectors[i], vectors[jcol]));
                STORE(t + triangle(i, jcol) * n + j, u);
            }
            STORE(t + triangle(i, i) * n + j, beta);
        }
    }
    return 0;
}

void o5_wy(int k, size_t n, const real *v, const real *t, const real *in, real *out)
{
    for (size_t head = 0; head < n; head += LANES) {
        vec x[D], vs[MAX_K][D], z[MAX_K];
        for (int d = 0; d < D; ++d)
            x[d] = LOAD(in + d * n + head);
        for (int i = 0; i < k; ++i) {
            for (int d = 0; d < D; ++d)
                vs[i][d] = LOAD(v + (i * D + d) * n + head);
            vec value = MUL(LOAD(t + triangle(i, i) * n + head), dot5(vs[i], x));
            for (int j = 0; j < i; ++j)
                value = FNMA(LOAD(t + triangle(i, j) * n + head), z[j], value);
            z[i] = value;
        }
        for (int d = 0; d < D; ++d) {
            vec value = x[d];
            for (int i = 0; i < k; ++i)
                value = FNMA(vs[i][d], z[i], value);
            STORE(out + d * n + head, value);
        }
    }
}

void o5_sequential(int k, size_t n, const real *v, const real *beta,
                   const real *in, real *out)
{
    for (size_t head = 0; head < n; head += LANES) {
        vec x[D];
        for (int d = 0; d < D; ++d)
            x[d] = LOAD(in + d * n + head);
        for (int i = 0; i < k; ++i) {
            vec normal[D];
            for (int d = 0; d < D; ++d)
                normal[d] = LOAD(v + (i * D + d) * n + head);
            const vec z = MUL(dot5(normal, x), LOAD(beta + i * n + head));
            for (int d = 0; d < D; ++d)
                x[d] = FNMA(normal[d], z, x[d]);
        }
        for (int d = 0; d < D; ++d)
            STORE(out + d * n + head, x[d]);
    }
}

void o5_dense(int k, size_t n, const real *matrix, const real *unused,
              const real *in, real *out)
{
    (void)k;
    (void)unused;
    for (size_t head = 0; head < n; head += LANES) {
        vec x[D];
        for (int d = 0; d < D; ++d)
            x[d] = LOAD(in + d * n + head);
        for (int i = 0; i < D; ++i) {
            vec row[D];
            for (int j = 0; j < D; ++j)
                row[j] = LOAD(matrix + (i * D + j) * n + head);
            STORE(out + i * n + head, dot5(row, x));
        }
    }
}

/* Restricted O(5) control: two independent Givens rotations on (0,1)
 * and (2,3), with an optional sign flip on coordinate 4.
 */
void o5_givens(int parity, size_t n, const real *angles, const real *unused,
               const real *in, real *out)
{
    (void)unused;
    const vec sign = SPLAT(parity < 0 ? -1 : 1);
    for (size_t head = 0; head < n; head += LANES) {
        for (int i = 0; i < 4; i += 2) {
            const vec c = LOAD(angles + i * n + head);
            const vec s = LOAD(angles + (i + 1) * n + head);
            const vec x = LOAD(in + i * n + head);
            const vec y = LOAD(in + (i + 1) * n + head);
            STORE(out + i * n + head, FNMA(s, y, MUL(c, x)));
            STORE(out + (i + 1) * n + head, FMA(s, x, MUL(c, y)));
        }
        STORE(out + 4 * n + head, MUL(sign, LOAD(in + 4 * n + head)));
    }
}

typedef void (*apply_fn)(int, size_t, const real *, const real *, const real *, real *);

/* Ping-pong buffers let each timed operation consume the previous output.
 * The result is in work after an odd number of repeats and in state otherwise.
 * For mode 3 the k argument carries the sign of the fifth coordinate.
 */
void o5_repeat(int mode, size_t repeats, int k, size_t n, const real *a,
               const real *b, real *state, real *work)
{
    static const apply_fn methods[] = {o5_wy, o5_sequential, o5_dense, o5_givens};
    if (mode < 0 || mode >= (int)(sizeof methods / sizeof methods[0]))
        return;
    for (size_t i = 0; i < repeats; ++i) {
        methods[mode](k, n, a, b, state, work);
        real *previous = state;
        state = work;
        work = previous;
    }
}
