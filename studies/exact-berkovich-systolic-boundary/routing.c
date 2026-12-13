// SPDX-License-Identifier: Apache-2.0
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>

enum { N = 32, PHASES = 8, K = 4, TICKETS = 16, MASS = N*PHASES*TICKETS,
       DRAWS = 10000, DEPTHS = 8, CONTRASTS = 2+2*DEPTHS, TESTS = 2*CONTRASTS };
typedef struct { int x, y; } Point;
typedef struct { int64_t n, d; } Ratio;
static int hits[2][N][N], to[2][N][TICKETS];

static void require(int ok, const char *reason) {
    if (!ok) {
        fprintf(stderr, "%s\n", reason);
        exit(EXIT_FAILURE);
    }
}

static void fraction(int64_t n, int64_t d) {
    int64_t a = llabs(n), b = d;
    while (b) {
        int64_t r = a % b;
        a = b;
        b = r;
    }
    printf(" %" PRId64, n/a);
    if (d != a) printf("/%" PRId64, d/a);
}

static int hop(int i, int j) {
    int h = abs(i-j);
    return h <= N/2 ? h : N-h;
}

static int reverse(int id) {
    int x = 0;
    for (int i = 0; i < 5; ++i) x = 2*x + ((id >> i) & 1);
    return x;
}

// Arc length in units of 1/16. The join radius is max(r, s, |x-y|_2).
static int arc(int x, int r, int y, int s) {
    int z = abs(x-y), radius = z ? 16 : 0;
    while (z && !(z & 1)) {
        z >>= 1;
        radius >>= 1;
    }
    if (radius < r) radius = r;
    if (radius < s) radius = s;
    return 2*radius - r - s;
}

static Point direction(int i) {
    static const Point octant[] = {{1100,105}, {1073,264}, {975,520}, {855,700}};
    int j = i % PHASES;
    Point v = j < 4 ? octant[j] : octant[7-j];
    if (j >= 4) v = (Point){v.y, v.x};
    for (int k = 0; k < i / PHASES; ++k) v = (Point){-v.y, v.x};
    require(v.x*v.x + v.y*v.y == 1105*1105, "off sphere");
    return v;
}

static void geometry(void) {
    Ratio lo[4] = {0}, hi[4] = {0};
    require(arc(0, 8, 2, 0) == 8 && arc(1, 4, 5, 4) == 0, "ball endpoints");
    for (int x = 0; x < N; ++x) {
        for (int phase = 0; phase < PHASES; ++phase) {
            int d[2][N];
            Point u = direction(x+phase);
            for (int y = 0; y < N; ++y) {
                Point v = direction(y+phase);
                int a = arc(reverse(x), 0, reverse(y), 0);
                d[0][y] = a*a;
                d[1][y] = 2*1105*1105 - 2*(u.x*v.x + u.y*v.y);
                if (y <= x) continue;
                for (int i = 0; i < 4; ++i) {
                    int ref = i < 2 ? (x ^ y) : hop(x, y);
                    Ratio r = {d[i%2][y], ref*ref};
                    int first = !x && !phase && y == 1;
                    if (first || r.n*lo[i].d < lo[i].n*r.d) lo[i] = r;
                    if (first || r.n*hi[i].d > hi[i].n*r.d) hi[i] = r;
                }
            }
            // Half-units permit a two-way tie across the fourth slot.
            for (int m = 0; m < 2; ++m) {
                for (int y = 0; y < N; ++y) {
                    int closer = 0, tied = 0;
                    for (int j = 0; j < N; ++j) {
                        closer += d[m][j] < d[m][y];
                        tied += d[m][j] == d[m][y];
                    }
                    if (closer >= K) continue;
                    int slots = K-closer < tied ? K-closer : tied;
                    require((2*slots) % tied == 0, "unresolved tie");
                    hits[m][x][y] += 2*slots / tied;
                }
            }
        }
        for (int m = 0; m < 2; ++m) {
            int budget = 0;
            for (int y = 0; y < N; ++y) {
                require(hits[m][x][y] % 2 == 0, "phase average");
                budget += (hits[m][x][y] /= 2);
            }
            require(budget == PHASES*K, "budget");
        }
    }
    printf("distortion^2 A.tree A.circle B.tree B.circle");
    for (int i = 0; i < 4; ++i) fraction(hi[i].n*lo[i].d, hi[i].d*lo[i].n);
    putchar('\n');
}

static int power(int base, int h) {
    int n = 1;
    while (h--) n *= base;
    return n;
}

static void census(void) {
    const int mask[] = {0,0,1,1,1,1,2,2,2,2,3,3,4,4,8,16};
    const int step[] = {0,0,1,1,1,1,-1,-1,-1,-1,2,2,-2,-2,3,-3};
    int scores[4] = {0}, quiet[2] = {0};
    for (int x = 0; x < N; ++x) {
        for (int i = 0; i < TICKETS; ++i) {
            to[0][x][i] = x ^ mask[i];
            to[1][x][i] = (x + N + step[i]) % N;
            for (int r = 0; r < 2; ++r) {
                int y = to[r][x][i];
                quiet[r] += hop(x, y) < K;
                for (int m = 0; m < 2; ++m) scores[2*r+m] += hits[m][x][y];
            }
        }
    }
    require(quiet[0]*4 == 3*N*TICKETS && quiet[1] == N*TICKETS, "context");
    int a = scores[0]-scores[1], b = scores[3]-scores[2];
    require(a > 0 && b > 0, "regime sign");
    printf("top4 A.tree A.circle B.tree B.circle");
    for (int i = 0; i < 4; ++i) fraction(scores[i], MASS);
    printf("\nsolo gaps");
    fraction(a, MASS);
    fraction(b, MASS);
    putchar('\n');
    for (int i = 0; i < DEPTHS; ++i) {
        int h = i+1, n = power(4, h), miss = power(3, h);
        int t = n*(scores[0]+scores[2]), den = 2*MASS*n;
        printf("history %d gate", h);
        fraction(t + n*b - miss*a, den);
        printf(" vs_tree");
        fraction(n*b - miss*a, den);
        printf(" vs_circle");
        fraction((n-miss)*a, den);
        printf(" stale");
        fraction(t + miss*b - n*a, den);
        putchar('\n');
    }
}

static uint64_t word(void) {
    static uint64_t seed = UINT64_C(0x243f6a8885a308d3);
    uint64_t z = (seed += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30))*UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27))*UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}

static void shuffle(int *p) {
    for (int i = 0; i < N; ++i) p[i] = i;
    for (uint64_t size = N; size > 1; --size) {
        uint64_t z;
        do { z = word(); } while (z < -size % size);
        int j = (int)(z % size), tmp = p[j];
        p[j] = p[size-1];
        p[size-1] = tmp;
    }
}

static int row_gap(int regime, int x, const int *p) {
    int sum = 0;
    for (int i = 0; i < TICKETS; ++i) {
        int y = p[to[regime][x][i]];
        sum += hits[regime][p[x]][y] - hits[1-regime][p[x]][y];
    }
    return sum;
}

// Fixed denominators cancel in the two-sided tests. |a|, |b| <= 4096.
static void contrasts(int a, int b, int *out) {
    out[0] = a;
    out[1] = b;
    for (int i = 0; i < DEPTHS; ++i) {
        int n = power(4, i+1), miss = power(3, i+1);
        out[2+i*2] = n*b - miss*a;
        out[3+i*2] = (n-miss)*a;
    }
}

static void holm(const int *counts) {
    int adj[TESTS] = {0}, running = 0;
    for (int left = TESTS; left; --left) {
        int best = -1;
        for (int j = 0; j < TESTS; ++j)
            if (!adj[j] && (best < 0 || counts[j] < counts[best])) best = j;
        int value = left*(counts[best]+1);
        if (value > running) running = value;
        adj[best] = running > DRAWS+1 ? DRAWS+1 : running;
    }
    printf("\nHolm");
    for (int i = 0; i < TESTS; ++i) fraction(adj[i], DRAWS+1);
    putchar('\n');
}

/* Exact paired tails, grouping identical vectors before sign flips. */
static void paired(const int *a, const int *b, const int *observed) {
    int64_t tails[CONTRASTS] = {0}, ways[N+1] = {1};
    int outer = 0;
    for (int i = 0; i < N; ++i) {
        int edge = (i % 4 == 0 || i % 4 == 3);
        require(a[i] == 16*(1+edge) && b[i] == 24*edge, "source blocks");
        outer += edge;
    }
    require(2*outer == N, "unbalanced blocks");
    for (int i = 1; i <= outer; ++i) ways[i] = ways[i-1]*(outer+1-i)/i;
    for (int i = 0; i <= outer; ++i) {
        for (int j = 0; j <= outer; ++j) {
            int x = 2*i - outer, y = 2*j - outer, stats[CONTRASTS];
            contrasts(a[0]*x + a[1]*y, b[0]*x + b[1]*y, stats);
            for (int k = 0; k < CONTRASTS; ++k)
                if (abs(stats[k]) >= abs(observed[k])) tails[k] += ways[i]*ways[j];
        }
    }
    printf("paired exact raw");
    for (int k = 0; k < CONTRASTS; ++k) fraction(tails[k], INT64_C(1) << N);
    putchar('\n');
}

static void calibrate(void) {
    int identity[N], a[N], b[N], sum_a = 0, sum_b = 0, observed[CONTRASTS];
    for (int x = 0; x < N; ++x) identity[x] = x;
    for (int x = 0; x < N; ++x) {
        sum_a += (a[x] = row_gap(0, x, identity));
        sum_b += (b[x] = row_gap(1, x, identity));
    }
    contrasts(sum_a, sum_b, observed);
    paired(a, b, observed);
    int counts[TESTS] = {0};
    uint64_t trace = 0;
    for (int draw = 0; draw < DRAWS; ++draw) {
        int p[N], stats[TESTS], gap[4] = {0};
        uint64_t signs = word();
        shuffle(p);
        for (int x = 0; x < N; ++x) {
            int s = ((signs >> x) & 1) ? -1 : 1;
            gap[0] += s*a[x];
            gap[1] += s*b[x];
            gap[2] += row_gap(0, x, p);
            gap[3] += row_gap(1, x, p);
        }
        for (int j = 0; j < 4; ++j) trace = trace*65599 + (uint64_t)gap[j];
        contrasts(gap[0], gap[1], stats);
        contrasts(gap[2], gap[3], stats + CONTRASTS);
        for (int j = 0; j < TESTS; ++j)
            counts[j] += abs(stats[j]) >= abs(observed[j % CONTRASTS]);
    }
    printf("permutations %d trace %" PRIu64 "\nexceedances", DRAWS, trace);
    for (int i = 0; i < TESTS; ++i) printf(" %d", counts[i]);
    holm(counts);
}

int main(void) {
    geometry();
    census();
    calibrate();
    return 0;
}
