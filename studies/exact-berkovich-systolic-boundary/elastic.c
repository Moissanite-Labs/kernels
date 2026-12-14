// SPDX-License-Identifier: Apache-2.0
/* Fixed four-cell array. Rates use exact integer pairs throughout. */
#include "bench.h"

enum { N = 4, E = 12, MAX_PERIOD = 8199 };
typedef struct { int u, v, m, d; } Edge;
typedef struct { int64_t n, d; } Ratio;
typedef struct { int delay[N], fill[N], capacity[N]; } Array;

static void require(int ok, const char *why) {
    if (!ok) {
        fprintf(stderr, "elastic: %s\n", why);
        exit(EXIT_FAILURE);
    }
}

static void graph(Edge *g, Array a) {
    const int src[] = {0, 1, 0, 2}, dst[] = {1, 3, 2, 3};
    for (int i = 0; i < N; ++i) {
        int u = src[i], v = dst[i], m = a.fill[i], c = a.capacity[i];
        require(0 <= m && m <= c, "illegal marking");
        g[i] = (Edge){i, i, 1, 1};
        g[N+2*i] = (Edge){u, v, m, a.delay[u]};
        g[N+2*i+1] = (Edge){v, u, c-m, 1};
    }
}

/* Nontrivial SCCs of the wait graph and any empty self-loops. */
static int blocked(const Edge *g) {
    unsigned reach[N] = {0};
    for (int i = 0; i < E; ++i)
        if (!g[i].m) reach[g[i].v] |= 1u << g[i].u;
    for (int j = 0; j < N; ++j)
        for (int i = 0; i < N; ++i)
            if (reach[i] & (1u << j)) reach[i] |= reach[j];
    int count = 0;
    for (int i = 0; i < N; ++i) count += (reach[i] >> i) & 1u;
    return count;
}

static int less(Ratio a, Ratio b) { return a.n * b.d < b.n * a.d; }

static Ratio reduce(Ratio r) {
    int64_t x = r.n, y = r.d;
    while (y) {
        int64_t t = x % y;
        x = y;
        y = t;
    }
    return (Ratio){r.n/x, r.d/x};
}

/* Each cell has a unit loop and two incoming neighbours. */
static inline void relax(const int64_t *w, const int64_t *prev,
                         int64_t *row, int *parent, int v, int u, int i, int t, int j) {
    int64_t x = prev[v] + w[v], y = prev[u] + w[i], z = prev[t] + w[j];
    row[v] = x < y ? x : y;
    parent[v] = x < y ? v : i;
    if (z < row[v]) {
        row[v] = z;
        parent[v] = j;
    }
}

/* Karp on q*m - p*d. A negative minimum mean supplies a better ratio
 * from a repeated vertex on the minimising N-edge path. Swap m,d for
 * the diagnostic. All costs and cross-products fit int64_t here. */
static Ratio solve(const Edge *g, int swap) {
    Ratio r = {1, 1};  /* Unit issue loop. */
    for (int pass = 0; pass <= 10; ++pass) {
        int parent[N+1][N] = {{0}};
        int64_t f[N+1][N] = {{0}}, w[E];
        for (int i = 0; i < E; ++i) {
            Edge e = g[i];
            w[i] = swap ? r.d*e.d - r.n*e.m : r.d*e.m - r.n*e.d;
        }
        for (int k = 1; k <= N; ++k) {
            relax(w, f[k-1], f[k], parent[k], 0, 1, 5, 2, 9);
            relax(w, f[k-1], f[k], parent[k], 1, 0, 4, 3, 7);
            relax(w, f[k-1], f[k], parent[k], 2, 0, 8, 3, 11);
            relax(w, f[k-1], f[k], parent[k], 3, 1, 6, 2, 10);
        }
        int v = 0;
        Ratio best = {0, 1};
        for (int i = 0; i < N; ++i) {
            Ratio worst = {f[N][i], N};
            for (int k = 1; k < N; ++k) {
                Ratio slope = {f[N][i] - f[k][i], N-k};
                if (less(worst, slope)) worst = slope;
            }
            if (i == 0 || less(worst, best)) {
                best = worst;
                v = i;
            }
        }
        if (best.n == 0) return reduce(r);
        require(best.n < 0, "missing tight cycle");
        int m = 0, d = 0, seen[N] = {0}, starts[N], times[N], k = N;
        while (!seen[v]) {
            seen[v] = 1;
            starts[v] = m;
            times[v] = d;
            Edge e = g[parent[k--][v]];
            m += e.m;
            d += e.d;
            v = e.u;
        }
        m -= starts[v];
        d -= times[v];
        Ratio next = swap ? (Ratio){d, m} : (Ratio){m, d};
        require(next.d > 0 && less(next, r), "cycle reconstruction");
        r = next;
    }
    exit(EXIT_FAILURE);
}

static void repair(Edge *g, Array a, int *x, int limit) {
    for (int b = 0; b <= limit; ++b)
        for (x[0] = 0; x[0] <= b; ++x[0])
            for (x[1] = 0; x[1] <= b-x[0]; ++x[1])
                for (x[2] = 0; x[2] <= b-x[0]-x[1]; ++x[2]) {
                    x[3] = b-x[0]-x[1]-x[2];
                    Array candidate = a;
                    for (int i = 0; i < N; ++i) candidate.capacity[i] += x[i];
                    graph(g, candidate);
                    Ratio r = solve(g, 0);
                    if (r.n == r.d) return;
                }
    require(0, "capacity budget insufficient");
}

/* F[t][v] counts firings strictly before t. A credit/data item issued at
 * t-d is usable at t. Positive delays permit synchronous updates. */
static void trace(const Edge *g, int period, int work, int first) {
    static int f[3*MAX_PERIOD+1][N];
    unsigned last = 0;
    int stall = -1, start = 0;
    printf("  %s=", first >= 0 ? "before" : "after");
    require(period > 0 && period <= MAX_PERIOD, "trace bound");
    for (int t = 0; t < 3*period; ++t) {
        unsigned mask = 15;
        for (int i = 0; i < E; ++i) {
            Edge e = g[i];
            int arrived = t >= e.d ? f[t+1-e.d][e.u] : 0;
            if (f[t][e.v] >= e.m + arrived) mask &= ~(1u << e.v);
        }
        for (int v = 0; v < N; ++v) f[t+1][v] = f[t][v] + ((mask >> v) & 1u);
        if (stall < 0 && mask != 15) stall = t;
        if (t > 0 && mask != last) {
            printf("%x*%d,", last, t-start);
            start = t;
        }
        last = mask;
    }
    for (int v = 0; v < N; ++v)
        require(f[3*period][v] - f[2*period][v] == work, "last firing window");
    if (first >= 0) require(stall == first, "first stall");
    if (first > 0) {
        for (int v = 0; v < N; ++v)
            require(f[100][v] == 100 && f[1000][v] == 1000 && f[4096][v] == 4096,
                    "prefix stall");
    }
    printf("%x*%d\n", last, 3*period-start);
}

static const Array empty_square = {{1,2,2,1}, {0,0,2,3}, {2,3,2,3}};

static void witness(int lag, int gap) {
    Array a = {{2,lag+gap,1,1}, {2,lag,2,1}, {3,lag+gap+1,3,2}};
    if (!lag) a = empty_square;
    int period = a.delay[0] + a.delay[1] + 2, work = period - gap, x[N];
    Edge g[E];
    graph(g, a);
    int wait = blocked(g);
    Ratio r = solve(g, 0), diagnostic = solve(g, 1);
    require(r.n*period == r.d*work && wait == (work ? 0 : N), "critical circuit");
    Edge fixed[E];
    repair(fixed, a, x, gap);
    Ratio post = solve(fixed, 1);
    int total = x[0]+x[1]+x[2]+x[3];
    require(total == gap && !blocked(fixed), "repair");
    printf("elastic first_stall=%d square=%d/%d rate=%" PRId64, lag, work, period, r.n);
    if (r.d != 1) printf("/%" PRId64, r.d);
    printf(" min_D_M=%" PRId64 "/%" PRId64 " blocked=%d delta=%d slots=%d,%d,%d,%d"
           " restored=1 post_min_D_M=%" PRId64 "/%" PRId64 "\n",
           diagnostic.n, diagnostic.d, wait, total, x[0], x[1], x[2], x[3],
           post.n, post.d);
    trace(g, period, work, lag);
    trace(fixed, period, period, -1);
}

static void sweep(void) {
    uint32_t digest = 0;
    int dead = 0;
    Array a = empty_square;
    for (int n = 0; n < 144; ++n) {
        int z = n;
        for (int i = N-1; i >= 0; --i) {
            a.fill[i] = z % (a.capacity[i]+1);
            z /= a.capacity[i]+1;
        }
        Edge g[E];
        graph(g, a);
        for (int swap = 0; swap <= 1; ++swap) {
            Ratio r = solve(g, swap);
            if (!swap) {
                require(blocked(g) == (r.n ? 0 : N), "wait SCC");
                dead += r.n == 0;
            }
            digest = digest * 31u + (uint32_t)(r.n * 16 + r.d);
        }
    }
    require(dead == 2, "empty square controls");
    printf("elastic fills=144 deadlocks=%d ratios=%08" PRIx32 "\n", dead, digest);
}

static int bench(void) {
    const uint64_t count = 1000000;
    uint64_t checksum = 0;
    Edge g[E];
    graph(g, empty_square);
    clock_t start = clock();
    for (uint64_t i = 0; i < count; ++i) {
        int m = (int)(i % 4096), gap = (int)((i >> 12) % 8);
        g[6].m = m;
        g[6].d = m + gap + 1;
        g[7].m = gap + 2;
        Ratio r = solve(g, 0);
        require(r.n * (m+gap+4) == m * r.d, "benchmark rate");
        checksum = checksum * 31 + (uint64_t)(r.n + r.d);
    }
    return report_rate("elastic", start, count, checksum);
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--bench")) return bench();
    if (argc != 1) return EXIT_FAILURE;
    witness(4096, 1);
    witness(8192, 3);
    witness(0, 5);
    sweep();
    return 0;
}
