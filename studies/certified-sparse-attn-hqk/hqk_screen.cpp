// CPU interval arithmetic and progressive refinement. Compile without fast-math.
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>
#include <limits>

namespace {
constexpr int B = 16;
constexpr double pad = 1e-7, guard = 1e-9;
constexpr double eps[] = {0.01, 0.005, 0.001};

// exp(x) for |x| <= 600. Reduce to |y| <= 0.14649, then square 12 times.
// Degree 12 Taylor with a relative allowance applied to the positive sums.
inline double series(double x) {
    double y = x / 4096, p = 1;
    for (int j = 12; j > 0; --j) p = 1 + (p * y) / j;
    for (int j = 0; j < 12; ++j) p *= p;
    return p;
}

// This is the only full K read in selection. It runs on a committed keep.
double witness(int b, const double* q, const double* k, int d, double pivot) {
    double sum = 0;
    for (int t = b*B; t < (b+1)*B; ++t) {
        double dot = 0;
        #pragma omp simd reduction(+:dot)
        for (int j = 0; j < d; ++j) dot += q[j] * k[t*d+j];
        double x = dot / std::sqrt(double(d)) - pad - pivot;
        if (x >= -600) sum += series(std::min(600., x));
    }
    return sum;
}
}

// No reference scores, values or true partition are available to this routine.
// The looser budgets stop earlier. Each suffix of the keep order stays unread
// until needed by a stricter budget.
extern "C" int screen(int g, int d, int m, const double* q, const double* k,
                      const double* pivots, const double* upper, unsigned char* drops, double* lb, double* spent) {
    std::vector<int> order(m-9);
    std::vector<double> cost(m), prefix(m-8);
    for (int h = 0; h < g; ++h) {
        double pivot = pivots[h];
        const double* query = q+h*d;
        for (int b = 0; b < m; ++b) {
            double sum = 0;
            for (int i = 0; i < B; ++i) {
                double x = upper[(h*m+b)*B+i] - pivot;
                if (!std::isfinite(x)) return 1;
                sum += x > 600 ? std::numeric_limits<double>::infinity()
                               : series(std::max(-600., x));
            }
            cost[b] = sum;
        }
        std::iota(order.begin(), order.end(), 1);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return cost[a] == cost[b] ? a < b : cost[a] < cost[b];
        });
        int n = int(order.size());
        for (int j = 0; j < n; ++j) prefix[j+1] = prefix[j] + cost[order[j]];
        double z = witness(0, query, k, d, pivot);
        for (int b = m-8; b < m; ++b) z += witness(b, query, k, d, pivot);
        for (int i = 0; i < 3; ++i) {
            while (n && prefix[n]*(1+guard) > eps[i]*(1-2*guard)*z)
                z += witness(order[--n], query, k, d, pivot);
            int a = i*g+h;
            if (!(z > 0 && std::isfinite(z))) return 2;
            lb[a] = z*(1-guard);
            spent[a] = prefix[n]*(1+guard);
            for (int j = 0; j < n; ++j) drops[a*m+order[j]] = 1;
        }
    }
    return 0;
}
