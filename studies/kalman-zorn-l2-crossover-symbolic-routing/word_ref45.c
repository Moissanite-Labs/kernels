/* CPU-only independent sequential reference. Each lane is one quaternion head.
   Inputs are the frozen token-local projections of the 24 individual letters.
   No targets, composition tables or label-dependent branching are available. */
#include <stdint.h>
enum { H=16, C=4, FEATURES=11 };

void word_terminal(int batch, int n, const uint8_t *ids,
                   const float *features, float *restrict out) {
    for (int b=0; b<batch; ++b) {
        float state[C][H] = {{0}}, p[H] = {0};
        for (int t=0; t<n; ++t) {
            int x = ids[b*n + t] + (t == 0 ? 0 : 24);
            const float (*f)[H] = (const float (*)[H])(features + x*FEATURES*H);
            for (int j=0; j<H; ++j) {
                const float a=f[0][j], i=f[1][j], k=f[2][j], l=f[3][j];
                const float rho=f[8][j], q=f[9][j], r=f[10][j];
                const float v=rho*rho*p[j]+q, beta=v/(v+r), alpha=rho*(r/(v+r));
                const float w=state[0][j], u=state[1][j], y=state[2][j], z=state[3][j];
                p[j]=r*beta;
                state[0][j]=alpha*(a*w-i*u-k*y-l*z)+beta*f[4][j];
                state[1][j]=alpha*(a*u+i*w+k*z-l*y)+beta*f[5][j];
                state[2][j]=alpha*(a*y-i*z+k*w+l*u)+beta*f[6][j];
                state[3][j]=alpha*(a*z+i*y-k*u+l*w)+beta*f[7][j];
            }
        }
        for (int j=0; j<H; ++j)
            for (int c=0; c<C; ++c)
                out[(b*H+j)*C+c] = state[c][j];
    }
}
