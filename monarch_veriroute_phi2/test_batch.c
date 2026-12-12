// SPDX-License-Identifier: Apache-2.0
/* Exercise the same C entry points as the offline replay without model data. */
#include <stdio.h>
#include "csrc/bench_bridge.c"

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "batch test line %d\n", __LINE__); \
    return 1; } } while (0)

int main(void) {
    enum { N = 32, D = 192 };
    float x[N*D], out[N*D], restored[N*D];
    uint8_t payload[N*112];
    double crest;
    for (unsigned i = 0; i < N*D; ++i)
        x[i] = (float)((int)((71*i)%127)-63)/16;
    CHECK(!mv_batch(x,out,N,D,MV_MONARCH,4,0,&crest,payload));
    CHECK(crest > 1 && crest <= sqrt(D));
    CHECK(!mv_restore(payload,restored,N));
    CHECK(!memcmp(out,restored,sizeof(out)));
    for (unsigned arm = MV_MONARCH; arm <= MV_PADDED; ++arm) {
        for (unsigned bits = 2; bits <= 8; bits *= 2) {
            CHECK(!mv_batch(x,out,N,D,arm,bits,0,&crest,NULL));
            double signal = 0, error = 0;
            for (unsigned i = 0; i < N*D; ++i) {
                signal += x[i]*x[i];
                error += (x[i]-out[i])*(x[i]-out[i]);
            }
            CHECK(error < signal/3 && error > 0);
        }
    }
    /* The second block cannot depend on the first block's predictor. */
    CHECK(!mv_batch(x,out,N,D,MV_MONARCH,3,16,NULL,NULL));
    CHECK(!mv_batch(x+16*D,restored,16,D,MV_MONARCH,3,16,NULL,NULL));
    CHECK(!memcmp(out+16*D,restored,16*D*sizeof(float)));
    CHECK(!mv_filter_blocks(x,out,N,D,16,MV_PHI2,8));
    CHECK(!mv_filter_blocks(x+16*D,restored,16,D,16,MV_PHI2,8));
    CHECK(!memcmp(out+16*D,restored,16*D*sizeof(float)));
    const double q[] = {1,1,1, 0,1,0}, k[] = {1e16,3,-1e16, 0,8,0};
    double logits[4];
    mv_logits(q,k,logits,2,2,3);
    CHECK(logits[0] == 0.375 && logits[1] == 1 && logits[2] == 0.375 && logits[3] == 1);
    puts("PASS packed rows, DPCM reset, frame blocks and scaled logits");
    return 0;
}
