// SPDX-License-Identifier: Apache-2.0
/* Fixed-shape C ABI for the offline experiment. */
#include "monarch_dyadic_fwht.h"
#include "variational_phi2_kv.h"
#include "ozaki_exact_dot.h"

enum { MV_MAX_WIDTH = 1024, MV_MAX_D = 576 };

int mv_batch(const float *in, float *out, unsigned rows, unsigned d,
             unsigned kind, unsigned bits, unsigned predictor_period,
             double *crest, uint8_t *payload) {
    if (!in || !out || !rows || (d != 192 && d != 576) || kind > MV_PADDED ||
        (bits != 0 && bits != 2 && bits != 3 && bits != 4 && bits != 8)) return -1;
    unsigned n = mv_width(d,kind);
    unsigned stride = (n/16)*(1+2*bits);
    float signs[MV_MAX_D], row[MV_MAX_WIDTH], scratch[MV_MAX_WIDTH/16];
    float prediction[MV_MAX_D] = {0};
    uint8_t packed[MV_MAX_WIDTH/16*17];
    double sum = 0;
    mv_signs(signs,d,42);
    for (unsigned r = 0; r < rows; ++r) {
        if (predictor_period && r%predictor_period == 0)
            memset(prediction,0,sizeof(prediction));
        for (unsigned j = 0; j < d; ++j) row[j] = in[j]-prediction[j];
        if (mv_rotate(row,signs,d,64,kind,0)) return -1;
        if (crest) {
            double power = 0, peak = 0;
            for (unsigned j = 0; j < n; ++j) {
                double u = fabs(row[j]);
                power += u*u;
                if (u > peak) peak = u;
            }
            if (power) sum += peak*sqrt(n/power);
        }
        if (bits) {
            float scale;
            if (mv_pack(row,n,bits,packed,scratch,&scale)) return -1;
            if (payload) {
                memcpy(payload,&scale,sizeof(scale));
                memcpy(payload+sizeof(scale),packed,stride);
                payload += stride + sizeof(scale);
            }
            if (mv_unpack(packed,n,bits,scale,row) || mv_rotate(row,signs,d,64,kind,1))
                return -1;
            for (unsigned j = 0; j < d; ++j) {
                out[j] = prediction[j]+row[j];
                if (predictor_period) prediction[j] += 0.5f*row[j];
            }
        } else memcpy(out,row,n*sizeof(float));
        in += d;
        out += bits ? d : n;
    }
    if (crest) *crest = sum/rows;
    return 0;
}

int mv_restore(const uint8_t *payload, float *out, unsigned rows) {
    if (!payload || !out || !rows) return -1;
    float signs[192];
    mv_signs(signs,192,42);
    for (unsigned i = 0; i < rows; ++i) {
        float scale;
        memcpy(&scale,payload,sizeof(scale));
        if (mv_unpack(payload+sizeof(scale),192,4,scale,out) ||
            mv_rotate(out,signs,192,64,MV_MONARCH,1)) return -1;
        out += 192;
        payload += sizeof(scale)+12*9;
    }
    return 0;
}

int mv_filter_blocks(const float *in, float *out, unsigned rows, unsigned d,
                     unsigned block, unsigned mode, unsigned m) {
    if (!in || !out || !rows || !block || rows%block) return -1;
    for (unsigned r = 0; r < rows; r += block) {
        size_t off = (size_t)r*d;
        if (mv_smooth(in+off,out+off,block,d,2.0,mode,m,32)) return -1;
    }
    return 0;
}

/* Evaluate a matrix of logits with a single binary64 RTNE per dot.
 * Conversion of each FP32 operand to binary64 is exact. */
void mv_logits(const double *q, const double *k, double *out,
               unsigned nq, unsigned nk, unsigned d) {
    for (unsigned i = 0; i < nq; ++i)
        for (unsigned j = 0; j < nk; ++j)
            *out++ = ozaki_exact_dot(q+(size_t)i*d,k+(size_t)j*d,d)/8;
}

void mv_angles(double angle, int reduce, double *c, double *s) {
    if (reduce) mv_half_turn(angle,c,s);
    else mv_pade(angle,c,s);
}
