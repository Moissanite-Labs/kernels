// Copyright 2026 Clean-Room Inference Authors
// SPDX-License-Identifier: Apache-2.0
// Native C test driver for ASan + UBSan (-fno-sanitize-recover=all) verification of suffix_draft.c.

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct Dory2DraftEngine Dory2DraftEngine;

Dory2DraftEngine* dory2_draft_create(int32_t max_tokens, int32_t ptr_dim, int32_t ptr_window);
void dory2_draft_destroy(Dory2DraftEngine* eng);
void dory2_draft_reset(Dory2DraftEngine* eng);
int dory2_draft_step(
    Dory2DraftEngine* eng,
    int32_t tok,
    const float* q_vec,
    const float* k_raw_vec,
    int32_t draft_k,
    int32_t min_sam_len,
    int32_t shortlist_k,
    int32_t* out_draft_tokens,
    int32_t* out_draft_len,
    int32_t* out_sam_match_len,
    int32_t* out_sam_match_end,
    int32_t* out_shortlist_toks,
    float* out_shortlist_probs,
    int32_t* out_shortlist_len
);
int dory2_twcr_window_or_xor_flux(
    const uint64_t* bitplanes,
    int32_t n_frames,
    int32_t n_words,
    int32_t window,
    uint32_t* out_flux
);
double dory2_twcr_loop_xor_ratio(
    const uint64_t* plane_prev,
    const uint64_t* plane_cur,
    int32_t n_words,
    int32_t n_bits
);

static int brute_longest_suffix(const int32_t* toks, int32_t pos) {
    int best = 0;
    for (int32_t e = 0; e < pos; ++e) {
        int l = 0;
        while (l <= e && toks[e - l] == toks[pos - l]) {
            l++;
        }
        if (l > best) best = l;
    }
    return best;
}

int main(void) {
    Dory2DraftEngine* eng = dory2_draft_create(4096, 64, 128);
    if (!eng) {
        fprintf(stderr, "FAIL: dory2_draft_create\n");
        return 1;
    }

    // Stream with large vocab IDs (up to 131,071), periodic repeats, and random jumps
    const int32_t N = 512;
    int32_t toks[512];
    uint32_t rng = 0x12345678u;
    for (int32_t i = 0; i < N; ++i) {
        if (i >= 64 && i < 160) {
            toks[i] = toks[i - 32]; // exact repeating code block
        } else if (i >= 200 && i < 240) {
            toks[i] = 131000 + (i % 3); // periodic high-vocab motif
        } else {
            rng = rng * 1664525u + 1013904223u;
            toks[i] = (int32_t)((rng >> 16) % 12u);
        }
    }

    int32_t draft_toks[8], draft_len = 0, sam_len = 0, sam_end = -1;
    int32_t sl_toks[16], sl_len = 0;
    float sl_probs[16];

    for (int32_t i = 0; i < N; ++i) {
        int rc = dory2_draft_step(
            eng, toks[i], NULL, NULL, 4, 2, 8,
            draft_toks, &draft_len, &sam_len, &sam_end,
            sl_toks, sl_probs, &sl_len
        );
        if (rc != 0) {
            fprintf(stderr, "FAIL: dory2_draft_step rc=%d at i=%d\n", rc, i);
            return 2;
        }
        int expected_len = brute_longest_suffix(toks, i);
        if (sam_len != expected_len) {
            fprintf(stderr, "FAIL: SAM mismatch at i=%d: got=%d expected=%d\n", i, sam_len, expected_len);
            return 3;
        }
        if (sam_len > 0) {
            if (sam_end < 0 || sam_end >= i) {
                fprintf(stderr, "FAIL: invalid sam_end=%d at i=%d\n", sam_end, i);
                return 4;
            }
            for (int l = 0; l < sam_len; ++l) {
                if (toks[sam_end - l] != toks[i - l]) {
                    fprintf(stderr, "FAIL: suffix text mismatch at i=%d l=%d\n", i, l);
                    return 5;
                }
            }
        }
        if (sl_len > 0) {
            float psum = 0.0f;
            for (int s = 0; s < sl_len; ++s) {
                if (!(sl_probs[s] >= 0.0f && sl_probs[s] <= 1.0001f)) {
                    fprintf(stderr, "FAIL: bad shortlist prob %f\n", sl_probs[s]);
                    return 6;
                }
                psum += sl_probs[s];
            }
            if (psum > 1.01f) {
                fprintf(stderr, "FAIL: shortlist prob sum %f > 1.01\n", psum);
                return 7;
            }
        }
    }

    // Exercise reset + coupled hidden-state q_vec/k_raw_vec mode
    dory2_draft_reset(eng);
    float qv[64], kv[64];
    for (int t = 0; t < 32; ++t) {
        for (int d = 0; d < 64; ++d) {
            qv[d] = ((t + d) & 1) ? 0.125f : -0.125f;
            kv[d] = ((t * 3 + d) & 1) ? 0.125f : -0.125f;
        }
        int rc = dory2_draft_step(
            eng, 1000 + (t % 7), qv, kv, 4, 2, 8,
            draft_toks, &draft_len, &sam_len, &sam_end,
            sl_toks, sl_probs, &sl_len
        );
        if (rc != 0) {
            fprintf(stderr, "FAIL: coupled step rc=%d\n", rc);
            return 8;
        }
    }

    // Exercise TWCR-v1 C bitwise helpers (23 MLP layers x 96 tiles = 2208 bits -> 35 uint64 words)
    const int32_t n_frames = 32;
    const int32_t n_words = 35;
    uint64_t* planes = (uint64_t*)calloc((size_t)n_frames * (size_t)n_words, sizeof(uint64_t));
    uint32_t flux[32];
    for (int t = 0; t < n_frames; ++t) {
        for (int w = 0; w < n_words; ++w) {
            planes[t * n_words + w] = (t < 16) ? 0x0000FFFF0000FFFFULL : 0xFFFF0000FFFF0000ULL;
        }
    }
    if (dory2_twcr_window_or_xor_flux(planes, n_frames, n_words, 8, flux) != 0) {
        fprintf(stderr, "FAIL: twcr flux\n");
        return 9;
    }
    // At boundary t=16, every bit flipped across 35 * 64 = 2240 bits!
    if (flux[16] != 2240u || flux[8] != 0u || flux[24] != 0u) {
        fprintf(stderr, "FAIL: unexpected flux values f[8]=%u f[16]=%u f[24]=%u\n", flux[8], flux[16], flux[24]);
        return 10;
    }
    double r0 = dory2_twcr_loop_xor_ratio(planes, planes, n_words, 2208);
    double r1 = dory2_twcr_loop_xor_ratio(planes, planes + 16 * n_words, n_words, 2208);
    if (fabs(r0) > 1e-12 || fabs(r1 - (2240.0 / 2208.0)) > 1e-9) {
        fprintf(stderr, "FAIL: loop xor ratio r0=%f r1=%f\n", r0, r1);
        return 11;
    }

    free(planes);
    dory2_draft_destroy(eng);
    printf("ASAN_UBSAN_PASS: 512 exact SAM steps + coupled A4 + TWCR-v1 bitwise checks (0 errors, 0 leaks)\n");
    return 0;
}
