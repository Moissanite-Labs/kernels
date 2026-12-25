// Copyright 2026 Clean-Room Inference Authors
// SPDX-License-Identifier: Apache-2.0
//
// Clean-room <50 us CPU Draft Engine for Dory 2.0 4B:
//   1. Exact online SuffixAutomaton (O(1) amortized append, O(1) exact longest-suffix
//      recency query, arbitrary 32-bit token IDs up to vocab_size=131,072).
//   2. Daughter A4 (PostBlock-Shift-Ptr) non-recursive HalfShift-K structural pointer
//      (k_t = [k_{t-1}[:r/2], k_t[r/2:]], zero at t=0) + LogPower-Pos (+0.7 - 0.45 ln d)
//      + Tier-1 Top-K Shortlist merger.
//   3. TWCR-v1 relu^2 1-bit XOR+POPCNT piano-roll windowed flux & cross-loop delta.

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

// -----------------------------------------------------------------------------
// Fast SplitMix64 hash helpers
// -----------------------------------------------------------------------------
static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline uint32_t hash_state_tok(int32_t state, int32_t tok) {
    uint64_t k = ((uint64_t)(uint32_t)state << 32) | (uint64_t)(uint32_t)tok;
    return (uint32_t)splitmix64(k);
}

static uint32_t next_pow2_u32(uint32_t v) {
    if (v <= 16u) return 16u;
    v--;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return v + 1u;
}

// -----------------------------------------------------------------------------
// Exact Online SuffixAutomaton + Daughter A4 Shift-Ptr + Tier-1 Shortlist State
// -----------------------------------------------------------------------------
typedef struct {
    int32_t state;
    int32_t tok;
    int32_t target;
    int32_t next;
} SamEdge;

#define A4_MAX_DIM 128
#define TIER1_RING 64

typedef struct {
    // Token history
    int32_t max_tokens;
    int32_t stream_len;
    int32_t* tokens;

    // SuffixAutomaton arrays
    int32_t max_states;
    int32_t num_states;
    int32_t last_state;
    int32_t* st_len;
    int32_t* st_link;
    int32_t* st_first_pos;
    int32_t* st_recent_pos;
    int32_t* st_prev_pos;
    int32_t* st_head_edge;

    // Edge pool + open-addressed hash table (stores edge index, -1 = empty)
    int32_t max_edges;
    int32_t num_edges;
    SamEdge* edges;
    uint32_t ht_mask;
    uint32_t ht_cap;
    int32_t* ht_slots;

    // Cached exact longest-suffix match from most recent append
    int32_t last_match_len;
    int32_t last_match_end;

    // Daughter A4 (PostBlock-Shift-Ptr) ring buffer
    int32_t ptr_dim;        // even, <= A4_MAX_DIM (default 64)
    int32_t ptr_window;     // sliding history window (default 128)
    float inv_sqrt_dim;
    float ptr_temp;         // softmax temperature (default 0.25)
    float logpower_alpha;   // +0.7
    float logpower_beta;    // -0.45
    float* log_lut;         // precomputed log(d) for d in [1..ptr_window]
    float* k_ring;          // [ptr_window * ptr_dim] shifted keys k_j
    int32_t* pos_ring;      // [ptr_window] stream position j of each slot
    float prev_k_raw[A4_MAX_DIM];
    float cur_k_raw[A4_MAX_DIM];
    float cur_q[A4_MAX_DIM];
    float* scores_scratch;  // [ptr_window]

    // Tier-1 recent unigram frequency ring
    int32_t recent_ring[TIER1_RING];
    int32_t recent_count;
} Dory2DraftEngine;

static int32_t sam_find_edge(const Dory2DraftEngine* eng, int32_t state, int32_t tok) {
    uint32_t idx = hash_state_tok(state, tok) & eng->ht_mask;
    for (;;) {
        int32_t e = eng->ht_slots[idx];
        if (e == -1) {
            return -1;
        }
        if (eng->edges[e].state == state && eng->edges[e].tok == tok) {
            return e;
        }
        idx = (idx + 1u) & eng->ht_mask;
    }
}

static int sam_add_edge(Dory2DraftEngine* eng, int32_t state, int32_t tok, int32_t target) {
    if (eng->num_edges >= eng->max_edges) {
        return -1;
    }
    int32_t e = eng->num_edges++;
    eng->edges[e].state = state;
    eng->edges[e].tok = tok;
    eng->edges[e].target = target;
    eng->edges[e].next = eng->st_head_edge[state];
    eng->st_head_edge[state] = e;

    uint32_t idx = hash_state_tok(state, tok) & eng->ht_mask;
    while (eng->ht_slots[idx] != -1) {
        idx = (idx + 1u) & eng->ht_mask;
    }
    eng->ht_slots[idx] = e;
    return 0;
}

static void token_sketch_rademacher(int32_t tok, int32_t dim, float* out) {
    // Deterministic zero-VRAM unit-RMS Rademacher projection phi(tok) in {-1, +1}^dim.
    // Matches transformer RMSNorm scale so (q . k) / sqrt(dim) has exact match peak sqrt(dim)
    // and half-match peak sqrt(dim)/2, cleanly dominating LogPower-Pos (+0.7 - 0.45 ln d)
    // while letting LogPower-Pos break ambiguous-recency ties.
    uint64_t seed = splitmix64((uint64_t)(uint32_t)tok ^ 0x517cc1b727220a95ULL);
    int32_t i = 0;
    while (i < dim) {
        uint64_t bits = splitmix64(seed + (uint64_t)i);
        for (int b = 0; b < 64 && i < dim; ++b, ++i) {
            out[i] = ((bits >> b) & 1ULL) ? 1.0f : -1.0f;
        }
    }
}

Dory2DraftEngine* dory2_draft_create(int32_t max_tokens, int32_t ptr_dim, int32_t ptr_window) {
    if (max_tokens < 16 || max_tokens > (1 << 20)) return NULL;
    if (ptr_dim < 4 || ptr_dim > A4_MAX_DIM || (ptr_dim & 1) != 0) return NULL;
    if (ptr_window < 4 || ptr_window > 4096) return NULL;

    Dory2DraftEngine* eng = (Dory2DraftEngine*)calloc(1, sizeof(Dory2DraftEngine));
    if (!eng) return NULL;

    eng->max_tokens = max_tokens;
    eng->max_states = 2 * max_tokens + 4;
    eng->max_edges = 4 * max_tokens + 16;
    eng->ht_cap = next_pow2_u32((uint32_t)(eng->max_edges * 2));
    eng->ht_mask = eng->ht_cap - 1u;

    eng->ptr_dim = ptr_dim;
    eng->ptr_window = ptr_window;
    eng->inv_sqrt_dim = 1.0f / sqrtf((float)ptr_dim);
    eng->ptr_temp = 1.0f;
    eng->logpower_alpha = 0.7f;
    eng->logpower_beta = -0.45f;

    eng->tokens = (int32_t*)malloc((size_t)max_tokens * sizeof(int32_t));
    eng->st_len = (int32_t*)malloc((size_t)eng->max_states * sizeof(int32_t));
    eng->st_link = (int32_t*)malloc((size_t)eng->max_states * sizeof(int32_t));
    eng->st_first_pos = (int32_t*)malloc((size_t)eng->max_states * sizeof(int32_t));
    eng->st_recent_pos = (int32_t*)malloc((size_t)eng->max_states * sizeof(int32_t));
    eng->st_prev_pos = (int32_t*)malloc((size_t)eng->max_states * sizeof(int32_t));
    eng->st_head_edge = (int32_t*)malloc((size_t)eng->max_states * sizeof(int32_t));
    eng->edges = (SamEdge*)malloc((size_t)eng->max_edges * sizeof(SamEdge));
    eng->ht_slots = (int32_t*)malloc((size_t)eng->ht_cap * sizeof(int32_t));
    eng->log_lut = (float*)malloc((size_t)(ptr_window + 2) * sizeof(float));
    eng->k_ring = (float*)calloc((size_t)ptr_window * (size_t)ptr_dim, sizeof(float));
    eng->pos_ring = (int32_t*)malloc((size_t)ptr_window * sizeof(int32_t));
    eng->scores_scratch = (float*)malloc((size_t)ptr_window * sizeof(float));

    if (!eng->tokens || !eng->st_len || !eng->st_link || !eng->st_first_pos ||
        !eng->st_recent_pos || !eng->st_prev_pos || !eng->st_head_edge ||
        !eng->edges || !eng->ht_slots || !eng->log_lut || !eng->k_ring ||
        !eng->pos_ring || !eng->scores_scratch) {
        free(eng->tokens);
        free(eng->st_len);
        free(eng->st_link);
        free(eng->st_first_pos);
        free(eng->st_recent_pos);
        free(eng->st_prev_pos);
        free(eng->st_head_edge);
        free(eng->edges);
        free(eng->ht_slots);
        free(eng->log_lut);
        free(eng->k_ring);
        free(eng->pos_ring);
        free(eng->scores_scratch);
        free(eng);
        return NULL;
    }

    eng->log_lut[0] = 0.0f;
    for (int32_t d = 1; d <= ptr_window + 1; ++d) {
        eng->log_lut[d] = logf((float)d);
    }

    // Initialize empty state
    memset(eng->ht_slots, -1, (size_t)eng->ht_cap * sizeof(int32_t));
    memset(eng->pos_ring, -1, (size_t)ptr_window * sizeof(int32_t));
    eng->num_states = 1;
    eng->last_state = 0;
    eng->st_len[0] = 0;
    eng->st_link[0] = -1;
    eng->st_first_pos[0] = -1;
    eng->st_recent_pos[0] = -1;
    eng->st_prev_pos[0] = -1;
    eng->st_head_edge[0] = -1;
    eng->last_match_len = 0;
    eng->last_match_end = -1;
    return eng;
}

void dory2_draft_destroy(Dory2DraftEngine* eng) {
    if (!eng) return;
    free(eng->tokens);
    free(eng->st_len);
    free(eng->st_link);
    free(eng->st_first_pos);
    free(eng->st_recent_pos);
    free(eng->st_prev_pos);
    free(eng->st_head_edge);
    free(eng->edges);
    free(eng->ht_slots);
    free(eng->log_lut);
    free(eng->k_ring);
    free(eng->pos_ring);
    free(eng->scores_scratch);
    free(eng);
}

void dory2_draft_reset(Dory2DraftEngine* eng) {
    if (!eng) return;
    eng->stream_len = 0;
    eng->num_states = 1;
    eng->num_edges = 0;
    eng->last_state = 0;
    eng->st_len[0] = 0;
    eng->st_link[0] = -1;
    eng->st_first_pos[0] = -1;
    eng->st_recent_pos[0] = -1;
    eng->st_prev_pos[0] = -1;
    eng->st_head_edge[0] = -1;
    memset(eng->ht_slots, -1, (size_t)eng->ht_cap * sizeof(int32_t));
    memset(eng->pos_ring, -1, (size_t)eng->ptr_window * sizeof(int32_t));
    memset(eng->prev_k_raw, 0, sizeof(eng->prev_k_raw));
    memset(eng->cur_k_raw, 0, sizeof(eng->cur_k_raw));
    memset(eng->cur_q, 0, sizeof(eng->cur_q));
    eng->last_match_len = 0;
    eng->last_match_end = -1;
    eng->recent_count = 0;
}

// Append one token (and optional Daughter A4 q_vec / k_raw_vec of length ptr_dim).
// If q_vec or k_raw_vec is NULL, uses deterministic zero-VRAM Rademacher token sketch.
// Returns 0 on success, negative error code on capacity overflow / invalid input.
int dory2_draft_append(
    Dory2DraftEngine* eng,
    int32_t tok,
    const float* q_vec,
    const float* k_raw_vec
) {
    if (!eng) return -1;
    if (eng->stream_len >= eng->max_tokens) return -2;
    if (eng->num_states + 2 >= eng->max_states) return -3;

    const int32_t pos = eng->stream_len++;
    eng->tokens[pos] = tok;
    eng->recent_ring[pos % TIER1_RING] = tok;
    if (eng->recent_count < TIER1_RING) {
        eng->recent_count++;
    }

    // 1. Online SuffixAutomaton O(1) amortized append
    const int32_t cur = eng->num_states++;
    eng->st_len[cur] = eng->st_len[eng->last_state] + 1;
    eng->st_link[cur] = 0;
    eng->st_first_pos[cur] = pos;
    eng->st_recent_pos[cur] = pos;
    eng->st_prev_pos[cur] = -1;
    eng->st_head_edge[cur] = -1;

    int32_t p = eng->last_state;
    int32_t e = -1;
    while (p != -1 && (e = sam_find_edge(eng, p, tok)) == -1) {
        if (sam_add_edge(eng, p, tok, cur) != 0) return -4;
        p = eng->st_link[p];
    }

    int32_t link_target = 0;
    if (p == -1) {
        link_target = 0;
    } else {
        const int32_t q = eng->edges[e].target;
        if (eng->st_len[p] + 1 == eng->st_len[q]) {
            link_target = q;
        } else {
            const int32_t clone = eng->num_states++;
            eng->st_len[clone] = eng->st_len[p] + 1;
            eng->st_link[clone] = eng->st_link[q];
            eng->st_first_pos[clone] = eng->st_first_pos[q];
            eng->st_recent_pos[clone] = eng->st_recent_pos[q];
            eng->st_prev_pos[clone] = eng->st_prev_pos[q];
            eng->st_head_edge[clone] = -1;

            // Clone outgoing edges of q (only deg(q) edges)
            for (int32_t qe = eng->st_head_edge[q]; qe != -1; qe = eng->edges[qe].next) {
                if (sam_add_edge(eng, clone, eng->edges[qe].tok, eng->edges[qe].target) != 0) {
                    return -5;
                }
            }
            while (p != -1) {
                int32_t pe = sam_find_edge(eng, p, tok);
                if (pe == -1 || eng->edges[pe].target != q) break;
                eng->edges[pe].target = clone;
                p = eng->st_link[p];
            }
            eng->st_link[q] = clone;
            link_target = clone;
        }
    }

    eng->st_link[cur] = link_target;
    eng->last_state = cur;

    // Exact longest previously-occurring suffix of tokens[0..pos] is state link_target!
    if (link_target > 0) {
        int32_t match_end = eng->st_recent_pos[link_target];
        if (match_end < 0 || match_end >= pos) {
            match_end = eng->st_first_pos[link_target];
        }
        eng->last_match_len = eng->st_len[link_target];
        eng->last_match_end = match_end;
        // Update recency on link_target now that prior match_end has been captured
        eng->st_prev_pos[link_target] = eng->st_recent_pos[link_target];
        eng->st_recent_pos[link_target] = pos;
    } else {
        eng->last_match_len = 0;
        eng->last_match_end = -1;
    }

    // 2. Daughter A4 (PostBlock-Shift-Ptr) non-recursive HalfShift-K update:
    //    k_t = [k_{t-1}^{raw}[:r/2], k_t^{raw}[r/2:]]  (0 for first half at t=0)
    const int32_t r = eng->ptr_dim;
    const int32_t half = r >> 1;

    if (k_raw_vec != NULL) {
        memcpy(eng->cur_k_raw, k_raw_vec, (size_t)r * sizeof(float));
    } else {
        token_sketch_rademacher(tok, r, eng->cur_k_raw);
    }

    const int32_t slot = pos % eng->ptr_window;
    float* k_dst = eng->k_ring + (size_t)slot * (size_t)r;
    if (pos == 0) {
        memset(k_dst, 0, (size_t)half * sizeof(float));
    } else {
        memcpy(k_dst, eng->prev_k_raw, (size_t)half * sizeof(float));
    }
    memcpy(k_dst + half, eng->cur_k_raw + half, (size_t)half * sizeof(float));
    eng->pos_ring[slot] = pos;

    if (q_vec != NULL) {
        memcpy(eng->cur_q, q_vec, (size_t)r * sizeof(float));
    } else {
        // Zero-VRAM shifted query matches (tok_{t-1}, tok_t) against k_j = (tok_{j-1}, tok_j)
        memcpy(eng->cur_q, k_dst, (size_t)r * sizeof(float));
    }
    memcpy(eng->prev_k_raw, eng->cur_k_raw, (size_t)r * sizeof(float));
    return 0;
}

// Query combined SuffixAutomaton + Daughter A4 Shift-Ptr + Tier-1 Shortlist proposal.
// Outputs:
//   - out_draft_tokens[0..draft_k-1]: proposed next draft tokens
//   - out_draft_len: number of valid proposed tokens (0..draft_k)
//   - out_sam_match_len: exact SAM longest suffix match length
//   - out_sam_match_end: exact SAM matched prior end position (-1 if none)
//   - out_shortlist_toks[0..shortlist_k-1], out_shortlist_probs[0..shortlist_k-1]
//   - out_shortlist_len: number of populated shortlist entries
int dory2_draft_propose(
    Dory2DraftEngine* eng,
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
) {
    if (!eng || !out_draft_len || !out_sam_match_len || !out_sam_match_end || !out_shortlist_len) {
        return -1;
    }
    if (draft_k < 0 || shortlist_k < 0 || shortlist_k > 32) {
        return -2;
    }

    const int32_t pos = eng->stream_len - 1;
    *out_sam_match_len = eng->last_match_len;
    *out_sam_match_end = eng->last_match_end;

    // Candidate shortlist accumulator (max 32 unique tokens)
    int32_t cand_tok[32];
    float cand_prob[32];
    int32_t n_cand = 0;

    // 1. Daughter A4 (PostBlock-Shift-Ptr + LogPower-Pos) pointer distribution over window
    const int32_t r = eng->ptr_dim;
    const int32_t win = eng->ptr_window;
    const int32_t max_hist = (pos > 0) ? ((pos < win) ? pos : win) : 0;

    if (max_hist > 0 && shortlist_k > 0) {
        float max_s = -1e30f;
        const float inv_t = 1.0f / eng->ptr_temp;
        const float* q = eng->cur_q;
        int32_t valid_n = 0;

        // History positions j in [pos - max_hist .. pos - 1]
        const int32_t j_start = pos - max_hist;
        for (int32_t j = j_start; j < pos; ++j) {
            const int32_t slot = j % win;
            if (eng->pos_ring[slot] != j) continue;
            const float* kj = eng->k_ring + (size_t)slot * (size_t)r;
            float dot = 0.0f;
            for (int32_t d = 0; d < r; ++d) {
                dot += q[d] * kj[d];
            }
            const int32_t lag = pos - j;
            const float bias = eng->logpower_alpha + eng->logpower_beta * eng->log_lut[lag];
            const float s = (dot * eng->inv_sqrt_dim + bias) * inv_t;
            eng->scores_scratch[valid_n++] = s;
            if (s > max_s) max_s = s;
        }

        float sum_exp = 0.0f;
        for (int32_t i = 0; i < valid_n; ++i) {
            float e = expf(eng->scores_scratch[i] - max_s);
            eng->scores_scratch[i] = e;
            sum_exp += e;
        }

        if (sum_exp > 0.0f) {
            const float inv_sum = 1.0f / sum_exp;
            int32_t vi = 0;
            for (int32_t j = j_start; j < pos; ++j) {
                const int32_t slot = j % win;
                if (eng->pos_ring[slot] != j) continue;
                const float prob = eng->scores_scratch[vi++] * inv_sum;
                if (prob < 1e-4f) continue;
                const int32_t next_tok = eng->tokens[j + 1];
                int32_t found = -1;
                for (int32_t c = 0; c < n_cand; ++c) {
                    if (cand_tok[c] == next_tok) {
                        found = c;
                        break;
                    }
                }
                if (found >= 0) {
                    cand_prob[found] += prob;
                } else if (n_cand < 32) {
                    cand_tok[n_cand] = next_tok;
                    cand_prob[n_cand] = prob;
                    n_cand++;
                } else {
                    // Replace smallest candidate if larger
                    int32_t min_i = 0;
                    for (int32_t c = 1; c < 32; ++c) {
                        if (cand_prob[c] < cand_prob[min_i]) min_i = c;
                    }
                    if (prob > cand_prob[min_i]) {
                        cand_tok[min_i] = next_tok;
                        cand_prob[min_i] = prob;
                    }
                }
            }
        }
    }

    // 2. Exact SuffixAutomaton continuation proposal + boost in Tier-1 shortlist
    int32_t dlen = 0;
    if (eng->last_match_len >= min_sam_len && eng->last_match_end >= 0 && eng->last_match_end < pos) {
        const int32_t period = pos - eng->last_match_end;
        for (int32_t s = 0; s < draft_k; ++s) {
            const int32_t idx = eng->last_match_end + 1 + (s % period);
            if (idx <= pos && out_draft_tokens != NULL) {
                out_draft_tokens[dlen++] = eng->tokens[idx];
            }
        }
        // Blend exact SAM top continuation into shortlist with confidence weight by match length
        if (dlen > 0 && shortlist_k > 0) {
            const int32_t sam_tok = out_draft_tokens[0];
            const float sam_w = 1.0f - expf(-0.5f * (float)eng->last_match_len);
            // Scale existing A4 probabilities by (1 - sam_w)
            for (int32_t c = 0; c < n_cand; ++c) {
                cand_prob[c] *= (1.0f - sam_w);
            }
            int32_t found = -1;
            for (int32_t c = 0; c < n_cand; ++c) {
                if (cand_tok[c] == sam_tok) {
                    found = c;
                    break;
                }
            }
            if (found >= 0) {
                cand_prob[found] += sam_w;
            } else if (n_cand < 32) {
                cand_tok[n_cand] = sam_tok;
                cand_prob[n_cand] = sam_w;
                n_cand++;
            } else {
                int32_t min_i = 0;
                for (int32_t c = 1; c < 32; ++c) {
                    if (cand_prob[c] < cand_prob[min_i]) min_i = c;
                }
                cand_tok[min_i] = sam_tok;
                cand_prob[min_i] = sam_w;
            }
        }
    }

    // Sort shortlist candidates descending by probability (small N <= 32, insertion sort)
    for (int32_t i = 1; i < n_cand; ++i) {
        int32_t tk = cand_tok[i];
        float pr = cand_prob[i];
        int32_t j = i - 1;
        while (j >= 0 && (cand_prob[j] < pr || (cand_prob[j] == pr && cand_tok[j] > tk))) {
            cand_tok[j + 1] = cand_tok[j];
            cand_prob[j + 1] = cand_prob[j];
            j--;
        }
        cand_tok[j + 1] = tk;
        cand_prob[j + 1] = pr;
    }

    // Fallback: if SAM had no match >= min_sam_len, propose top Daughter A4 pointer token
    if (dlen == 0 && draft_k > 0 && n_cand > 0 && out_draft_tokens != NULL) {
        out_draft_tokens[0] = cand_tok[0];
        dlen = 1;
    }

    const int32_t out_k = (n_cand < shortlist_k) ? n_cand : shortlist_k;
    if (out_shortlist_toks != NULL && out_shortlist_probs != NULL) {
        for (int32_t i = 0; i < out_k; ++i) {
            out_shortlist_toks[i] = cand_tok[i];
            out_shortlist_probs[i] = cand_prob[i];
        }
    }
    *out_draft_len = dlen;
    *out_shortlist_len = out_k;
    return 0;
}

// Combined append + propose in ONE FFI boundary crossing (minimizes ctypes overhead).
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
) {
    int rc = dory2_draft_append(eng, tok, q_vec, k_raw_vec);
    if (rc != 0) return rc;
    return dory2_draft_propose(
        eng, draft_k, min_sam_len, shortlist_k,
        out_draft_tokens, out_draft_len,
        out_sam_match_len, out_sam_match_end,
        out_shortlist_toks, out_shortlist_probs, out_shortlist_len
    );
}

// -----------------------------------------------------------------------------
// TWCR-v1 Bitwise XOR + POPCNT Piano-Roll Accelerators (23 relu^2 MLP layers)
// -----------------------------------------------------------------------------
int dory2_twcr_window_or_xor_flux(
    const uint64_t* bitplanes, // [n_frames, n_words]
    int32_t n_frames,
    int32_t n_words,
    int32_t window,
    uint32_t* out_flux         // [n_frames]
) {
    if (!bitplanes || !out_flux || n_frames <= 0 || n_words <= 0 || window <= 0) {
        return -1;
    }
    uint64_t* env_a = (uint64_t*)malloc((size_t)n_words * sizeof(uint64_t));
    uint64_t* env_b = (uint64_t*)malloc((size_t)n_words * sizeof(uint64_t));
    if (!env_a || !env_b) {
        free(env_a);
        free(env_b);
        return -2;
    }
    for (int32_t t = 0; t < n_frames; ++t) {
        if (t < window || t + window > n_frames) {
            out_flux[t] = 0u;
            continue;
        }
        memset(env_a, 0, (size_t)n_words * sizeof(uint64_t));
        memset(env_b, 0, (size_t)n_words * sizeof(uint64_t));
        for (int32_t u = 0; u < window; ++u) {
            const uint64_t* p_prev = bitplanes + (size_t)(t - window + u) * (size_t)n_words;
            const uint64_t* p_cur = bitplanes + (size_t)(t + u) * (size_t)n_words;
            for (int32_t w = 0; w < n_words; ++w) {
                env_a[w] |= p_prev[w];
                env_b[w] |= p_cur[w];
            }
        }
        uint32_t flux = 0u;
        for (int32_t w = 0; w < n_words; ++w) {
            flux += (uint32_t)__builtin_popcountll(env_a[w] ^ env_b[w]);
        }
        out_flux[t] = flux;
    }
    free(env_a);
    free(env_b);
    return 0;
}

double dory2_twcr_loop_xor_ratio(
    const uint64_t* plane_prev,
    const uint64_t* plane_cur,
    int32_t n_words,
    int32_t n_bits
) {
    if (!plane_prev || !plane_cur || n_words <= 0 || n_bits <= 0) {
        return -1.0;
    }
    uint64_t diff = 0ULL;
    for (int32_t w = 0; w < n_words; ++w) {
        diff += (uint64_t)__builtin_popcountll(plane_prev[w] ^ plane_cur[w]);
    }
    return (double)diff / (double)n_bits;
}

int dory2_draft_abi_version(void) {
    return 100;
}

#ifdef __cplusplus
}
#endif
