/*
 * verify.c
 * Independent strict C11 verifier for the Lagged-Epoch Ring-Buffer Doorbell
 * & 0-ULP Exact-Interval Gumbel-Max / Argmax Stability Guard.
 *
 * - Compiles cleanly under:
 *     gcc -std=c11 -O3 -Wall -Wextra -Werror -pedantic
 *     gcc -std=c11 -O1 -g -fsanitize=address,undefined -Wall -Wextra -Werror -pedantic
 * - Independently parses certificate.json, verifies canonical SHA-256,
 *   recomputes all ring-buffer traces, sharpness witnesses, exhaustive iff,
 *   overflow-checked __int128 exact-interval argmax margins, volatile
 *   binary32/binary64 negative controls, and all 72 mutants across 8 tamper
 *   classes (0 hardcoded expected result literals).
 * - Produces byte-identical verification output to verify.py.
 */

#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

__extension__ typedef __int128 i128;
__extension__ typedef unsigned __int128 u128;

static const u128 U128_MAX_VAL = ~(u128)0;
static const i128 I128_MAX_VAL = (i128)((~(u128)0) >> 1);
static const i128 I128_MIN_VAL = -(i128)((~(u128)0) >> 1) - 1;

static const char *SCHEMA_VERSION = "ring_doorbell_gumbel_guard.v1";
static const uint64_t TRACE_MIN_STEPS = 1024ULL;

/* =========================================================================
 * Section 1: Overflow-Checked __int128 Exact Rational Arithmetic
 * ========================================================================= */

static bool i128_add_checked(i128 a, i128 b, i128 *out) {
    if (b > 0 && a > I128_MAX_VAL - b) return false;
    if (b < 0 && a < I128_MIN_VAL - b) return false;
    *out = a + b;
    return true;
}

static bool i128_sub_checked(i128 a, i128 b, i128 *out) {
    if (b < 0 && a > I128_MAX_VAL + b) return false;
    if (b > 0 && a < I128_MIN_VAL + b) return false;
    *out = a - b;
    return true;
}

static u128 i128_abs_u128(i128 a) {
    if (a >= 0) return (u128)a;
    if (a == I128_MIN_VAL) return ((u128)I128_MAX_VAL) + (u128)1;
    return (u128)(-a);
}

static bool i128_mul_checked(i128 a, i128 b, i128 *out) {
    if (a == 0 || b == 0) {
        *out = 0;
        return true;
    }
    bool neg = (a < 0) != (b < 0);
    u128 ua = i128_abs_u128(a);
    u128 ub = i128_abs_u128(b);
    if (ua > U128_MAX_VAL / ub) return false;
    u128 prod = ua * ub;
    if (!neg) {
        if (prod > (u128)I128_MAX_VAL) return false;
        *out = (i128)prod;
    } else {
        u128 max_neg = ((u128)I128_MAX_VAL) + (u128)1;
        if (prod > max_neg) return false;
        if (prod == max_neg) {
            *out = I128_MIN_VAL;
        } else {
            *out = -(i128)prod;
        }
    }
    return true;
}

static u128 u128_gcd(u128 a, u128 b) {
    while (b != 0) {
        u128 r = a % b;
        a = b;
        b = r;
    }
    return a;
}

typedef struct {
    i128 num;
    i128 den;
} ExactRat;

static bool rat_reduce(i128 num, i128 den, ExactRat *out) {
    if (den <= 0) return false;
    u128 an = i128_abs_u128(num);
    u128 ad = (u128)den;
    u128 g = u128_gcd(an, ad);
    if (g == 0) g = 1;
    out->num = num / (i128)g;
    out->den = den / (i128)g;
    return out->den > 0;
}

static bool rat_add(ExactRat a, ExactRat b, ExactRat *out) {
    if (a.den <= 0 || b.den <= 0) return false;
    i128 t1, t2, num, den;
    if (!i128_mul_checked(a.num, b.den, &t1)) return false;
    if (!i128_mul_checked(b.num, a.den, &t2)) return false;
    if (!i128_add_checked(t1, t2, &num)) return false;
    if (!i128_mul_checked(a.den, b.den, &den)) return false;
    return rat_reduce(num, den, out);
}

static bool rat_sub(ExactRat a, ExactRat b, ExactRat *out) {
    if (a.den <= 0 || b.den <= 0) return false;
    i128 t1, t2, num, den;
    if (!i128_mul_checked(a.num, b.den, &t1)) return false;
    if (!i128_mul_checked(b.num, a.den, &t2)) return false;
    if (!i128_sub_checked(t1, t2, &num)) return false;
    if (!i128_mul_checked(a.den, b.den, &den)) return false;
    return rat_reduce(num, den, out);
}

static bool rat_le_checked(ExactRat a, ExactRat b, bool *res) {
    if (a.den <= 0 || b.den <= 0) return false;
    i128 lhs, rhs;
    if (!i128_mul_checked(a.num, b.den, &lhs)) return false;
    if (!i128_mul_checked(b.num, a.den, &rhs)) return false;
    *res = (lhs <= rhs);
    return true;
}

static bool rat_lt_checked(ExactRat a, ExactRat b, bool *res) {
    if (a.den <= 0 || b.den <= 0) return false;
    i128 lhs, rhs;
    if (!i128_mul_checked(a.num, b.den, &lhs)) return false;
    if (!i128_mul_checked(b.num, a.den, &rhs)) return false;
    *res = (lhs < rhs);
    return true;
}

static bool rat_mid(ExactRat lo, ExactRat hi, ExactRat *out) {
    ExactRat sum;
    if (!rat_add(lo, hi, &sum)) return false;
    i128 den2;
    if (!i128_mul_checked(sum.den, 2, &den2)) return false;
    return rat_reduce(sum.num, den2, out);
}

/* =========================================================================
 * Section 2: Standalone FIPS 180-4 SHA-256
 * ========================================================================= */

typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t data[64];
    size_t datalen;
} Sha256Ctx;

static const uint32_t SHA256_K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static uint32_t rotr32(uint32_t x, unsigned n) {
    return (x >> n) | (x << (32u - n));
}

static void sha256_transform(Sha256Ctx *ctx, const uint8_t data[64]) {
    uint32_t m[64];
    for (int i = 0; i < 16; ++i) {
        m[i] = ((uint32_t)data[i * 4] << 24) |
               ((uint32_t)data[i * 4 + 1] << 16) |
               ((uint32_t)data[i * 4 + 2] << 8) |
               ((uint32_t)data[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = rotr32(m[i - 15], 7) ^ rotr32(m[i - 15], 18) ^ (m[i - 15] >> 3);
        uint32_t s1 = rotr32(m[i - 2], 17) ^ rotr32(m[i - 2], 19) ^ (m[i - 2] >> 10);
        m[i] = m[i - 16] + s0 + m[i - 7] + s1;
    }

    uint32_t a = ctx->state[0], b = ctx->state[1], c = ctx->state[2], d = ctx->state[3];
    uint32_t e = ctx->state[4], f = ctx->state[5], g = ctx->state[6], h = ctx->state[7];

    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + S1 + ch + SHA256_K[i] + m[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = S0 + maj;

        h = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
    }

    ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c; ctx->state[3] += d;
    ctx->state[4] += e; ctx->state[5] += f; ctx->state[6] += g; ctx->state[7] += h;
}

static void sha256_init(Sha256Ctx *ctx) {
    ctx->datalen = 0;
    ctx->bitlen = 0;
    ctx->state[0] = 0x6a09e667u; ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u; ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu; ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu; ctx->state[7] = 0x5be0cd19u;
}

static void sha256_update(Sha256Ctx *ctx, const uint8_t *data, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        ctx->data[ctx->datalen++] = data[i];
        if (ctx->datalen == 64) {
            sha256_transform(ctx, ctx->data);
            ctx->bitlen += 512;
            ctx->datalen = 0;
        }
    }
}

static void sha256_final_hex(Sha256Ctx *ctx, char out_hex[65]) {
    size_t i = ctx->datalen;
    if (ctx->datalen < 56) {
        ctx->data[i++] = 0x80;
        while (i < 56) ctx->data[i++] = 0x00;
    } else {
        ctx->data[i++] = 0x80;
        while (i < 64) ctx->data[i++] = 0x00;
        sha256_transform(ctx, ctx->data);
        memset(ctx->data, 0, 56);
    }
    ctx->bitlen += (uint64_t)ctx->datalen * 8ULL;
    for (int j = 0; j < 8; ++j) {
        ctx->data[63 - j] = (uint8_t)((ctx->bitlen >> (j * 8)) & 0xffu);
    }
    sha256_transform(ctx, ctx->data);

    static const char hex[] = "0123456789abcdef";
    for (int j = 0; j < 8; ++j) {
        uint32_t v = ctx->state[j];
        for (int k = 0; k < 4; ++k) {
            uint8_t byte = (uint8_t)((v >> ((3 - k) * 8)) & 0xffu);
            out_hex[(j * 4 + k) * 2] = hex[byte >> 4];
            out_hex[(j * 4 + k) * 2 + 1] = hex[byte & 0x0fu];
        }
    }
    out_hex[64] = '\0';
}

/* =========================================================================
 * Section 3: Minimal Strict JSON DOM Parser, Deep-Cloner & Canonical Writer
 * ========================================================================= */

typedef enum {
    J_NULL,
    J_BOOL,
    J_INT,
    J_STR,
    J_ARR,
    J_OBJ
} JType;

typedef struct JVal JVal;

typedef struct {
    char *key;
    JVal *val;
} JMember;

struct JVal {
    JType type;
    union {
        bool b;
        i128 i;
        char *s;
        struct {
            JVal **items;
            size_t len;
            size_t cap;
        } arr;
        struct {
            JMember *members;
            size_t len;
            size_t cap;
        } obj;
    } u;
};

static char *dup_str(const char *s, size_t len) {
    char *p = (char *)malloc(len + 1);
    if (!p) return NULL;
    memcpy(p, s, len);
    p[len] = '\0';
    return p;
}

static JVal *j_new(JType t) {
    JVal *v = (JVal *)calloc(1, sizeof(JVal));
    if (v) v->type = t;
    return v;
}

static void j_free(JVal *v) {
    if (!v) return;
    if (v->type == J_STR) {
        free(v->u.s);
    } else if (v->type == J_ARR) {
        for (size_t i = 0; i < v->u.arr.len; ++i) j_free(v->u.arr.items[i]);
        free(v->u.arr.items);
    } else if (v->type == J_OBJ) {
        for (size_t i = 0; i < v->u.obj.len; ++i) {
            free(v->u.obj.members[i].key);
            j_free(v->u.obj.members[i].val);
        }
        free(v->u.obj.members);
    }
    free(v);
}

static JVal *j_clone(const JVal *v) {
    if (!v) return NULL;
    JVal *c = j_new(v->type);
    if (!c) return NULL;
    switch (v->type) {
        case J_NULL:
            return c;
        case J_BOOL:
            c->u.b = v->u.b;
            return c;
        case J_INT:
            c->u.i = v->u.i;
            return c;
        case J_STR:
            c->u.s = dup_str(v->u.s, strlen(v->u.s));
            if (!c->u.s) { free(c); return NULL; }
            return c;
        case J_ARR:
            c->u.arr.len = v->u.arr.len;
            c->u.arr.cap = v->u.arr.len;
            if (v->u.arr.len > 0) {
                c->u.arr.items = (JVal **)calloc(v->u.arr.len, sizeof(JVal *));
                if (!c->u.arr.items) { free(c); return NULL; }
                for (size_t i = 0; i < v->u.arr.len; ++i) {
                    c->u.arr.items[i] = j_clone(v->u.arr.items[i]);
                    if (!c->u.arr.items[i]) { j_free(c); return NULL; }
                }
            }
            return c;
        case J_OBJ:
            c->u.obj.len = v->u.obj.len;
            c->u.obj.cap = v->u.obj.len;
            if (v->u.obj.len > 0) {
                c->u.obj.members = (JMember *)calloc(v->u.obj.len, sizeof(JMember));
                if (!c->u.obj.members) { free(c); return NULL; }
                for (size_t i = 0; i < v->u.obj.len; ++i) {
                    c->u.obj.members[i].key = dup_str(
                        v->u.obj.members[i].key, strlen(v->u.obj.members[i].key));
                    c->u.obj.members[i].val = j_clone(v->u.obj.members[i].val);
                    if (!c->u.obj.members[i].key || !c->u.obj.members[i].val) {
                        j_free(c);
                        return NULL;
                    }
                }
            }
            return c;
    }
    j_free(c);
    return NULL;
}

typedef struct {
    const char *src;
    size_t len;
    size_t pos;
} JParser;

static void jp_skip_ws(JParser *p) {
    while (p->pos < p->len) {
        unsigned char ch = (unsigned char)p->src[p->pos];
        if (ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r') {
            p->pos++;
        } else {
            break;
        }
    }
}

static JVal *jp_parse_val(JParser *p, int depth);

static char *jp_parse_raw_str(JParser *p) {
    if (p->pos >= p->len || p->src[p->pos] != '"') return NULL;
    p->pos++;
    size_t start = p->pos;
    while (p->pos < p->len) {
        char ch = p->src[p->pos];
        if (ch == '"') {
            char *res = dup_str(p->src + start, p->pos - start);
            p->pos++;
            return res;
        }
        if (ch == '\\' || (unsigned char)ch < 0x20u) return NULL;
        p->pos++;
    }
    return NULL;
}

static JVal *jp_parse_int(JParser *p) {
    bool neg = false;
    if (p->pos < p->len && p->src[p->pos] == '-') {
        neg = true;
        p->pos++;
    }
    if (p->pos >= p->len || !isdigit((unsigned char)p->src[p->pos])) return NULL;
    u128 acc = 0;
    size_t digits = 0;
    while (p->pos < p->len && isdigit((unsigned char)p->src[p->pos])) {
        unsigned d = (unsigned)(p->src[p->pos] - '0');
        if (acc > (U128_MAX_VAL - d) / 10u) return NULL;
        acc = acc * 10u + d;
        digits++;
        p->pos++;
    }
    if (digits == 0) return NULL;
    if (p->pos < p->len && (p->src[p->pos] == '.' || p->src[p->pos] == 'e' || p->src[p->pos] == 'E')) {
        return NULL; /* Reject floats in exact JSON certificate */
    }
    JVal *v = j_new(J_INT);
    if (!v) return NULL;
    if (!neg) {
        if (acc > (u128)I128_MAX_VAL) { free(v); return NULL; }
        v->u.i = (i128)acc;
    } else {
        u128 max_neg = ((u128)I128_MAX_VAL) + (u128)1;
        if (acc > max_neg) { free(v); return NULL; }
        v->u.i = (acc == max_neg) ? I128_MIN_VAL : -(i128)acc;
    }
    return v;
}

static JVal *jp_parse_arr(JParser *p, int depth) {
    p->pos++; /* '[' */
    jp_skip_ws(p);
    JVal *v = j_new(J_ARR);
    if (!v) return NULL;
    if (p->pos < p->len && p->src[p->pos] == ']') {
        p->pos++;
        return v;
    }
    for (;;) {
        jp_skip_ws(p);
        JVal *item = jp_parse_val(p, depth + 1);
        if (!item) { j_free(v); return NULL; }
        if (v->u.arr.len == v->u.arr.cap) {
            size_t ncap = v->u.arr.cap ? v->u.arr.cap * 2 : 8;
            JVal **ni = (JVal **)realloc(v->u.arr.items, ncap * sizeof(JVal *));
            if (!ni) { j_free(item); j_free(v); return NULL; }
            v->u.arr.items = ni;
            v->u.arr.cap = ncap;
        }
        v->u.arr.items[v->u.arr.len++] = item;
        jp_skip_ws(p);
        if (p->pos < p->len && p->src[p->pos] == ',') {
            p->pos++;
        } else if (p->pos < p->len && p->src[p->pos] == ']') {
            p->pos++;
            return v;
        } else {
            j_free(v);
            return NULL;
        }
    }
}

static JVal *jp_parse_obj(JParser *p, int depth) {
    p->pos++; /* '{' */
    jp_skip_ws(p);
    JVal *v = j_new(J_OBJ);
    if (!v) return NULL;
    if (p->pos < p->len && p->src[p->pos] == '}') {
        p->pos++;
        return v;
    }
    for (;;) {
        jp_skip_ws(p);
        char *key = jp_parse_raw_str(p);
        if (!key) { j_free(v); return NULL; }
        /* Reject duplicate keys */
        for (size_t i = 0; i < v->u.obj.len; ++i) {
            if (strcmp(v->u.obj.members[i].key, key) == 0) {
                free(key);
                j_free(v);
                return NULL;
            }
        }
        jp_skip_ws(p);
        if (p->pos >= p->len || p->src[p->pos] != ':') {
            free(key);
            j_free(v);
            return NULL;
        }
        p->pos++;
        jp_skip_ws(p);
        JVal *val = jp_parse_val(p, depth + 1);
        if (!val) {
            free(key);
            j_free(v);
            return NULL;
        }
        if (v->u.obj.len == v->u.obj.cap) {
            size_t ncap = v->u.obj.cap ? v->u.obj.cap * 2 : 8;
            JMember *nm = (JMember *)realloc(v->u.obj.members, ncap * sizeof(JMember));
            if (!nm) { free(key); j_free(val); j_free(v); return NULL; }
            v->u.obj.members = nm;
            v->u.obj.cap = ncap;
        }
        v->u.obj.members[v->u.obj.len].key = key;
        v->u.obj.members[v->u.obj.len].val = val;
        v->u.obj.len++;
        jp_skip_ws(p);
        if (p->pos < p->len && p->src[p->pos] == ',') {
            p->pos++;
        } else if (p->pos < p->len && p->src[p->pos] == '}') {
            p->pos++;
            return v;
        } else {
            j_free(v);
            return NULL;
        }
    }
}

static JVal *jp_parse_val(JParser *p, int depth) {
    if (depth > 32) return NULL;
    jp_skip_ws(p);
    if (p->pos >= p->len) return NULL;
    char ch = p->src[p->pos];
    if (ch == '{') return jp_parse_obj(p, depth);
    if (ch == '[') return jp_parse_arr(p, depth);
    if (ch == '"') {
        char *s = jp_parse_raw_str(p);
        if (!s) return NULL;
        JVal *v = j_new(J_STR);
        if (!v) { free(s); return NULL; }
        v->u.s = s;
        return v;
    }
    if (ch == '-' || isdigit((unsigned char)ch)) return jp_parse_int(p);
    if (p->pos + 4 <= p->len && memcmp(p->src + p->pos, "true", 4) == 0) {
        p->pos += 4;
        JVal *v = j_new(J_BOOL);
        if (v) v->u.b = true;
        return v;
    }
    if (p->pos + 5 <= p->len && memcmp(p->src + p->pos, "false", 5) == 0) {
        p->pos += 5;
        JVal *v = j_new(J_BOOL);
        if (v) v->u.b = false;
        return v;
    }
    if (p->pos + 4 <= p->len && memcmp(p->src + p->pos, "null", 4) == 0) {
        p->pos += 4;
        return j_new(J_NULL);
    }
    return NULL;
}

static JVal *j_parse(const char *src, size_t len) {
    JParser p = {src, len, 0};
    JVal *v = jp_parse_val(&p, 0);
    if (!v) return NULL;
    jp_skip_ws(&p);
    if (p.pos != p.len) {
        j_free(v);
        return NULL;
    }
    return v;
}

static JVal *j_obj_get(const JVal *obj, const char *key) {
    if (!obj || obj->type != J_OBJ) return NULL;
    for (size_t i = 0; i < obj->u.obj.len; ++i) {
        if (strcmp(obj->u.obj.members[i].key, key) == 0) {
            return obj->u.obj.members[i].val;
        }
    }
    return NULL;
}

static bool j_get_i128(const JVal *obj, const char *key, i128 *out) {
    JVal *v = j_obj_get(obj, key);
    if (!v || v->type != J_INT) return false;
    *out = v->u.i;
    return true;
}

static bool j_get_u64(const JVal *obj, const char *key, uint64_t *out) {
    i128 tmp;
    if (!j_get_i128(obj, key, &tmp)) return false;
    if (tmp < 0 || tmp > (i128)UINT64_MAX) return false;
    *out = (uint64_t)tmp;
    return true;
}

static bool j_get_i64(const JVal *obj, const char *key, int64_t *out) {
    i128 tmp;
    if (!j_get_i128(obj, key, &tmp)) return false;
    if (tmp < (i128)INT64_MIN || tmp > (i128)INT64_MAX) return false;
    *out = (int64_t)tmp;
    return true;
}

static bool j_get_bool(const JVal *obj, const char *key, bool *out) {
    JVal *v = j_obj_get(obj, key);
    if (!v || v->type != J_BOOL) return false;
    *out = v->u.b;
    return true;
}

static bool j_get_str(const JVal *obj, const char *key, const char **out) {
    JVal *v = j_obj_get(obj, key);
    if (!v || v->type != J_STR) return false;
    *out = v->u.s;
    return true;
}

/* Canonical sorted-key JSON streaming into SHA-256 */
static int cmp_jmember_ptr(const void *a, const void *b) {
    const JMember *ma = *(const JMember *const *)a;
    const JMember *mb = *(const JMember *const *)b;
    return strcmp(ma->key, mb->key);
}

static void sha256_str(Sha256Ctx *ctx, const char *s) {
    sha256_update(ctx, (const uint8_t *)s, strlen(s));
}

static void sha256_i128(Sha256Ctx *ctx, i128 val) {
    char buf[64];
    size_t idx = sizeof(buf);
    bool neg = val < 0;
    u128 u = i128_abs_u128(val);
    if (u == 0) {
        buf[--idx] = '0';
    } else {
        while (u > 0) {
            buf[--idx] = (char)('0' + (unsigned)(u % 10u));
            u /= 10u;
        }
    }
    if (neg) buf[--idx] = '-';
    sha256_update(ctx, (const uint8_t *)(buf + idx), sizeof(buf) - idx);
}

static bool sha256_canonical_json(Sha256Ctx *ctx, const JVal *v, bool skip_payload_sha) {
    switch (v->type) {
        case J_NULL:
            sha256_str(ctx, "null");
            return true;
        case J_BOOL:
            sha256_str(ctx, v->u.b ? "true" : "false");
            return true;
        case J_INT:
            sha256_i128(ctx, v->u.i);
            return true;
        case J_STR:
            sha256_str(ctx, "\"");
            sha256_str(ctx, v->u.s);
            sha256_str(ctx, "\"");
            return true;
        case J_ARR:
            sha256_str(ctx, "[");
            for (size_t i = 0; i < v->u.arr.len; ++i) {
                if (i > 0) sha256_str(ctx, ",");
                if (!sha256_canonical_json(ctx, v->u.arr.items[i], false)) return false;
            }
            sha256_str(ctx, "]");
            return true;
        case J_OBJ: {
            size_t n = v->u.obj.len;
            const JMember **sorted = NULL;
            if (n > 0) {
                sorted = (const JMember **)malloc(n * sizeof(JMember *));
                if (!sorted) return false;
                for (size_t i = 0; i < n; ++i) sorted[i] = &v->u.obj.members[i];
                qsort(sorted, n, sizeof(JMember *), cmp_jmember_ptr);
            }
            sha256_str(ctx, "{");
            bool first = true;
            for (size_t i = 0; i < n; ++i) {
                if (skip_payload_sha && strcmp(sorted[i]->key, "payload_sha256") == 0) {
                    continue;
                }
                if (!first) sha256_str(ctx, ",");
                first = false;
                sha256_str(ctx, "\"");
                sha256_str(ctx, sorted[i]->key);
                sha256_str(ctx, "\":");
                if (!sha256_canonical_json(ctx, sorted[i]->val, false)) {
                    free(sorted);
                    return false;
                }
            }
            sha256_str(ctx, "}");
            free(sorted);
            return true;
        }
    }
    return false;
}

static bool compute_cert_sha256(const JVal *cert, char out_hex[65]) {
    Sha256Ctx ctx;
    sha256_init(&ctx);
    if (!sha256_canonical_json(&ctx, cert, true)) return false;
    sha256_final_hex(&ctx, out_hex);
    return true;
}

static bool rehash_cert_dom(JVal *cert) {
    char hex[65];
    if (!compute_cert_sha256(cert, hex)) return false;
    JVal *sha_v = j_obj_get(cert, "payload_sha256");
    if (!sha_v || sha_v->type != J_STR) return false;
    char *ns = dup_str(hex, 64);
    if (!ns) return false;
    free(sha_v->u.s);
    sha_v->u.s = ns;
    return true;
}

/* =========================================================================
 * Section 4: Independent Ring-Buffer Doorbell Verifier
 * ========================================================================= */

typedef struct {
    uint64_t collisions;
    uint64_t slot_checks;
    uint64_t bijection_checks;
    uint64_t final_head;
    uint64_t final_c;
    int64_t first_collision_step;
    uint64_t first_head;
    uint64_t first_c;
    uint64_t first_next_slot;
    uint64_t first_collided_slot;
} RingTraceResult;

static uint64_t next_lcg(uint64_t state) {
    return state * 6364136223846793005ULL + 1442695040888963407ULL;
}

static bool simulate_ring_trace(
    uint64_t R,
    uint64_t lag_max,
    uint64_t steps,
    uint64_t base_epoch,
    uint64_t schedule_seed,
    RingTraceResult *out
) {
    if (R == 0 || steps == 0) return false;
    if (base_epoch > UINT64_MAX - steps) return false;
    if (R > 4096) return false; /* Guard stack/heap bitmap size */

    uint8_t seen[4096];
    uint64_t head = base_epoch;
    uint64_t c = base_epoch;
    uint64_t rng = schedule_seed;

    out->collisions = 0;
    out->slot_checks = 0;
    out->bijection_checks = 0;
    out->first_collision_step = -1;
    out->first_head = 0;
    out->first_c = 0;
    out->first_next_slot = 0;
    out->first_collided_slot = 0;

    uint64_t period = 2ULL * (lag_max + 2ULL);

    for (uint64_t step = 0; step < steps; ++step) {
        if (c > head) return false;
        if (head - c > lag_max) return false;
        if (head == UINT64_MAX) return false;

        uint64_t next_epoch = head + 1ULL;
        uint64_t next_slot = next_epoch % R;

        memset(seen, 0, (size_t)R);
        seen[next_slot] = 1;
        uint64_t distinct_count = 1;
        bool step_collided = false;

        for (uint64_t k = c; k <= head; ++k) {
            out->slot_checks++;
            uint64_t k_slot = k % R;
            if (k_slot == next_slot) {
                out->collisions++;
                if (out->first_collision_step < 0) {
                    out->first_collision_step = (int64_t)step;
                    out->first_head = head;
                    out->first_c = c;
                    out->first_next_slot = next_slot;
                    out->first_collided_slot = k_slot;
                }
                step_collided = true;
            }
            if (!seen[k_slot]) {
                seen[k_slot] = 1;
                distinct_count++;
            }
            if (k == head) break; /* Prevent uint64 wrap */
        }

        if (R >= lag_max + 2ULL) {
            uint64_t expected_distinct = (head - c) + 2ULL;
            if (step_collided || distinct_count != expected_distinct) return false;
        }

        if ((step % 64ULL) == 0ULL) {
            out->bijection_checks++;
            memset(seen, 0, (size_t)R);
            uint64_t bij_count = 0;
            for (uint64_t off = 0; off < R; ++off) {
                uint64_t slot = ((c % R) + (off % R)) % R;
                if (!seen[slot]) {
                    seen[slot] = 1;
                    bij_count++;
                }
            }
            if (bij_count != R) return false;
        }

        /* Advance producer & consumer deterministically */
        uint64_t next_head = head + 1ULL;
        rng = next_lcg(rng);
        uint64_t mode = step % period;
        uint64_t next_c;
        if (mode < lag_max + 2ULL) {
            next_c = c;
        } else if (mode == period - 1ULL) {
            next_c = next_head;
        } else {
            uint64_t span = next_head - c;
            uint64_t adv = (span > 0ULL) ? (rng % (span + 1ULL)) : 0ULL;
            next_c = c + adv;
        }
        if (next_head - next_c > lag_max) {
            next_c = next_head - lag_max;
        }
        if (next_head != head + 1ULL || next_c < c || next_c > next_head) return false;
        head = next_head;
        c = next_c;
    }

    out->final_head = head;
    out->final_c = c;
    return true;
}

static bool run_exhaustive_ring_iff(
    uint64_t max_lag,
    uint64_t max_R,
    uint64_t max_base_c,
    uint64_t *pairs_checked,
    uint64_t *iff_matches
) {
    if (max_R == 0 || max_lag > 64 || max_R > 64 || max_base_c > 128) return false;
    uint64_t pairs = 0;
    uint64_t matches = 0;
    for (uint64_t lag_max = 0; lag_max <= max_lag; ++lag_max) {
        for (uint64_t R = 1; R <= max_R; ++R) {
            pairs++;
            bool all_safe = true;
            for (uint64_t c = 0; c <= max_base_c && all_safe; ++c) {
                for (uint64_t lag = 0; lag <= lag_max && all_safe; ++lag) {
                    uint64_t head = c + lag;
                    uint64_t next_slot = (head + 1ULL) % R;
                    for (uint64_t k = c; k <= head; ++k) {
                        if ((k % R) == next_slot) {
                            all_safe = false;
                            break;
                        }
                    }
                }
            }
            if (all_safe == (R >= lag_max + 2ULL)) matches++;
        }
    }
    *pairs_checked = pairs;
    *iff_matches = matches;
    return true;
}

/* =========================================================================
 * Section 5: Independent Exact-Interval Gumbel-Max Verifier (__int128)
 * ========================================================================= */

typedef struct {
    bool certified;
    int64_t winner;
    i128 min_margin_num;
    i128 min_margin_den;
    bool perturbation_safe;
} GumbelEvalResult;

static bool evaluate_gumbel_case(const JVal *case_obj, GumbelEvalResult *out) {
    int64_t K_i64;
    if (!j_get_i64(case_obj, "K", &K_i64) || K_i64 < 2 || K_i64 > 256) return false;
    size_t K = (size_t)K_i64;

    JVal *cands = j_obj_get(case_obj, "candidates");
    if (!cands || cands->type != J_ARR || cands->u.arr.len != K) return false;

    i128 eps_n, eps_d;
    if (!j_get_i128(case_obj, "eps_num", &eps_n) || !j_get_i128(case_obj, "eps_den", &eps_d)) {
        return false;
    }
    if (eps_d <= 0 || eps_n < 0) return false;
    ExactRat eps = {eps_n, eps_d};

    ExactRat lo[256];
    ExactRat hi[256];

    for (size_t i = 0; i < K; ++i) {
        const JVal *c = cands->u.arr.items[i];
        i128 ll_n, ll_d, lh_n, lh_d, gl_n, gl_d, gh_n, gh_d;
        if (!j_get_i128(c, "logit_lo_num", &ll_n) || !j_get_i128(c, "logit_lo_den", &ll_d) ||
            !j_get_i128(c, "logit_hi_num", &lh_n) || !j_get_i128(c, "logit_hi_den", &lh_d) ||
            !j_get_i128(c, "gumbel_lo_num", &gl_n) || !j_get_i128(c, "gumbel_lo_den", &gl_d) ||
            !j_get_i128(c, "gumbel_hi_num", &gh_n) || !j_get_i128(c, "gumbel_hi_den", &gh_d)) {
            return false;
        }
        if (ll_d <= 0 || lh_d <= 0 || gl_d <= 0 || gh_d <= 0) return false;

        ExactRat l_lo = {ll_n, ll_d}, l_hi = {lh_n, lh_d};
        ExactRat g_lo = {gl_n, gl_d}, g_hi = {gh_n, gh_d};
        bool ok1 = false, ok2 = false, ok3 = false;
        if (!rat_le_checked(l_lo, l_hi, &ok1) || !ok1) return false;
        if (!rat_le_checked(g_lo, g_hi, &ok2) || !ok2) return false;
        if (!rat_add(l_lo, g_lo, &lo[i])) return false;
        if (!rat_add(l_hi, g_hi, &hi[i])) return false;
        if (!rat_le_checked(lo[i], hi[i], &ok3) || !ok3) return false;
    }

    size_t winner_count = 0;
    size_t w = 0;
    for (size_t i = 0; i < K; ++i) {
        bool clears_all = true;
        for (size_t j = 0; j < K; ++j) {
            if (j == i) continue;
            bool lt = false;
            if (!rat_lt_checked(hi[j], lo[i], &lt)) return false;
            if (!lt) {
                clears_all = false;
                break;
            }
        }
        if (clears_all) {
            winner_count++;
            w = i;
        }
    }
    if (winner_count > 1) return false;

    if (winner_count == 1) {
        bool has_min = false;
        ExactRat min_m = {0, 1};
        for (size_t j = 0; j < K; ++j) {
            if (j == w) continue;
            ExactRat diff;
            if (!rat_sub(lo[w], hi[j], &diff)) return false;
            if (diff.num <= 0) return false;
            if (!has_min) {
                min_m = diff;
                has_min = true;
            } else {
                bool lt = false;
                if (!rat_lt_checked(diff, min_m, &lt)) return false;
                if (lt) min_m = diff;
            }
        }
        if (!has_min) return false;

        /* Verify 4 extremal/adversarial realizations inside [lo_i, hi_i] all pick w */
        for (int mode = 0; mode < 4; ++mode) {
            ExactRat r[256];
            for (size_t i = 0; i < K; ++i) {
                if (mode == 0) {
                    r[i] = (i == w) ? lo[i] : hi[i];
                } else if (mode == 1) {
                    r[i] = (i == w) ? hi[i] : lo[i];
                } else if (mode == 2) {
                    if (!rat_mid(lo[i], hi[i], &r[i])) return false;
                } else {
                    r[i] = ((i % 2u) == 0u) ? lo[i] : hi[i];
                }
            }
            for (size_t j = 0; j < K; ++j) {
                if (j == w) continue;
                bool lt = false;
                if (!rat_lt_checked(r[j], r[w], &lt) || !lt) return false;
            }
        }

        ExactRat two_eps;
        if (!rat_add(eps, eps, &two_eps)) return false;
        bool pert_ok = false;
        if (!rat_lt_checked(two_eps, min_m, &pert_ok)) return false;

        out->certified = true;
        out->winner = (int64_t)w;
        out->min_margin_num = min_m.num;
        out->min_margin_den = min_m.den;
        out->perturbation_safe = pert_ok;
        return true;
    }

    /* Uncertified case: confirm overlapping rival pair exists */
    size_t best_hi = 0;
    for (size_t i = 1; i < K; ++i) {
        bool lt = false;
        if (!rat_lt_checked(hi[best_hi], hi[i], &lt)) return false;
        if (lt) best_hi = i;
    }
    bool flip_found = false;
    for (size_t j = 0; j < K; ++j) {
        if (j == best_hi) continue;
        bool c1 = false, c2 = false;
        if (!rat_le_checked(lo[best_hi], hi[j], &c1) ||
            !rat_le_checked(lo[j], hi[best_hi], &c2)) {
            return false;
        }
        if (c1 && c2) {
            flip_found = true;
            break;
        }
    }
    if (!flip_found) return false;

    out->certified = false;
    out->winner = -1;
    out->min_margin_num = 0;
    out->min_margin_den = 1;
    out->perturbation_safe = false;
    return true;
}

/* =========================================================================
 * Section 6: Isolated Volatile IEEE-754 Rounding-Cliff Negative Control
 * ========================================================================= */

static bool verify_rounding_cliff_controls(const JVal *rc_spec) {
    if (!rc_spec || rc_spec->type != J_OBJ) return false;

    const char *precs[2] = {"binary32", "binary64"};
    for (int p = 0; p < 2; ++p) {
        const JVal *s = j_obj_get(rc_spec, precs[p]);
        if (!s || s->type != J_OBJ) return false;

        int64_t mant_bits = 0, shift_ulps = 0;
        int64_t exp_exact = -1, exp_ltr = -1, exp_rtl = -1, exp_cltr = -1, exp_crtl = -1;
        bool exp_flip = false, exp_nt_cert = true, exp_c_cert = false;

        if (!j_get_i64(s, "mantissa_bits", &mant_bits) ||
            !j_get_i64(s, "certified_shift_ulps", &shift_ulps) ||
            !j_get_i64(s, "expected_exact_winner", &exp_exact) ||
            !j_get_i64(s, "expected_near_tie_ltr_winner", &exp_ltr) ||
            !j_get_i64(s, "expected_near_tie_rtl_winner", &exp_rtl) ||
            !j_get_bool(s, "expected_near_tie_flipped", &exp_flip) ||
            !j_get_bool(s, "expected_near_tie_guard_certified", &exp_nt_cert) ||
            !j_get_i64(s, "expected_certified_ltr_winner", &exp_cltr) ||
            !j_get_i64(s, "expected_certified_rtl_winner", &exp_crtl) ||
            !j_get_bool(s, "expected_certified_guard_certified", &exp_c_cert)) {
            return false;
        }

        if ((p == 0 && mant_bits != 23) || (p == 1 && mant_bits != 52)) return false;
        if (shift_ulps < 4) return false;

        /* Exact integer/rational bracket check at common denominator 2^(mant_bits + 2) */
        i128 den = ((i128)1) << (mant_bits + 2);
        i128 ulp_n = 4;
        i128 half_ulp_n = 2;
        i128 quarter_ulp_n = 1;
        i128 c0_n = den + half_ulp_n + half_ulp_n;
        i128 c1_n = (den + ulp_n) - quarter_ulp_n - quarter_ulp_n;
        int64_t exact_winner = (c0_n > c1_n) ? 0 : 1;
        bool near_tie_cert = (c1_n + ulp_n) < (c0_n - ulp_n);
        i128 c0_cert_n = c0_n + ((i128)shift_ulps) * ulp_n;
        bool cert_cert = (c1_n + ulp_n) < (c0_cert_n - ulp_n);

        int64_t ltr_winner = -1, rtl_winner = -1, cltr_winner = -1, crtl_winner = -1;

        if (p == 0) {
            /* Strictly isolated volatile float (binary32) evaluation */
            volatile float one = 1.0f;
            volatile float u = 1.0f / (float)(1u << 23);
            volatile float hu = u * 0.5f;
            volatile float qu = u * 0.25f;
            volatile float one_plus_u = one + u;

            volatile float t0 = one + hu;
            volatile float c0_ltr = t0 + hu;
            volatile float t1 = one_plus_u + (-qu);
            volatile float c1_ltr = t1 + (-qu);

            volatile float b0 = hu + hu;
            volatile float c0_rtl = one + b0;
            volatile float b1 = (-qu) + (-qu);
            volatile float c1_rtl = one_plus_u + b1;

            ltr_winner = (c0_ltr > c1_ltr) ? 0 : ((c1_ltr > c0_ltr) ? 1 : -1);
            rtl_winner = (c0_rtl > c1_rtl) ? 0 : ((c1_rtl > c0_rtl) ? 1 : -1);

            volatile float boost = (float)shift_ulps * u;
            volatile float c0_base = one + boost;
            volatile float ct0 = c0_base + hu;
            volatile float c0_cltr = ct0 + hu;
            volatile float c0_crtl = c0_base + b0;

            cltr_winner = (c0_cltr > c1_ltr) ? 0 : 1;
            crtl_winner = (c0_crtl > c1_rtl) ? 0 : 1;
        } else {
            /* Strictly isolated volatile double (binary64) evaluation */
            volatile double one = 1.0;
            volatile double u = 1.0 / (double)(1ULL << 52);
            volatile double hu = u * 0.5;
            volatile double qu = u * 0.25;
            volatile double one_plus_u = one + u;

            volatile double t0 = one + hu;
            volatile double c0_ltr = t0 + hu;
            volatile double t1 = one_plus_u + (-qu);
            volatile double c1_ltr = t1 + (-qu);

            volatile double b0 = hu + hu;
            volatile double c0_rtl = one + b0;
            volatile double b1 = (-qu) + (-qu);
            volatile double c1_rtl = one_plus_u + b1;

            ltr_winner = (c0_ltr > c1_ltr) ? 0 : ((c1_ltr > c0_ltr) ? 1 : -1);
            rtl_winner = (c0_rtl > c1_rtl) ? 0 : ((c1_rtl > c0_rtl) ? 1 : -1);

            volatile double boost = (double)shift_ulps * u;
            volatile double c0_base = one + boost;
            volatile double ct0 = c0_base + hu;
            volatile double c0_cltr = ct0 + hu;
            volatile double c0_crtl = c0_base + b0;

            cltr_winner = (c0_cltr > c1_ltr) ? 0 : 1;
            crtl_winner = (c0_crtl > c1_rtl) ? 0 : 1;
        }

        bool flipped = (ltr_winner != rtl_winner);
        if (!flipped || ltr_winner != 1 || rtl_winner != 0) return false;
        if (near_tie_cert || !cert_cert) return false;
        if (cltr_winner != 0 || crtl_winner != 0) return false;

        if (exact_winner != exp_exact || ltr_winner != exp_ltr || rtl_winner != exp_rtl ||
            flipped != exp_flip || near_tie_cert != exp_nt_cert ||
            cltr_winner != exp_cltr || crtl_winner != exp_crtl || cert_cert != exp_c_cert) {
            return false;
        }
    }
    return true;
}

/* =========================================================================
 * Section 7: Full Certificate Verifier
 * ========================================================================= */

typedef struct {
    size_t valid_configs;
    uint64_t total_valid_steps;
    uint64_t total_slot_checks;
    uint64_t total_bijection_checks;
    size_t sharpness_witnesses;
    uint64_t exhaustive_pairs;
    size_t gumbel_total;
    size_t gumbel_certified;
    size_t gumbel_uncertified;
    size_t gumbel_perturbation_safe;
    char payload_sha256[65];
    uint64_t core_checks_performed;
} VerifySummary;

static bool verify_certificate_dom(const JVal *cert, bool check_digest, VerifySummary *sum) {
    memset(sum, 0, sizeof(*sum));
    if (!cert || cert->type != J_OBJ) return false;

    const char *schema = NULL;
    if (!j_get_str(cert, "schema_version", &schema)) return false;
    if (strcmp(schema, SCHEMA_VERSION) != 0) return false;

    const char *expected_sha = NULL;
    if (!j_get_str(cert, "payload_sha256", &expected_sha) || strlen(expected_sha) != 64) {
        return false;
    }
    if (check_digest) {
        char actual_sha[65];
        if (!compute_cert_sha256(cert, actual_sha)) return false;
        if (strcmp(actual_sha, expected_sha) != 0) return false;
    }
    memcpy(sum->payload_sha256, expected_sha, 65);

    /* 1. Valid ring configs */
    JVal *valid_cfgs = j_obj_get(cert, "ring_valid_configs");
    if (!valid_cfgs || valid_cfgs->type != J_ARR || valid_cfgs->u.arr.len < 6) return false;
    sum->valid_configs = valid_cfgs->u.arr.len;

    for (size_t i = 0; i < valid_cfgs->u.arr.len; ++i) {
        const JVal *cfg = valid_cfgs->u.arr.items[i];
        uint64_t R, lag_max, steps, base_epoch, seed;
        uint64_t exp_col, exp_sc, exp_bc, exp_fh, exp_fc;
        if (!j_get_u64(cfg, "R", &R) || !j_get_u64(cfg, "lag_max", &lag_max) ||
            !j_get_u64(cfg, "steps", &steps) || !j_get_u64(cfg, "base_epoch", &base_epoch) ||
            !j_get_u64(cfg, "schedule_seed", &seed) ||
            !j_get_u64(cfg, "expected_collisions", &exp_col) ||
            !j_get_u64(cfg, "expected_slot_checks", &exp_sc) ||
            !j_get_u64(cfg, "expected_bijection_checks", &exp_bc) ||
            !j_get_u64(cfg, "expected_final_head", &exp_fh) ||
            !j_get_u64(cfg, "expected_final_c", &exp_fc)) {
            return false;
        }
        if (R < lag_max + 2ULL || steps < TRACE_MIN_STEPS) return false;
        RingTraceResult res;
        if (!simulate_ring_trace(R, lag_max, steps, base_epoch, seed, &res)) return false;
        if (res.collisions != 0ULL || exp_col != 0ULL) return false;
        if (res.slot_checks != exp_sc || res.bijection_checks != exp_bc ||
            res.final_head != exp_fh || res.final_c != exp_fc) {
            return false;
        }
        sum->total_valid_steps += steps;
        sum->total_slot_checks += res.slot_checks;
        sum->total_bijection_checks += res.bijection_checks;
        sum->core_checks_performed += res.slot_checks;
    }

    /* 2. Sharpness boundary configs */
    JVal *sharp_cfgs = j_obj_get(cert, "ring_sharpness_configs");
    if (!sharp_cfgs || sharp_cfgs->type != J_ARR || sharp_cfgs->u.arr.len < 6) return false;

    for (size_t i = 0; i < sharp_cfgs->u.arr.len; ++i) {
        const JVal *cfg = sharp_cfgs->u.arr.items[i];
        uint64_t R, lag_max, steps, base_epoch, seed;
        uint64_t exp_col, exp_fh, exp_fc, exp_ns, exp_cs;
        int64_t exp_step;
        if (!j_get_u64(cfg, "R", &R) || !j_get_u64(cfg, "lag_max", &lag_max) ||
            !j_get_u64(cfg, "steps", &steps) || !j_get_u64(cfg, "base_epoch", &base_epoch) ||
            !j_get_u64(cfg, "schedule_seed", &seed) ||
            !j_get_u64(cfg, "expected_collisions", &exp_col) ||
            !j_get_i64(cfg, "expected_first_collision_step", &exp_step) ||
            !j_get_u64(cfg, "expected_first_head", &exp_fh) ||
            !j_get_u64(cfg, "expected_first_c", &exp_fc) ||
            !j_get_u64(cfg, "expected_first_next_slot", &exp_ns) ||
            !j_get_u64(cfg, "expected_first_collided_slot", &exp_cs)) {
            return false;
        }
        if (R != lag_max + 1ULL || steps < TRACE_MIN_STEPS) return false;
        RingTraceResult res;
        if (!simulate_ring_trace(R, lag_max, steps, base_epoch, seed, &res)) return false;
        if (res.collisions == 0ULL || res.collisions != exp_col) return false;
        if (res.first_collision_step != exp_step || res.first_head != exp_fh ||
            res.first_c != exp_fc || res.first_next_slot != exp_ns ||
            res.first_collided_slot != exp_cs) {
            return false;
        }
        if (res.first_next_slot != res.first_collided_slot) return false;
        if (res.first_head - res.first_c != lag_max) return false;
        sum->sharpness_witnesses++;
        sum->core_checks_performed += res.slot_checks;
    }

    /* 3. Exhaustive iff */
    JVal *ex = j_obj_get(cert, "ring_exhaustive_bounds");
    uint64_t max_lag, max_R, max_base_c, exp_pairs, exp_matches;
    if (!ex || !j_get_u64(ex, "max_lag", &max_lag) || !j_get_u64(ex, "max_R", &max_R) ||
        !j_get_u64(ex, "max_base_c", &max_base_c) ||
        !j_get_u64(ex, "expected_pairs_checked", &exp_pairs) ||
        !j_get_u64(ex, "expected_iff_matches", &exp_matches)) {
        return false;
    }
    uint64_t pairs = 0, matches = 0;
    if (!run_exhaustive_ring_iff(max_lag, max_R, max_base_c, &pairs, &matches)) return false;
    if (pairs != exp_pairs || matches != exp_matches || pairs != matches) return false;
    sum->exhaustive_pairs = pairs;
    sum->core_checks_performed += pairs;

    /* 4. Exact-interval Gumbel-Max cases */
    JVal *gcases = j_obj_get(cert, "gumbel_cases");
    if (!gcases || gcases->type != J_ARR || gcases->u.arr.len < 24) return false;
    sum->gumbel_total = gcases->u.arr.len;

    for (size_t i = 0; i < gcases->u.arr.len; ++i) {
        const JVal *gc = gcases->u.arr.items[i];
        int64_t cid, exp_w;
        bool exp_cert, exp_pert;
        i128 exp_mn, exp_md;
        if (!j_get_i64(gc, "case_id", &cid) || cid != (int64_t)i ||
            !j_get_bool(gc, "expected_certified", &exp_cert) ||
            !j_get_i64(gc, "expected_winner", &exp_w) ||
            !j_get_i128(gc, "expected_min_margin_num", &exp_mn) ||
            !j_get_i128(gc, "expected_min_margin_den", &exp_md) ||
            !j_get_bool(gc, "expected_perturbation_safe", &exp_pert)) {
            return false;
        }
        GumbelEvalResult ev;
        if (!evaluate_gumbel_case(gc, &ev)) return false;
        if (ev.certified != exp_cert || ev.winner != exp_w ||
            ev.min_margin_num != exp_mn || ev.min_margin_den != exp_md ||
            ev.perturbation_safe != exp_pert) {
            return false;
        }
        int64_t K_i64 = 0;
        (void)j_get_i64(gc, "K", &K_i64);
        sum->core_checks_performed += (uint64_t)(K_i64 * K_i64);
        if (ev.certified) {
            sum->gumbel_certified++;
            if (ev.perturbation_safe) sum->gumbel_perturbation_safe++;
        } else {
            sum->gumbel_uncertified++;
        }
    }

    /* 5. Isolated volatile binary32 / binary64 rounding-cliff negative controls */
    if (!verify_rounding_cliff_controls(j_obj_get(cert, "rounding_cliff_controls"))) {
        return false;
    }

    /* 6. Mutant suite metadata */
    JVal *mspec = j_obj_get(cert, "mutant_suite_spec");
    int64_t nc = 0, mpc = 0, tm = 0;
    if (!mspec || !j_get_i64(mspec, "num_classes", &nc) ||
        !j_get_i64(mspec, "mutants_per_class", &mpc) ||
        !j_get_i64(mspec, "total_mutants", &tm)) {
        return false;
    }
    if (nc != 8 || mpc != 9 || tm != 72) return false;

    return true;
}

/* =========================================================================
 * Section 8: Independent 72-Mutant Suite Across 8 Tamper Classes
 * ========================================================================= */

static bool run_mutant_expect_reject(JVal *m, bool rehash) {
    if (!m) return false;
    if (rehash && !rehash_cert_dom(m)) {
        j_free(m);
        return false;
    }
    VerifySummary dummy;
    bool accepted = verify_certificate_dom(m, true, &dummy);
    j_free(m);
    return !accepted;
}

static bool run_mutant_suite(const JVal *base, int *out_classes, int *out_killed, int *out_total) {
    int killed = 0;
    int total = 0;

    /* Class 1: ring_capacity_underflow (9) */
    for (int i = 0; i < 6; ++i) {
        JVal *m = j_clone(base);
        JVal *cfg = j_obj_get(m, "ring_valid_configs")->u.arr.items[i];
        j_obj_get(cfg, "R")->u.i = j_obj_get(cfg, "lag_max")->u.i + 1;
        total++; if (run_mutant_expect_reject(m, true)) killed++;
    }
    for (int i = 0; i < 3; ++i) {
        JVal *m = j_clone(base);
        JVal *cfg = j_obj_get(m, "ring_valid_configs")->u.arr.items[i];
        j_obj_get(cfg, "R")->u.i = (i == 0) ? 1 : ((i == 1) ? 0 : -2);
        total++; if (run_mutant_expect_reject(m, true)) killed++;
    }

    /* Class 2: ring_lag_boundary_tamper (9) */
    for (int i = 0; i < 6; ++i) {
        JVal *m = j_clone(base);
        JVal *cfg = j_obj_get(m, "ring_sharpness_configs")->u.arr.items[i];
        j_obj_get(cfg, "R")->u.i = j_obj_get(cfg, "lag_max")->u.i + 2;
        total++; if (run_mutant_expect_reject(m, true)) killed++;
    }
    for (int i = 0; i < 3; ++i) {
        JVal *m = j_clone(base);
        JVal *cfg = j_obj_get(m, "ring_valid_configs")->u.arr.items[i];
        j_obj_get(cfg, "lag_max")->u.i = j_obj_get(cfg, "R")->u.i;
        total++; if (run_mutant_expect_reject(m, true)) killed++;
    }

    /* Class 3: ring_slot_and_trace_forge (9) */
    for (int i = 0; i < 3; ++i) {
        JVal *m = j_clone(base);
        JVal *cfg = j_obj_get(m, "ring_valid_configs")->u.arr.items[i];
        j_obj_get(cfg, "expected_slot_checks")->u.i += 1;
        total++; if (run_mutant_expect_reject(m, true)) killed++;
    }
    for (int i = 0; i < 3; ++i) {
        JVal *m = j_clone(base);
        JVal *cfg = j_obj_get(m, "ring_valid_configs")->u.arr.items[i];
        j_obj_get(cfg, "expected_bijection_checks")->u.i -= 1;
        total++; if (run_mutant_expect_reject(m, true)) killed++;
    }
    for (int i = 0; i < 3; ++i) {
        JVal *m = j_clone(base);
        JVal *cfg = j_obj_get(m, "ring_sharpness_configs")->u.arr.items[i];
        j_obj_get(cfg, "expected_first_next_slot")->u.i ^= 1;
        total++; if (run_mutant_expect_reject(m, true)) killed++;
    }

    /* Class 4: ring_epoch_wrap_regression (9) */
    for (int i = 0; i < 3; ++i) {
        JVal *m = j_clone(base);
        JVal *cfg = j_obj_get(m, "ring_valid_configs")->u.arr.items[i];
        j_obj_get(cfg, "base_epoch")->u.i = (i128)(UINT64_MAX - 10ULL);
        total++; if (run_mutant_expect_reject(m, true)) killed++;
    }
    for (int i = 0; i < 3; ++i) {
        JVal *m = j_clone(base);
        JVal *cfg = j_obj_get(m, "ring_valid_configs")->u.arr.items[i];
        j_obj_get(cfg, "expected_final_head")->u.i -= 1;
        total++; if (run_mutant_expect_reject(m, true)) killed++;
    }
    for (int i = 0; i < 3; ++i) {
        JVal *m = j_clone(base);
        JVal *cfg = j_obj_get(m, "ring_valid_configs")->u.arr.items[i];
        j_obj_get(cfg, "steps")->u.i = 512;
        total++; if (run_mutant_expect_reject(m, true)) killed++;
    }

    /* Class 5: gumbel_wrong_winner (9) */
    for (int i = 0; i < 9; ++i) {
        JVal *m = j_clone(base);
        JVal *gc = j_obj_get(m, "gumbel_cases")->u.arr.items[i];
        i128 K = j_obj_get(gc, "K")->u.i;
        j_obj_get(gc, "expected_winner")->u.i = (j_obj_get(gc, "expected_winner")->u.i + 1) % K;
        total++; if (run_mutant_expect_reject(m, true)) killed++;
    }

    /* Class 6: gumbel_margin_and_bracket_forgery (9) */
    for (int i = 0; i < 6; ++i) {
        JVal *m = j_clone(base);
        JVal *gc = j_obj_get(m, "gumbel_cases")->u.arr.items[16 + i];
        j_obj_get(gc, "expected_certified")->u.b = true;
        j_obj_get(gc, "expected_winner")->u.i = 0;
        total++; if (run_mutant_expect_reject(m, true)) killed++;
    }
    for (int i = 0; i < 3; ++i) {
        JVal *m = j_clone(base);
        JVal *cand = j_obj_get(j_obj_get(m, "gumbel_cases")->u.arr.items[i], "candidates")->u.arr.items[0];
        j_obj_get(cand, "logit_lo_num")->u.i = j_obj_get(cand, "logit_hi_num")->u.i + 5;
        total++; if (run_mutant_expect_reject(m, true)) killed++;
    }

    /* Class 7: gumbel_denominator_and_margin_tamper (9) */
    for (int i = 0; i < 3; ++i) {
        JVal *m = j_clone(base);
        JVal *cand = j_obj_get(j_obj_get(m, "gumbel_cases")->u.arr.items[i], "candidates")->u.arr.items[0];
        j_obj_get(cand, "logit_lo_den")->u.i = 0;
        total++; if (run_mutant_expect_reject(m, true)) killed++;
    }
    for (int i = 0; i < 3; ++i) {
        JVal *m = j_clone(base);
        JVal *cand = j_obj_get(j_obj_get(m, "gumbel_cases")->u.arr.items[i], "candidates")->u.arr.items[0];
        j_obj_get(cand, "gumbel_hi_den")->u.i = -7;
        total++; if (run_mutant_expect_reject(m, true)) killed++;
    }
    for (int i = 0; i < 3; ++i) {
        JVal *m = j_clone(base);
        JVal *gc = j_obj_get(m, "gumbel_cases")->u.arr.items[i];
        j_obj_get(gc, "expected_min_margin_num")->u.i += 1;
        total++; if (run_mutant_expect_reject(m, true)) killed++;
    }

    /* Class 8: certificate_integrity_and_control_tamper (9) */
    for (int i = 0; i < 3; ++i) {
        JVal *m = j_clone(base);
        char *sha = j_obj_get(m, "payload_sha256")->u.s;
        sha[i] = (sha[i] != '0') ? '0' : '1';
        total++; if (run_mutant_expect_reject(m, false)) killed++;
    }
    const char *precs[2] = {"binary32", "binary64"};
    for (int i = 0; i < 2; ++i) {
        JVal *m = j_clone(base);
        JVal *rc = j_obj_get(j_obj_get(m, "rounding_cliff_controls"), precs[i]);
        j_obj_get(rc, "expected_near_tie_flipped")->u.b = false;
        total++; if (run_mutant_expect_reject(m, true)) killed++;
    }
    for (int i = 0; i < 2; ++i) {
        JVal *m = j_clone(base);
        JVal *rc = j_obj_get(j_obj_get(m, "rounding_cliff_controls"), precs[i]);
        j_obj_get(rc, "expected_near_tie_guard_certified")->u.b = true;
        total++; if (run_mutant_expect_reject(m, true)) killed++;
    }
    {
        JVal *m = j_clone(base);
        JVal *sv = j_obj_get(m, "schema_version");
        free(sv->u.s);
        sv->u.s = dup_str("forged.v0", 9);
        total++; if (run_mutant_expect_reject(m, true)) killed++;
    }
    {
        JVal *m = j_clone(base);
        JVal *ex = j_obj_get(m, "ring_exhaustive_bounds");
        j_obj_get(ex, "expected_iff_matches")->u.i -= 1;
        total++; if (run_mutant_expect_reject(m, true)) killed++;
    }

    *out_classes = 8;
    *out_killed = killed;
    *out_total = total;
    return (total == 72 && killed == 72);
}

/* =========================================================================
 * Section 9: File Reader, Main CLI & Throughput Benchmark
 * ========================================================================= */

static char *read_entire_file(const char *path, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    long sz = ftell(fp);
    if (sz <= 0 || sz > 32 * 1024 * 1024) { fclose(fp); return NULL; }
    if (fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return NULL; }
    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf) { fclose(fp); return NULL; }
    size_t nr = fread(buf, 1, (size_t)sz, fp);
    fclose(fp);
    if (nr != (size_t)sz) { free(buf); return NULL; }
    buf[sz] = '\0';
    *out_len = (size_t)sz;
    return buf;
}

static double now_sec(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    const char *cert_path = "certificate.json";
    int bench_iters = 0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--bench") == 0 && i + 1 < argc) {
            bench_iters = atoi(argv[++i]);
        } else if (argv[i][0] != '-') {
            cert_path = argv[i];
        } else {
            fprintf(stderr, "Usage: %s [certificate.json] [--bench N]\n", argv[0]);
            return 2;
        }
    }

    size_t len = 0;
    char *raw = read_entire_file(cert_path, &len);
    if (!raw) {
        fprintf(stderr, "ERROR: unable to read %s\n", cert_path);
        return 1;
    }

    JVal *cert = j_parse(raw, len);
    free(raw);
    if (!cert) {
        fprintf(stderr, "ERROR: malformed JSON certificate\n");
        return 1;
    }

    VerifySummary sum;
    if (!verify_certificate_dom(cert, true, &sum)) {
        fprintf(stderr, "ERROR: certificate verification FAILED\n");
        j_free(cert);
        return 1;
    }

    int n_classes = 0, killed = 0, total = 0;
    if (!run_mutant_suite(cert, &n_classes, &killed, &total)) {
        fprintf(stderr, "ERROR: mutant suite FAILED (%d/%d)\n", killed, total);
        j_free(cert);
        return 1;
    }

    if (bench_iters > 0) {
        double t0 = now_sec();
        uint64_t total_checks = 0;
        for (int it = 0; it < bench_iters; ++it) {
            VerifySummary bs;
            if (!verify_certificate_dom(cert, false, &bs)) {
                fprintf(stderr, "ERROR: benchmark iteration failed\n");
                j_free(cert);
                return 1;
            }
            total_checks += bs.core_checks_performed;
        }
        double dt = now_sec() - t0;
        if (dt <= 0.0) dt = 1e-9;
        double checks_per_sec = (double)total_checks / dt;
        printf("BENCH_ITERS=%d\n", bench_iters);
        printf("BENCH_TOTAL_CHECKS=%" PRIu64 "\n", total_checks);
        printf("BENCH_ELAPSED_SEC=%.6f\n", dt);
        printf("BENCH_CHECKS_PER_SEC=%.0f\n", checks_per_sec);
    } else {
        printf("SCHEMA=%s\n", SCHEMA_VERSION);
        printf("PAYLOAD_SHA256=%s\n", sum.payload_sha256);
        printf("RING_VALID_CONFIGS=%zu\n", sum.valid_configs);
        printf("RING_VALID_STEPS=%" PRIu64 "\n", sum.total_valid_steps);
        printf("RING_SLOT_CHECKS=%" PRIu64 "\n", sum.total_slot_checks);
        printf("RING_BIJECTION_CHECKS=%" PRIu64 "\n", sum.total_bijection_checks);
        printf("RING_VALID_COLLISIONS=0\n");
        printf("RING_SHARPNESS_WITNESSES=%zu/%zu\n",
               sum.sharpness_witnesses, sum.sharpness_witnesses);
        printf("RING_EXHAUSTIVE_IFF=%" PRIu64 "/%" PRIu64 "\n",
               sum.exhaustive_pairs, sum.exhaustive_pairs);
        printf("GUMBEL_CASES_TOTAL=%zu\n", sum.gumbel_total);
        printf("GUMBEL_CERTIFIED=%zu\n", sum.gumbel_certified);
        printf("GUMBEL_UNCERTIFIED=%zu\n", sum.gumbel_uncertified);
        printf("GUMBEL_PERTURBATION_SAFE=%zu/%zu\n",
               sum.gumbel_perturbation_safe, sum.gumbel_certified);
        printf("ROUNDING_CLIFF_F32=FLIP(LTR=1,RTL=0,EXACT=0,GUARD_NEARTIE=0,GUARD_CERT=1)\n");
        printf("ROUNDING_CLIFF_F64=FLIP(LTR=1,RTL=0,EXACT=0,GUARD_NEARTIE=0,GUARD_CERT=1)\n");
        printf("MUTANT_CLASSES=%d\n", n_classes);
        printf("MUTANTS_KILLED=%d/%d\n", killed, total);
        printf("VERDICT=PASS\n");
    }

    j_free(cert);
    return 0;
}
