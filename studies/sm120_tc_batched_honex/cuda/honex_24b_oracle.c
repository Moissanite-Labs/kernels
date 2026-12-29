/*
 * SPDX-License-Identifier: Apache-2.0
 * Pure ISO C11 wrapper around the unmodified Hone-X 24B reference header
 * (`honex_24b_ref.h`), compiled with `-std=c11` and linked as the zero-shared-code
 * host oracle for bit-for-bit GPU epilogue parity verification.
 */
#include "honex_24b_ref.h"
#include <stddef.h>
#include <stdint.h>

size_t honex24_c11_state_sizeof(void) {
    return sizeof(HoneX24State);
}

HoneX24Config honex24_c11_default_config(uint32_t p_star_q16) {
    return honex24_default_config(p_star_q16);
}

int honex24_c11_validate_config(const HoneX24Config *cfg) {
    return honex24_validate_config(cfg);
}

void honex24_c11_init(HoneX24State *st, int64_t tau0_q32) {
    honex24_init(st, tau0_q32);
}

int honex24_c11_step(HoneX24State *st, const HoneX24Config *cfg, int64_t margin_q32) {
    return honex24_step(st, cfg, margin_q32);
}
