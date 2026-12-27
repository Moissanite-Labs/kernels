/* The arithmetic behind the demos on index.html, with no DOM access.
 * Each block names the source file it follows, so it can be checked against it. */
(function (root) {
  'use strict';

  /* --- 16-weight packet: cuda/sm86/hf_reference_sm86_a16_blockh4.cu,
   *     include/silikernels_v2_contracts.h ---------------------------------- */
  const popc = (x) => { let c = 0; for (x >>>= 0; x; x &= x - 1) c++; return c; };
  const signed4 = (n) => (n & 8 ? n - 16 : n);

  // Two 32-bit words from 16 nibbles. Weight 0 sits in the lowest four bits.
  function words(nib) {
    let lo = 0, hi = 0;
    for (let i = 0; i < 8; i++) { lo |= nib[i] << (4 * i); hi |= nib[i + 8] << (4 * i); }
    return { lo: lo >>> 0, hi: hi >>> 0 };
  }

  // One XOR-and-mask, then five parity counts.
  function syndrome(lo, hi) {
    const px = ((lo ^ hi) & 0x11111111) >>> 0;
    const p0 = popc(px) & 1;
    const s = [popc(px & 0x10101010) & 1, popc(px & 0x11001100) & 1,
      popc(px & 0x11110000) & 1, popc(hi & 0x11111111) & 1];
    const pos = s[0] | (s[1] << 1) | (s[2] << 2) | (s[3] << 3);
    const verdict = !p0 && !pos ? 'clean' : p0 ? 'single' : 'double';
    return { px, p0, s, pos, verdict };
  }

  // Nudge weights toward zero until the check row is a valid codeword.
  function encode(values) {
    const v = values.slice();
    const odd = v.reduce((m, x, i) => m | ((x & 1) << i), 0);
    const p0 = popc(odd) & 1;
    const syn = (popc(odd & 0xAAAA) & 1) | ((popc(odd & 0xCCCC) & 1) << 1)
      | ((popc(odd & 0xF0F0) & 1) << 2) | ((popc(odd & 0xFF00) & 1) << 3);
    const nudge = (i) => { v[i] += v[i] >= 0 ? -1 : 1; };
    if (p0) nudge(syn);
    else if (syn) {
      let m = 0;
      v.forEach((x, i) => { if (Math.abs(x) < Math.abs(v[m])) m = i; });
      nudge(m); nudge(m ^ syn);
    }
    return v.map((x) => x & 15);
  }

  const h4 = ([a, b, c, d]) => [a + b + c + d, a - b + c - d, a + b - c - d, a - b - c + d];

  /* --- 4-bit block rounding: studies/sm120_joint1b_fouroversix_dekker -------
   *     Simplified: the block scale is kept exact instead of rounded to 8 bits,
   *     and the stored mean is kept exact instead of rounded to 16 bits. */
  const GRID = [0, 0.5, 1, 1.5, 2, 3, 4, 6];
  function e2m1(x) {
    const a = Math.abs(x);
    const m = a <= 0.25 ? 0 : a < 0.75 ? 1 : a <= 1.25 ? 2 : a < 1.75 ? 3
      : a <= 2.5 ? 4 : a < 3.5 ? 5 : a <= 5 ? 6 : 7;
    return (x < 0 ? -1 : 1) * GRID[m];
  }
  function roundBlock(x) {
    const s = Math.max(...x.map(Math.abs)) / 6;
    return s ? x.map((v) => e2m1(v / s) * s) : x.slice();
  }
  function fwht16(x) {
    const y = x.slice();
    for (let h = 1; h < 16; h *= 2)
      for (let i = 0; i < 16; i += 2 * h)
        for (let j = i; j < i + h; j++) { const a = y[j], b = y[j + h]; y[j] = a + b; y[j + h] = a - b; }
    return y.map((v) => v / 4);
  }
  const relErr = (x, y) => Math.sqrt(x.reduce((s, v, i) => s + (v - y[i]) ** 2, 0)
    / (x.reduce((s, v) => s + v * v, 0) || 1));
  function threeWays(x) {
    const mean = x.reduce((a, b) => a + b, 0) / 16;
    const plain = roundBlock(x);
    const rot = fwht16(roundBlock(fwht16(x)));
    const h = fwht16(x); h[0] = 0;
    const cen = fwht16(roundBlock(h)).map((v) => v + mean);
    return { plain, rot, cen, err: { plain: relErr(x, plain), rot: relErr(x, rot), cen: relErr(x, cen) } };
  }

  /* --- 2x2 determinant in 32-bit floats:
   *     studies/sm120_joint1b_fouroversix_dekker/cuda/dekker_equivariant_det2x2_bench.cu
   *     Exact for integers below 2^24: products stay below 2^48, so the double
   *     arithmetic inside fma() is exact before the single rounding. */
  const f = Math.fround;
  const fma = (a, b, c) => f(a * b + c);
  const mul = (a, b) => f(a * b);
  const twoSum = (a, b) => { const s = f(a + b), z = f(s - a); return [s, f(f(a - f(s - z)) + f(b - z))]; };
  const det = {
    exact: (a, b, c, d) => a * d - b * c,
    fma: (a, b, c, d) => fma(a, d, -mul(b, c)),
    strict: (a, b, c, d) => f(mul(a, d) - mul(b, c)),
    kahan: (a, b, c, d) => { const w = mul(b, c); return f(fma(a, d, -w) + fma(-b, c, w)); },
    twotier: (a, b, c, d) => {
      const p1 = mul(a, d), p2 = mul(b, c), fast = f(p1 - p2);
      if (Math.abs(fast) > mul(2 ** -21, f(Math.abs(p1) + Math.abs(p2)))) return fast;
      const e1 = fma(a, d, -p1), e2 = fma(b, c, -p2);
      const [sLo, tLo] = twoSum(e1, -e2);
      const [rHi, rLo] = twoSum(fast, sLo);
      return f(rHi + f(rLo + tLo));
    },
  };

  /* --- Spill addresses: doorbell_expdec_dda_certs/doorbell.py --------------- */
  // Five requests, one sequence, two passes, two layers, two cache slots.
  const REQUESTS = [[0, 0], [0, 1], [1, 0], [1, 1], [0, 0]];
  function spillTrace(withPass) {
    const addr = ([p, l]) => (withPass ? p * 2 + l : l);
    const slots = [null, null], store = {}, truth = {}, steps = [];
    let hand = 0;
    REQUESTS.forEach((key, i) => {
      let slot = slots.findIndex((s) => s && String(s.key) === String(key)), evicted = null, value;
      if (slot < 0) {
        slot = hand;
        if (slots[slot]) {
          evicted = { key: slots[slot].key, value: slots[slot].value, addr: addr(slots[slot].key) };
          store[evicted.addr] = evicted.value;
        }
        value = store[addr(key)] || 0;
        hand = (hand + 1) % 2;
      } else value = slots[slot].value;
      const want = truth[key] || 0;
      truth[key] = i + 1;
      slots[slot] = { key, value: i + 1 };
      steps.push({ key, slot, addr: addr(key), evicted, read: value, want,
        slots: slots.map((s) => s && { ...s }), store: { ...store } });
    });
    return steps;
  }

  const api = { popc, signed4, words, syndrome, encode, h4, GRID, e2m1, roundBlock, fwht16, relErr,
    threeWays, det, spillTrace };
  if (typeof module !== 'undefined') module.exports = api; else root.Kernels = api;
})(this);
