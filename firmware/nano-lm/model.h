// Integer forward pass: 1 layer, d=32, 4 heads, MLP 128, context 8, V=30. Bit-exact Python twin: tools/export.py.
// Weights int8 (scale 2^-S_*), activations Q8.8 int16, K/V cache int8 (>>KS, >>VS). Matvec: dot_q88 in dot.S.
#pragma once
#include <avr/pgmspace.h>
#include "weights.h"
#define MD 32
#define MH 4
#define MF 128
#define MT 8
#define MV 30
#define HD (MD / MH)
#define MAXLEN 20

extern "C" int32_t dot_q88(const int8_t *w, const int16_t *a, uint8_t n8);

static int16_t x[MD], xn[MD], q[MD], hbuf[MF];  // hbuf: K/V scratch, MLP hidden, logits
static int8_t kc[MT][MD], vc[MT][MD];
static uint32_t rng;

static int16_t sat16(int32_t v) { return v > 32767 ? 32767 : v < -32768 ? -32768 : (int16_t)v; }
static int8_t sat8(int16_t v) { return v > 127 ? 127 : v < -128 ? -128 : (int8_t)v; }

// out[r] = sat16((W[r].a >> sh) (+ out[r])). n is a multiple of 8; a and out must not alias.
static void matvec(const int8_t *W, const int16_t *a, int16_t *out, uint8_t n, uint8_t rows, uint8_t sh, uint8_t add) {
  for (uint8_t r = 0; r < rows; r++, W += n) {
    int32_t s = dot_q88(W, a, n >> 3) >> sh;
    if (add) s += out[r];
    out[r] = sat16(s);
  }
}

static uint16_t isqrt32(uint32_t v) {
  uint32_t r = 0, b = 1UL << 30;
  while (b > v) b >>= 2;
  while (b) {
    if (v >= r + b) { v -= r + b; r = (r >> 1) + b; } else r >>= 1;
    b >>= 2;
  }
  return (uint16_t)r;
}

// RMSNorm with int8 gain G (>>sg). Output Q8.8.
static void rmsnorm(const int16_t *a, int16_t *o, const int8_t *G, uint8_t sg) {
  uint32_t ss = 0;
  for (uint8_t i = 0; i < MD; i++) { int16_t t = a[i] >> 2; ss += (uint32_t)((int32_t)t * t); }
  uint16_t r = isqrt32(ss / MD);
  if (!r) r = 1;
  int32_t inv = 0x400000L / r;
  for (uint8_t i = 0; i < MD; i++) {
    int16_t n = sat16((a[i] * inv) >> 16);
    o[i] = sat16(((int32_t)n * (int8_t)pgm_read_byte(&G[i])) >> sg);
  }
}

// Embeds position pos into x and the K/V cache. With full (last position only): attention, MLP and logits in hbuf[0..MV).
static void step(uint8_t tok, uint8_t pos, uint8_t full) {
  for (uint8_t i = 0; i < MD; i++)
    x[i] = (((int16_t)(int8_t)pgm_read_byte(&TOK[tok][i]) << 8) >> S_TOK) +
           (((int16_t)(int8_t)pgm_read_byte(&POS[pos][i]) << 8) >> S_POS);
  rmsnorm(x, xn, G1, S_G1);
  matvec(WK[0], xn, hbuf, MD, MD, S_WK, 0);
  for (uint8_t i = 0; i < MD; i++) kc[pos][i] = sat8(hbuf[i] >> KS);
  matvec(WV[0], xn, hbuf, MD, MD, S_WV, 0);
  for (uint8_t i = 0; i < MD; i++) vc[pos][i] = sat8(hbuf[i] >> VS);
  if (!full) return;
  matvec(WQ[0], xn, q, MD, MD, S_WQ, 0);
  for (uint8_t h = 0; h < MH; h++) {  // pos == MT-1: attend over the whole window
    uint8_t o = h * HD;
    int32_t sc[MT], m = -0x7FFFFFFFL;
    uint16_t e[MT];
    uint32_t sum = 0;
    for (uint8_t t = 0; t <= pos; t++) {
      int32_t s = 0;
      for (uint8_t j = 0; j < HD; j++) s += (int32_t)q[o + j] * kc[t][o + j];
      sc[t] = (s * 23) >> (18 - KS);  // q.k / sqrt(8), in 1/16 units
      if (sc[t] > m) m = sc[t];
    }
    for (uint8_t t = 0; t <= pos; t++) {
      int32_t d = m - sc[t];
      e[t] = pgm_read_word(&EXP_LUT[d > 255 ? 255 : d]);
      sum += e[t];
    }
    uint32_t inv = (1UL << 30) / sum;
    for (uint8_t t = 0; t <= pos; t++) e[t] = (uint16_t)(((uint32_t)e[t] * inv) >> 15);
    for (uint8_t j = 0; j < HD; j++) {
      int32_t acc = 0;
      for (uint8_t t = 0; t <= pos; t++) acc += (int32_t)e[t] * vc[t][o + j];
      xn[o + j] = sat16(acc >> (15 - VS));
    }
  }
  matvec(WO[0], xn, x, MD, MD, S_WO, 1);
  rmsnorm(x, xn, G2, S_G2);
  matvec(W1[0], xn, hbuf, MD, MF, S_W1, 0);
  for (uint8_t i = 0; i < MF; i++) if (hbuf[i] < 0) hbuf[i] = 0;
  matvec(W2[0], hbuf, x, MF, MD, S_W2, 1);
  rmsnorm(x, xn, GF, S_GF);
  matvec(TOK[0], xn, hbuf, MD, MV, S_TOK, 0);  // tied output head: reuses the embedding matrix
}

static uint32_t xs32(void) { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; }

static uint16_t lg_exp(int16_t m, int16_t l, uint16_t kt) {
  int32_t d = ((int32_t)(m - l) * kt) >> 8;
  return pgm_read_word(&EXP_LUT[d > 255 ? 255 : d]);
}

// Window h (newest token in h[MT-1]) -> logits in hbuf, m = max logit. Returns the sum of exp-LUT weights.
// kt = 1600 / (temperature x 100).
static uint32_t dist(const uint8_t *h, uint16_t kt, int16_t &m) {
  for (uint8_t p = 0; p < MT; p++) step(h[p], p, p == MT - 1);
  m = -32768;
  for (uint8_t i = 0; i < MV; i++) if (hbuf[i] > m) m = hbuf[i];
  uint32_t sum = 0;
  for (uint8_t i = 0; i < MV; i++) sum += lg_exp(m, hbuf[i], kt);
  return sum;
}

static uint8_t next_token(const uint8_t *h, uint16_t kt) {
  int16_t m;
  uint32_t r = xs32() % dist(h, kt, m);
  for (uint8_t i = 0; i < MV; i++) {
    uint16_t e = lg_exp(m, hbuf[i], kt);
    if (r < e) return i;
    r -= e;
  }
  return MV - 1;
}
