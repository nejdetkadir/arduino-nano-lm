// Serial protocol, 115200 baud, one command per line:
//   i                               -> "model <tag>"
//   g <count> <temp x100> <seed> [prefix]
//                                   -> "<name>\t<ms>" per name, then "ok <total ms>"
//   l <name>                        -> "<weight>/<sum>" per character and the end token, at temperature 1
//   m                               -> lowest free RAM since reset, in bytes
// The prefix is lowercase UTF-8 (e.g. "kara"). `tools/export.py ref` must print the same names for the same command.
#include "model.h"

static char line[64];
static uint8_t len, over;

static void printTok(uint8_t t) {
  char c;
  for (const char *p = CH[t]; (c = pgm_read_byte(p)); p++) Serial.write(c);
}

// Parses one UTF-8 letter into a token and advances s. Returns 0 if the letter is not in the vocabulary.
static uint8_t parseTok(const char *&s) {
  for (uint8_t t = 1; t < MV; t++) {
    uint8_t k = 0;
    char c;
    while ((c = pgm_read_byte(&CH[t][k])) && s[k] == c) k++;
    if (!c) { s += k; return t; }
  }
  return 0;
}

static void gen(char *args) {
  uint16_t n = strtoul(args, &args, 10), t100 = strtoul(args, &args, 10);
  rng = strtoul(args, &args, 10);
  if (!rng) rng = 2463534242UL;
  while (*args == ' ') args++;
  uint8_t pre[MAXLEN], np = 0;
  for (const char *s = args; *s;) {
    uint8_t t = parseTok(s);
    if (!t || np == MAXLEN) { Serial.println(F("err prefix")); return; }
    pre[np++] = t;
  }
  uint16_t kt = 1600 / (t100 ? t100 : 1);
  uint32_t t0 = millis();
  for (uint16_t k = 0; k < n; k++) {
    uint32_t ts = millis();
    uint8_t h[MT] = {0}, l = 0;
    for (uint8_t i = 0; i < np; i++) { memmove(h, h + 1, MT - 1); h[MT - 1] = pre[i]; printTok(pre[i]); l++; }
    while (l < MAXLEN) {
      uint8_t t = next_token(h, kt);
      if (!t) break;
      memmove(h, h + 1, MT - 1);
      h[MT - 1] = t;
      printTok(t);
      l++;
    }
    Serial.write('\t');
    Serial.println(millis() - ts);
  }
  Serial.print(F("ok "));
  Serial.println(millis() - t0);
}

extern uint8_t _end;  // end of .bss; there is no heap, so everything above it belongs to the stack

static void score(const char *s) {
  while (*s == ' ') s++;
  uint8_t h[MT] = {0};
  for (;;) {
    uint8_t t = *s ? parseTok(s) : 0;
    if (*s && !t) { Serial.println(F("err name")); return; }
    int16_t m;
    uint32_t sum = dist(h, 16, m);
    Serial.print(lg_exp(m, hbuf[t], 16)); Serial.write('/'); Serial.print(sum); Serial.write(' ');
    if (!t) break;
    memmove(h, h + 1, MT - 1);
    h[MT - 1] = t;
  }
  Serial.println();
}

void setup() {
  for (uint8_t *p = &_end; p < (uint8_t *)SP - 32; p++) *p = 0xAA;
  Serial.begin(115200);
  Serial.println(F("nano-lm " MODEL_NAME " ready"));
}

void loop() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\r') continue;
    if (c != '\n') { if (len < sizeof(line) - 1) line[len++] = c; else over = 1; continue; }
    line[len] = 0;
    len = 0;
    char cmd = line[1] == ' ' || !line[1] ? line[0] : 0;
    if (over) { over = 0; Serial.println(F("err line too long")); }
    else if (cmd == 'i') { Serial.print(F("model ")); Serial.println(F(MODEL_NAME)); }
    else if (cmd == 'g') gen(line + 1);
    else if (cmd == 'l') score(line + 1);
    else if (cmd == 'm') { uint8_t *p = &_end; while (*p == 0xAA && p < (uint8_t *)SP) p++; Serial.println(p - &_end); }
    else Serial.println(F("err usage: i | g <count> <temp x100> <seed> [prefix] | l <name> | m"));
  }
}
