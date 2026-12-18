; Hand-written dot product kernels, avr-gcc ABI. w is in PROGMEM, n8 = n / 8 (loop unrolled 8x).
; Returns int32 in r22..r25. Clobbers r18-r27, r30-r31, r0; leaves r1 zero.

  .section .text.dot_i8,"ax",@progbits
  .global dot_i8
; int32_t dot_i8(const int8_t *w, const int8_t *a, uint8_t n8)  ~12 cycles/MAC
dot_i8:
  movw r30, r24
  movw r26, r22
  clr r22
  clr r23
  movw r24, r22
1:
  .rept 8
  lpm r18, Z+
  ld r19, X+
  muls r18, r19        ; r1:r0 = w*a, C = sign
  sbc r21, r21         ; sign extension: 0x00 / 0xFF
  add r22, r0
  adc r23, r1
  adc r24, r21
  adc r25, r21
  .endr
  dec r20
  breq 2f
  rjmp 1b
2:
  clr r1
  ret

  .section .text.dot_q88,"ax",@progbits
  .global dot_q88
; int32_t dot_q88(const int8_t *w, const int16_t *a, uint8_t n8)  ~20 cycles/MAC
dot_q88:
  movw r30, r24
  movw r26, r22
  clr r22
  clr r23
  movw r24, r22
1:
  .rept 8
  lpm r18, Z+
  ld r19, X+           ; a low byte (unsigned)
  ld r21, X+           ; a high byte (signed)
  mulsu r18, r19       ; w*lo
  sbc r19, r19
  add r22, r0
  adc r23, r1
  adc r24, r19
  adc r25, r19
  muls r18, r21        ; w*hi, added shifted by 8 bits
  sbc r21, r21
  add r23, r0
  adc r24, r1
  adc r25, r21
  .endr
  dec r20
  breq 2f
  rjmp 1b
2:
  clr r1
  ret
