// Round 7: scalar FP immediate FMOV, FCCMP/FCCMPE and narrowing extracts
// (XTN/SQXTUN/SQXTN/UQXTN).
.text
.global _start
_start:
    sub sp, sp, #512

    // [0] fmov d0, #1.25
    fmov d0, #1.25
    str d0, [sp, #0]
    // [8] fmov d0, #26.0
    fmov d0, #26.0
    str d0, [sp, #8]
    // [16] fmov s0, #1.0
    fmov s0, #1.0
    str s0, [sp, #16]
    str wzr, [sp, #20]
    // [24] fmov s0, #-0.5
    fmov s0, #-0.5
    str s0, [sp, #24]
    str wzr, [sp, #28]

    ldr d1, c_2p5
    ldr d2, c_4

    // [32] fccmp condition true (eq): d1 < d2 -> NZCV = 0x8
    cmp xzr, xzr
    fccmp d1, d2, #5, eq
    mrs x3, nzcv
    str x3, [sp, #32]
    // [40] fccmp condition false (ne): NZCV = imm4 = 5
    cmp xzr, xzr
    fccmp d1, d2, #5, ne
    mrs x3, nzcv
    str x3, [sp, #40]
    // [48] fccmpe condition true (eq): equal -> NZCV = 0x6
    cmp xzr, xzr
    fccmpe d1, d1, #0, eq
    mrs x3, nzcv
    str x3, [sp, #48]
    // [56] fccmp unordered NaN vs 1.0 -> NZCV = 0x3
    fmov d3, #1.0
    ldr d4, c_nan
    cmp xzr, xzr
    fccmp d4, d3, #0, eq
    mrs x3, nzcv
    str x3, [sp, #56]

    // Narrowing sources at aligned stack slots.
    ldr x0, src_q0_lo
    ldr x1, src_q0_hi
    ldr x2, src_q1_lo
    ldr x3, src_q1_hi
    str x0, [sp, #400]
    str x1, [sp, #408]
    str x2, [sp, #416]
    str x3, [sp, #424]
    ldr q0, [sp, #400]
    ldr q1, [sp, #416]

    // [64] xtn v2.2s, v0.2d (truncate low 32 bits)
    xtn v2.2s, v0.2d
    str d2, [sp, #64]
    // [80] xtn2 v2.4s, v0.2d (upper half narrowed, lower preserved)
    ldr q3, [sp, #400]
    xtn2 v3.4s, v0.2d
    str q3, [sp, #80]
    // [96] sqxtn v2.2s, v0.2d (signed saturate)
    sqxtn v2.2s, v0.2d
    str d2, [sp, #96]
    // [104] sqxtn v2.4h, v0.4s
    sqxtn v2.4h, v0.4s
    str d2, [sp, #104]
    // [112] uqxtn v2.4h, v0.4s (unsigned source saturate)
    uqxtn v2.4h, v0.4s
    str d2, [sp, #112]
    // [120] sqxtun v2.4h, v0.4s (signed source -> unsigned saturate)
    sqxtun v2.4h, v0.4s
    str d2, [sp, #120]
    // [128] xtn v2.8b, v0.8h
    xtn v2.8b, v0.8h
    str d2, [sp, #128]
    // [144] xtn2 v2.16b, v1.8h with preserved lower byte lanes
    ldr q3, [sp, #400]
    xtn2 v3.16b, v1.8h
    str q3, [sp, #144]
    // [160] sqxtn v2.8b, v0.8h
    sqxtn v2.8b, v0.8h
    str d2, [sp, #160]
    // [168] uqxtn v2.8b, v0.8h
    uqxtn v2.8b, v0.8h
    str d2, [sp, #168]
    // [176] sqxtun v2.8b, v0.8h
    sqxtun v2.8b, v0.8h
    str d2, [sp, #176]
    // [184] sqxtn with rd == rn alias (v4.4h <- v4.4s)
    mov v4.16b, v0.16b
    sqxtn v4.4h, v4.4s
    str d4, [sp, #184]
    // [192] uqxtn with rd == rn alias
    mov v5.16b, v0.16b
    uqxtn v5.4h, v5.4s
    str d5, [sp, #192]
    // [200] scalar DUP (element): mov s0, v1.s[2]
    mov s0, v1.s[2]
    str s0, [sp, #200]
    str wzr, [sp, #204]
    // [208] scalar DUP d: mov d0, v0.d[1]
    mov d0, v0.d[1]
    str d0, [sp, #208]
    // [216] scalar DUP h: mov h0, v1.h[5]
    str xzr, [sp, #216]
    mov h0, v1.h[5]
    str h0, [sp, #216]
    // [224] scalar DUP b: mov b0, v0.b[7]
    str xzr, [sp, #224]
    mov b0, v0.b[7]
    str b0, [sp, #224]
    // [232] spare zero slot
    str xzr, [sp, #232]
    // [240] scalar FABD double: |2.5 - 4.0| = 1.5
    ldr d1, c_2p5
    ldr d2, c_4
    fabd d0, d1, d2
    str d0, [sp, #240]
    // [248] scalar FABD single: |1.0 - 3.0| = 2.0
    fmov s0, #1.0
    fmov s1, #3.0
    fabd s2, s0, s1
    str s2, [sp, #248]
    str wzr, [sp, #252]
    // [256] fmov v0.d[1], x3 (keep lower d lane)
    ldr q0, [sp, #400]
    ldr x3, c_hi64
    fmov v0.d[1], x3
    str q0, [sp, #256]
    // [272] ushr d0, d1, #32
    ldr x4, c_shift
    fmov d1, x4
    ushr d0, d1, #32
    str d0, [sp, #272]
    // [280] sshr d0, d1, #32 (negative input)
    ldr x4, c_negshift
    fmov d1, x4
    sshr d0, d1, #32
    str d0, [sp, #280]
    // [288] shl d0, d1, #32
    ldr x4, c_shift
    fmov d1, x4
    shl d0, d1, #32
    str d0, [sp, #288]
    // reload narrowing test sources (v0 was modified by the fmov test above)
    ldr q0, [sp, #400]
    ldr q1, [sp, #416]
    // [296] zero slot
    str xzr, [sp, #296]
    // [304] saddw v2.4s, v0.4s, v1.4h
    saddw v2.4s, v0.4s, v1.4h
    str q2, [sp, #304]
    // [320] shrn v2.2s, v0.2d, #32
    shrn v2.2s, v0.2d, #32
    str d2, [sp, #320]
    str xzr, [sp, #328]
    // [336] shrn2 v2.4s, v1.2d, #20 (lower half preserved from v0)
    mov v2.16b, v0.16b
    shrn2 v2.4s, v1.2d, #20
    str q2, [sp, #336]
    // [352] rshrn v2.2s, v0.2d, #32
    rshrn v2.2s, v0.2d, #32
    str d2, [sp, #352]
    // [360] sqshrn v2.2s, v0.2d, #32
    sqshrn v2.2s, v0.2d, #32
    str d2, [sp, #360]
    // [368] uqshrn v2.2s, v0.2d, #32
    uqshrn v2.2s, v0.2d, #32
    str d2, [sp, #368]
    // [376] sqshrun v2.2s, v0.2d, #32
    sqshrun v2.2s, v0.2d, #32
    str d2, [sp, #376]
    // [384] saddl v2.4s, v0.4h, v1.4h
    saddl v2.4s, v0.4h, v1.4h
    str q2, [sp, #384]
    // [432] smull v2.4s, v0.4h, v1.4h
    smull v2.4s, v0.4h, v1.4h
    str q2, [sp, #432]
    // [448] addhn v2.2s, v0.2d, v1.2d
    addhn v2.2s, v0.2d, v1.2d
    str d2, [sp, #448]

    mov x0, #1
    mov x1, sp
    mov x2, #456
    mov x8, #64
    svc #0

    mov x0, #0
    mov x8, #93
    svc #0

.align 3
c_2p5: .quad 0x4004000000000000
c_4:   .quad 0x4010000000000000
c_nan: .quad 0x7ff8000000000000
// q0: four 32-bit signed values (for sqxtn/uqxtn/sqxtun .4h):
//   lanes: -40000 (0xffff63c0), 40000 (0x00009c40), -1, 70000 (0x00011170)
// and as 2x64-bit: 0x00009c40ffff63c0, 0x00011170ffffffff
src_q0_lo: .quad 0x00009c40ffff63c0
src_q0_hi: .quad 0x00011170ffffffff
// q1: 8x16-bit values for 8b narrow:
//   halfwords little-endian: -200 (0xff38), 200 (0x00c8), -1 (0xffff),
//   300 (0x012c), -300 (0xfed4), 127 (0x007f), 128 (0x0080), 255 (0x00ff)
src_q1_lo: .quad 0x012cffff00c8ff38
src_q1_hi: .quad 0x00ff0080007ffed4
c_hi64:    .quad 0x1122334455667788
c_shift:   .quad 0x00009c40ffff63c0
c_negshift: .quad 0xffffffff00009c40
