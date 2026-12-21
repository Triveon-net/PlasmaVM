// Phase 2: scalar FP subset (double/single arithmetic, fused, compare, cvt, fmov, mem).
.text
.global _start
_start:
    sub sp, sp, #512

    ldr d1, c_2p5
    ldr d2, c_4
    ldr d3, c_1
    ldr d4, c_9
    ldr d5, c_neg3p5

    // [0] fadd
    fadd d0, d1, d2
    str d0, [sp, #0]
    // [8] fsub
    fsub d0, d1, d2
    str d0, [sp, #8]
    // [16] fmul
    fmul d0, d1, d2
    str d0, [sp, #16]
    // [24] fdiv
    fdiv d0, d1, d2
    str d0, [sp, #24]

    // [32] fmadd = c + a*b = 1 + 10 = 11
    fmadd d0, d1, d2, d3
    str d0, [sp, #32]
    // [40] fmsub = c - a*b = -9
    fmsub d0, d1, d2, d3
    str d0, [sp, #40]
    // [48] fnmadd = -11
    fnmadd d0, d1, d2, d3
    str d0, [sp, #48]
    // [56] fnmsub = 9
    fnmsub d0, d1, d2, d3
    str d0, [sp, #56]

    // [64] fneg
    fneg d0, d1
    str d0, [sp, #64]
    // [72] fabs of -3.5
    fabs d0, d5
    str d0, [sp, #72]
    // [80] fsqrt(9) = 3
    fsqrt d0, d4
    str d0, [sp, #80]

    // [88] single fadd 1.5 + 2.5 = 4.0, converted to double
    ldr s3, c_1p5f
    ldr s4, c_2p5f
    fadd s0, s3, s4
    fcvt d0, s0
    str d0, [sp, #88]

    // [96] fcvt d,s (1.5)
    fcvt d0, s3
    str d0, [sp, #96]

    // [104] fcvt s,d then back to double
    fcvt s0, d1
    fcvt d0, s0
    str d0, [sp, #104]

    // [112] fmov x0, d1 (raw bits of 2.5)
    fmov x0, d1
    str x0, [sp, #112]

    // [120] fmov d0, x1 (raw bits of 12.5)
    ldr x1, c_12p5_bits
    fmov d0, x1
    str d0, [sp, #120]

    // [128] fmov s0, w0 (raw bits of 3.0f), convert to double
    ldr w0, c_3f_bits
    fmov s0, w0
    fcvt d0, s0
    str d0, [sp, #128]

    // [136] fcmp equal -> 1
    mov x3, #1
    mov x4, #0
    fcmp d1, d1
    csel x2, x3, x4, eq
    str x2, [sp, #136]

    // [144] fcmp less (2.5 < 4.0) -> 1
    fcmp d1, d2
    csel x2, x3, x4, lt
    str x2, [sp, #144]

    // [152] fcmp greater (4.0 > 2.5) -> 1
    fcmp d2, d1
    csel x2, x3, x4, gt
    str x2, [sp, #152]

    // [160] fcsel (condition lt true from fcmp d1, d2 -> pick d1=2.5)
    fcmp d1, d2
    fcsel d6, d1, d2, lt
    str d6, [sp, #160]

    // [168..192] fmax/fmin/fmaxnm/fminnm
    fmax d0, d1, d2
    str d0, [sp, #168]
    fmin d0, d1, d2
    str d0, [sp, #176]
    fmaxnm d0, d1, d2
    str d0, [sp, #184]
    fminnm d0, d1, d2
    str d0, [sp, #192]

    // [200] ldr/str d roundtrip via stack scratch
    str d1, [sp, #400]
    ldr d0, [sp, #400]
    fmov x0, d0
    str x0, [sp, #200]

    // write 26 words = 208 bytes
    mov x0, #1
    mov x1, sp
    mov x2, #208
    mov x8, #64
    svc #0

    mov x0, #0
    mov x8, #93
    svc #0

.align 3
c_2p5:       .quad 0x4004000000000000
c_4:         .quad 0x4010000000000000
c_1:         .quad 0x3ff0000000000000
c_9:         .quad 0x4022000000000000
c_neg3p5:    .quad 0xc00c000000000000
c_12p5_bits: .quad 0x4029000000000000
c_1p5f:      .word 0x3fc00000
c_2p5f:      .word 0x40200000
c_3f_bits:   .word 0x40400000
