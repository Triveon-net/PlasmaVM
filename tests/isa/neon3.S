// Phase 2: broad NEON test (copy/imm/shift/permute/tbl/ext/across/ldst/comparisons).
.text
.global _start
_start:
    sub sp, sp, #0x1000
    sub sp, sp, #0x800
    add x19, sp, #2048
    add x20, sp, #3072

    ldr x0, lit_a_lo
    ldr x1, lit_a_hi
    str x0, [x19, #0]
    str x1, [x19, #8]
    ldr x0, lit_b_lo
    ldr x1, lit_b_hi
    str x0, [x19, #16]
    str x1, [x19, #24]
    ldr q1, [x19]
    ldr q2, [x19, #16]

    // Modified immediates
    movi v0.4s, #0x12
    str q0, [sp, #0]
    movi v0.4s, #0x12, lsl #8
    str q0, [sp, #16]
    mvni v0.4s, #0x12
    str q0, [sp, #32]
    movi v0.8h, #0x34, lsl #8
    str q0, [sp, #48]
    movi v0.16b, #0x5a
    str q0, [sp, #64]
    movi v0.2d, #0xff00ff00ff00ff00
    str q0, [sp, #80]
    movi v0.4s, #0x12, msl #8
    str q0, [sp, #96]

    // Copy / element moves
    dup v0.8h, v1.h[2]
    str q0, [sp, #112]
    mov v0.16b, v1.16b
    ins v0.s[1], v2.s[2]
    str q0, [sp, #128]
    ins v0.d[1], x0
    str q0, [sp, #144]
    smov x4, v1.b[2]
    str x4, [sp, #160]
    umov w5, v2.h[3]
    str x5, [sp, #168]
    umov x6, v2.d[1]
    str x6, [sp, #176]

    // Shifts
    shl v0.4s, v1.4s, #5
    str q0, [sp, #192]
    sshr v0.4s, v1.4s, #3
    str q0, [sp, #208]
    ushr v0.16b, v1.16b, #2
    str q0, [sp, #224]
    shl v0.8h, v2.8h, #1
    str q0, [sp, #240]
    sshll v0.4s, v1.4h, #2
    str q0, [sp, #256]
    ushll2 v0.4s, v1.8h, #1
    str q0, [sp, #272]
    sri v0.4s, v1.4s, #7
    str q0, [sp, #288]
    sri v0.4s, v2.4s, #7
    str q0, [sp, #304]

    // Permute
    zip1 v0.4s, v1.4s, v2.4s
    str q0, [sp, #320]
    zip2 v0.4s, v1.4s, v2.4s
    str q0, [sp, #336]
    uzp1 v0.8h, v1.8h, v2.8h
    str q0, [sp, #352]
    trn1 v0.8h, v1.8h, v2.8h
    str q0, [sp, #368]
    trn2 v0.16b, v1.16b, v2.16b
    str q0, [sp, #384]
    ext v0.16b, v1.16b, v2.16b, #5
    str q0, [sp, #400]
    ext v0.8b, v1.8b, v2.8b, #3
    str q0, [sp, #416]

    // TBL / TBX
    mov v0.16b, v1.16b
    tbl v0.16b, {v2.16b}, v1.16b
    str q0, [sp, #432]
    tbx v0.16b, {v2.16b}, v1.16b
    str q0, [sp, #448]

    // Across lanes
    addv b0, v1.16b
    str q0, [sp, #464]
    smaxv b0, v1.16b
    str q0, [sp, #480]
    uminv h0, v1.8h
    str q0, [sp, #496]
    saddlv h0, v1.8b
    str q0, [sp, #512]
    uaddlv s0, v1.4h
    str q0, [sp, #528]

    // Two-register misc
    cmeq v0.4s, v1.4s, #0
    str q0, [sp, #544]
    cmgt v0.4s, v1.4s, #0
    str q0, [sp, #560]
    cmle v0.4s, v1.4s, #0
    str q0, [sp, #576]
    abs v0.4s, v1.4s
    str q0, [sp, #592]
    neg v0.8h, v1.8h
    str q0, [sp, #608]
    cnt v0.16b, v1.16b
    str q0, [sp, #624]
    not v0.16b, v1.16b
    str q0, [sp, #640]
    rev16 v0.16b, v1.16b
    str q0, [sp, #656]
    rev32 v0.16b, v1.16b
    str q0, [sp, #672]
    rev64 v0.4s, v1.4s
    str q0, [sp, #688]

    // Three-same
    addp v0.4s, v1.4s, v2.4s
    str q0, [sp, #704]
    smaxp v0.4s, v1.4s, v2.4s
    str q0, [sp, #720]
    uminp v0.8h, v1.8h, v2.8h
    str q0, [sp, #736]
    sabd v0.4s, v1.4s, v2.4s
    str q0, [sp, #752]
    saba v0.4s, v1.4s, v2.4s
    str q0, [sp, #768]
    mls v1.4s, v2.4s, v2.4s
    str q1, [sp, #784]
    pmul v0.16b, v1.16b, v2.16b
    str q0, [sp, #800]
    bsl v0.16b, v1.16b, v2.16b
    str q0, [sp, #816]
    bit v0.16b, v1.16b, v2.16b
    str q0, [sp, #832]
    bif v0.16b, v1.16b, v2.16b
    str q0, [sp, #848]
    cmeq v0.4s, v1.4s, v2.4s
    str q0, [sp, #864]
    cmge v0.8h, v1.8h, v2.8h
    str q0, [sp, #880]
    sshl v0.4s, v1.4s, v2.4s
    str q0, [sp, #896]
    ushl v0.4s, v1.4s, v2.4s
    str q0, [sp, #912]

    // Load/store structures
    st1 {v1.4s, v2.4s}, [x20]
    ld1 {v4.4s, v5.4s}, [x20]
    str q4, [sp, #928]
    str q5, [sp, #944]
    ld1r {v0.4s}, [x19]
    str q0, [sp, #960]
    ld2r {v0.4s, v1.4s}, [x19]
    str q0, [sp, #976]
    str q1, [sp, #992]
    mov v0.16b, v2.16b
    ld1 {v0.s}[1], [x19]
    str q0, [sp, #1008]
    st1 {v0.s}[1], [x20]
    ld1 {v6.4s}, [x20]
    str q6, [sp, #1024]
    mov v0.16b, v2.16b
    st1 {v0.4s}, [x20]
    mov x21, #16
    ld1 {v7.4s}, [x20], x21
    str q7, [sp, #1040]

    mov x0, #1
    mov x1, sp
    mov x2, #1088
    mov x8, #64
    svc #0

    mov x0, #0
    mov x8, #93
    svc #0

.align 3
lit_a_lo: .quad 0xdeadc0de80ff7f01
lit_a_hi: .quad 0x0000000300000002
lit_b_lo: .quad 0x0000000510203040
lit_b_hi: .quad 0xfffffff800000010
