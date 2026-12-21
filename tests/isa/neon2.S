// Phase 2: NEON vector multiply (MUL/MLA), compare (CMGT/CMHI),
// DUP (general) and UMOV/INS (element <-> GPR).
.text
.global _start
_start:
    sub sp, sp, #1024
    add x20, sp, #512

    ldr x0, lit_a_lo
    ldr x1, lit_a_hi
    str x0, [x20, #0]
    str x1, [x20, #8]
    ldr x2, lit_b_lo
    ldr x3, lit_b_hi
    str x2, [x20, #16]
    str x3, [x20, #24]

    ldr q1, [x20]
    ldr q2, [x20, #16]

    // MUL / MLA (4S, 8H, 16B)
    mul v0.4s, v1.4s, v2.4s
    str q0, [sp, #0]
    mov v0.16b, v1.16b
    mla v0.4s, v1.4s, v2.4s
    str q0, [sp, #16]
    mul v0.8h, v1.8h, v2.8h
    str q0, [sp, #32]
    mla v0.8h, v1.8h, v2.8h
    str q0, [sp, #48]
    mul v0.16b, v1.16b, v2.16b
    str q0, [sp, #64]

    // CMGT (signed) / CMHI (unsigned)
    cmgt v0.4s, v1.4s, v2.4s
    str q0, [sp, #80]
    cmhi v0.4s, v1.4s, v2.4s
    str q0, [sp, #96]
    cmgt v0.8h, v1.8h, v2.8h
    str q0, [sp, #112]
    cmhi v0.8h, v1.8h, v2.8h
    str q0, [sp, #128]

    // DUP (general)
    mov w4, #0x1234
    dup v0.4s, w4
    str q0, [sp, #144]
    mov w4, #0xab
    dup v0.16b, w4
    str q0, [sp, #160]
    mov w4, #0xbeef
    dup v0.8h, w4
    str q0, [sp, #176]
    ldr x4, lit_d
    dup v0.2d, x4
    str q0, [sp, #192]

    // UMOV / INS
    umov w5, v1.s[1]
    str x5, [sp, #208]
    umov x6, v1.d[1]
    str x6, [sp, #216]
    mov v0.16b, v2.16b
    mov w7, #0x77
    ins v0.s[2], w7
    ins v0.d[1], x6
    str q0, [sp, #224]
    mov v3.16b, v1.16b
    ins v3.s[1], w5
    umov w8, v3.s[1]
    str x8, [sp, #240]

    mov x0, #1
    mov x1, sp
    mov x2, #256
    mov x8, #64
    svc #0

    mov x0, #0
    mov x8, #93
    svc #0

.align 3
lit_a_lo: .quad 0x0000000400000003
lit_a_hi: .quad 0xfffffffd00000007
lit_b_lo: .quad 0x0000000500000002
lit_b_hi: .quad 0x0000000300000006
lit_d:    .quad 0x1122334455667788
