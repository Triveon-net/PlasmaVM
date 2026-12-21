// Phase 2: minimal NEON vector subset (LDR/STR Q, add/sub 4S/2D/16B, logical).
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

    add v0.4s, v1.4s, v2.4s
    str q0, [sp, #0]
    sub v0.4s, v1.4s, v2.4s
    str q0, [sp, #16]
    add v0.2d, v1.2d, v2.2d
    str q0, [sp, #32]
    sub v0.16b, v1.16b, v2.16b
    str q0, [sp, #48]

    and v0.16b, v1.16b, v2.16b
    str q0, [sp, #64]
    orr v0.16b, v1.16b, v2.16b
    str q0, [sp, #80]
    eor v0.16b, v1.16b, v2.16b
    str q0, [sp, #96]
    mov v0.16b, v1.16b
    str q0, [sp, #112]

    mov x0, #1
    mov x1, sp
    mov x2, #128
    mov x8, #64
    svc #0

    mov x0, #0
    mov x8, #93
    svc #0

.align 3
lit_a_lo: .quad 0x0000000200000001
lit_a_hi: .quad 0x0000000400000003
lit_b_lo: .quad 0x000000140000000a
lit_b_hi: .quad 0x000000280000001e
