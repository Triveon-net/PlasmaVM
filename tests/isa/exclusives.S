// Phase 2: exclusive monitors (LDXR/STXR, LDAXR/STLXR, CLREX) and LDAR/STLR.
.text
.global _start
_start:
    sub sp, sp, #512
    add x20, sp, #256          // scratch memory

    // [0] STXR without prior LDXR must fail (status=1) and not write.
    mov x0, #0x1111
    str x0, [x20, #0]
    mov x0, #0x2222
    stxr w1, x0, [x20]
    str x1, [sp, #0]           // 1
    // [8] memory unchanged (0x1111)
    ldr x2, [x20, #0]
    str x2, [sp, #8]

    // [16] LDXR/STXR success (status=0, memory updated)
    ldxr x3, [x20]
    str x3, [sp, #16]          // 0x1111
    mov x4, #0x3333
    stxr w5, x4, [x20]
    str x5, [sp, #24]          // 0
    ldr x6, [x20]
    str x6, [sp, #32]          // 0x3333

    // [40] STXR after monitor consumed must fail
    stxr w7, x4, [x20]
    str x7, [sp, #40]          // 1

    // [48] CLREX clears monitor -> STXR fails
    ldxr x8, [x20]
    clrex
    stxr w9, x4, [x20]
    str x9, [sp, #48]          // 1

    // [56] LDXR/STXR to different address fails
    ldxr x10, [x20]
    add x21, x20, #16
    stxr w11, x4, [x21]
    str x11, [sp, #56]         // 1

    // [64],[72] byte exclusive success
    str xzr, [x20, #32]
    mov x12, #0xaa
    add x21, x20, #32
    ldxrb w13, [x21]
    str x13, [sp, #64]         // 0
    stxrb w14, w12, [x21]
    str x14, [sp, #72]         // 0
    ldr x15, [x20, #32]
    str x15, [sp, #80]         // 0xaa

    // [88],[96] halfword exclusive success
    str xzr, [x20, #40]
    mov x16, #0xbeef
    add x21, x20, #40
    ldxrh w17, [x21]
    stxrh w18, w16, [x21]
    str x18, [sp, #88]         // 0
    ldr x19, [x20, #40]
    str x19, [sp, #96]         // 0xbeef

    // [104],[112] word exclusive success + 32-bit zero extension
    mov w22, #0x80000000
    add x21, x20, #48
    ldxr w23, [x21]
    stxr w24, w22, [x21]
    str x24, [sp, #104]        // 0
    ldr x25, [x20, #48]
    str x25, [sp, #112]        // 0x80000000

    // [120],[128] LDAXR/STLXR
    mov x26, #0x1234
    str x26, [x20, #56]
    add x21, x20, #56
    ldaxr x27, [x21]
    str x27, [sp, #120]
    mov x28, #0x5678
    stlxr w29, x28, [x21]
    str x29, [sp, #128]        // 0
    ldr x30, [x20, #56]
    str x30, [sp, #136]        // 0x5678

    // [144],[152] LDAR/STLR
    mov x1, #0x7777
    add x21, x20, #64
    stlr x1, [x21]
    ldar x2, [x21]
    str x2, [sp, #144]
    str x1, [sp, #152]

    // write 20 words = 160 bytes
    mov x0, #1
    mov x1, sp
    mov x2, #160
    mov x8, #64
    svc #0

    mov x0, #0
    mov x8, #93
    svc #0
