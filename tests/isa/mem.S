// Phase 0 load/store / addressing-mode test (32 result words on stdout).
.text
.global _start
_start:
    sub sp, sp, #1024
    add x20, sp, #512          // scratch memory area

    movz x0, #0x7788
    movk x0, #0x5566, lsl #16
    movk x0, #0x3344, lsl #32
    movk x0, #0x1122, lsl #48  // x0 = 0x1122334455667788
    str x0, [x20, #0]

    movz x1, #0xff00
    movk x1, #0xeeff, lsl #16
    movk x1, #0xddcc, lsl #32
    movk x1, #0x99aa, lsl #48  // x1 = 0x99aabbccddeeff00
    str x1, [x20, #8]

    // [0] ldr x
    ldr x2, [x20]
    str x2, [sp, #0]

    // [8] ldr w zero-extends
    ldr w3, [x20]
    str x3, [sp, #8]

    // [16] ldrb w
    ldrb w4, [x20, #1]         // 0x77
    str x4, [sp, #16]

    // [24] ldrh w
    ldrh w5, [x20, #2]         // 0x5566
    str x5, [sp, #24]

    // [32] ldrsb x (0x88 at [x20] -> -120)
    ldrsb x6, [x20]
    str x6, [sp, #32]

    // [40] ldrsb w (zero-extended 32-bit)
    ldrsb w7, [x20]
    str x7, [sp, #40]

    // [48] ldrsh x (0xff00 -> -256)
    ldrsh x8, [x20, #8]
    str x8, [sp, #48]

    // [56] ldrsh w
    ldrsh w9, [x20, #8]
    str x9, [sp, #56]

    // [64] ldrsw (0xddeeff00 -> sign-extended)
    ldrsw x10, [x20, #8]
    str x10, [sp, #64]

    // [72] strb only writes one byte
    str xzr, [x20, #64]
    strb w0, [x20, #64]
    ldr x11, [x20, #64]
    str x11, [sp, #72]

    // [80] strh only writes two bytes
    str xzr, [x20, #72]
    strh w0, [x20, #72]
    ldr x12, [x20, #72]
    str x12, [sp, #80]

    // [88] unsigned immediate offset load
    ldr x13, [x20, #8]
    str x13, [sp, #88]

    // [96],[104] pre-index load
    add x21, x20, #0
    ldr x14, [x21, #8]!
    str x14, [sp, #96]
    sub x15, x21, x20
    str x15, [sp, #104]

    // [112],[120] post-index load
    mov x22, x20
    ldr x16, [x22], #8
    str x16, [sp, #112]
    sub x17, x22, x20
    str x17, [sp, #120]

    // [128] ldur negative offset
    add x23, x20, #8
    ldur x18, [x23, #-8]
    str x18, [sp, #128]

    // [136] register offset (UXTX default)
    mov x24, #8
    ldr x19, [x20, x24]
    str x19, [sp, #136]

    // [144] register offset with LSL #3
    mov x25, #1
    ldr x26, [x20, x25, lsl #3]
    str x26, [sp, #144]

    // [152] register offset with UXTW #3
    mov w27, #1
    ldr x28, [x20, w27, uxtw #3]
    str x28, [sp, #152]

    // [160] literal ldr x
    ldr x29, lit64
    str x29, [sp, #160]

    // [168] literal ldr w
    ldr w29, lit32
    str x29, [sp, #168]

    // [176] literal ldrsw
    ldrsw x30, lit32neg
    str x30, [sp, #176]

    // [184] combined strb+strh
    str xzr, [x20, #96]
    strb w0, [x20, #96]
    strh w1, [x20, #98]
    ldr x29, [x20, #96]
    str x29, [sp, #184]

    // [192],[200] stp/ldp offset
    stp x0, x1, [x20, #128]
    ldp x2, x3, [x20, #128]
    str x2, [sp, #192]
    str x3, [sp, #200]

    // [208],[216],[224] ldp post-index
    add x21, x20, #128
    ldp x4, x5, [x21], #16
    str x4, [sp, #208]
    str x5, [sp, #216]
    sub x6, x21, x20
    str x6, [sp, #224]

    // [232],[240] stp pre-index + reload
    add x21, x20, #128
    stp x4, x5, [x21, #16]!
    sub x6, x21, x20
    str x6, [sp, #232]
    ldp x7, x8, [x21]
    str x7, [sp, #240]

    // [248] str w writes 4 bytes only
    str xzr, [x20, #160]
    str w0, [x20, #160]
    ldr x9, [x20, #160]
    str x9, [sp, #248]

    // write 32 words = 256 bytes
    mov x0, #1
    mov x1, sp
    mov x2, #256
    mov x8, #64
    svc #0

    mov x0, #0
    mov x8, #93
    svc #0

.align 3
lit64:
    .quad 0x0123456789abcdef
lit32:
    .word 0xdeadbeef
lit32neg:
    .word 0xf0000001
