// Phase 0 ALU / flag / multiply / bitfield / conditional test.
// Writes N 64-bit result words to stdout (must match QEMU oracle byte-for-byte).
.text
.global _start
_start:
    sub sp, sp, #512

    // [0] movz/movk
    movz x0, #0x1234, lsl #16
    movk x0, #0xabcd
    str x0, [sp, #0]

    // [8] movn
    movn x1, #0
    str x1, [sp, #8]

    // [16],[24] add/sub immediate with lsl#12
    mov x2, #0x1000
    add x3, x2, #0x123, lsl #12
    str x3, [sp, #16]
    sub x4, x2, #0x10
    str x4, [sp, #24]

    // [32] 32-bit wrap: 0xffffffff stored zero-extended
    mov w0, #-1
    str x0, [sp, #32]

    // [40],[48],[56],[64] flags + csel/csinc/csinv/csneg
    mov x5, #5
    mov x6, #7
    subs x7, x5, x6          // 5-7 = -2: N=1,Z=0,C=0,V=0
    csel x8, x5, x6, mi      // N=1 -> x5 = 5
    str x8, [sp, #40]
    csinc x9, x5, x6, eq     // Z=0 -> x6+1 = 8
    str x9, [sp, #48]
    csinv x10, x5, x6, mi    // N=1 -> x5 = 5
    str x10, [sp, #56]
    csneg x11, x6, x5, pl    // N=1, PL is !N? PL = 0, so else: -x5 = -5
    cneg x12, x5, pl         // same: -5
    str x11, [sp, #64]

    // [72] add/sub shifted register
    mov x13, #1
    mov x14, #4
    add x15, x13, x14, lsl #3    // 1 + 32 = 33
    str x15, [sp, #72]

    // [80] sub shifted register with ASR
    mov x16, #-64
    sub x17, x13, x16, asr #2    // 1 - (-16) = 17
    str x17, [sp, #80]

    // [88] add extended register (SXTW)
    mov w18, #-1
    add x19, x13, w18, sxtw #2   // 1 + (-4) = -3
    str x19, [sp, #88]

    // [96] add extended register (UXTW)
    mov w20, #0x80000000
    mov x22, #0
    add x21, x22, w20, uxtw #1   // 0x100000000
    str x21, [sp, #96]

    // [104] logical immediate AND
    mov x1, #0x1234
    and x2, x1, #0xff
    str x2, [sp, #104]

    // [112] logical immediate ORR
    mov x3, #0x100
    orr x4, x3, #0xf
    str x4, [sp, #112]

    // [120] logical immediate EOR + ANDS flags
    mov x5, #0xf0
    eor x6, x5, #0xff
    str x6, [sp, #120]
    ands x7, x6, #0x0f0        // non-zero, positive => N=0,Z=0,C=0,V=0
    csinc x8, xzr, xzr, eq     // Z=0 -> 0+1 = 1
    str x8, [sp, #128]

    // [136],[144],[152] logical shifted register and bic/orn/eon
    mov x1, #0xf0
    mov x2, #0x0f
    orr x3, x1, x2, lsl #4     // 0xf0 | 0xf0 = 0xf0
    str x3, [sp, #136]
    bic x4, x1, x2, lsl #4     // 0xf0 & ~0xf0 = 0
    str x4, [sp, #144]
    eon x5, x1, x2             // 0xf0 ^ ~0x0f = 0xffffffffffffff00
    str x5, [sp, #152]

    // [160] lsl/lsr/asr/ror immediate aliases (bitfield/extr)
    movz x6, #0x1234, lsl #16
    movk x6, #0x5678
    lsl x7, x6, #4
    str x7, [sp, #160]
    // [168] lsr
    lsr x8, x6, #8
    str x8, [sp, #168]
    // [176] asr of negative value
    mov x9, #-16
    asr x10, x9, #2            // -4
    str x10, [sp, #176]
    // [184] ror
    ror x11, x6, #8
    str x11, [sp, #184]
    // [192] ubfx
    ubfx x12, x6, #4, #8
    str x12, [sp, #192]
    // [200] sbfx
    sbfx x13, x6, #4, #8
    str x13, [sp, #200]
    // [208] extr
    movz x14, #0xbbbb
    movz x15, #0xaaaa
    extr x16, x14, x15, #16
    str x16, [sp, #208]

    // [216] madd/msub/mul
    mov x17, #7
    mov x18, #3
    madd x19, x17, x18, x17    // 21 + 7 = 28
    str x19, [sp, #216]
    // [224] msub
    msub x20, x17, x18, x17    // 7 - 21 = -14
    str x20, [sp, #224]
    // [232] mul (32-bit)
    mov w21, #1000
    mov w22, #1000
    mul w23, w21, w22          // 1,000,000 zero-extended
    str x23, [sp, #232]

    // [240] sdiv / [248] udiv / [256] sdiv negative
    mov x1, #-100
    mov x2, #7
    sdiv x3, x1, x2            // -14 (trunc toward zero)
    str x3, [sp, #240]
    mov x4, #100
    udiv x5, x4, x2            // 14
    str x5, [sp, #248]
    mov x6, #-17
    mov x7, #5
    sdiv x8, x6, x7            // -3
    str x8, [sp, #256]
    // [264] division by zero
    udiv x9, x4, xzr           // 0
    str x9, [sp, #264]

    // [272] variable shifts lslv/lsrv/asrv/rorv
    mov x10, #0x1234
    mov x11, #4
    lsl x12, x10, x11
    str x12, [sp, #272]
    // [280] rorv
    mov x13, #0x8000000000000000
    mov x14, #4
    ror x15, x13, x14          // 0x0800000000000000
    str x15, [sp, #280]
    // [288] asrv negative
    mov x16, #-64
    mov x17, #2
    asr x18, x16, x17
    str x18, [sp, #288]

    // [296] clz/cls/rbit/rev/rev16/rev32
    mov x19, #1
    clz x20, x19               // 63
    str x20, [sp, #296]
    // [304] cls
    cls x21, x19               // 62
    str x21, [sp, #304]
    // [312] rev of 0x1122334455667788
    movz x22, #0x7788
    movk x22, #0x5566, lsl #16
    movk x22, #0x3344, lsl #32
    movk x22, #0x1122, lsl #48
    rev x23, x22
    str x23, [sp, #312]
    // [320] rev16
    rev16 x24, x22
    str x24, [sp, #320]
    // [328] rev32
    rev32 x25, x22
    str x25, [sp, #328]
    // [336] rbit of 0x8000000000000001
    movz x26, #1
    movk x26, #0x8000, lsl #48
    rbit x27, x26
    str x27, [sp, #336]

    // [344] adc/sbc via carry flag
    mov x1, #-1
    adds x2, x1, #1            // 0, C=1, Z=1
    adc x3, xzr, xzr           // 0+0+1 = 1
    str x3, [sp, #344]
    // [352] sbc with C=0 (borrow)
    mov x4, #1
    subs xzr, xzr, x4          // 0-1 -> C=0
    sbc x5, xzr, xzr           // 0-0-1 = -1
    str x5, [sp, #352]

    // [360] ccmp with condition true (x0=5, x1=5)
    mov x6, #5
    mov x7, #5
    cmp x6, x7                 // Z=1
    ccmp x6, x7, #0, eq        // condition true: compare 5-5 => Z=1
    csel x8, x6, x7, eq        // Z=1 -> x6=5
    str x8, [sp, #360]
    // [368] ccmp condition false -> nzcv immediate = 0 (Z=0)
    cmp x6, x7                 // Z=1
    ccmp x6, x7, #0, ne        // cond false -> NZCV=0 => Z=0
    csinc x9, xzr, xzr, eq     // Z=0 -> 1
    str x9, [sp, #368]
    // [376] ccmn condition true (add)
    cmp x6, x7                 // Z=1
    ccmn x6, xzr, #0, eq       // 5+0 = 5 nonzero -> Z=0
    csinc x10, xzr, xzr, eq    // 1
    str x10, [sp, #376]

    // [384] adr
    adr x11, .+8                // address of next instruction + 4? adr of label below
    adr x12, adr_target
    sub x13, x12, x11           // difference = 8 (two instructions apart? check)
    str x13, [sp, #384]
adr_target:
    nop
    nop

    // [392] adrp page alignment
    adrp x14, adr_target
    str x14, [sp, #392]

    // write 50 words = 400 bytes
    mov x0, #1
    mov x1, sp
    mov x2, #400
    mov x8, #64
    svc #0

    mov x0, #0
    mov x8, #93
    svc #0
