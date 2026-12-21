// Phase 2: FP<->integer conversions and FRINT* rounding (differential vs QEMU).
.text
.global _start
_start:
    sub sp, sp, #256

    ldr d1, c_2p5
    ldr d2, c_neg2p7
    ldr d3, c_2p7
    ldr d4, c_neg2p5
    ldr d5, c_2p1
    ldr d6, c_neg2p1

    // [0] scvtf d0, x0 (x0=42) -> 42.0
    mov x0, #42
    scvtf d0, x0
    str d0, [sp, #0]

    // [8] ucvtf d0, x0 (x0=100) -> 100.0
    mov x0, #100
    ucvtf d0, x0
    str d0, [sp, #8]

    // [16] fcvtas x0, d1 (2.5 ties away -> 3)
    fcvtas x0, d1
    str x0, [sp, #16]

    // [24] fcvtzs x0, d2 (-2.7 -> -2)
    fcvtzs x0, d2
    str x0, [sp, #24]

    // [32] fcvtzu w0, d3 (2.7 -> 2)
    fcvtzu w0, d3
    str x0, [sp, #32]

    // [40] fcvtns x0, d1 (2.5 nearest even -> 2)
    fcvtns x0, d1
    str x0, [sp, #40]

    // [48] frintn d1 (2.5 -> 2.0)
    frintn d0, d1
    str d0, [sp, #48]

    // [56] frintp (2.1 -> 3.0)
    frintp d0, d5
    str d0, [sp, #56]

    // [64] frintm (-2.1 -> -3.0)
    frintm d0, d6
    str d0, [sp, #64]

    // [72] frintz (-2.7 -> -2.0)
    frintz d0, d2
    str d0, [sp, #72]

    // [80] frinta (2.5 -> 3.0)
    frinta d0, d1
    str d0, [sp, #80]

    // [88] frinta (-2.5 -> -3.0)
    frinta d0, d4
    str d0, [sp, #88]

    // [96] scvtf s0, w0 (-7) -> float -7.0 -> double
    mov w0, #-7
    scvtf s0, w0
    fcvt d0, s0
    str d0, [sp, #96]

    // [104] fcvtzs x0, d3 (2.7 -> 2)
    fcvtzs x0, d3
    str x0, [sp, #104]

    // write 14 words = 112 bytes
    mov x0, #1
    mov x1, sp
    mov x2, #112
    mov x8, #64
    svc #0

    mov x0, #0
    mov x8, #93
    svc #0

.align 3
c_2p5:    .quad 0x4004000000000000
c_neg2p7: .quad 0xc00599999999999a
c_2p7:    .quad 0x400599999999999a
c_neg2p5: .quad 0xc004000000000000
c_2p1:    .quad 0x4000cccccccccccd
c_neg2p1: .quad 0xc000cccccccccccd
