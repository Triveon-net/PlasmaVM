// Phase 0 branch / call / loop / compare-branch test (15 result words on stdout).
.text
.global _start
_start:
    sub sp, sp, #256

    // [0] B.cond taken/not-taken via flags
    mov x0, #5
    mov x1, #5
    cmp x0, x1
    b.ne skip_eq
    mov x2, #0x1111
    b done_eq
skip_eq:
    mov x2, #0xbad
done_eq:
    str x2, [sp, #0]

    // [8] CBZ taken
    mov x3, #0
    cbz x3, cbz_taken
    mov x4, #0xbad
    b cbz_done
cbz_taken:
    mov x4, #0x2222
cbz_done:
    str x4, [sp, #8]

    // [16] CBNZ taken
    mov w5, #7
    cbnz w5, cbnz_taken
    mov x6, #0xbad
    b cbnz_done
cbnz_taken:
    mov x6, #0x3333
cbnz_done:
    str x6, [sp, #16]

    // [24] TBZ taken
    mov x7, #0x80
    tbz x7, #7, tbz_taken
    mov x8, #0xbad
    b tbz_done
tbz_taken:
    mov x8, #0x4444
tbz_done:
    str x8, [sp, #24]

    // [32] TBNZ not taken
    mov x9, #1
    tbnz w9, #31, tbnz_bad
    mov x10, #0x5555
    b tbnz_done
tbnz_bad:
    mov x10, #0xbad
tbnz_done:
    str x10, [sp, #32]

    // [40] BL / RET
    mov x11, #10
    bl add_three
    str x0, [sp, #40]         // 13

    // [48] BLR / RET with register
    adr x12, add_three
    mov x11, #20
    blr x12
    str x0, [sp, #48]         // 23

    // [56] BR with register
    adr x13, br_target
    br x13
    mov x14, #0xbad
    b br_done
br_target:
    mov x14, #0x6666
br_done:
    str x14, [sp, #56]

    // [64] loop: sum 1..100 using CBNZ, ADD, SUBS
    mov x15, #100
    mov x16, #0
loop_sum:
    add x16, x16, x15
    subs x15, x15, #1
    cbnz x15, loop_sum
    str x16, [sp, #64]        // 5050

    // [72] conditional select after compare
    mov x17, #-1
    mov x18, #1
    cmp x17, x18
    csel x19, x17, x18, lt    // -1 < 1 -> x17 = -1
    str x19, [sp, #72]

    // [80] B.cond (hi/ls)
    mov x20, #5
    cmp x20, #10
    b.hi not_hi
    mov x21, #0x7777
    b hi_done
not_hi:
    mov x21, #0xbad
hi_done:
    str x21, [sp, #80]

    // [88] backward branch loop using B.NE
    mov x22, #0
    mov x23, #5
count_loop:
    add x22, x22, #2
    subs x23, x23, #1
    b.ne count_loop
    str x22, [sp, #88]        // 10

    // [96],[104] BL link capture
    bl capture_link
capture_after:
    str x0, [sp, #96]         // x0 = address of capture_after
    sub x1, x30, x0
    str x1, [sp, #104]        // 0

    // [112] WRITE 15 words = 120 bytes
    mov x0, #1
    mov x1, sp
    mov x2, #120
    mov x8, #64
    svc #0

    mov x0, #0
    mov x8, #93
    svc #0

add_three:
    add x0, x11, #3
    ret

capture_link:
    mov x0, x30
    ret
