// Phase 1 benchmark loop: 1,000,000 iterations x 5 instructions.
// Result is stored to [sp] and written to stdout (8 bytes) so CPU/GPU results
// can be compared; timing is measured by the runners.
.text
.global _start
_start:
    sub sp, sp, #16
    mov x0, #0
    movz x1, #0x1234
    movz x2, #0x000f, lsl #16
    movk x2, #0x4240            // x2 = 1,000,000
    mov x3, #0
loop:
    add x3, x3, x1
    eor x3, x3, x2
    add x3, x3, #1
    sub x2, x2, #1
    cbnz x2, loop
    str x3, [sp, #0]

    mov x0, #1
    mov x1, sp
    mov x2, #8
    mov x8, #64
    svc #0

    mov x0, #0
    mov x8, #93
    svc #0
