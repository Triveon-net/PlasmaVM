// Phase 0 smoke test: basic ALU + write syscall, linked at 0x400000.
.text
.global _start
_start:
    sub sp, sp, #256

    add x0, x1, #0x123
    movz x1, #0x1234, lsl #16
    movk x1, #0x5678
    add x2, x1, x0

    // store x2 at [sp]
    str x2, [sp, #0]
    str x1, [sp, #8]
    str x0, [sp, #16]

    mov x0, #1          // stdout
    mov x1, sp          // buf
    mov x2, #24         // len
    mov x8, #64         // write
    svc #0

    mov x0, #0
    mov x8, #93         // exit
    svc #0
