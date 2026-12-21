// Phase 3 start: MRS/MSR subset (TPIDR_EL0, NZCV, FPCR, FPSR, CNTFRQ, MPIDR).
.text
.global _start
_start:
    sub sp, sp, #128

    // [0] TPIDR_EL0 write/read
    ldr x0, val_tpidr
    msr tpidr_el0, x0
    mrs x1, tpidr_el0
    str x1, [sp, #0]

    // [8] NZCV write/read (Z=1, C=1 via bits 30,29)
    movz x0, #0x6000, lsl #16
    msr nzcv, x0
    mrs x1, nzcv
    str x1, [sp, #8]

    // [16] FPCR write/read (0)
    mov x0, #0
    msr fpcr, x0
    mrs x1, fpcr
    str x1, [sp, #16]

    // [24] FPSR write/read (0)
    msr fpsr, x0
    mrs x1, fpsr
    str x1, [sp, #24]

    // [32] CNTFRQ_EL0 -> 62,500,000 (0x3b9aca0)
    mrs x1, cntfrq_el0
    str x1, [sp, #32]

    // [40] MPIDR_EL1 -> 0x80000000 (single core)
    mrs x1, mpidr_el1
    str x1, [sp, #40]

    // write 6 words = 48 bytes
    mov x0, #1
    mov x1, sp
    mov x2, #48
    mov x8, #64
    svc #0

    mov x0, #0
    mov x8, #93
    svc #0

.align 3
val_tpidr: .quad 0x123456789abcdef0
