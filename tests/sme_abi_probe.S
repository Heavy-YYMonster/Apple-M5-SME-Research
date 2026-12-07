/* The probe is a normal C-callable routine, with the same preservation duty
 * as the kernels under test. D8–D15 and the caller's lazy ZA save are checked. */
.text
.p2align 4
.globl _probe_sme_abi
_probe_sme_abi:
    mov x5, #0
    b Lprobe_common

.globl _probe_sme_chunk_abi
_probe_sme_chunk_abi:
    mov x3, x1
    mov x4, x2
    mov x5, #1
Lprobe_common:
    stp d15, d14, [sp, #-96]!
    stp d13, d12, [sp, #16]
    stp d11, d10, [sp, #32]
    stp d9, d8, [sp, #48]
    stp x19, x20, [sp, #64]
    stp x29, x30, [sp, #80]
    add x29, sp, #80
    mov x19, x3                       // Zero iterations should preserve dormant ZA.
    mov x20, x4                       // Lazy-save block pointer.

    smstart
    zero {za}
    ptrue p0.b
    mov z0.b, #0x5a
    mov w12, #0
    mova za0h.b[w12, 0], p0/m, z0.b
    smstop sm
    msr TPIDR2_EL0, x20

    mov x9, #0x1234
    fmov d8, x9
    add x9, x9, #1
    fmov d9, x9
    add x9, x9, #1
    fmov d10, x9
    add x9, x9, #1
    fmov d11, x9
    add x9, x9, #1
    fmov d12, x9
    add x9, x9, #1
    fmov d13, x9
    add x9, x9, #1
    fmov d14, x9
    add x9, x9, #1
    fmov d15, x9
    mov x8, x0
    cbnz x5, Lprobe_chunk
    mov x0, x1
    mov x1, x2
    mov x2, x3
    mov x3, #0
    mov x4, #0
    blr x8

    cbnz x0, Lwrong_chunks
    b Lprobe_registers
Lprobe_chunk:
    mov x0, x3
    blr x8
    mov x0, #0
Lprobe_registers:
    mov x9, #0x1234
.irp reg, d8,d9,d10,d11,d12,d13,d14,d15
    fmov x10, \reg
    cmp x10, x9
    b.ne Lwrong_dregs
    add x9, x9, #1
.endr
    mrs x10, TPIDR2_EL0
    cmp x19, #0
    csel x11, x20, xzr, eq
    cmp x10, x11
    b.ne Lwrong_lazy_state
    b Lprobe_done
Lwrong_chunks:
    mov x0, #1
    b Lprobe_done
Lwrong_dregs:
    mov x0, #2
    b Lprobe_done
Lwrong_lazy_state:
    mov x0, #3
Lprobe_done:
    msr TPIDR2_EL0, xzr
    smstop za
    ldp x29, x30, [sp, #80]
    ldp x19, x20, [sp, #64]
    ldp d9, d8, [sp, #48]
    ldp d11, d10, [sp, #32]
    ldp d13, d12, [sp, #16]
    ldp d15, d14, [sp], #96
    ret
