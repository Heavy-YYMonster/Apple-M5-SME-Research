/* Build this assembly with SME enabled. Ordinary C units stay non-streaming. */
#include "bench_kernels.h"

.text
.p2align 4
.globl _sme_read_svl_bytes
_sme_read_svl_bytes:
    rdsvl x0, #1
    ret

/* 8 FP64 tiles or 4 FP32 tiles, each with (SVL / sizeof(element)) squared lanes. */
.macro fmopa_chunk element, fp64, count_reg
    zero {za}
    mov x5, \count_reg
Linner\@:
    fmopa za0.\element, p0/m, p0/m, z0.\element, z1.\element
    fmopa za1.\element, p0/m, p0/m, z0.\element, z1.\element
    fmopa za2.\element, p0/m, p0/m, z0.\element, z1.\element
    fmopa za3.\element, p0/m, p0/m, z0.\element, z1.\element
.if \fp64
    fmopa za4.d, p0/m, p0/m, z0.d, z1.d
    fmopa za5.d, p0/m, p0/m, z0.d, z1.d
    fmopa za6.d, p0/m, p0/m, z0.d, z1.d
    fmopa za7.d, p0/m, p0/m, z0.d, z1.d
.endif
    subs x5, x5, #1
    b.ne Linner\@
.endm

.macro fmopa_enter
    /* SM transitions clear V registers, including the ABI-preserved D8–D15. */
    stp d15, d14, [sp, #-80]!
    stp d13, d12, [sp, #16]
    stp d11, d10, [sp, #32]
    stp d9, d8, [sp, #48]
    stp x29, x30, [sp, #64]
    add x29, sp, #64
    .cfi_def_cfa w29, 16
    .cfi_offset w29, -16
    .cfi_offset w30, -8
    .cfi_offset b8, -24
    .cfi_offset b9, -32
    .cfi_offset b10, -40
    .cfi_offset b11, -48
    .cfi_offset b12, -56
    .cfi_offset b13, -64
    .cfi_offset b14, -72
    .cfi_offset b15, -80

    /* The private-ZA entry may inherit a dormant ZA with a pending lazy save. */
    mrs x6, TPIDR2_EL0
    cbz x6, Lstream\@
    bl ___arm_tpidr2_save
    msr TPIDR2_EL0, xzr
Lstream\@:
.endm

.macro fmopa_return
    ldp x29, x30, [sp, #64]
    ldp d9, d8, [sp, #48]
    ldp d11, d10, [sp, #32]
    ldp d13, d12, [sp, #16]
    ldp d15, d14, [sp], #80
    ret
.endm

.macro fmopa_worker symbol, element, fp64
    .p2align 4
    .globl \symbol
\symbol:
    .cfi_startproc
    cbz x2, Lempty\@
    ldar w6, [x0]
    cbz w6, Lenter\@
Lempty\@:
    mov x0, #0
    ret
Lenter\@:

    fmopa_enter
    mov x4, #0
    /* Warmup uses inner_iters / 4 (clamped >= 1) to cut start-boundary spillover on slow BG workers. */
    lsr x16, x2, #2
    mov x17, #1
    cmp x16, #0
    csel x16, x17, x16, eq
    smstart
    ptrue p0.\element
    fmov z0.\element, #1.0
    fmov z1.\element, #1.0
    fmopa_chunk \element, \fp64, x16
    mov w6, #WORKER_READY
    stlr w6, [x1]
Lwarm\@:
    ldar w6, [x0]
    cbnz w6, Lwarmed\@
    fmopa_chunk \element, \fp64, x16
    b Lwarm\@
Lwarmed\@:
    cmp w6, #PHASE_MEASURING
    b.ne Ldone\@
    cbnz x3, Ldiagnose\@
Lmeasure\@:
    fmopa_chunk \element, \fp64, x2
    ldar w6, [x0]
    cmp w6, #PHASE_MEASURING
    b.ne Ldone\@
    add x4, x4, #1
    b Lmeasure\@

Ldiagnose\@:
    ldr x7, [x3, #PLACEMENT_CLOCK_OFFSET]
    ldp x14, x15, [x7, #PLACEMENT_START_OFFSET]
    str xzr, [x3, #PLACEMENT_COUNT_OFFSET]
    cbz x15, Lmeasure\@
    add x8, x3, #PLACEMENT_SAMPLES_OFFSET
    mov x12, x14                     // Next counter threshold eligible for sampling (bucket 0 start).
    mov x13, #0                      // Number of samples written.
Ldiag_measure\@:
    fmopa_chunk \element, \fp64, x2
    ldar w6, [x0]
    cmp w6, #PHASE_MEASURING
    b.ne Ldiag_done\@
    add x4, x4, #1
    cmp x13, #PLACEMENT_MAX_SAMPLES
    b.hs Ldiag_measure\@

    /* Fast gate: skip redundant TPIDR_EL0/double-ISB/udiv on the ~99% of chunks
     * still inside the current 1 ms bucket. */
    mrs x9, CNTVCT_EL0
    cmp x9, x12
    b.lo Ldiag_measure\@

    /* These Darwin IDs are diagnostic, not an application ABI. Reject a read
     * that moves across an ID change or ends after phase 1 has closed. */
    mrs x10, TPIDR_EL0
    isb
    mrs x9, CNTVCT_EL0
    isb
    mrs x11, TPIDR_EL0
    cmp x10, x11
    b.ne Ldiag_measure\@
    ldar w6, [x0]
    cmp w6, #PHASE_MEASURING
    b.ne Ldiag_done\@
    cmp x9, x12
    b.lo Ldiag_measure\@
    sub x7, x9, x14
    udiv x7, x7, x15
    stp x7, x9, [x8]
    str x10, [x8, #16]
    add x8, x8, #PLACEMENT_SAMPLE_SIZE
    add x13, x13, #1
    add x7, x7, #1
    madd x12, x7, x15, x14           // next_bucket_counter = start + (bucket + 1) * ticks_per_ms
    b Ldiag_measure\@
Ldiag_done\@:
    str x13, [x3, #PLACEMENT_COUNT_OFFSET]
Ldone\@:
    smstop
    mov x0, x4
    fmopa_return
    .cfi_endproc
.endm

fmopa_worker _sme_fmopa_f64_loop, d, 1
fmopa_worker _sme_fmopa_f32_loop, s, 0


/* One private-ZA chunk for workers switching between streaming and NEON. */
.macro fmopa_standalone symbol, element, fp64
    .p2align 4
    .globl \symbol
\symbol:
    .cfi_startproc
    cbnz x0, Lchunk_enter\@
    ret
Lchunk_enter\@:
    fmopa_enter
    smstart
    ptrue p0.\element
    fmov z0.\element, #1.0
    fmov z1.\element, #1.0
    fmopa_chunk \element, \fp64, x0
    smstop
    fmopa_return
    .cfi_endproc
.endm

fmopa_standalone _sme_fmopa_f64_chunk, d, 1
fmopa_standalone _sme_fmopa_f32_chunk, s, 0
