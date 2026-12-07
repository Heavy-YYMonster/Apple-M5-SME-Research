/* Supplemental microbenchmark kernels for Apple M5 Pro controls:
 *   1. 1-cycle serial integer ADD-chain clock probe (non-streaming, with optional EL0 tracing)
 *   2. ZA tile-count sweep kernels (FP64: 1/2/4/8 tiles; FP32: 1/2/4 tiles)
 *   3. Arbitrary-operand SME FMOPA kernels (distinct lanes across z0..z7 loaded from caller buffer)
 *   4. Live-counter sustained SME FMOPA kernels (60 s continuous time series)
 *
 * Build this assembly with -march=armv9.2-a+sme+sme-f64f64. Pure C units stay non-streaming.
 */
#include "bench_kernels.h"

.text

/* ============================================================================
 * 1. 1-Cycle Serial Integer ADD Chain (64 dependent adds per inner iteration)
 * uint64_t add_chain64_loop(_Atomic int *phase, _Atomic int *ready,
 *                           uint64_t inner_iters, struct placement_trace *trace);
 * Returns completed chunks (each chunk = inner_iters * 64 dependent ADD ops).
 * ============================================================================ */
.macro add64_body count_reg
    mov x5, \count_reg
Ladd_inner\@:
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    add x6, x6, #1
    subs x5, x5, #1
    b.ne Ladd_inner\@
.endm

.p2align 4
.globl _add_chain64_loop
_add_chain64_loop:
    .cfi_startproc
    cbz x2, Ladd_empty
    ldar w7, [x0]
    cbz w7, Ladd_enter
Ladd_empty:
    mov x0, #0
    ret
Ladd_enter:
    mov x4, #0
    mov x6, #0
    lsr x16, x2, #2
    mov x17, #1
    cmp x16, #0
    csel x16, x17, x16, eq
    add64_body x16
    mov w7, #WORKER_READY
    stlr w7, [x1]
Ladd_warm:
    ldar w7, [x0]
    cbnz w7, Ladd_warmed
    add64_body x16
    b Ladd_warm
Ladd_warmed:
    cmp w7, #PHASE_MEASURING
    b.ne Ladd_done
    cbnz x3, Ladd_diag
Ladd_meas:
    add64_body x2
    ldar w7, [x0]
    cmp w7, #PHASE_MEASURING
    b.ne Ladd_done
    add x4, x4, #1
    b Ladd_meas
Ladd_diag:
    ldr x7, [x3, #PLACEMENT_CLOCK_OFFSET]
    ldp x14, x15, [x7, #PLACEMENT_START_OFFSET]
    str xzr, [x3, #PLACEMENT_COUNT_OFFSET]
    cbz x15, Ladd_meas
    add x8, x3, #PLACEMENT_SAMPLES_OFFSET
    mov x12, x14
    mov x13, #0
Ladd_diag_meas:
    add64_body x2
    ldar w7, [x0]
    cmp w7, #PHASE_MEASURING
    b.ne Ladd_diag_done
    add x4, x4, #1
    cmp x13, #PLACEMENT_MAX_SAMPLES
    b.hs Ladd_diag_meas
    mrs x9, CNTVCT_EL0
    cmp x9, x12
    b.lo Ladd_diag_meas
    mrs x10, TPIDR_EL0
    isb
    mrs x9, CNTVCT_EL0
    isb
    mrs x11, TPIDR_EL0
    cmp x10, x11
    b.ne Ladd_diag_meas
    ldar w7, [x0]
    cmp w7, #PHASE_MEASURING
    b.ne Ladd_diag_done
    cmp x9, x12
    b.lo Ladd_diag_meas
    sub x7, x9, x14
    udiv x7, x7, x15
    stp x7, x9, [x8]
    str x10, [x8, #16]
    add x8, x8, #PLACEMENT_SAMPLE_SIZE
    add x13, x13, #1
    add x7, x7, #1
    madd x12, x7, x15, x14
    b Ladd_diag_meas
Ladd_diag_done:
    str x13, [x3, #PLACEMENT_COUNT_OFFSET]
Ladd_done:
    mov x0, x4
    ret
    .cfi_endproc

/* ============================================================================
 * 2. Shared SME prologue/epilogue helper macros (full ABI compliance)
 * ============================================================================ */
.macro sme_prologue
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
    mrs x6, TPIDR2_EL0
    cbz x6, Lpro_stream\@
    bl ___arm_tpidr2_save
    msr TPIDR2_EL0, xzr
Lpro_stream\@:
.endm

.macro sme_epilogue
    smstop
    mov x0, x4
    ldp x29, x30, [sp, #64]
    ldp d9, d8, [sp, #48]
    ldp d11, d10, [sp, #32]
    ldp d13, d12, [sp, #16]
    ldp d15, d14, [sp], #80
    ret
.endm

/* ============================================================================
 * 3. ZA Tile-Count Sweep Kernels
 *    FP64: 8 FMOPA instructions per inner iteration over T in {1, 2, 4, 8} tiles
 *    FP32: 4 FMOPA instructions per inner iteration over T in {1, 2, 4} tiles
 * Signature: uint64_t fn(_Atomic int *phase, _Atomic int *ready, uint64_t inner_iters,
 *                        const void *operand_buf, struct placement_trace *trace)
 * If operand_buf == NULL, uses fmov z0/z1 #1.0; otherwise loads z0..z7 from operand_buf
 * (8 * SVL bytes, 64-byte aligned) and rotates across (z0,z1),(z2,z3),(z4,z5),(z6,z7).
 * If trace != NULL, samples 1 ms CNTVCT_EL0 / TPIDR_EL0 placement buckets during phase 1.
 * ============================================================================ */
.macro fmopa_f64_tiles ntiles, count_reg, multi_reg
    zero {za}
    mov x5, \count_reg
Ltile64_\@:
.if \multi_reg
    fmopa za0.d, p0/m, p0/m, z0.d, z1.d
    fmopa za1.d, p0/m, p0/m, z2.d, z3.d
    fmopa za2.d, p0/m, p0/m, z4.d, z5.d
    fmopa za3.d, p0/m, p0/m, z6.d, z7.d
    fmopa za4.d, p0/m, p0/m, z0.d, z3.d
    fmopa za5.d, p0/m, p0/m, z2.d, z5.d
    fmopa za6.d, p0/m, p0/m, z4.d, z7.d
    fmopa za7.d, p0/m, p0/m, z6.d, z1.d
.else
.if \ntiles == 1
    fmopa za0.d, p0/m, p0/m, z0.d, z1.d
    fmopa za0.d, p0/m, p0/m, z0.d, z1.d
    fmopa za0.d, p0/m, p0/m, z0.d, z1.d
    fmopa za0.d, p0/m, p0/m, z0.d, z1.d
    fmopa za0.d, p0/m, p0/m, z0.d, z1.d
    fmopa za0.d, p0/m, p0/m, z0.d, z1.d
    fmopa za0.d, p0/m, p0/m, z0.d, z1.d
    fmopa za0.d, p0/m, p0/m, z0.d, z1.d
.elseif \ntiles == 2
    fmopa za0.d, p0/m, p0/m, z0.d, z1.d
    fmopa za1.d, p0/m, p0/m, z0.d, z1.d
    fmopa za0.d, p0/m, p0/m, z0.d, z1.d
    fmopa za1.d, p0/m, p0/m, z0.d, z1.d
    fmopa za0.d, p0/m, p0/m, z0.d, z1.d
    fmopa za1.d, p0/m, p0/m, z0.d, z1.d
    fmopa za0.d, p0/m, p0/m, z0.d, z1.d
    fmopa za1.d, p0/m, p0/m, z0.d, z1.d
.elseif \ntiles == 4
    fmopa za0.d, p0/m, p0/m, z0.d, z1.d
    fmopa za1.d, p0/m, p0/m, z0.d, z1.d
    fmopa za2.d, p0/m, p0/m, z0.d, z1.d
    fmopa za3.d, p0/m, p0/m, z0.d, z1.d
    fmopa za0.d, p0/m, p0/m, z0.d, z1.d
    fmopa za1.d, p0/m, p0/m, z0.d, z1.d
    fmopa za2.d, p0/m, p0/m, z0.d, z1.d
    fmopa za3.d, p0/m, p0/m, z0.d, z1.d
.else
    fmopa za0.d, p0/m, p0/m, z0.d, z1.d
    fmopa za1.d, p0/m, p0/m, z0.d, z1.d
    fmopa za2.d, p0/m, p0/m, z0.d, z1.d
    fmopa za3.d, p0/m, p0/m, z0.d, z1.d
    fmopa za4.d, p0/m, p0/m, z0.d, z1.d
    fmopa za5.d, p0/m, p0/m, z0.d, z1.d
    fmopa za6.d, p0/m, p0/m, z0.d, z1.d
    fmopa za7.d, p0/m, p0/m, z0.d, z1.d
.endif
.endif
    subs x5, x5, #1
    b.ne Ltile64_\@
.endm

.macro fmopa_f32_tiles ntiles, count_reg, multi_reg
    zero {za}
    mov x5, \count_reg
Ltile32_\@:
.if \multi_reg
    fmopa za0.s, p0/m, p0/m, z0.s, z1.s
    fmopa za1.s, p0/m, p0/m, z2.s, z3.s
    fmopa za2.s, p0/m, p0/m, z4.s, z5.s
    fmopa za3.s, p0/m, p0/m, z6.s, z7.s
.else
.if \ntiles == 1
    fmopa za0.s, p0/m, p0/m, z0.s, z1.s
    fmopa za0.s, p0/m, p0/m, z0.s, z1.s
    fmopa za0.s, p0/m, p0/m, z0.s, z1.s
    fmopa za0.s, p0/m, p0/m, z0.s, z1.s
.elseif \ntiles == 2
    fmopa za0.s, p0/m, p0/m, z0.s, z1.s
    fmopa za1.s, p0/m, p0/m, z0.s, z1.s
    fmopa za0.s, p0/m, p0/m, z0.s, z1.s
    fmopa za1.s, p0/m, p0/m, z0.s, z1.s
.else
    fmopa za0.s, p0/m, p0/m, z0.s, z1.s
    fmopa za1.s, p0/m, p0/m, z0.s, z1.s
    fmopa za2.s, p0/m, p0/m, z0.s, z1.s
    fmopa za3.s, p0/m, p0/m, z0.s, z1.s
.endif
.endif
    subs x5, x5, #1
    b.ne Ltile32_\@
.endm

.macro sme_tile_worker symbol, fp64, ntiles, multi_reg
    .p2align 4
    .globl \symbol
\symbol:
    .cfi_startproc
    cbz x2, Ltw_empty\@
    ldar w6, [x0]
    cbz w6, Ltw_enter\@
Ltw_empty\@:
    mov x0, #0
    ret
Ltw_enter\@:
    sme_prologue
    lsr x16, x2, #2
    mov x17, #1
    cmp x16, #0
    csel x16, x17, x16, eq
    smstart
.if \fp64
    ptrue p0.d
.else
    ptrue p0.s
.endif
    cbz x3, Ltw_ones\@
    ldr z0, [x3, #0, mul vl]
    ldr z1, [x3, #1, mul vl]
    ldr z2, [x3, #2, mul vl]
    ldr z3, [x3, #3, mul vl]
    ldr z4, [x3, #4, mul vl]
    ldr z5, [x3, #5, mul vl]
    ldr z6, [x3, #6, mul vl]
    ldr z7, [x3, #7, mul vl]
    b Ltw_loaded\@
Ltw_ones\@:
.if \fp64
    fmov z0.d, #1.0
    fmov z1.d, #1.0
    fmov z2.d, #1.0
    fmov z3.d, #1.0
    fmov z4.d, #1.0
    fmov z5.d, #1.0
    fmov z6.d, #1.0
    fmov z7.d, #1.0
.else
    fmov z0.s, #1.0
    fmov z1.s, #1.0
    fmov z2.s, #1.0
    fmov z3.s, #1.0
    fmov z4.s, #1.0
    fmov z5.s, #1.0
    fmov z6.s, #1.0
    fmov z7.s, #1.0
.endif
Ltw_loaded\@:
    /* operand_buf (x3) is only consumed above; shift trace pointer into x3 and clear chunk count x4. */
    mov x3, x4
    mov x4, #0
.if \fp64
    fmopa_f64_tiles \ntiles, x16, \multi_reg
.else
    fmopa_f32_tiles \ntiles, x16, \multi_reg
.endif
    mov w6, #WORKER_READY
    stlr w6, [x1]
Ltw_warm\@:
    ldar w6, [x0]
    cbnz w6, Ltw_warmed\@
.if \fp64
    fmopa_f64_tiles \ntiles, x16, \multi_reg
.else
    fmopa_f32_tiles \ntiles, x16, \multi_reg
.endif
    b Ltw_warm\@
Ltw_warmed\@:
    cmp w6, #PHASE_MEASURING
    b.ne Ltw_done\@
    cbnz x3, Ltw_diag\@
Ltw_meas\@:
.if \fp64
    fmopa_f64_tiles \ntiles, x2, \multi_reg
.else
    fmopa_f32_tiles \ntiles, x2, \multi_reg
.endif
    ldar w6, [x0]
    cmp w6, #PHASE_MEASURING
    b.ne Ltw_done\@
    add x4, x4, #1
    b Ltw_meas\@
Ltw_diag\@:
    ldr x7, [x3, #PLACEMENT_CLOCK_OFFSET]
    ldp x14, x15, [x7, #PLACEMENT_START_OFFSET]
    str xzr, [x3, #PLACEMENT_COUNT_OFFSET]
    cbz x15, Ltw_meas\@
    add x8, x3, #PLACEMENT_SAMPLES_OFFSET
    mov x12, x14
    mov x13, #0
Ltw_diag_meas\@:
.if \fp64
    fmopa_f64_tiles \ntiles, x2, \multi_reg
.else
    fmopa_f32_tiles \ntiles, x2, \multi_reg
.endif
    ldar w6, [x0]
    cmp w6, #PHASE_MEASURING
    b.ne Ltw_diag_done\@
    add x4, x4, #1
    cmp x13, #PLACEMENT_MAX_SAMPLES
    b.hs Ltw_diag_meas\@
    mrs x9, CNTVCT_EL0
    cmp x9, x12
    b.lo Ltw_diag_meas\@
    mrs x10, TPIDR_EL0
    isb
    mrs x9, CNTVCT_EL0
    isb
    mrs x11, TPIDR_EL0
    cmp x10, x11
    b.ne Ltw_diag_meas\@
    ldar w6, [x0]
    cmp w6, #PHASE_MEASURING
    b.ne Ltw_diag_done\@
    cmp x9, x12
    b.lo Ltw_diag_meas\@
    sub x7, x9, x14
    udiv x7, x7, x15
    stp x7, x9, [x8]
    str x10, [x8, #16]
    add x8, x8, #PLACEMENT_SAMPLE_SIZE
    add x13, x13, #1
    add x7, x7, #1
    madd x12, x7, x15, x14
    b Ltw_diag_meas\@
Ltw_diag_done\@:
    str x13, [x3, #PLACEMENT_COUNT_OFFSET]
Ltw_done\@:
    sme_epilogue
    .cfi_endproc
.endm

sme_tile_worker _sme_fmopa_f64_t1_loop, 1, 1, 0
sme_tile_worker _sme_fmopa_f64_t2_loop, 1, 2, 0
sme_tile_worker _sme_fmopa_f64_t4_loop, 1, 4, 0
sme_tile_worker _sme_fmopa_f64_t8_loop, 1, 8, 0
sme_tile_worker _sme_fmopa_f64_multi_loop, 1, 8, 1

sme_tile_worker _sme_fmopa_f32_t1_loop, 0, 1, 0
sme_tile_worker _sme_fmopa_f32_t2_loop, 0, 2, 0
sme_tile_worker _sme_fmopa_f32_t4_loop, 0, 4, 0
sme_tile_worker _sme_fmopa_f32_multi_loop, 0, 4, 1

/* ============================================================================
 * 4. Sustained SME Loop with Live Atomic Chunk Counter (60 s Time Series)
 * uint64_t sme_fmopa_f64_live_loop(_Atomic int *phase, _Atomic int *ready,
 *                                  uint64_t inner_iters, _Atomic uint64_t *live_chunks);
 * ============================================================================ */
.macro sme_live_worker symbol, fp64
    .p2align 4
    .globl \symbol
\symbol:
    .cfi_startproc
    cbz x2, Lsl_empty\@
    ldar w6, [x0]
    cbz w6, Lsl_enter\@
Lsl_empty\@:
    mov x0, #0
    ret
Lsl_enter\@:
    sme_prologue
    mov x4, #0
    lsr x16, x2, #2
    mov x17, #1
    cmp x16, #0
    csel x16, x17, x16, eq
    smstart
.if \fp64
    ptrue p0.d
    fmov z0.d, #1.0
    fmov z1.d, #1.0
    fmopa_f64_tiles 8, x16, 0
.else
    ptrue p0.s
    fmov z0.s, #1.0
    fmov z1.s, #1.0
    fmopa_f32_tiles 4, x16, 0
.endif
    mov w6, #WORKER_READY
    stlr w6, [x1]
Lsl_warm\@:
    ldar w6, [x0]
    cbnz w6, Lsl_warmed\@
.if \fp64
    fmopa_f64_tiles 8, x16, 0
.else
    fmopa_f32_tiles 4, x16, 0
.endif
    b Lsl_warm\@
Lsl_warmed\@:
    cmp w6, #PHASE_MEASURING
    b.ne Lsl_done\@
Lsl_meas\@:
.if \fp64
    fmopa_f64_tiles 8, x2, 0
.else
    fmopa_f32_tiles 4, x2, 0
.endif
    ldar w6, [x0]
    cmp w6, #PHASE_MEASURING
    b.ne Lsl_done\@
    add x4, x4, #1
    cbz x3, Lsl_meas\@
    str x4, [x3]
    b Lsl_meas\@
Lsl_done\@:
    sme_epilogue
    .cfi_endproc
.endm

sme_live_worker _sme_fmopa_f64_live_loop, 1
sme_live_worker _sme_fmopa_f32_live_loop, 0
