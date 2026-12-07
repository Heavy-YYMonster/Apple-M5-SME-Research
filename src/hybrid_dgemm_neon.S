/* Hand-tuned AArch64 NEON FP64 DGEMM microkernels for Apple Silicon.
 *
 * Uses exact 20-accumulator 5x8 (centered in Apple M5 Pro's k_acc = 18..20
 * saturation plateau) paired with 6x8 (5+5+6 per 16-row SME strip) and 4x8
 * for partial edge rows. Compiled WITHOUT -march=armv9.2-a+sme per AGENTS.md
 * Rule #1.
 */
#if defined(__APPLE__) && defined(__aarch64__)
.text

.macro neon_save_v8_v15
    stp d15, d14, [sp, #-64]!
    .cfi_def_cfa_offset 64
    .cfi_offset b15, -64
    .cfi_offset b14, -56
    stp d13, d12, [sp, #16]
    .cfi_offset b13, -48
    .cfi_offset b12, -40
    stp d11, d10, [sp, #32]
    .cfi_offset b11, -32
    .cfi_offset b10, -24
    stp d9, d8, [sp, #48]
    .cfi_offset b9, -16
    .cfi_offset b8, -8
.endm

.macro neon_restore_v8_v15
    ldp d9, d8, [sp, #48]
    .cfi_restore b9
    .cfi_restore b8
    ldp d11, d10, [sp, #32]
    .cfi_restore b11
    .cfi_restore b10
    ldp d13, d12, [sp, #16]
    .cfi_restore b13
    .cfi_restore b12
    ldp d15, d14, [sp], #64
    .cfi_def_cfa_offset 0
    .cfi_restore b15
    .cfi_restore b14
.endm

/* void hybrid_neon_f64_5x8(size_t kc, const double *a, const double *b,
 *                          double *acc, size_t acc_ld, int continuation);
 *
 * Fixed K-stride = 16 doubles (128 bytes) for both packed A and packed B.
 * Exact 20 independent accumulators (v0..v19), double-buffered B (v24..v27 / v28..v31)
 * and pipelined A loads (v20..v23). Strictly bounded reads (5 doubles A, 8 doubles B).
 */
.p2align 4
.globl _hybrid_neon_f64_5x8
.private_extern _hybrid_neon_f64_5x8
_hybrid_neon_f64_5x8:
    .cfi_startproc
    neon_save_v8_v15
    lsl x4, x4, #3
    cbz w5, L5x8_zero
    mov x10, x3
    ldp q0,  q1,  [x10]
    ldp q2,  q3,  [x10, #32]
    add x10, x10, x4
    ldp q4,  q5,  [x10]
    ldp q6,  q7,  [x10, #32]
    add x10, x10, x4
    ldp q8,  q9,  [x10]
    ldp q10, q11, [x10, #32]
    add x10, x10, x4
    ldp q12, q13, [x10]
    ldp q14, q15, [x10, #32]
    add x10, x10, x4
    ldp q16, q17, [x10]
    ldp q18, q19, [x10, #32]
    b L5x8_check_k
L5x8_zero:
    movi v0.2d,  #0
    movi v1.2d,  #0
    movi v2.2d,  #0
    movi v3.2d,  #0
    movi v4.2d,  #0
    movi v5.2d,  #0
    movi v6.2d,  #0
    movi v7.2d,  #0
    movi v8.2d,  #0
    movi v9.2d,  #0
    movi v10.2d, #0
    movi v11.2d, #0
    movi v12.2d, #0
    movi v13.2d, #0
    movi v14.2d, #0
    movi v15.2d, #0
    movi v16.2d, #0
    movi v17.2d, #0
    movi v18.2d, #0
    movi v19.2d, #0
L5x8_check_k:
    cbz x0, L5x8_store
    lsr x9, x0, #1
    cbz x9, L5x8_tail

    ldp q24, q25, [x2]
    ldp q26, q27, [x2, #32]
    ldp q20, q21, [x1]
    ldr d22,      [x1, #32]

.p2align 4
L5x8_loop:
    ldp q28, q29, [x2, #128]
    fmla v0.2d,  v24.2d, v20.d[0]
    fmla v1.2d,  v25.2d, v20.d[0]
    fmla v2.2d,  v26.2d, v20.d[0]
    fmla v3.2d,  v27.2d, v20.d[0]

    ldp q30, q31, [x2, #160]
    fmla v4.2d,  v24.2d, v20.d[1]
    fmla v5.2d,  v25.2d, v20.d[1]
    fmla v6.2d,  v26.2d, v20.d[1]
    fmla v7.2d,  v27.2d, v20.d[1]

    ldr q20, [x1, #128]
    ldr d23, [x1, #160]
    fmla v8.2d,  v24.2d, v21.d[0]
    fmla v9.2d,  v25.2d, v21.d[0]
    fmla v10.2d, v26.2d, v21.d[0]
    fmla v11.2d, v27.2d, v21.d[0]

    fmla v12.2d, v24.2d, v21.d[1]
    fmla v13.2d, v25.2d, v21.d[1]
    fmla v14.2d, v26.2d, v21.d[1]
    fmla v15.2d, v27.2d, v21.d[1]

    ldr q21, [x1, #144]
    add x1, x1, #256
    add x2, x2, #256
    fmla v16.2d, v24.2d, v22.d[0]
    fmla v17.2d, v25.2d, v22.d[0]
    fmla v18.2d, v26.2d, v22.d[0]
    fmla v19.2d, v27.2d, v22.d[0]

    subs x9, x9, #1
    b.eq L5x8_drain

    ldp q24, q25, [x2]
    fmla v0.2d,  v28.2d, v20.d[0]
    fmla v1.2d,  v29.2d, v20.d[0]
    fmla v2.2d,  v30.2d, v20.d[0]
    fmla v3.2d,  v31.2d, v20.d[0]

    ldp q26, q27, [x2, #32]
    fmla v4.2d,  v28.2d, v20.d[1]
    fmla v5.2d,  v29.2d, v20.d[1]
    fmla v6.2d,  v30.2d, v20.d[1]
    fmla v7.2d,  v31.2d, v20.d[1]

    ldr q20, [x1]
    ldr d22, [x1, #32]
    fmla v8.2d,  v28.2d, v21.d[0]
    fmla v9.2d,  v29.2d, v21.d[0]
    fmla v10.2d, v30.2d, v21.d[0]
    fmla v11.2d, v31.2d, v21.d[0]

    fmla v12.2d, v28.2d, v21.d[1]
    fmla v13.2d, v29.2d, v21.d[1]
    fmla v14.2d, v30.2d, v21.d[1]
    fmla v15.2d, v31.2d, v21.d[1]

    ldr q21, [x1, #16]
    fmla v16.2d, v28.2d, v23.d[0]
    fmla v17.2d, v29.2d, v23.d[0]
    fmla v18.2d, v30.2d, v23.d[0]
    fmla v19.2d, v31.2d, v23.d[0]
    b L5x8_loop

L5x8_drain:
    fmla v0.2d,  v28.2d, v20.d[0]
    fmla v1.2d,  v29.2d, v20.d[0]
    fmla v2.2d,  v30.2d, v20.d[0]
    fmla v3.2d,  v31.2d, v20.d[0]
    fmla v4.2d,  v28.2d, v20.d[1]
    fmla v5.2d,  v29.2d, v20.d[1]
    fmla v6.2d,  v30.2d, v20.d[1]
    fmla v7.2d,  v31.2d, v20.d[1]
    fmla v8.2d,  v28.2d, v21.d[0]
    fmla v9.2d,  v29.2d, v21.d[0]
    fmla v10.2d, v30.2d, v21.d[0]
    fmla v11.2d, v31.2d, v21.d[0]
    fmla v12.2d, v28.2d, v21.d[1]
    fmla v13.2d, v29.2d, v21.d[1]
    fmla v14.2d, v30.2d, v21.d[1]
    fmla v15.2d, v31.2d, v21.d[1]
    fmla v16.2d, v28.2d, v23.d[0]
    fmla v17.2d, v29.2d, v23.d[0]
    fmla v18.2d, v30.2d, v23.d[0]
    fmla v19.2d, v31.2d, v23.d[0]
    tbz x0, #0, L5x8_store

L5x8_tail:
    ldp q24, q25, [x2]
    ldp q26, q27, [x2, #32]
    ldp q20, q21, [x1]
    ldr d22,      [x1, #32]
    fmla v0.2d,  v24.2d, v20.d[0]
    fmla v1.2d,  v25.2d, v20.d[0]
    fmla v2.2d,  v26.2d, v20.d[0]
    fmla v3.2d,  v27.2d, v20.d[0]
    fmla v4.2d,  v24.2d, v20.d[1]
    fmla v5.2d,  v25.2d, v20.d[1]
    fmla v6.2d,  v26.2d, v20.d[1]
    fmla v7.2d,  v27.2d, v20.d[1]
    fmla v8.2d,  v24.2d, v21.d[0]
    fmla v9.2d,  v25.2d, v21.d[0]
    fmla v10.2d, v26.2d, v21.d[0]
    fmla v11.2d, v27.2d, v21.d[0]
    fmla v12.2d, v24.2d, v21.d[1]
    fmla v13.2d, v25.2d, v21.d[1]
    fmla v14.2d, v26.2d, v21.d[1]
    fmla v15.2d, v27.2d, v21.d[1]
    fmla v16.2d, v24.2d, v22.d[0]
    fmla v17.2d, v25.2d, v22.d[0]
    fmla v18.2d, v26.2d, v22.d[0]
    fmla v19.2d, v27.2d, v22.d[0]

L5x8_store:
    mov x10, x3
    stp q0,  q1,  [x10]
    stp q2,  q3,  [x10, #32]
    add x10, x10, x4
    stp q4,  q5,  [x10]
    stp q6,  q7,  [x10, #32]
    add x10, x10, x4
    stp q8,  q9,  [x10]
    stp q10, q11, [x10, #32]
    add x10, x10, x4
    stp q12, q13, [x10]
    stp q14, q15, [x10, #32]
    add x10, x10, x4
    stp q16, q17, [x10]
    stp q18, q19, [x10, #32]
    neon_restore_v8_v15
    ret
    .cfi_endproc

/* void hybrid_neon_f64_6x8(size_t kc, const double *a, const double *b,
 *                          double *acc, size_t acc_ld, int continuation);
 *
 * Companion 6x8 microkernel completing 5+5+6 across each 16-row SME strip
 * with ldp/stp accumulator transfers and pipelined A preloads.
 */
.p2align 4
.globl _hybrid_neon_f64_6x8
.private_extern _hybrid_neon_f64_6x8
_hybrid_neon_f64_6x8:
    .cfi_startproc
    neon_save_v8_v15
    lsl x4, x4, #3
    cbz w5, L6x8_zero
    mov x10, x3
    ldp q0,  q1,  [x10]
    ldp q2,  q3,  [x10, #32]
    add x10, x10, x4
    ldp q4,  q5,  [x10]
    ldp q6,  q7,  [x10, #32]
    add x10, x10, x4
    ldp q16, q17, [x10]
    ldp q18, q19, [x10, #32]
    add x10, x10, x4
    ldp q20, q21, [x10]
    ldp q22, q23, [x10, #32]
    add x10, x10, x4
    ldp q24, q25, [x10]
    ldp q26, q27, [x10, #32]
    add x10, x10, x4
    ldp q28, q29, [x10]
    ldp q30, q31, [x10, #32]
    b L6x8_check_k
L6x8_zero:
    movi v0.2d,  #0
    movi v1.2d,  #0
    movi v2.2d,  #0
    movi v3.2d,  #0
    movi v4.2d,  #0
    movi v5.2d,  #0
    movi v6.2d,  #0
    movi v7.2d,  #0
    movi v16.2d, #0
    movi v17.2d, #0
    movi v18.2d, #0
    movi v19.2d, #0
    movi v20.2d, #0
    movi v21.2d, #0
    movi v22.2d, #0
    movi v23.2d, #0
    movi v24.2d, #0
    movi v25.2d, #0
    movi v26.2d, #0
    movi v27.2d, #0
    movi v28.2d, #0
    movi v29.2d, #0
    movi v30.2d, #0
    movi v31.2d, #0
L6x8_check_k:
    cbz x0, L6x8_store
    lsr x9, x0, #1
    cbz x9, L6x8_tail

.p2align 4
L6x8_loop:
    ldp q8,  q9,  [x1]
    ldr q10,      [x1, #32]
    ldp q12, q13, [x2]
    ldp q14, q15, [x2, #32]
    fmla v0.2d,  v12.2d, v8.d[0]
    fmla v1.2d,  v13.2d, v8.d[0]
    fmla v2.2d,  v14.2d, v8.d[0]
    fmla v3.2d,  v15.2d, v8.d[0]
    fmla v4.2d,  v12.2d, v8.d[1]
    fmla v5.2d,  v13.2d, v8.d[1]
    fmla v6.2d,  v14.2d, v8.d[1]
    fmla v7.2d,  v15.2d, v8.d[1]
    ldr q11,      [x1, #128]
    fmla v16.2d, v12.2d, v9.d[0]
    fmla v17.2d, v13.2d, v9.d[0]
    fmla v18.2d, v14.2d, v9.d[0]
    fmla v19.2d, v15.2d, v9.d[0]
    fmla v20.2d, v12.2d, v9.d[1]
    fmla v21.2d, v13.2d, v9.d[1]
    fmla v22.2d, v14.2d, v9.d[1]
    fmla v23.2d, v15.2d, v9.d[1]
    ldr q8,       [x1, #144]
    fmla v24.2d, v12.2d, v10.d[0]
    fmla v25.2d, v13.2d, v10.d[0]
    fmla v26.2d, v14.2d, v10.d[0]
    fmla v27.2d, v15.2d, v10.d[0]
    ldr q9,       [x1, #160]
    fmla v28.2d, v12.2d, v10.d[1]
    fmla v29.2d, v13.2d, v10.d[1]
    fmla v30.2d, v14.2d, v10.d[1]
    fmla v31.2d, v15.2d, v10.d[1]

    ldp q12, q13, [x2, #128]
    ldp q14, q15, [x2, #160]
    add x1, x1, #256
    add x2, x2, #256
    fmla v0.2d,  v12.2d, v11.d[0]
    fmla v1.2d,  v13.2d, v11.d[0]
    fmla v2.2d,  v14.2d, v11.d[0]
    fmla v3.2d,  v15.2d, v11.d[0]
    fmla v4.2d,  v12.2d, v11.d[1]
    fmla v5.2d,  v13.2d, v11.d[1]
    fmla v6.2d,  v14.2d, v11.d[1]
    fmla v7.2d,  v15.2d, v11.d[1]
    fmla v16.2d, v12.2d, v8.d[0]
    fmla v17.2d, v13.2d, v8.d[0]
    fmla v18.2d, v14.2d, v8.d[0]
    fmla v19.2d, v15.2d, v8.d[0]
    fmla v20.2d, v12.2d, v8.d[1]
    fmla v21.2d, v13.2d, v8.d[1]
    fmla v22.2d, v14.2d, v8.d[1]
    fmla v23.2d, v15.2d, v8.d[1]
    fmla v24.2d, v12.2d, v9.d[0]
    fmla v25.2d, v13.2d, v9.d[0]
    fmla v26.2d, v14.2d, v9.d[0]
    fmla v27.2d, v15.2d, v9.d[0]
    fmla v28.2d, v12.2d, v9.d[1]
    fmla v29.2d, v13.2d, v9.d[1]
    fmla v30.2d, v14.2d, v9.d[1]
    fmla v31.2d, v15.2d, v9.d[1]
    subs x9, x9, #1
    b.ne L6x8_loop
    tbz x0, #0, L6x8_store

L6x8_tail:
    ldp q8,  q9,  [x1]
    ldr q10,      [x1, #32]
    ldp q12, q13, [x2]
    ldp q14, q15, [x2, #32]
    fmla v0.2d,  v12.2d, v8.d[0]
    fmla v1.2d,  v13.2d, v8.d[0]
    fmla v2.2d,  v14.2d, v8.d[0]
    fmla v3.2d,  v15.2d, v8.d[0]
    fmla v4.2d,  v12.2d, v8.d[1]
    fmla v5.2d,  v13.2d, v8.d[1]
    fmla v6.2d,  v14.2d, v8.d[1]
    fmla v7.2d,  v15.2d, v8.d[1]
    fmla v16.2d, v12.2d, v9.d[0]
    fmla v17.2d, v13.2d, v9.d[0]
    fmla v18.2d, v14.2d, v9.d[0]
    fmla v19.2d, v15.2d, v9.d[0]
    fmla v20.2d, v12.2d, v9.d[1]
    fmla v21.2d, v13.2d, v9.d[1]
    fmla v22.2d, v14.2d, v9.d[1]
    fmla v23.2d, v15.2d, v9.d[1]
    fmla v24.2d, v12.2d, v10.d[0]
    fmla v25.2d, v13.2d, v10.d[0]
    fmla v26.2d, v14.2d, v10.d[0]
    fmla v27.2d, v15.2d, v10.d[0]
    fmla v28.2d, v12.2d, v10.d[1]
    fmla v29.2d, v13.2d, v10.d[1]
    fmla v30.2d, v14.2d, v10.d[1]
    fmla v31.2d, v15.2d, v10.d[1]

L6x8_store:
    mov x10, x3
    stp q0,  q1,  [x10]
    stp q2,  q3,  [x10, #32]
    add x10, x10, x4
    stp q4,  q5,  [x10]
    stp q6,  q7,  [x10, #32]
    add x10, x10, x4
    stp q16, q17, [x10]
    stp q18, q19, [x10, #32]
    add x10, x10, x4
    stp q20, q21, [x10]
    stp q22, q23, [x10, #32]
    add x10, x10, x4
    stp q24, q25, [x10]
    stp q26, q27, [x10, #32]
    add x10, x10, x4
    stp q28, q29, [x10]
    stp q30, q31, [x10, #32]
    neon_restore_v8_v15
    ret
    .cfi_endproc

/* void hybrid_neon_f64_4x8(size_t kc, const double *a, const double *b,
 *                          double *acc, size_t acc_ld, int continuation);
 *
 * 16 independent accumulators (v0..v15) with full double-buffered ldp loads for
 * both A (v20..v21 / v22..v23) and B (v24..v27 / v28..v31). Used for partial edge rows.
 */
.p2align 4
.globl _hybrid_neon_f64_4x8
.private_extern _hybrid_neon_f64_4x8
_hybrid_neon_f64_4x8:
    .cfi_startproc
    neon_save_v8_v15
    lsl x4, x4, #3
    cbz w5, L4x8_zero
    mov x10, x3
    ldp q0,  q1,  [x10]
    ldp q2,  q3,  [x10, #32]
    add x10, x10, x4
    ldp q4,  q5,  [x10]
    ldp q6,  q7,  [x10, #32]
    add x10, x10, x4
    ldp q8,  q9,  [x10]
    ldp q10, q11, [x10, #32]
    add x10, x10, x4
    ldp q12, q13, [x10]
    ldp q14, q15, [x10, #32]
    b L4x8_check_k
L4x8_zero:
    movi v0.2d,  #0
    movi v1.2d,  #0
    movi v2.2d,  #0
    movi v3.2d,  #0
    movi v4.2d,  #0
    movi v5.2d,  #0
    movi v6.2d,  #0
    movi v7.2d,  #0
    movi v8.2d,  #0
    movi v9.2d,  #0
    movi v10.2d, #0
    movi v11.2d, #0
    movi v12.2d, #0
    movi v13.2d, #0
    movi v14.2d, #0
    movi v15.2d, #0
L4x8_check_k:
    cbz x0, L4x8_store
    lsr x9, x0, #1
    cbz x9, L4x8_tail

    ldp q24, q25, [x2]
    ldp q26, q27, [x2, #32]
    ldp q20, q21, [x1]

.p2align 4
L4x8_loop:
    ldp q28, q29, [x2, #128]
    fmla v0.2d,  v24.2d, v20.d[0]
    fmla v1.2d,  v25.2d, v20.d[0]
    fmla v2.2d,  v26.2d, v20.d[0]
    fmla v3.2d,  v27.2d, v20.d[0]

    ldp q30, q31, [x2, #160]
    fmla v4.2d,  v24.2d, v20.d[1]
    fmla v5.2d,  v25.2d, v20.d[1]
    fmla v6.2d,  v26.2d, v20.d[1]
    fmla v7.2d,  v27.2d, v20.d[1]

    ldp q22, q23, [x1, #128]
    fmla v8.2d,  v24.2d, v21.d[0]
    fmla v9.2d,  v25.2d, v21.d[0]
    fmla v10.2d, v26.2d, v21.d[0]
    fmla v11.2d, v27.2d, v21.d[0]

    add x1, x1, #256
    add x2, x2, #256
    fmla v12.2d, v24.2d, v21.d[1]
    fmla v13.2d, v25.2d, v21.d[1]
    fmla v14.2d, v26.2d, v21.d[1]
    fmla v15.2d, v27.2d, v21.d[1]

    subs x9, x9, #1
    b.eq L4x8_drain

    ldp q24, q25, [x2]
    fmla v0.2d,  v28.2d, v22.d[0]
    fmla v1.2d,  v29.2d, v22.d[0]
    fmla v2.2d,  v30.2d, v22.d[0]
    fmla v3.2d,  v31.2d, v22.d[0]

    ldp q26, q27, [x2, #32]
    fmla v4.2d,  v28.2d, v22.d[1]
    fmla v5.2d,  v29.2d, v22.d[1]
    fmla v6.2d,  v30.2d, v22.d[1]
    fmla v7.2d,  v31.2d, v22.d[1]

    ldp q20, q21, [x1]
    fmla v8.2d,  v28.2d, v23.d[0]
    fmla v9.2d,  v29.2d, v23.d[0]
    fmla v10.2d, v30.2d, v23.d[0]
    fmla v11.2d, v31.2d, v23.d[0]

    fmla v12.2d, v28.2d, v23.d[1]
    fmla v13.2d, v29.2d, v23.d[1]
    fmla v14.2d, v30.2d, v23.d[1]
    fmla v15.2d, v31.2d, v23.d[1]
    b L4x8_loop

L4x8_drain:
    fmla v0.2d,  v28.2d, v22.d[0]
    fmla v1.2d,  v29.2d, v22.d[0]
    fmla v2.2d,  v30.2d, v22.d[0]
    fmla v3.2d,  v31.2d, v22.d[0]
    fmla v4.2d,  v28.2d, v22.d[1]
    fmla v5.2d,  v29.2d, v22.d[1]
    fmla v6.2d,  v30.2d, v22.d[1]
    fmla v7.2d,  v31.2d, v22.d[1]
    fmla v8.2d,  v28.2d, v23.d[0]
    fmla v9.2d,  v29.2d, v23.d[0]
    fmla v10.2d, v30.2d, v23.d[0]
    fmla v11.2d, v31.2d, v23.d[0]
    fmla v12.2d, v28.2d, v23.d[1]
    fmla v13.2d, v29.2d, v23.d[1]
    fmla v14.2d, v30.2d, v23.d[1]
    fmla v15.2d, v31.2d, v23.d[1]
    tbz x0, #0, L4x8_store

L4x8_tail:
    ldp q24, q25, [x2]
    ldp q26, q27, [x2, #32]
    ldp q20, q21, [x1]
    fmla v0.2d,  v24.2d, v20.d[0]
    fmla v1.2d,  v25.2d, v20.d[0]
    fmla v2.2d,  v26.2d, v20.d[0]
    fmla v3.2d,  v27.2d, v20.d[0]
    fmla v4.2d,  v24.2d, v20.d[1]
    fmla v5.2d,  v25.2d, v20.d[1]
    fmla v6.2d,  v26.2d, v20.d[1]
    fmla v7.2d,  v27.2d, v20.d[1]
    fmla v8.2d,  v24.2d, v21.d[0]
    fmla v9.2d,  v25.2d, v21.d[0]
    fmla v10.2d, v26.2d, v21.d[0]
    fmla v11.2d, v27.2d, v21.d[0]
    fmla v12.2d, v24.2d, v21.d[1]
    fmla v13.2d, v25.2d, v21.d[1]
    fmla v14.2d, v26.2d, v21.d[1]
    fmla v15.2d, v27.2d, v21.d[1]

L4x8_store:
    mov x10, x3
    stp q0,  q1,  [x10]
    stp q2,  q3,  [x10, #32]
    add x10, x10, x4
    stp q4,  q5,  [x10]
    stp q6,  q7,  [x10, #32]
    add x10, x10, x4
    stp q8,  q9,  [x10]
    stp q10, q11, [x10, #32]
    add x10, x10, x4
    stp q12, q13, [x10]
    stp q14, q15, [x10, #32]
    neon_restore_v8_v15
    ret
    .cfi_endproc

#ifdef HYBRID_SME_ABI_TEST
/* Probe AAPCS64 callee-saved D8-D15 preservation for NEON microkernels. */
.macro neon_probe_abi symbol, target
.p2align 4
.globl \symbol
.private_extern \symbol
\symbol:
    .cfi_startproc
    stp x29, x30, [sp, #-80]!
    .cfi_def_cfa_offset 80
    .cfi_offset x29, -80
    .cfi_offset x30, -72
    stp d15, d14, [sp, #16]
    .cfi_offset b15, -64
    .cfi_offset b14, -56
    stp d13, d12, [sp, #32]
    .cfi_offset b13, -48
    .cfi_offset b12, -40
    stp d11, d10, [sp, #48]
    .cfi_offset b11, -32
    .cfi_offset b10, -24
    stp d9, d8, [sp, #64]
    .cfi_offset b9, -16
    .cfi_offset b8, -8
    mov x9, #0x5678
.irp reg, d8,d9,d10,d11,d12,d13,d14,d15
    fmov \reg, x9
    add x9, x9, #1
.endr
    bl \target
    mov w0, #1
    mov x9, #0x5678
.irp reg, d8,d9,d10,d11,d12,d13,d14,d15
    fmov x10, \reg
    cmp x10, x9
    b.ne Lneon_probe_done\@
    add x9, x9, #1
.endr
    mov w0, #0
Lneon_probe_done\@:
    ldp d9, d8, [sp, #64]
    .cfi_restore b9
    .cfi_restore b8
    ldp d11, d10, [sp, #48]
    .cfi_restore b11
    .cfi_restore b10
    ldp d13, d12, [sp, #32]
    .cfi_restore b13
    .cfi_restore b12
    ldp d15, d14, [sp, #16]
    .cfi_restore b15
    .cfi_restore b14
    ldp x29, x30, [sp], #80
    .cfi_def_cfa_offset 0
    .cfi_restore x29
    .cfi_restore x30
    ret
    .cfi_endproc
.endm

neon_probe_abi _hybrid_neon_f64_test_5x8_abi, _hybrid_neon_f64_5x8
neon_probe_abi _hybrid_neon_f64_test_6x8_abi, _hybrid_neon_f64_6x8
neon_probe_abi _hybrid_neon_f64_test_4x8_abi, _hybrid_neon_f64_4x8
#endif

#endif
