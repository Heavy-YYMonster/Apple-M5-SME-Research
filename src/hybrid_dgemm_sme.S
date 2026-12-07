/* Darwin AArch64 private-ZA FP64 SME GEMM microkernels (8-tile 32x16 + 4-tile 16x16 tail).
 * Keep SME ISA features inside the arm64 assembly slice. */
#if defined(__APPLE__) && defined(__aarch64__)
.arch armv9.2-a+sme+sme-f64f64
.text

.p2align 2
.globl _hybrid_sme_f64_svl
.private_extern _hybrid_sme_f64_svl
_hybrid_sme_f64_svl:
    rdsvl x0, #1
    ret

/* Entering or leaving streaming mode clears the SIMD registers. Preserve the
 * low 64 bits of D8-D15 and use Darwin's frame record for the lazy-save call. */
.macro sme_save_frame
    stp d15, d14, [sp, #-80]!
    .cfi_def_cfa_offset 80
    .cfi_offset b15, -80
    .cfi_offset b14, -72
    stp d13, d12, [sp, #16]
    .cfi_offset b13, -64
    .cfi_offset b12, -56
    stp d11, d10, [sp, #32]
    .cfi_offset b11, -48
    .cfi_offset b10, -40
    stp d9, d8, [sp, #48]
    .cfi_offset b9, -32
    .cfi_offset b8, -24
    stp x29, x30, [sp, #64]
    .cfi_offset w29, -16
    .cfi_offset w30, -8
    add x29, sp, #64
    .cfi_def_cfa w29, 16
.endm

.macro sme_restore_frame
    ldp d9, d8, [sp, #48]
    .cfi_restore b9
    .cfi_restore b8
    ldp d11, d10, [sp, #32]
    .cfi_restore b11
    .cfi_restore b10
    ldp d13, d12, [sp, #16]
    .cfi_restore b13
    .cfi_restore b12
    ldp d15, d14, [sp]
    .cfi_restore b15
    .cfi_restore b14
    ldp x29, x30, [sp, #64]
    .cfi_def_cfa wsp, 80
    .cfi_restore w29
    .cfi_restore w30
    add sp, sp, #80
    .cfi_def_cfa_offset 0
    ret
.endm

.macro sme_commit_lazy_save
    mrs x16, TPIDR2_EL0
    cbz x16, Lza_ready\@
    /* The AAPCS64 support routine preserves the kernel arguments in X0-X7. */
    bl ___arm_tpidr2_save
    msr TPIDR2_EL0, xzr
Lza_ready\@:
.endm

/* Transfer 16x16 (za0..za3) horizontal slices to/from row-major scratch at X11,
 * row stride X6 bytes, X17 = 8 (offset 8 doubles = 64 bytes). */
.macro transfer_accumulator_4t op, pred
    mov x13, x11
    add x14, x11, x6, lsl #3
    mov w12, #0
Lacc4_row\@:
    \op {za0h.d[w12, 0]}, \pred, [x13]
    \op {za1h.d[w12, 0]}, \pred, [x13, x17, lsl #3]
    \op {za2h.d[w12, 0]}, \pred, [x14]
    \op {za3h.d[w12, 0]}, \pred, [x14, x17, lsl #3]
    add x13, x13, x6
    add x14, x14, x6
    add w12, w12, #1
    cmp w12, #8
    b.lo Lacc4_row\@
.endm

/* Transfer 32x16 (za0..za7) horizontal slices to/from row-major scratch at X11,
 * row stride X6 bytes, X17 = 8. */
.macro transfer_accumulator_8t op, pred
    mov x13, x11
    add x14, x11, x6, lsl #3
    add x15, x14, x6, lsl #3
    add x16, x15, x6, lsl #3
    mov w12, #0
Lacc8_row\@:
    \op {za0h.d[w12, 0]}, \pred, [x13]
    \op {za1h.d[w12, 0]}, \pred, [x13, x17, lsl #3]
    \op {za2h.d[w12, 0]}, \pred, [x14]
    \op {za3h.d[w12, 0]}, \pred, [x14, x17, lsl #3]
    \op {za4h.d[w12, 0]}, \pred, [x15]
    \op {za5h.d[w12, 0]}, \pred, [x15, x17, lsl #3]
    \op {za6h.d[w12, 0]}, \pred, [x16]
    \op {za7h.d[w12, 0]}, \pred, [x16, x17, lsl #3]
    add x13, x13, x6
    add x14, x14, x6
    add x15, x15, x6
    add x16, x16, x6
    add w12, w12, #1
    cmp w12, #8
    b.lo Lacc8_row\@
.endm

/* Accumulate 16x16 into za0..za3 with unroll-by-2 software pipelining.
 * Inputs: X0 = kc, \areg = pack_a strip, \breg = pack_b strip.
 * Clobbers: X13, X14, X15, Z0-Z7. Preserves Z30, Z31, P0, X17. */
.macro accumulate_group_4t areg, breg
    cbz x0, Lacc4_done\@
    mov x13, \areg
    mov x14, \breg
    lsr x15, x0, #1
    cbz x15, Lacc4_tail\@
    ld1d {z0.d}, p0/z, [x13]
    ld1d {z1.d}, p0/z, [x13, #1, mul vl]
    ld1d {z2.d}, p0/z, [x14]
    ld1d {z3.d}, p0/z, [x14, #1, mul vl]
Lacc4_loop\@:
    ld1d {z4.d}, p0/z, [x13, #2, mul vl]
    ld1d {z5.d}, p0/z, [x13, #3, mul vl]
    fmopa za0.d, p0/m, p0/m, z0.d, z2.d
    fmopa za1.d, p0/m, p0/m, z0.d, z3.d
    ld1d {z6.d}, p0/z, [x14, #2, mul vl]
    ld1d {z7.d}, p0/z, [x14, #3, mul vl]
    fmopa za2.d, p0/m, p0/m, z1.d, z2.d
    fmopa za3.d, p0/m, p0/m, z1.d, z3.d
    add x13, x13, #256
    add x14, x14, #256
    subs x15, x15, #1
    b.eq Lacc4_drain\@
    ld1d {z0.d}, p0/z, [x13]
    ld1d {z1.d}, p0/z, [x13, #1, mul vl]
    fmopa za0.d, p0/m, p0/m, z4.d, z6.d
    fmopa za1.d, p0/m, p0/m, z4.d, z7.d
    ld1d {z2.d}, p0/z, [x14]
    ld1d {z3.d}, p0/z, [x14, #1, mul vl]
    fmopa za2.d, p0/m, p0/m, z5.d, z6.d
    fmopa za3.d, p0/m, p0/m, z5.d, z7.d
    b Lacc4_loop\@
Lacc4_drain\@:
    fmopa za0.d, p0/m, p0/m, z4.d, z6.d
    fmopa za1.d, p0/m, p0/m, z4.d, z7.d
    fmopa za2.d, p0/m, p0/m, z5.d, z6.d
    fmopa za3.d, p0/m, p0/m, z5.d, z7.d
    tbz x0, #0, Lacc4_done\@
Lacc4_tail\@:
    ld1d {z0.d}, p0/z, [x13]
    ld1d {z1.d}, p0/z, [x13, #1, mul vl]
    ld1d {z2.d}, p0/z, [x14]
    ld1d {z3.d}, p0/z, [x14, #1, mul vl]
    fmopa za0.d, p0/m, p0/m, z0.d, z2.d
    fmopa za1.d, p0/m, p0/m, z0.d, z3.d
    fmopa za2.d, p0/m, p0/m, z1.d, z2.d
    fmopa za3.d, p0/m, p0/m, z1.d, z3.d
Lacc4_done\@:
.endm

/* Accumulate 32x16 into all 8 FP64 tiles za0..za7 (6 loads per 8 FMOPAs = 0.75 ld/FMOPA)
 * with unroll-by-2 software pipelining.
 * Inputs: X0 = kc, \a0reg = strip 0 (rows 0..15), \a1reg = strip 1 (rows 16..31), \breg = B strip.
 * Clobbers: X13, X14, X15, X16, Z0-Z11. Preserves Z30, Z31, P0, X17. */
.macro accumulate_group_8t a0reg, a1reg, breg
    cbz x0, Lacc8_done\@
    mov x13, \a0reg
    mov x16, \a1reg
    mov x14, \breg
    lsr x15, x0, #1
    cbz x15, Lacc8_tail\@
    ld1d {z0.d}, p0/z, [x13]
    ld1d {z1.d}, p0/z, [x13, #1, mul vl]
    ld1d {z2.d}, p0/z, [x16]
    ld1d {z3.d}, p0/z, [x16, #1, mul vl]
    ld1d {z4.d}, p0/z, [x14]
    ld1d {z5.d}, p0/z, [x14, #1, mul vl]
Lacc8_loop\@:
    ld1d {z6.d}, p0/z, [x13, #2, mul vl]
    ld1d {z7.d}, p0/z, [x13, #3, mul vl]
    fmopa za0.d, p0/m, p0/m, z0.d, z4.d
    fmopa za1.d, p0/m, p0/m, z0.d, z5.d
    ld1d {z8.d}, p0/z, [x16, #2, mul vl]
    ld1d {z9.d}, p0/z, [x16, #3, mul vl]
    fmopa za2.d, p0/m, p0/m, z1.d, z4.d
    fmopa za3.d, p0/m, p0/m, z1.d, z5.d
    ld1d {z10.d}, p0/z, [x14, #2, mul vl]
    ld1d {z11.d}, p0/z, [x14, #3, mul vl]
    fmopa za4.d, p0/m, p0/m, z2.d, z4.d
    fmopa za5.d, p0/m, p0/m, z2.d, z5.d
    add x13, x13, #256
    add x16, x16, #256
    add x14, x14, #256
    fmopa za6.d, p0/m, p0/m, z3.d, z4.d
    fmopa za7.d, p0/m, p0/m, z3.d, z5.d
    subs x15, x15, #1
    b.eq Lacc8_drain\@
    ld1d {z0.d}, p0/z, [x13]
    ld1d {z1.d}, p0/z, [x13, #1, mul vl]
    fmopa za0.d, p0/m, p0/m, z6.d, z10.d
    fmopa za1.d, p0/m, p0/m, z6.d, z11.d
    ld1d {z2.d}, p0/z, [x16]
    ld1d {z3.d}, p0/z, [x16, #1, mul vl]
    fmopa za2.d, p0/m, p0/m, z7.d, z10.d
    fmopa za3.d, p0/m, p0/m, z7.d, z11.d
    ld1d {z4.d}, p0/z, [x14]
    ld1d {z5.d}, p0/z, [x14, #1, mul vl]
    fmopa za4.d, p0/m, p0/m, z8.d, z10.d
    fmopa za5.d, p0/m, p0/m, z8.d, z11.d
    fmopa za6.d, p0/m, p0/m, z9.d, z10.d
    fmopa za7.d, p0/m, p0/m, z9.d, z11.d
    b Lacc8_loop\@
Lacc8_drain\@:
    fmopa za0.d, p0/m, p0/m, z6.d, z10.d
    fmopa za1.d, p0/m, p0/m, z6.d, z11.d
    fmopa za2.d, p0/m, p0/m, z7.d, z10.d
    fmopa za3.d, p0/m, p0/m, z7.d, z11.d
    fmopa za4.d, p0/m, p0/m, z8.d, z10.d
    fmopa za5.d, p0/m, p0/m, z8.d, z11.d
    fmopa za6.d, p0/m, p0/m, z9.d, z10.d
    fmopa za7.d, p0/m, p0/m, z9.d, z11.d
    tbz x0, #0, Lacc8_done\@
Lacc8_tail\@:
    ld1d {z0.d}, p0/z, [x13]
    ld1d {z1.d}, p0/z, [x13, #1, mul vl]
    ld1d {z2.d}, p0/z, [x16]
    ld1d {z3.d}, p0/z, [x16, #1, mul vl]
    ld1d {z4.d}, p0/z, [x14]
    ld1d {z5.d}, p0/z, [x14, #1, mul vl]
    fmopa za0.d, p0/m, p0/m, z0.d, z4.d
    fmopa za1.d, p0/m, p0/m, z0.d, z5.d
    fmopa za2.d, p0/m, p0/m, z1.d, z4.d
    fmopa za3.d, p0/m, p0/m, z1.d, z5.d
    fmopa za4.d, p0/m, p0/m, z2.d, z4.d
    fmopa za5.d, p0/m, p0/m, z2.d, z5.d
    fmopa za6.d, p0/m, p0/m, z3.d, z4.d
    fmopa za7.d, p0/m, p0/m, z3.d, z5.d
Lacc8_done\@:
.endm

#ifdef HYBRID_SME_ABI_TEST
/* Adapt the six-argument test entry to the grouped entry below. */
.macro single_tile_wrapper symbol, target
    .p2align 2
    .globl \symbol
    .private_extern \symbol
\symbol:
    mov x6, x4
    mov w7, w5
    mov x4, #1
    mov x5, #1
    b \target
.endm
#endif

/* void hybrid_sme_f64_macro(size_t kc, const double *pack_a,
 *     const double *pack_b, double *accumulator, size_t a_groups,
 *     size_t b_groups, size_t acc_ld, int continuation);
 *
 * Uses 8-tile 32x16 blocks for pairs of A groups and 4-tile 16x16 for any odd tail.
 */
.p2align 4
.globl _hybrid_sme_f64_macro
.private_extern _hybrid_sme_f64_macro
_hybrid_sme_f64_macro:
    .cfi_startproc
    cbz x4, Lgemm_return
    cbz x5, Lgemm_return
    cbnz x0, Lgemm_enter
    cbz w7, Lgemm_enter
Lgemm_return:
    ret
Lgemm_enter:
    sme_save_frame
    sme_commit_lazy_save
    lsl x6, x6, #3
    lsl x8, x0, #7                   // Group stride: kc * 16 doubles in bytes.
    smstart
    ptrue p0.d
    mov x17, #8
Lgemm_b_group:
    mov x9, x1                       // Current A group strip 0.
    mov x10, x4                      // Remaining A groups.
    mov x11, x3                      // Current accumulator tile (row-major).
Lgemm_a_pair:
    cmp x10, #2
    b.lo Lgemm_a_tail
    cbz w7, Lgemm_zero8
    transfer_accumulator_8t ld1d, p0/z
    b Lgemm_begin_k8
Lgemm_zero8:
    zero {za}
    cbz x0, Lgemm_store8
Lgemm_begin_k8:
    add x12, x9, x8
    accumulate_group_8t x9, x12, x2
Lgemm_store8:
    transfer_accumulator_8t st1d, p0
    add x9, x9, x8, lsl #1
    add x11, x11, x6, lsl #5         // Advance 32 accumulator rows.
    sub x10, x10, #2
    b Lgemm_a_pair
Lgemm_a_tail:
    cbz x10, Lgemm_b_next
    cbz w7, Lgemm_zero4
    transfer_accumulator_4t ld1d, p0/z
    b Lgemm_begin_k4
Lgemm_zero4:
    zero {za}
    cbz x0, Lgemm_store4
Lgemm_begin_k4:
    accumulate_group_4t x9, x2
Lgemm_store4:
    transfer_accumulator_4t st1d, p0
Lgemm_b_next:
    add x2, x2, x8                   // Next B group.
    add x3, x3, #128                 // Advance 16 accumulator columns.
    subs x5, x5, #1
    b.ne Lgemm_b_group
    smstop
    sme_restore_frame
    .cfi_endproc

/* Direct column-major store for 16x16 (za0..za3), alpha in Z30, beta in Z31. */
.macro store_column_quad beta_mode
    mov x13, x11
    add x14, x11, x6, lsl #3
    mov w12, #0
Lstore_cols4\@:
    mova z0.d, p0/m, za0v.d[w12, 0]
    mova z1.d, p0/m, za2v.d[w12, 0]
    mova z2.d, p0/m, za1v.d[w12, 0]
    mova z3.d, p0/m, za3v.d[w12, 0]
    fmul z0.d, z30.d, z0.d
    fmul z1.d, z30.d, z1.d
    fmul z2.d, z30.d, z2.d
    fmul z3.d, z30.d, z3.d
.if \beta_mode != 0
    ld1d {z16.d}, p0/z, [x13]
    ld1d {z17.d}, p0/z, [x13, #1, mul vl]
    ld1d {z18.d}, p0/z, [x14]
    ld1d {z19.d}, p0/z, [x14, #1, mul vl]
.if \beta_mode == 2
    fmul z16.d, z31.d, z16.d
    fmul z17.d, z31.d, z17.d
    fmul z18.d, z31.d, z18.d
    fmul z19.d, z31.d, z19.d
.endif
    fadd z0.d, z0.d, z16.d
    fadd z1.d, z1.d, z17.d
    fadd z2.d, z2.d, z18.d
    fadd z3.d, z3.d, z19.d
.endif
    st1d {z0.d}, p0, [x13]
    st1d {z1.d}, p0, [x13, #1, mul vl]
    st1d {z2.d}, p0, [x14]
    st1d {z3.d}, p0, [x14, #1, mul vl]
    add x13, x13, x6
    add x14, x14, x6
    add w12, w12, #1
    cmp w12, #8
    b.lo Lstore_cols4\@
.endm

/* Direct column-major store for 32x16 (za0..za7), alpha in Z30, beta in Z31. */
.macro store_column_oct beta_mode
    mov x13, x11
    add x14, x11, x6, lsl #3
    mov w12, #0
Lstore_cols8\@:
    mova z0.d, p0/m, za0v.d[w12, 0]
    mova z1.d, p0/m, za2v.d[w12, 0]
    mova z2.d, p0/m, za4v.d[w12, 0]
    mova z3.d, p0/m, za6v.d[w12, 0]
    mova z4.d, p0/m, za1v.d[w12, 0]
    mova z5.d, p0/m, za3v.d[w12, 0]
    mova z6.d, p0/m, za5v.d[w12, 0]
    mova z7.d, p0/m, za7v.d[w12, 0]
    fmul z0.d, z30.d, z0.d
    fmul z1.d, z30.d, z1.d
    fmul z2.d, z30.d, z2.d
    fmul z3.d, z30.d, z3.d
    fmul z4.d, z30.d, z4.d
    fmul z5.d, z30.d, z5.d
    fmul z6.d, z30.d, z6.d
    fmul z7.d, z30.d, z7.d
.if \beta_mode != 0
    ld1d {z16.d}, p0/z, [x13]
    ld1d {z17.d}, p0/z, [x13, #1, mul vl]
    ld1d {z18.d}, p0/z, [x13, #2, mul vl]
    ld1d {z19.d}, p0/z, [x13, #3, mul vl]
    ld1d {z20.d}, p0/z, [x14]
    ld1d {z21.d}, p0/z, [x14, #1, mul vl]
    ld1d {z22.d}, p0/z, [x14, #2, mul vl]
    ld1d {z23.d}, p0/z, [x14, #3, mul vl]
.if \beta_mode == 2
    fmul z16.d, z31.d, z16.d
    fmul z17.d, z31.d, z17.d
    fmul z18.d, z31.d, z18.d
    fmul z19.d, z31.d, z19.d
    fmul z20.d, z31.d, z20.d
    fmul z21.d, z31.d, z21.d
    fmul z22.d, z31.d, z22.d
    fmul z23.d, z31.d, z23.d
.endif
    fadd z0.d, z0.d, z16.d
    fadd z1.d, z1.d, z17.d
    fadd z2.d, z2.d, z18.d
    fadd z3.d, z3.d, z19.d
    fadd z4.d, z4.d, z20.d
    fadd z5.d, z5.d, z21.d
    fadd z6.d, z6.d, z22.d
    fadd z7.d, z7.d, z23.d
.endif
    st1d {z0.d}, p0, [x13]
    st1d {z1.d}, p0, [x13, #1, mul vl]
    st1d {z2.d}, p0, [x13, #2, mul vl]
    st1d {z3.d}, p0, [x13, #3, mul vl]
    st1d {z4.d}, p0, [x14]
    st1d {z5.d}, p0, [x14, #1, mul vl]
    st1d {z6.d}, p0, [x14, #2, mul vl]
    st1d {z7.d}, p0, [x14, #3, mul vl]
    add x13, x13, x6
    add x14, x14, x6
    add w12, w12, #1
    cmp w12, #8
    b.lo Lstore_cols8\@
.endm

.p2align 4
.globl _hybrid_sme_f64_colmajor
.private_extern _hybrid_sme_f64_colmajor
_hybrid_sme_f64_colmajor:
    .cfi_startproc
    cbz x4, Lcol_return
    cbz x5, Lcol_return
    sme_save_frame
    sub sp, sp, #16
    stp d0, d1, [sp]
    sme_commit_lazy_save
    ldp x16, x17, [sp]
    add sp, sp, #16
    lsl x6, x6, #3
    lsl x8, x0, #7
    smstart
    ptrue p0.d
    dup z30.d, x16
    dup z31.d, x17
Lcol_b_group:
    mov x9, x1
    mov x10, x4
    mov x11, x3
Lcol_a_pair:
    cmp x10, #2
    b.lo Lcol_a_tail
    zero {za}
    add x12, x9, x8
    accumulate_group_8t x9, x12, x2

    cbz w7, Lcol_store8_beta0
    cmp w7, #1
    b.eq Lcol_store8_beta1
    store_column_oct 2
    b Lcol_pair_adv
Lcol_store8_beta0:
    store_column_oct 0
    b Lcol_pair_adv
Lcol_store8_beta1:
    store_column_oct 1
Lcol_pair_adv:
    add x9, x9, x8, lsl #1
    add x11, x11, #256
    sub x10, x10, #2
    b Lcol_a_pair
Lcol_a_tail:
    cbz x10, Lcol_b_next
    zero {za}
    accumulate_group_4t x9, x2

    cbz w7, Lcol_store4_beta0
    cmp w7, #1
    b.eq Lcol_store4_beta1
    store_column_quad 2
    b Lcol_b_next
Lcol_store4_beta0:
    store_column_quad 0
    b Lcol_b_next
Lcol_store4_beta1:
    store_column_quad 1
Lcol_b_next:
    add x2, x2, x8
    add x3, x3, x6, lsl #4
    subs x5, x5, #1
    b.ne Lcol_b_group
    smstop
    sme_restore_frame
Lcol_return:
    ret
    .cfi_endproc

/* Direct row-major store for 16x16 (za0..za3), alpha in Z30, beta in Z31. */
.macro store_row_quad beta_mode
    mov x13, x11
    add x14, x11, x6, lsl #3
    mov w12, #0
Lstore_rows4\@:
    mova z0.d, p0/m, za0h.d[w12, 0]
    mova z1.d, p0/m, za1h.d[w12, 0]
    mova z2.d, p0/m, za2h.d[w12, 0]
    mova z3.d, p0/m, za3h.d[w12, 0]
    fmul z0.d, z30.d, z0.d
    fmul z1.d, z30.d, z1.d
    fmul z2.d, z30.d, z2.d
    fmul z3.d, z30.d, z3.d
.if \beta_mode != 0
    ld1d {z16.d}, p0/z, [x13]
    ld1d {z17.d}, p0/z, [x13, #1, mul vl]
    ld1d {z18.d}, p0/z, [x14]
    ld1d {z19.d}, p0/z, [x14, #1, mul vl]
.if \beta_mode == 2
    fmul z16.d, z31.d, z16.d
    fmul z17.d, z31.d, z17.d
    fmul z18.d, z31.d, z18.d
    fmul z19.d, z31.d, z19.d
.endif
    fadd z0.d, z0.d, z16.d
    fadd z1.d, z1.d, z17.d
    fadd z2.d, z2.d, z18.d
    fadd z3.d, z3.d, z19.d
.endif
    st1d {z0.d}, p0, [x13]
    st1d {z1.d}, p0, [x13, #1, mul vl]
    st1d {z2.d}, p0, [x14]
    st1d {z3.d}, p0, [x14, #1, mul vl]
    add x13, x13, x6
    add x14, x14, x6
    add w12, w12, #1
    cmp w12, #8
    b.lo Lstore_rows4\@
.endm

/* Direct row-major store for 32x16 (za0..za7), alpha in Z30, beta in Z31. */
.macro store_row_oct beta_mode
    mov x13, x11
    add x14, x11, x6, lsl #3
    add x15, x14, x6, lsl #3
    add x16, x15, x6, lsl #3
    mov w12, #0
Lstore_rows8\@:
    mova z0.d, p0/m, za0h.d[w12, 0]
    mova z1.d, p0/m, za1h.d[w12, 0]
    mova z2.d, p0/m, za2h.d[w12, 0]
    mova z3.d, p0/m, za3h.d[w12, 0]
    mova z4.d, p0/m, za4h.d[w12, 0]
    mova z5.d, p0/m, za5h.d[w12, 0]
    mova z6.d, p0/m, za6h.d[w12, 0]
    mova z7.d, p0/m, za7h.d[w12, 0]
    fmul z0.d, z30.d, z0.d
    fmul z1.d, z30.d, z1.d
    fmul z2.d, z30.d, z2.d
    fmul z3.d, z30.d, z3.d
    fmul z4.d, z30.d, z4.d
    fmul z5.d, z30.d, z5.d
    fmul z6.d, z30.d, z6.d
    fmul z7.d, z30.d, z7.d
.if \beta_mode != 0
    ld1d {z16.d}, p0/z, [x13]
    ld1d {z17.d}, p0/z, [x13, #1, mul vl]
    ld1d {z18.d}, p0/z, [x14]
    ld1d {z19.d}, p0/z, [x14, #1, mul vl]
    ld1d {z20.d}, p0/z, [x15]
    ld1d {z21.d}, p0/z, [x15, #1, mul vl]
    ld1d {z22.d}, p0/z, [x16]
    ld1d {z23.d}, p0/z, [x16, #1, mul vl]
.if \beta_mode == 2
    fmul z16.d, z31.d, z16.d
    fmul z17.d, z31.d, z17.d
    fmul z18.d, z31.d, z18.d
    fmul z19.d, z31.d, z19.d
    fmul z20.d, z31.d, z20.d
    fmul z21.d, z31.d, z21.d
    fmul z22.d, z31.d, z22.d
    fmul z23.d, z31.d, z23.d
.endif
    fadd z0.d, z0.d, z16.d
    fadd z1.d, z1.d, z17.d
    fadd z2.d, z2.d, z18.d
    fadd z3.d, z3.d, z19.d
    fadd z4.d, z4.d, z20.d
    fadd z5.d, z5.d, z21.d
    fadd z6.d, z6.d, z22.d
    fadd z7.d, z7.d, z23.d
.endif
    st1d {z0.d}, p0, [x13]
    st1d {z1.d}, p0, [x13, #1, mul vl]
    st1d {z2.d}, p0, [x14]
    st1d {z3.d}, p0, [x14, #1, mul vl]
    st1d {z4.d}, p0, [x15]
    st1d {z5.d}, p0, [x15, #1, mul vl]
    st1d {z6.d}, p0, [x16]
    st1d {z7.d}, p0, [x16, #1, mul vl]
    add x13, x13, x6
    add x14, x14, x6
    add x15, x15, x6
    add x16, x16, x6
    add w12, w12, #1
    cmp w12, #8
    b.lo Lstore_rows8\@
.endm

.p2align 4
.globl _hybrid_sme_f64_rowmajor
.private_extern _hybrid_sme_f64_rowmajor
_hybrid_sme_f64_rowmajor:
    .cfi_startproc
    cbz x4, Lrow_return
    cbz x5, Lrow_return
    sme_save_frame
    sub sp, sp, #16
    stp d0, d1, [sp]
    sme_commit_lazy_save
    ldp x16, x17, [sp]
    add sp, sp, #16
    lsl x6, x6, #3
    lsl x8, x0, #7
    smstart
    ptrue p0.d
    dup z30.d, x16
    dup z31.d, x17
Lrow_a_pair:
    cmp x4, #2
    b.lo Lrow_a_tail
    mov x9, x2                       // Current B group.
    mov x10, x5                      // Remaining B groups.
    mov x11, x3                      // Current C tile (row-major).
Lrow_b_oct:
    zero {za}
    add x12, x1, x8
    accumulate_group_8t x1, x12, x9

    cbz w7, Lrow_store8_beta0
    cmp w7, #1
    b.eq Lrow_store8_beta1
    store_row_oct 2
    b Lrow_b_oct_adv
Lrow_store8_beta0:
    store_row_oct 0
    b Lrow_b_oct_adv
Lrow_store8_beta1:
    store_row_oct 1
Lrow_b_oct_adv:
    add x9, x9, x8
    add x11, x11, #128
    subs x10, x10, #1
    b.ne Lrow_b_oct
    add x1, x1, x8, lsl #1
    add x3, x3, x6, lsl #5
    sub x4, x4, #2
    b Lrow_a_pair
Lrow_a_tail:
    cbz x4, Lrow_done
    mov x9, x2
    mov x10, x5
    mov x11, x3
Lrow_b_quad:
    zero {za}
    accumulate_group_4t x1, x9

    cbz w7, Lrow_store4_beta0
    cmp w7, #1
    b.eq Lrow_store4_beta1
    store_row_quad 2
    b Lrow_b_quad_adv
Lrow_store4_beta0:
    store_row_quad 0
    b Lrow_b_quad_adv
Lrow_store4_beta1:
    store_row_quad 1
Lrow_b_quad_adv:
    add x9, x9, x8
    add x11, x11, #128
    subs x10, x10, #1
    b.ne Lrow_b_quad
Lrow_done:
    smstop
    sme_restore_frame
Lrow_return:
    ret
    .cfi_endproc


#ifdef HYBRID_SME_ABI_TEST
/* Same arguments and capability requirements as the kernel. Create a private
 * caller with dormant ZA and distinct D8-D15 sentinels. The stack houses a
 * 16-byte TPIDR2 block, the expected state, a 16-slice ZA buffer, and a canary. */
.set probe_save_area, 48
.set probe_canary, probe_save_area + 16 * 64
.set probe_frame_size, probe_canary + 16

single_tile_wrapper _hybrid_sme_f64_test_abi, _hybrid_sme_f64_test_macro_abi

.macro sme_probe_abi symbol, target, direct
.p2align 4
.globl \symbol
.private_extern \symbol
\symbol:
    .cfi_startproc
    sme_save_frame
    sme_commit_lazy_save
    sub sp, sp, #probe_frame_size
.if \direct
    stp d0, d1, [sp, #32]
.endif
    add x9, sp, #probe_save_area
    mov x10, #16
    stp x9, x10, [sp]
    stp xzr, xzr, [x9]
    stp xzr, xzr, [x9, #16]
    stp xzr, xzr, [x9, #32]
    stp xzr, xzr, [x9, #48]
    mov x9, #0x4321
    str x9, [sp, #probe_canary]
    /* No-op calls return with ZA dormant and the save untouched. */
    mov x9, #1
    cbz x4, Lprobe_expected_state\@
    cbz x5, Lprobe_expected_state\@
.if \direct
    mov x9, #0
.else
    cmp w7, #0
    ccmp x0, #0, #0, ne
    cset x9, eq
.endif
Lprobe_expected_state\@:
    str x9, [sp, #16]

    smstart
    zero {za}
    ptrue p0.b
    mov z0.b, #0x5a
    mov w12, #0
    mova za0h.b[w12, 0], p0/m, z0.b
    smstop sm
    mov x9, sp
    msr TPIDR2_EL0, x9

    mov x9, #0x1234
.irp reg, d8,d9,d10,d11,d12,d13,d14,d15
    fmov \reg, x9
    add x9, x9, #1
.endr
.if \direct
    ldp d0, d1, [sp, #32]
.endif
    bl \target

    ldr x9, [sp, #16]
    mrs x10, SVCR
    mov w0, #1
    cmp x10, x9, lsl #1
    b.ne Lprobe_done\@
    mrs x10, TPIDR2_EL0
    mov x11, sp
    cmp x9, #0
    csel x11, x11, xzr, ne
    mov w0, #2
    cmp x10, x11
    b.ne Lprobe_done\@

    mov w0, #3
    mov x9, #0x1234
.irp reg, d8,d9,d10,d11,d12,d13,d14,d15
    fmov x10, \reg
    cmp x10, x9
    b.ne Lprobe_done\@
    add x9, x9, #1
.endr

    ldr x9, [sp, #16]
    mov w10, #0x5a
    cmp x9, #0
    csel w10, wzr, w10, ne
    add x9, sp, #probe_save_area
    mov x11, #64
    mov w0, #4
Lprobe_check_slice\@:
    ldrb w12, [x9], #1
    cmp w12, w10
    b.ne Lprobe_done\@
    subs x11, x11, #1
    b.ne Lprobe_check_slice\@
    ldr x10, [sp, #probe_canary]
    mov x9, #0x4321
    cmp x10, x9
    b.ne Lprobe_done\@
    mov w0, #0
Lprobe_done\@:
    msr TPIDR2_EL0, xzr
    smstop
    add sp, sp, #probe_frame_size
    sme_restore_frame
    .cfi_endproc
.endm

sme_probe_abi _hybrid_sme_f64_test_macro_abi, _hybrid_sme_f64_macro, 0
sme_probe_abi _hybrid_sme_f64_test_colmajor_abi, _hybrid_sme_f64_colmajor, 1
sme_probe_abi _hybrid_sme_f64_test_rowmajor_abi, _hybrid_sme_f64_rowmajor, 1

#endif

.subsections_via_symbols
#endif /* Darwin arm64 */
