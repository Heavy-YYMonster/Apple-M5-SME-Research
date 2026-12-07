#include "bench_kernels.h"

#include <arm_neon.h>

/* 20 independent float64x2_t accumulators (40 f64 FMAs = 80 FLOP/iter):
 * Centered in the verified Apple M5 Pro plateau (k_acc = 18-20).
 * Saturates 4-wide Super (P) cores at 100% (406 GFLOP/s FP64 / 812 GFLOP/s FP32
 * across 6 P cores) and 3-wide M-cores at 100%, fitting 22 live SIMD registers
 * (20 accumulators + a, b) inside the 24 caller-saved V registers with zero spills.
 * Avoids the 2.4% P-core shortfall at k_acc = 16 and the throughput drops
 * measured at k_acc = 24 (-17.7% on M-cores) and k_acc = 28 (-9.3% on P-cores).
 * Keep accumulator `c` as operand 0 of vfmaq(c, a, b) for in-place FMLA
 * without register-copy MOVs.
 */
__attribute__((noinline))
double neon_fma20_f64_chunk(uint64_t iters, double seed) {
    const float64x2_t a = vdupq_n_f64(1.0000001);
    const float64x2_t b = vdupq_n_f64(0.9999999);
    float64x2_t c0  = vdupq_n_f64(seed + 0.0),  c1  = vdupq_n_f64(seed + 1.0);
    float64x2_t c2  = vdupq_n_f64(seed + 2.0),  c3  = vdupq_n_f64(seed + 3.0);
    float64x2_t c4  = vdupq_n_f64(seed + 4.0),  c5  = vdupq_n_f64(seed + 5.0);
    float64x2_t c6  = vdupq_n_f64(seed + 6.0),  c7  = vdupq_n_f64(seed + 7.0);
    float64x2_t c8  = vdupq_n_f64(seed + 8.0),  c9  = vdupq_n_f64(seed + 9.0);
    float64x2_t c10 = vdupq_n_f64(seed + 10.0), c11 = vdupq_n_f64(seed + 11.0);
    float64x2_t c12 = vdupq_n_f64(seed + 12.0), c13 = vdupq_n_f64(seed + 13.0);
    float64x2_t c14 = vdupq_n_f64(seed + 14.0), c15 = vdupq_n_f64(seed + 15.0);
    float64x2_t c16 = vdupq_n_f64(seed + 16.0), c17 = vdupq_n_f64(seed + 17.0);
    float64x2_t c18 = vdupq_n_f64(seed + 18.0), c19 = vdupq_n_f64(seed + 19.0);

    for (uint64_t i = 0; i < iters; ++i) {
        c0  = vfmaq_f64(c0,  a, b); c1  = vfmaq_f64(c1,  a, b);
        c2  = vfmaq_f64(c2,  a, b); c3  = vfmaq_f64(c3,  a, b);
        c4  = vfmaq_f64(c4,  a, b); c5  = vfmaq_f64(c5,  a, b);
        c6  = vfmaq_f64(c6,  a, b); c7  = vfmaq_f64(c7,  a, b);
        c8  = vfmaq_f64(c8,  a, b); c9  = vfmaq_f64(c9,  a, b);
        c10 = vfmaq_f64(c10, a, b); c11 = vfmaq_f64(c11, a, b);
        c12 = vfmaq_f64(c12, a, b); c13 = vfmaq_f64(c13, a, b);
        c14 = vfmaq_f64(c14, a, b); c15 = vfmaq_f64(c15, a, b);
        c16 = vfmaq_f64(c16, a, b); c17 = vfmaq_f64(c17, a, b);
        c18 = vfmaq_f64(c18, a, b); c19 = vfmaq_f64(c19, a, b);
    }

    float64x2_t s0 = vaddq_f64(vaddq_f64(c0, c1),   vaddq_f64(c2, c3));
    float64x2_t s1 = vaddq_f64(vaddq_f64(c4, c5),   vaddq_f64(c6, c7));
    float64x2_t s2 = vaddq_f64(vaddq_f64(c8, c9),   vaddq_f64(c10, c11));
    float64x2_t s3 = vaddq_f64(vaddq_f64(c12, c13), vaddq_f64(c14, c15));
    float64x2_t s4 = vaddq_f64(vaddq_f64(c16, c17), vaddq_f64(c18, c19));
    float64x2_t s  = vaddq_f64(vaddq_f64(vaddq_f64(s0, s1), vaddq_f64(s2, s3)), s4);
    return vgetq_lane_f64(s, 0) + vgetq_lane_f64(s, 1);
}

/* 20 independent float32x4_t accumulators (80 f32 FMAs = 160 FLOP/iter). */
__attribute__((noinline))
float neon_fma20_f32_chunk(uint64_t iters, float seed) {
    const float32x4_t a = vdupq_n_f32(1.00001f);
    const float32x4_t b = vdupq_n_f32(0.99999f);
    float32x4_t c0  = vdupq_n_f32(seed + 0.0f),  c1  = vdupq_n_f32(seed + 1.0f);
    float32x4_t c2  = vdupq_n_f32(seed + 2.0f),  c3  = vdupq_n_f32(seed + 3.0f);
    float32x4_t c4  = vdupq_n_f32(seed + 4.0f),  c5  = vdupq_n_f32(seed + 5.0f);
    float32x4_t c6  = vdupq_n_f32(seed + 6.0f),  c7  = vdupq_n_f32(seed + 7.0f);
    float32x4_t c8  = vdupq_n_f32(seed + 8.0f),  c9  = vdupq_n_f32(seed + 9.0f);
    float32x4_t c10 = vdupq_n_f32(seed + 10.0f), c11 = vdupq_n_f32(seed + 11.0f);
    float32x4_t c12 = vdupq_n_f32(seed + 12.0f), c13 = vdupq_n_f32(seed + 13.0f);
    float32x4_t c14 = vdupq_n_f32(seed + 14.0f), c15 = vdupq_n_f32(seed + 15.0f);
    float32x4_t c16 = vdupq_n_f32(seed + 16.0f), c17 = vdupq_n_f32(seed + 17.0f);
    float32x4_t c18 = vdupq_n_f32(seed + 18.0f), c19 = vdupq_n_f32(seed + 19.0f);

    for (uint64_t i = 0; i < iters; ++i) {
        c0  = vfmaq_f32(c0,  a, b); c1  = vfmaq_f32(c1,  a, b);
        c2  = vfmaq_f32(c2,  a, b); c3  = vfmaq_f32(c3,  a, b);
        c4  = vfmaq_f32(c4,  a, b); c5  = vfmaq_f32(c5,  a, b);
        c6  = vfmaq_f32(c6,  a, b); c7  = vfmaq_f32(c7,  a, b);
        c8  = vfmaq_f32(c8,  a, b); c9  = vfmaq_f32(c9,  a, b);
        c10 = vfmaq_f32(c10, a, b); c11 = vfmaq_f32(c11, a, b);
        c12 = vfmaq_f32(c12, a, b); c13 = vfmaq_f32(c13, a, b);
        c14 = vfmaq_f32(c14, a, b); c15 = vfmaq_f32(c15, a, b);
        c16 = vfmaq_f32(c16, a, b); c17 = vfmaq_f32(c17, a, b);
        c18 = vfmaq_f32(c18, a, b); c19 = vfmaq_f32(c19, a, b);
    }

    float32x4_t s0 = vaddq_f32(vaddq_f32(c0, c1),   vaddq_f32(c2, c3));
    float32x4_t s1 = vaddq_f32(vaddq_f32(c4, c5),   vaddq_f32(c6, c7));
    float32x4_t s2 = vaddq_f32(vaddq_f32(c8, c9),   vaddq_f32(c10, c11));
    float32x4_t s3 = vaddq_f32(vaddq_f32(c12, c13), vaddq_f32(c14, c15));
    float32x4_t s4 = vaddq_f32(vaddq_f32(c16, c17), vaddq_f32(c18, c19));
    float32x4_t s  = vaddq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)), s4);
    return vgetq_lane_f32(s, 0) + vgetq_lane_f32(s, 1) +
           vgetq_lane_f32(s, 2) + vgetq_lane_f32(s, 3);
}
