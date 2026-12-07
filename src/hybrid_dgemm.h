#ifndef HYBRID_DGEMM_H
#define HYBRID_DGEMM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* CBLAS-compatible integer constants for matrix layout and transpose flags. */
#define HYBRID_ROW_MAJOR 101
#define HYBRID_COL_MAJOR 102
#define HYBRID_NO_TRANS  111
#define HYBRID_TRANS     112

/* Returns 1 when Apple Silicon FEAT_SME + FEAT_SME_F64F64 with 64-byte SVL is available. */
int hybrid_dgemm_available(void);

/* Query active streaming vector length and default static SME/NEON worker counts. */
int hybrid_dgemm_get_config(int *svl_bytes, int *sme_threads, int *neon_threads);

/* Packed native IEEE-754 FP64 DGEMM across cluster-shared SME units and per-core NEON.
 *
 * Environment controls (precedence: explicit thread counts > STATIC_QOS >
 * DYNAMIC_CLUSTER > default uniform static):
 *   HYBRID_SME_THREADS=S                 Force static split with S SME workers
 *   HYBRID_NEON_THREADS=N                Force static split with N NEON workers
 *   HYBRID_SME_STATIC_QOS=1              Opt-in 100% public-API QoS-tiered static split
 *                                        (Super tier: USER_INTERACTIVE, Perf tier: DEFAULT)
 *   HYBRID_SME_DYNAMIC_CLUSTER=1         Enable user-space cluster self-election
 *   HYBRID_SME_CLUSTER_SCHEDULE=per-tile Re-elect per tile (default: cluster-sticky)
 */
int hybrid_dgemm(
    int order, int trans_a, int trans_b,
    int m, int n, int k,
    double alpha, const double *a, int lda,
    const double *b, int ldb,
    double beta, double *c, int ldc);

#ifdef __cplusplus
}
#endif

#endif
