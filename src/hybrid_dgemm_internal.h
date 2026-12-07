#ifndef HYBRID_DGEMM_INTERNAL_H
#define HYBRID_DGEMM_INTERNAL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum { HYBRID_MAX_CLUSTERS = 16, HYBRID_TPIDR_CPU_IDS = 4096 };

/* Runtime status snapshot for observability and benchmark validation.
 *   active_mode:    actual executing mode:
 *                     "uninit", "static", "static_qos", "per-tile", "sticky".
 *                   On TPIDR_EL0 decode failure (placement_failed != 0) or startup
 *                   placement fallback, active_mode reflects "static_qos" (tiered)
 *                   or "static" (uniform) while requested_mode preserves intent.
 *   requested_mode: originally configured mode ("uninit", "static", "static_qos",
 *                   "per-tile", "sticky"). */
typedef struct {
    char active_mode[16];
    char requested_mode[16];
    int32_t sme_threads;
    int32_t neon_threads;
    uint32_t detected_clusters;
    uint32_t placement_failed;
    uint32_t qos_set_failures;
    uint32_t tier0_qos;
    uint32_t tier1_qos;
    uint32_t active_sme_count;
} hybrid_dgemm_status_t;

_Static_assert(sizeof(hybrid_dgemm_status_t) == 64,
               "hybrid_dgemm_status_t layout must stay packed and ABI-stable");

int hybrid_dgemm_runtime_status(hybrid_dgemm_status_t *out);

/* Darwin's TPIDR_EL0 placement encoding is an observed internal layout, not a public OS ABI. */
static inline bool hybrid_sme_decode_placement(uint64_t raw, unsigned cpu_budget,
                                               unsigned *cpu, unsigned *cluster)
{
    *cpu = (unsigned)(raw & 0xfff);
    *cluster = (unsigned)((raw >> 12) & 0xff);
    return raw >> 20 == 0 && *cpu < cpu_budget && *cluster < HYBRID_MAX_CLUSTERS;
}

static inline unsigned hybrid_sme_probe_placement(const uint64_t *samples, size_t count,
                                                  unsigned cpu_budget)
{
    unsigned char seen[HYBRID_TPIDR_CPU_IDS] = {0};
    unsigned clusters = 0, cpus = 0;
    for (size_t i = 0; i < count; ++i) {
        unsigned cpu, cluster;
        if (!hybrid_sme_decode_placement(samples[i], cpu_budget, &cpu, &cluster)) return 0;
        if (seen[cpu] != 0 && seen[cpu] != cluster + 1) return 0;
        if (seen[cpu] == 0) ++cpus;
        seen[cpu] = (unsigned char)(cluster + 1);
        clusters |= 1u << cluster;
    }
    return cpus >= 2 ? (unsigned)__builtin_popcount(clusters) : 0;
}

#if defined(__APPLE__) && defined(__aarch64__)
size_t hybrid_sme_f64_svl(void);
void hybrid_sme_f64_macro(size_t kc, const double *pack_a, const double *pack_b,
                          double *accumulator, size_t a_groups, size_t b_groups,
                          size_t acc_ld, int continuation);

void hybrid_sme_f64_colmajor(size_t kc, const double *pack_a, const double *pack_b,
                             double *c, size_t a_groups, size_t b_groups,
                             size_t ldc, int beta_mode, double alpha, double beta);

void hybrid_sme_f64_rowmajor(size_t kc, const double *pack_a, const double *pack_b,
                             double *c, size_t a_groups, size_t b_groups,
                             size_t ldc, int beta_mode, double alpha, double beta);

void hybrid_neon_f64_5x8(size_t kc, const double *a, const double *b,
                         double *acc, size_t acc_ld, int continuation);
void hybrid_neon_f64_6x8(size_t kc, const double *a, const double *b,
                         double *acc, size_t acc_ld, int continuation);
void hybrid_neon_f64_4x8(size_t kc, const double *a, const double *b,
                         double *acc, size_t acc_ld, int continuation);

#ifdef HYBRID_SME_ABI_TEST
int hybrid_sme_f64_test_macro_abi(size_t kc, const double *pack_a, const double *pack_b,
                                  double *accumulator, size_t a_groups, size_t b_groups,
                                  size_t acc_ld, int continuation);
int hybrid_sme_f64_test_colmajor_abi(size_t kc, const double *pack_a, const double *pack_b,
                                     double *c, size_t a_groups, size_t b_groups,
                                     size_t ldc, int beta_mode, double alpha, double beta);
int hybrid_sme_f64_test_rowmajor_abi(size_t kc, const double *pack_a, const double *pack_b,
                                     double *c, size_t a_groups, size_t b_groups,
                                     size_t ldc, int beta_mode, double alpha, double beta);
int hybrid_neon_f64_test_5x8_abi(size_t kc, const double *a, const double *b,
                                 double *acc, size_t acc_ld, int continuation);
int hybrid_neon_f64_test_6x8_abi(size_t kc, const double *a, const double *b,
                                 double *acc, size_t acc_ld, int continuation);
int hybrid_neon_f64_test_4x8_abi(size_t kc, const double *a, const double *b,
                                 double *acc, size_t acc_ld, int continuation);
#endif
#endif

#ifdef HYBRID_DGEMM_STATS
#if defined(__APPLE__) && defined(__aarch64__)
int hybrid_sme_neon_test_placement_failure(void);
int hybrid_sme_neon_test_mode_precedence(void);
#endif
uint64_t hybrid_sme_neon_bench_tiles(void);
int hybrid_sme_neon_cluster_stats(uint64_t *sme, uint64_t *neon, uint64_t *events);
#endif

#endif
