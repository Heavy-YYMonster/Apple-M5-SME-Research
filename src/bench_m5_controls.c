#include "bench_kernels.h"
#include "controls_kernels.h"

#include <arm_neon.h>
#include <errno.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <mach/thread_policy.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <sched.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#define NS_PER_MS UINT64_C(1000000)
#define NS_PER_SECOND UINT64_C(1000000000)
#define MS_PER_SECOND UINT64_C(1000)

#define SME_INNER UINT64_C(10000)
#define NEON_INNER UINT64_C(100000)
#define SME_SELF_INNER UINT64_C(30000)
#define NEON_SELF_INNER UINT64_C(120000)
#define NEON_DIAG_INNER UINT64_C(100000)
#define NEON_BG_DIAG_INNER UINT64_C(40000)
#define ADD_INNER UINT64_C(8000)

enum { STARTING = 0, MAX_CLUSTERS = 16, TPIDR_CPU_IDS = 4096 };

typedef struct {
    _Alignas(128) _Atomic int busy;
} cluster_slot_t;

_Static_assert(sizeof(cluster_slot_t) == 128, "SME slots must not share cache lines");

typedef struct {
    cluster_slot_t slots[MAX_CLUSTERS];
    atomic_bool ready;
    unsigned cpu_budget;
} self_election_t;

typedef enum {
    WORK_NEON = 0,
    WORK_SME = 1,
    WORK_ADD = 2,
    WORK_SME_TILE = 3,
    WORK_SME_MULTI = 4,
    WORK_NEON_MULTI = 5,
    WORK_SME_LIVE = 6,
    WORK_NEON_LIVE = 7,
    WORK_SELF_ELECT_LIVE = 8,
} work_kind_t;

typedef struct {
    _Alignas(128) _Atomic int *phase;
    _Atomic int startup;
    _Atomic uint64_t live_chunks;
    _Atomic uint64_t live_sme_chunks;
    _Atomic uint64_t live_neon_chunks;
    work_kind_t kind;
    bool fp32;
    int tiles;
    qos_class_t qos;
    const char *role;
    const void *operand_buf;
    uint64_t inner_iters;
    uint64_t sme_inner;
    uint64_t neon_inner;
    uint64_t chunks;
    uint64_t ops; /* FLOPs for SME/NEON, dependent ADDs for ADD-chain */
    volatile double sink;
    struct placement_trace *trace;
    self_election_t *election;
    uint64_t initial_placement;
    uint64_t self_sme_chunks;
    uint64_t self_neon_chunks;
    uint64_t invalid_placements;
    uint64_t changed_placements;
} ctrl_worker_t;

_Static_assert(sizeof(ctrl_worker_t) % 128 == 0,
               "ctrl_worker_t must span whole 128-byte Apple cache lines");

static uint64_t ticks_to_ns(mach_timebase_info_data_t tb, uint64_t ticks) {
    return (uint64_t)((__uint128_t)ticks * tb.numer / tb.denom);
}

static uint64_t ns_to_ticks(mach_timebase_info_data_t tb, uint64_t ns) {
    return (uint64_t)(((__uint128_t)ns * tb.denom + tb.numer - 1) / tb.numer);
}

static uint64_t read_cntvct(void) {
    uint64_t counter;
    __asm__ volatile("isb\n\tmrs %0, CNTVCT_EL0" : "=r"(counter) :: "memory");
    return counter;
}

static uint64_t read_cntfrq(void) {
    uint64_t freq;
    __asm__ volatile("mrs %0, CNTFRQ_EL0" : "=r"(freq));
    return freq;
}

static kern_return_t enable_realtime_coordinator(mach_timebase_info_data_t tb) {
    uint64_t comp = ns_to_ticks(tb, 200000);
    uint64_t cons = ns_to_ticks(tb, 1000000);
    if (comp > UINT32_MAX || cons > UINT32_MAX) return KERN_INVALID_ARGUMENT;
    thread_time_constraint_policy_data_t policy;
    policy.period = 0;
    policy.computation = (uint32_t)comp;
    policy.constraint = (uint32_t)cons;
    policy.preemptible = 1;
    return thread_policy_set(pthread_mach_thread_np(pthread_self()),
                             THREAD_TIME_CONSTRAINT_POLICY,
                             (thread_policy_t)&policy, THREAD_TIME_CONSTRAINT_POLICY_COUNT);
}

static int sysctl_int(const char *name) {
    int value = 0;
    size_t size = sizeof(value);
    return sysctlbyname(name, &value, &size, NULL, 0) == 0 && size == sizeof(value) ? value : 0;
}

static void print_json_string(const char *s) {
    putchar('"');
    for (const unsigned char *p = (const unsigned char *)s; *p; ++p) {
        if (*p == '"' || *p == '\\') putchar('\\');
        if (*p < 0x20) printf("\\u%04x", (unsigned)*p);
        else putchar(*p);
    }
    putchar('"');
}

/* Cold out-of-line sampler called only on bucket crossings (~1x per ms) so the
 * hot NEON loop stays identical in codegen to the untraced loop (zero M-core penalty). */
__attribute__((noinline))
static void neon_sample_slow(_Atomic int *phase_ptr, struct placement_trace *trace,
                             uint64_t start_cnt, uint64_t ticks_per_ms,
                             uint64_t *next_cnt, uint64_t *sample_count) {
    if (*sample_count >= PLACEMENT_MAX_SAMPLES) return;
    uint64_t t1, cnt, t2;
    __asm__ volatile(
        "mrs %0, TPIDR_EL0\n\t"
        "isb\n\t"
        "mrs %1, CNTVCT_EL0\n\t"
        "isb\n\t"
        "mrs %2, TPIDR_EL0"
        : "=r"(t1), "=r"(cnt), "=r"(t2) :: "memory");
    if (t1 != t2) return;
    if (atomic_load_explicit(phase_ptr, memory_order_acquire) != PHASE_MEASURING) return;
    if (cnt < *next_cnt) return;
    uint64_t bucket = (cnt - start_cnt) / ticks_per_ms;
    struct placement_sample *s = &trace->samples[*sample_count];
    s->bucket = bucket;
    s->counter = cnt;
    s->tpidr_el0 = t1;
    ++(*sample_count);
    *next_cnt = start_cnt + (bucket + 1) * ticks_per_ms;
}

static inline void neon_maybe_sample(_Atomic int *phase_ptr, struct placement_trace *trace,
                                     uint64_t start_cnt, uint64_t ticks_per_ms,
                                     uint64_t *next_cnt, uint64_t *sample_count) {
    uint64_t cnt;
    __asm__ volatile("mrs %0, CNTVCT_EL0" : "=r"(cnt));
    if (__builtin_expect(cnt >= *next_cnt, 0)) {
        neon_sample_slow(phase_ptr, trace, start_cnt, ticks_per_ms, next_cnt, sample_count);
    }
}

/* Controlled 20-accumulator NEON kernels accepting 4 distinct 128-bit operand vectors
 * (20 accumulators + 4 operands = 24 live V registers: zero spills, identical codegen
 * across ones / fixed-nontrivial / random-lane operands). */
__attribute__((noinline))
static double neon_fma20_f64_multi_chunk(uint64_t iters, const double *ops) {
    const float64x2_t a0 = vld1q_f64(ops + 0);
    const float64x2_t b0 = vld1q_f64(ops + 2);
    const float64x2_t a1 = vld1q_f64(ops + 4);
    const float64x2_t b1 = vld1q_f64(ops + 6);
    float64x2_t c0  = vdupq_n_f64(1.0),  c1  = vdupq_n_f64(2.0);
    float64x2_t c2  = vdupq_n_f64(3.0),  c3  = vdupq_n_f64(4.0);
    float64x2_t c4  = vdupq_n_f64(5.0),  c5  = vdupq_n_f64(6.0);
    float64x2_t c6  = vdupq_n_f64(7.0),  c7  = vdupq_n_f64(8.0);
    float64x2_t c8  = vdupq_n_f64(9.0),  c9  = vdupq_n_f64(10.0);
    float64x2_t c10 = vdupq_n_f64(11.0), c11 = vdupq_n_f64(12.0);
    float64x2_t c12 = vdupq_n_f64(13.0), c13 = vdupq_n_f64(14.0);
    float64x2_t c14 = vdupq_n_f64(15.0), c15 = vdupq_n_f64(16.0);
    float64x2_t c16 = vdupq_n_f64(17.0), c17 = vdupq_n_f64(18.0);
    float64x2_t c18 = vdupq_n_f64(19.0), c19 = vdupq_n_f64(20.0);

    for (uint64_t i = 0; i < iters; ++i) {
        c0  = vfmaq_f64(c0,  a0, b0); c1  = vfmaq_f64(c1,  a0, b1);
        c2  = vfmaq_f64(c2,  a1, b0); c3  = vfmaq_f64(c3,  a1, b1);
        c4  = vfmaq_f64(c4,  a0, b0); c5  = vfmaq_f64(c5,  a0, b1);
        c6  = vfmaq_f64(c6,  a1, b0); c7  = vfmaq_f64(c7,  a1, b1);
        c8  = vfmaq_f64(c8,  a0, b0); c9  = vfmaq_f64(c9,  a0, b1);
        c10 = vfmaq_f64(c10, a1, b0); c11 = vfmaq_f64(c11, a1, b1);
        c12 = vfmaq_f64(c12, a0, b0); c13 = vfmaq_f64(c13, a0, b1);
        c14 = vfmaq_f64(c14, a1, b0); c15 = vfmaq_f64(c15, a1, b1);
        c16 = vfmaq_f64(c16, a0, b0); c17 = vfmaq_f64(c17, a0, b1);
        c18 = vfmaq_f64(c18, a1, b0); c19 = vfmaq_f64(c19, a1, b1);
    }

    float64x2_t s0 = vaddq_f64(vaddq_f64(c0, c1),   vaddq_f64(c2, c3));
    float64x2_t s1 = vaddq_f64(vaddq_f64(c4, c5),   vaddq_f64(c6, c7));
    float64x2_t s2 = vaddq_f64(vaddq_f64(c8, c9),   vaddq_f64(c10, c11));
    float64x2_t s3 = vaddq_f64(vaddq_f64(c12, c13), vaddq_f64(c14, c15));
    float64x2_t s4 = vaddq_f64(vaddq_f64(c16, c17), vaddq_f64(c18, c19));
    float64x2_t s  = vaddq_f64(vaddq_f64(vaddq_f64(s0, s1), vaddq_f64(s2, s3)), s4);
    return vgetq_lane_f64(s, 0) + vgetq_lane_f64(s, 1);
}

__attribute__((noinline))
static float neon_fma20_f32_multi_chunk(uint64_t iters, const float *ops) {
    const float32x4_t a0 = vld1q_f32(ops + 0);
    const float32x4_t b0 = vld1q_f32(ops + 4);
    const float32x4_t a1 = vld1q_f32(ops + 8);
    const float32x4_t b1 = vld1q_f32(ops + 12);
    float32x4_t c0  = vdupq_n_f32(1.0f),  c1  = vdupq_n_f32(2.0f);
    float32x4_t c2  = vdupq_n_f32(3.0f),  c3  = vdupq_n_f32(4.0f);
    float32x4_t c4  = vdupq_n_f32(5.0f),  c5  = vdupq_n_f32(6.0f);
    float32x4_t c6  = vdupq_n_f32(7.0f),  c7  = vdupq_n_f32(8.0f);
    float32x4_t c8  = vdupq_n_f32(9.0f),  c9  = vdupq_n_f32(10.0f);
    float32x4_t c10 = vdupq_n_f32(11.0f), c11 = vdupq_n_f32(12.0f);
    float32x4_t c12 = vdupq_n_f32(13.0f), c13 = vdupq_n_f32(14.0f);
    float32x4_t c14 = vdupq_n_f32(15.0f), c15 = vdupq_n_f32(16.0f);
    float32x4_t c16 = vdupq_n_f32(17.0f), c17 = vdupq_n_f32(18.0f);
    float32x4_t c18 = vdupq_n_f32(19.0f), c19 = vdupq_n_f32(20.0f);

    for (uint64_t i = 0; i < iters; ++i) {
        c0  = vfmaq_f32(c0,  a0, b0); c1  = vfmaq_f32(c1,  a0, b1);
        c2  = vfmaq_f32(c2,  a1, b0); c3  = vfmaq_f32(c3,  a1, b1);
        c4  = vfmaq_f32(c4,  a0, b0); c5  = vfmaq_f32(c5,  a0, b1);
        c6  = vfmaq_f32(c6,  a1, b0); c7  = vfmaq_f32(c7,  a1, b1);
        c8  = vfmaq_f32(c8,  a0, b0); c9  = vfmaq_f32(c9,  a0, b1);
        c10 = vfmaq_f32(c10, a1, b0); c11 = vfmaq_f32(c11, a1, b1);
        c12 = vfmaq_f32(c12, a0, b0); c13 = vfmaq_f32(c13, a0, b1);
        c14 = vfmaq_f32(c14, a1, b0); c15 = vfmaq_f32(c15, a1, b1);
        c16 = vfmaq_f32(c16, a0, b0); c17 = vfmaq_f32(c17, a0, b1);
        c18 = vfmaq_f32(c18, a1, b0); c19 = vfmaq_f32(c19, a1, b1);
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

static uint64_t xorshift64star(uint64_t *state) {
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * UINT64_C(2685821657736338717);
}

/* Fill 8 * svl bytes (or 64 bytes for NEON) with bounded normal values:
 *   "ones"       -> 1.0
 *   "nontrivial" -> alternating 1.1234567890123456 / 0.8901103773584906
 *   "random"     -> deterministic xorshift64* dense mantissas in [-1.5,-0.5] U [0.5,1.5]
 */
static void fill_operand_buf(void *buf, size_t nbytes, bool fp32, const char *kind) {
    uint64_t rng = UINT64_C(0x20261129deadbeef);
    if (fp32) {
        float *p = buf;
        size_t n = nbytes / sizeof(float);
        for (size_t i = 0; i < n; ++i) {
            if (strcmp(kind, "ones") == 0) {
                p[i] = 1.0f;
            } else if (strcmp(kind, "nontrivial") == 0) {
                p[i] = (i & 1) ? 0.8901104f : 1.1234567f;
            } else {
                uint64_t r = xorshift64star(&rng);
                double u = (double)(r >> 11) * (1.0 / 9007199254740992.0); /* [0, 1) */
                double mag = 0.5 + u; /* [0.5, 1.5) */
                p[i] = (float)((r & 1) ? -mag : mag);
            }
        }
    } else {
        double *p = buf;
        size_t n = nbytes / sizeof(double);
        for (size_t i = 0; i < n; ++i) {
            if (strcmp(kind, "ones") == 0) {
                p[i] = 1.0;
            } else if (strcmp(kind, "nontrivial") == 0) {
                p[i] = (i & 1) ? 0.8901103773584906 : 1.1234567890123456;
            } else {
                uint64_t r = xorshift64star(&rng);
                double u = (double)(r >> 11) * (1.0 / 9007199254740992.0);
                double mag = 0.5 + u;
                p[i] = (r & 1) ? -mag : mag;
            }
        }
    }
}

static inline uint64_t read_placement(void) {
    uint64_t raw;
    __asm__ volatile("isb\n\tmrs %0, TPIDR_EL0" : "=r"(raw) :: "memory");
    return raw;
}

static bool decode_placement(uint64_t raw, unsigned budget, unsigned *cpu, unsigned *cluster) {
    *cpu = (unsigned)(raw & 0xfff);
    *cluster = (unsigned)((raw >> 12) & 0xff);
    return raw >> 20 == 0 && *cpu < budget && *cluster < MAX_CLUSTERS;
}

static unsigned probe_placement(const ctrl_worker_t *workers, int n, unsigned budget) {
    unsigned char seen[TPIDR_CPU_IDS] = {0};
    unsigned distinct = 0, clusters = 0;
    for (int i = 0; i < n; ++i) {
        unsigned cpu, cluster;
        if (!decode_placement(workers[i].initial_placement, budget, &cpu, &cluster)) return 0;
        if (seen[cpu] && seen[cpu] != cluster + 1) return 0;
        if (!seen[cpu]) ++distinct;
        seen[cpu] = (unsigned char)(cluster + 1);
        clusters |= 1u << cluster;
    }
    return distinct >= 2 ? (unsigned)__builtin_popcount(clusters) : 0;
}

static void drop_slot(self_election_t *election, int *held) {
    if (*held >= 0) {
        atomic_store_explicit(&election->slots[*held].busy, 0, memory_order_release);
        *held = -1;
    }
}

static void self_elect_live_worker(ctrl_worker_t *w) {
    self_election_t *election = w->election;
    w->initial_placement = read_placement();
    atomic_store_explicit(&w->startup, WORKER_READY, memory_order_release);
    while (!atomic_load_explicit(&election->ready, memory_order_acquire)) {
        if (atomic_load_explicit(w->phase, memory_order_acquire) == PHASE_STOPPED) return;
        sched_yield();
    }

    double sink = 0.0;
    int held = -1;
    void (*sme_chunk)(uint64_t) = w->fp32 ? sme_fmopa_f32_chunk : sme_fmopa_f64_chunk;
    const uint64_t sme_warm = w->sme_inner >= 4 ? w->sme_inner / 4 : 1;
    const uint64_t neon_warm = w->neon_inner >= 4 ? w->neon_inner / 4 : 1;
    for (;;) {
        const int phase = atomic_load_explicit(w->phase, memory_order_acquire);
        if (phase == PHASE_STOPPED) break;
        unsigned cpu, cluster;
        uint64_t raw = read_placement();
        const bool valid = decode_placement(raw, election->cpu_budget, &cpu, &cluster);
        if (held >= 0 && (!valid || held != (int)cluster)) {
            drop_slot(election, &held);
            if (phase == PHASE_MEASURING && valid) ++w->changed_placements;
        }
        if (valid && held < 0) {
            _Atomic int *busy = &election->slots[cluster].busy;
            int available = 0;
            if (atomic_load_explicit(busy, memory_order_relaxed) == 0 &&
                atomic_compare_exchange_strong_explicit(busy, &available, 1, memory_order_acquire,
                                                         memory_order_relaxed)) {
                held = (int)cluster;
            }
        }
        const uint64_t sme_iters = phase == PHASE_MEASURING ? w->sme_inner : sme_warm;
        const uint64_t neon_iters = phase == PHASE_MEASURING ? w->neon_inner : neon_warm;
        if (held >= 0) sme_chunk(sme_iters);
        else if (w->fp32) sink += (double)neon_fma20_f32_chunk(neon_iters, 1.0f);
        else sink += neon_fma20_f64_chunk(neon_iters, 1.0);
        if (!valid) ++w->invalid_placements;
        if (phase != PHASE_MEASURING ||
            atomic_load_explicit(w->phase, memory_order_acquire) != PHASE_MEASURING) continue;
        if (held >= 0) {
            ++w->self_sme_chunks;
            atomic_store_explicit(&w->live_sme_chunks, w->self_sme_chunks, memory_order_relaxed);
        } else {
            ++w->self_neon_chunks;
            atomic_store_explicit(&w->live_neon_chunks, w->self_neon_chunks, memory_order_relaxed);
        }
    }
    drop_slot(election, &held);
    w->sink = sink;
    w->chunks = w->self_sme_chunks + w->self_neon_chunks;
}

static void *ctrl_worker_entry(void *arg) {
    ctrl_worker_t *w = arg;
    int rc = pthread_set_qos_class_self_np(w->qos, 0);
    if (rc) {
        atomic_store_explicit(&w->startup, rc, memory_order_release);
        return NULL;
    }

    _Atomic int *const phase_ptr = w->phase;
    const bool fp32 = w->fp32;
    const uint64_t inner = w->inner_iters;
    const uint64_t warm_inner = inner / 4 > 0 ? inner / 4 : 1;

    switch (w->kind) {
    case WORK_SME:
        w->chunks = fp32 ? sme_fmopa_f32_loop(phase_ptr, &w->startup, inner, w->trace)
                         : sme_fmopa_f64_loop(phase_ptr, &w->startup, inner, w->trace);
        break;
    case WORK_ADD:
        w->chunks = add_chain64_loop(phase_ptr, &w->startup, inner, w->trace);
        break;
    case WORK_SME_TILE:
        if (fp32) {
            if (w->tiles == 1) w->chunks = sme_fmopa_f32_t1_loop(phase_ptr, &w->startup, inner, w->operand_buf, w->trace);
            else if (w->tiles == 2) w->chunks = sme_fmopa_f32_t2_loop(phase_ptr, &w->startup, inner, w->operand_buf, w->trace);
            else w->chunks = sme_fmopa_f32_t4_loop(phase_ptr, &w->startup, inner, w->operand_buf, w->trace);
        } else {
            if (w->tiles == 1) w->chunks = sme_fmopa_f64_t1_loop(phase_ptr, &w->startup, inner, w->operand_buf, w->trace);
            else if (w->tiles == 2) w->chunks = sme_fmopa_f64_t2_loop(phase_ptr, &w->startup, inner, w->operand_buf, w->trace);
            else if (w->tiles == 4) w->chunks = sme_fmopa_f64_t4_loop(phase_ptr, &w->startup, inner, w->operand_buf, w->trace);
            else w->chunks = sme_fmopa_f64_t8_loop(phase_ptr, &w->startup, inner, w->operand_buf, w->trace);
        }
        break;
    case WORK_SME_MULTI:
        w->chunks = fp32 ? sme_fmopa_f32_multi_loop(phase_ptr, &w->startup, inner, w->operand_buf, NULL)
                         : sme_fmopa_f64_multi_loop(phase_ptr, &w->startup, inner, w->operand_buf, NULL);
        break;
    case WORK_SME_LIVE:
        w->chunks = fp32 ? sme_fmopa_f32_live_loop(phase_ptr, &w->startup, inner, &w->live_chunks)
                         : sme_fmopa_f64_live_loop(phase_ptr, &w->startup, inner, &w->live_chunks);
        break;
    case WORK_SELF_ELECT_LIVE:
        self_elect_live_worker(w);
        break;
    case WORK_NEON:
    case WORK_NEON_MULTI:
    case WORK_NEON_LIVE: {
        if (atomic_load_explicit(phase_ptr, memory_order_acquire) != PHASE_WARMING) break;
        double sink_acc = 0.0;
        uint64_t chunks = 0;
        struct placement_trace *trace = w->trace;
        uint64_t start_cnt = 0, ticks_per_ms = 0, next_cnt = 0, sample_count = 0;

        if (w->kind == WORK_NEON_MULTI) {
            if (fp32) {
                const float *ops = w->operand_buf;
                sink_acc += (double)neon_fma20_f32_multi_chunk(warm_inner, ops);
                atomic_store_explicit(&w->startup, WORKER_READY, memory_order_release);
                while (atomic_load_explicit(phase_ptr, memory_order_acquire) == PHASE_WARMING)
                    sink_acc += (double)neon_fma20_f32_multi_chunk(warm_inner, ops);
                while (atomic_load_explicit(phase_ptr, memory_order_acquire) == PHASE_MEASURING) {
                    sink_acc += (double)neon_fma20_f32_multi_chunk(inner, ops);
                    if (atomic_load_explicit(phase_ptr, memory_order_acquire) != PHASE_MEASURING) break;
                    ++chunks;
                }
            } else {
                const double *ops = w->operand_buf;
                sink_acc += neon_fma20_f64_multi_chunk(warm_inner, ops);
                atomic_store_explicit(&w->startup, WORKER_READY, memory_order_release);
                while (atomic_load_explicit(phase_ptr, memory_order_acquire) == PHASE_WARMING)
                    sink_acc += neon_fma20_f64_multi_chunk(warm_inner, ops);
                while (atomic_load_explicit(phase_ptr, memory_order_acquire) == PHASE_MEASURING) {
                    sink_acc += neon_fma20_f64_multi_chunk(inner, ops);
                    if (atomic_load_explicit(phase_ptr, memory_order_acquire) != PHASE_MEASURING) break;
                    ++chunks;
                }
            }
        } else if (w->kind == WORK_NEON_LIVE) {
            if (fp32) {
                sink_acc += (double)neon_fma20_f32_chunk(warm_inner, 1.0f);
                atomic_store_explicit(&w->startup, WORKER_READY, memory_order_release);
                while (atomic_load_explicit(phase_ptr, memory_order_acquire) == PHASE_WARMING)
                    sink_acc += (double)neon_fma20_f32_chunk(warm_inner, 1.0f);
                while (atomic_load_explicit(phase_ptr, memory_order_acquire) == PHASE_MEASURING) {
                    sink_acc += (double)neon_fma20_f32_chunk(inner, 1.0f);
                    if (atomic_load_explicit(phase_ptr, memory_order_acquire) != PHASE_MEASURING) break;
                    ++chunks;
                    atomic_store_explicit(&w->live_chunks, chunks, memory_order_relaxed);
                }
            } else {
                sink_acc += neon_fma20_f64_chunk(warm_inner, 1.0);
                atomic_store_explicit(&w->startup, WORKER_READY, memory_order_release);
                while (atomic_load_explicit(phase_ptr, memory_order_acquire) == PHASE_WARMING)
                    sink_acc += neon_fma20_f64_chunk(warm_inner, 1.0);
                while (atomic_load_explicit(phase_ptr, memory_order_acquire) == PHASE_MEASURING) {
                    sink_acc += neon_fma20_f64_chunk(inner, 1.0);
                    if (atomic_load_explicit(phase_ptr, memory_order_acquire) != PHASE_MEASURING) break;
                    ++chunks;
                    atomic_store_explicit(&w->live_chunks, chunks, memory_order_relaxed);
                }
            }
        } else {
            /* WORK_NEON with hoisted optional dual-sided EL0 placement tracing */
            if (fp32) {
                sink_acc += (double)neon_fma20_f32_chunk(warm_inner, 1.0f);
                atomic_store_explicit(&w->startup, WORKER_READY, memory_order_release);
                while (atomic_load_explicit(phase_ptr, memory_order_acquire) == PHASE_WARMING)
                    sink_acc += (double)neon_fma20_f32_chunk(warm_inner, 1.0f);
                if (atomic_load_explicit(phase_ptr, memory_order_acquire) == PHASE_MEASURING) {
                    if (trace && trace->clock && trace->clock->ticks_per_ms) {
                        start_cnt = trace->clock->start_counter;
                        ticks_per_ms = trace->clock->ticks_per_ms;
                        next_cnt = start_cnt;
                        trace->count = 0;
                        while (atomic_load_explicit(phase_ptr, memory_order_acquire) == PHASE_MEASURING) {
                            sink_acc += (double)neon_fma20_f32_chunk(inner, 1.0f);
                            if (atomic_load_explicit(phase_ptr, memory_order_acquire) != PHASE_MEASURING) break;
                            ++chunks;
                            neon_maybe_sample(phase_ptr, trace, start_cnt, ticks_per_ms, &next_cnt, &sample_count);
                        }
                        trace->count = sample_count;
                    } else {
                        while (atomic_load_explicit(phase_ptr, memory_order_acquire) == PHASE_MEASURING) {
                            sink_acc += (double)neon_fma20_f32_chunk(inner, 1.0f);
                            if (atomic_load_explicit(phase_ptr, memory_order_acquire) != PHASE_MEASURING) break;
                            ++chunks;
                        }
                    }
                }
            } else {
                sink_acc += neon_fma20_f64_chunk(warm_inner, 1.0);
                atomic_store_explicit(&w->startup, WORKER_READY, memory_order_release);
                while (atomic_load_explicit(phase_ptr, memory_order_acquire) == PHASE_WARMING)
                    sink_acc += neon_fma20_f64_chunk(warm_inner, 1.0);
                if (atomic_load_explicit(phase_ptr, memory_order_acquire) == PHASE_MEASURING) {
                    if (trace && trace->clock && trace->clock->ticks_per_ms) {
                        start_cnt = trace->clock->start_counter;
                        ticks_per_ms = trace->clock->ticks_per_ms;
                        next_cnt = start_cnt;
                        trace->count = 0;
                        while (atomic_load_explicit(phase_ptr, memory_order_acquire) == PHASE_MEASURING) {
                            sink_acc += neon_fma20_f64_chunk(inner, 1.0);
                            if (atomic_load_explicit(phase_ptr, memory_order_acquire) != PHASE_MEASURING) break;
                            ++chunks;
                            neon_maybe_sample(phase_ptr, trace, start_cnt, ticks_per_ms, &next_cnt, &sample_count);
                        }
                        trace->count = sample_count;
                    } else {
                        while (atomic_load_explicit(phase_ptr, memory_order_acquire) == PHASE_MEASURING) {
                            sink_acc += neon_fma20_f64_chunk(inner, 1.0);
                            if (atomic_load_explicit(phase_ptr, memory_order_acquire) != PHASE_MEASURING) break;
                            ++chunks;
                        }
                    }
                }
            }
        }
        w->sink = sink_acc;
        w->chunks = chunks;
        break;
    }
    }
    return NULL;
}

static bool parse_qos(const char *s, qos_class_t *out) {
    if (strcmp(s, "ui") == 0) { *out = QOS_CLASS_USER_INTERACTIVE; return true; }
    if (strcmp(s, "uinit") == 0) { *out = QOS_CLASS_USER_INITIATED; return true; }
    if (strcmp(s, "default") == 0) { *out = QOS_CLASS_DEFAULT; return true; }
    if (strcmp(s, "utility") == 0) { *out = QOS_CLASS_UTILITY; return true; }
    if (strcmp(s, "bg") == 0) { *out = QOS_CLASS_BACKGROUND; return true; }
    return false;
}

static const char *qos_str(qos_class_t qos) {
    if (qos == QOS_CLASS_BACKGROUND) return "background";
    if (qos == QOS_CLASS_UTILITY) return "utility";
    if (qos == QOS_CLASS_DEFAULT) return "default";
    if (qos == QOS_CLASS_USER_INITIATED) return "user-initiated";
    return "user-interactive";
}

static const char *work_kind_str(work_kind_t k) {
    switch (k) {
    case WORK_ADD: return "add";
    case WORK_SELF_ELECT_LIVE: return "self-elect";
    case WORK_SME:
    case WORK_SME_TILE:
    case WORK_SME_MULTI:
    case WORK_SME_LIVE: return "sme";
    default: return "neon";
    }
}

static bool wait_ready(ctrl_worker_t *workers, int n, mach_timebase_info_data_t tb, uint64_t started) {
    const uint64_t deadline = started + ns_to_ticks(tb, 8000 * NS_PER_MS);
    const uint64_t poll_ticks = ns_to_ticks(tb, NS_PER_MS / 4);
    for (;;) {
        int ready = 0;
        for (int i = 0; i < n; ++i) {
            int st = atomic_load_explicit(&workers[i].startup, memory_order_acquire);
            if (st > 0) {
                fprintf(stderr, "worker %d: pthread_set_qos_class_self_np: %s\n", i, strerror(st));
                return false;
            }
            if (st == WORKER_READY) ++ready;
        }
        if (ready == n) return true;
        uint64_t now = mach_absolute_time();
        if (now >= deadline) {
            fprintf(stderr, "worker readiness timed out (%d/%d ready)\n", ready, n);
            return false;
        }
        uint64_t next_poll = now + poll_ticks;
        if (mach_wait_until(next_poll < deadline ? next_poll : deadline) != KERN_SUCCESS) return false;
    }
}

static uint64_t ops_per_chunk(const ctrl_worker_t *w, uint64_t svl) {
    if (w->kind == WORK_ADD) {
        return w->inner_iters * UINT64_C(64);
    }
    if (w->kind == WORK_SME || w->kind == WORK_SME_TILE ||
        w->kind == WORK_SME_MULTI || w->kind == WORK_SME_LIVE) {
        uint64_t lanes = svl / (w->fp32 ? 4 : 8);
        /* Every SME kernel executes 8 FP64 FMOPAs or 4 FP32 FMOPAs per inner iter. */
        return w->inner_iters * (w->fp32 ? 4 : 8) * 2 * lanes * lanes;
    }
    return w->inner_iters * (uint64_t)NEON_ACCUMULATORS * (w->fp32 ? 8 : 4);
}

static void print_placement_json(const ctrl_worker_t *workers, int n,
                                 const struct placement_clock *clk,
                                 uint64_t stop_cnt, uint64_t freq_hz, uint64_t counter_win_ns) {
    uint64_t start = clk->start_counter;
    uint64_t period = clk->ticks_per_ms;
    uint64_t buckets = 1 + (stop_cnt - start - 1) / period;
    printf(",\n  \"placement\": {\"start_counter\": %llu, \"stop_counter\": %llu, "
           "\"counter_frequency_hz\": %llu, \"counter_window_ns\": %llu, "
           "\"counter_ticks_per_ms\": %llu, \"bucket_count\": %llu, \"sample_capacity\": %u, "
           "\"workers\": [\n",
           (unsigned long long)start, (unsigned long long)stop_cnt,
           (unsigned long long)freq_hz, (unsigned long long)counter_win_ns,
           (unsigned long long)period, (unsigned long long)buckets, PLACEMENT_MAX_SAMPLES);
    bool first_w = true;
    for (int i = 0; i < n; ++i) {
        if (!workers[i].trace) continue;
        if (!first_w) printf(",\n");
        first_w = false;
        const struct placement_trace *tr = workers[i].trace;
        printf("    {\"index\": %d, \"mode\": \"%s\", \"role\": \"%s\", \"samples\": [",
               i, work_kind_str(workers[i].kind), workers[i].role ? workers[i].role : "");
        for (uint64_t j = 0; j < tr->count; ++j) {
            const struct placement_sample *s = &tr->samples[j];
            printf("%s{\"bucket\": %llu, \"counter\": %llu, \"tpidr_el0\": %llu, "
                   "\"cpu\": %u, \"cluster\": %u}", j ? ", " : "",
                   (unsigned long long)s->bucket, (unsigned long long)s->counter,
                   (unsigned long long)s->tpidr_el0, (unsigned)(s->tpidr_el0 & 0xfff),
                   (unsigned)((s->tpidr_el0 >> 12) & 0xff));
        }
        printf("]}");
    }
    printf("\n  ]}");
}

static bool parse_nonneg_int(const char *s, int *out, int max_val) {
    if (!s || !*s || s[0] == '-' || s[0] == '+') return false;
    char *end = NULL;
    errno = 0;
    long v = strtol(s, &end, 10);
    if (errno || !end || *end != '\0' || v < 0 || v > max_val) return false;
    *out = (int)v;
    return true;
}

static bool parse_uint_range(const char *s, unsigned *out, unsigned min_val, unsigned max_val) {
    if (!s || !*s || s[0] == '-' || s[0] == '+') return false;
    char *end = NULL;
    errno = 0;
    unsigned long v = strtoul(s, &end, 10);
    if (errno || !end || *end != '\0' || v < min_val || v > max_val) return false;
    *out = (unsigned)v;
    return true;
}

static bool parse_u64_range(const char *s, uint64_t *out, uint64_t min_val, uint64_t max_val) {
    if (!s || !*s || s[0] == '-' || s[0] == '+') return false;
    char *end = NULL;
    errno = 0;
    unsigned long long v = strtoull(s, &end, 10);
    if (errno || !end || *end != '\0' || v < min_val || v > max_val) return false;
    *out = (uint64_t)v;
    return true;
}

static void usage(const char *prog) {
    fprintf(stderr,
        "Usage: %s --mode <same-cluster|add-clock|tile-sweep|random-operands|sustained> [options]\n"
        "  same-cluster:    --role <neon5|sme1|both> --qos <ui|uinit|default|utility|bg> [--anchor-ui N] [--no-trace] [--fp32]\n"
        "  add-clock:       --n-add N [--n-sme S] --qos <ui|uinit|default|utility|bg> [--fp32]\n"
        "  tile-sweep:      --tiles <1|2|4|8> --n-sme N --qos <ui|uinit|default|utility|bg> [--anchor-ui N] [--trace] [--fp32]\n"
        "  random-operands: --operand-kind <ones|nontrivial|random> --backend <sme|neon> --n N [--fp32]\n"
        "  sustained:       (--n-sme S --n-neon M | --self-elect [--n N]) [--seconds 60] [--sme-inner K] [--neon-inner K] [--fp32]\n"
        "  common:          [--window-ms 250] [--warmup-ms 80]\n", prog);
}

int main(int argc, char **argv) {
    const char *mode = NULL;
    const char *role = "both";
    const char *qos_arg = "ui";
    const char *op_kind = "ones";
    const char *backend = "sme";
    bool fp32 = false;
    bool trace_flag = false;
    bool no_trace = false;
    bool n_sme_set = false;
    bool n_neon_set = false;
    bool n_workers_set = false;
    bool self_elect = false;
    int anchor_ui = 0;
    int n_add = 1;
    int n_sme = 0;
    int n_neon = 0;
    int n_workers_arg = 1;
    int tiles = 8;
    unsigned warm_ms = 80;
    unsigned meas_ms = 250;
    unsigned sustained_s = 60;
    uint64_t sme_inner_override = 0;
    uint64_t neon_inner_override = 0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) mode = argv[++i];
        else if (strcmp(argv[i], "--role") == 0 && i + 1 < argc) role = argv[++i];
        else if (strcmp(argv[i], "--qos") == 0 && i + 1 < argc) qos_arg = argv[++i];
        else if (strcmp(argv[i], "--operand-kind") == 0 && i + 1 < argc) op_kind = argv[++i];
        else if (strcmp(argv[i], "--backend") == 0 && i + 1 < argc) backend = argv[++i];
        else if (strcmp(argv[i], "--anchor-ui") == 0 && i + 1 < argc) {
            if (!parse_nonneg_int(argv[++i], &anchor_ui, 1024)) { fprintf(stderr, "Invalid --anchor-ui\n"); return 2; }
        } else if (strcmp(argv[i], "--n-add") == 0 && i + 1 < argc) {
            if (!parse_nonneg_int(argv[++i], &n_add, 1024)) { fprintf(stderr, "Invalid --n-add\n"); return 2; }
        } else if (strcmp(argv[i], "--n-sme") == 0 && i + 1 < argc) {
            if (!parse_nonneg_int(argv[++i], &n_sme, 1024)) { fprintf(stderr, "Invalid --n-sme\n"); return 2; }
            n_sme_set = true;
        } else if (strcmp(argv[i], "--n-neon") == 0 && i + 1 < argc) {
            if (!parse_nonneg_int(argv[++i], &n_neon, 1024)) { fprintf(stderr, "Invalid --n-neon\n"); return 2; }
            n_neon_set = true;
        } else if (strcmp(argv[i], "--n") == 0 && i + 1 < argc) {
            if (!parse_nonneg_int(argv[++i], &n_workers_arg, 1024)) { fprintf(stderr, "Invalid --n\n"); return 2; }
            n_workers_set = true;
        } else if (strcmp(argv[i], "--tiles") == 0 && i + 1 < argc) {
            if (!parse_nonneg_int(argv[++i], &tiles, 64)) { fprintf(stderr, "Invalid --tiles\n"); return 2; }
        } else if (strcmp(argv[i], "--window-ms") == 0 && i + 1 < argc) {
            if (!parse_uint_range(argv[++i], &meas_ms, 1, 600000)) { fprintf(stderr, "Invalid --window-ms\n"); return 2; }
        } else if (strcmp(argv[i], "--warmup-ms") == 0 && i + 1 < argc) {
            if (!parse_uint_range(argv[++i], &warm_ms, 0, 60000)) { fprintf(stderr, "Invalid --warmup-ms\n"); return 2; }
        } else if (strcmp(argv[i], "--seconds") == 0 && i + 1 < argc) {
            if (!parse_uint_range(argv[++i], &sustained_s, 1, 600)) { fprintf(stderr, "Invalid --seconds\n"); return 2; }
        } else if (strcmp(argv[i], "--sme-inner") == 0 && i + 1 < argc) {
            if (!parse_u64_range(argv[++i], &sme_inner_override, 1, UINT64_C(100000000))) {
                fprintf(stderr, "Invalid --sme-inner\n"); return 2;
            }
        } else if (strcmp(argv[i], "--neon-inner") == 0 && i + 1 < argc) {
            if (!parse_u64_range(argv[++i], &neon_inner_override, 1, UINT64_C(100000000))) {
                fprintf(stderr, "Invalid --neon-inner\n"); return 2;
            }
        } else if (strcmp(argv[i], "--self-elect") == 0) self_elect = true;
        else if (strcmp(argv[i], "--fp32") == 0) fp32 = true;
        else if (strcmp(argv[i], "--trace") == 0) trace_flag = true;
        else if (strcmp(argv[i], "--no-trace") == 0) no_trace = true;
        else { usage(argv[0]); return 2; }
    }
    if (!mode) { usage(argv[0]); return 2; }
    if (trace_flag && no_trace) {
        fprintf(stderr, "--trace cannot be combined with --no-trace\n");
        return 2;
    }
    if (trace_flag && strcmp(mode, "tile-sweep") != 0 &&
        strcmp(mode, "same-cluster") != 0 && strcmp(mode, "add-clock") != 0) {
        fprintf(stderr, "--trace is only supported with same-cluster, add-clock, and tile-sweep\n");
        return 2;
    }
    if (self_elect && strcmp(mode, "sustained") != 0) {
        fprintf(stderr, "--self-elect is only supported with --mode sustained\n");
        return 2;
    }
    if ((sme_inner_override || neon_inner_override) && strcmp(mode, "sustained") != 0) {
        fprintf(stderr, "--sme-inner and --neon-inner are only supported with --mode sustained\n");
        return 2;
    }

    qos_class_t target_qos = QOS_CLASS_USER_INTERACTIVE;
    if (!parse_qos(qos_arg, &target_qos)) {
        fprintf(stderr, "Invalid --qos '%s'\n", qos_arg);
        return 2;
    }

    int ncpu = sysctl_int("hw.ncpu");
    if (ncpu < 1) { fprintf(stderr, "Unable to read hw.ncpu\n"); return 1; }
    char brand[128] = "unknown";
    size_t bsz = sizeof(brand);
    if (sysctlbyname("machdep.cpu.brand_string", brand, &bsz, NULL, 0) != 0) snprintf(brand, sizeof(brand), "unknown");
    brand[sizeof(brand) - 1] = '\0';

    int has_sme = sysctl_int("hw.optional.arm.FEAT_SME");
    int has_f64 = sysctl_int("hw.optional.arm.FEAT_SME_F64F64");

    /* Build worker roster */
    int total_n = 0;
    bool trace_all = false;
    bool needs_sme = false;

    if (strcmp(mode, "same-cluster") == 0) {
        if (strcmp(role, "neon5") == 0) total_n = anchor_ui + 5;
        else if (strcmp(role, "sme1") == 0) { total_n = anchor_ui + 1; needs_sme = true; }
        else if (strcmp(role, "both") == 0) { total_n = anchor_ui + 6; needs_sme = true; }
        else { fprintf(stderr, "Invalid --role '%s'\n", role); return 2; }
        trace_all = !no_trace;
    } else if (strcmp(mode, "add-clock") == 0) {
        if (!n_sme_set) n_sme = 0;
        if (n_add < 1) { fprintf(stderr, "add-clock requires --n-add >= 1\n"); return 2; }
        total_n = anchor_ui + n_add + n_sme;
        needs_sme = (n_sme > 0);
        trace_all = !no_trace;
    } else if (strcmp(mode, "tile-sweep") == 0) {
        if (!n_sme_set) n_sme = 1;
        if (n_sme < 1 || !(tiles == 1 || tiles == 2 || tiles == 4 || (!fp32 && tiles == 8))) {
            fprintf(stderr, "Invalid --tiles %d or --n-sme %d for %s\n", tiles, n_sme, fp32 ? "FP32" : "FP64");
            return 2;
        }
        total_n = anchor_ui + n_sme;
        needs_sme = true;
        trace_all = trace_flag;
    } else if (strcmp(mode, "random-operands") == 0) {
        if (n_workers_arg < 1 || !(strcmp(op_kind, "ones") == 0 || strcmp(op_kind, "nontrivial") == 0 || strcmp(op_kind, "random") == 0)) {
            fprintf(stderr, "Invalid random-operands parameters\n");
            return 2;
        }
        if (strcmp(backend, "sme") != 0 && strcmp(backend, "neon") != 0) return 2;
        total_n = n_workers_arg;
        needs_sme = (strcmp(backend, "sme") == 0);
    } else if (strcmp(mode, "sustained") == 0) {
        if (sustained_s < 1 || sustained_s > 600) return 2;
        if (self_elect) {
            if (n_sme_set || n_neon_set) {
                fprintf(stderr, "sustained --self-elect cannot be combined with --n-sme or --n-neon\n");
                return 2;
            }
            total_n = n_workers_set ? n_workers_arg : ncpu;
            if (total_n < 2) {
                fprintf(stderr, "sustained --self-elect requires at least 2 workers\n");
                return 2;
            }
            needs_sme = true;
        } else {
            if (!n_sme_set) n_sme = 0;
            if (n_sme + n_neon < 1) return 2;
            total_n = n_sme + n_neon;
            needs_sme = (n_sme > 0);
        }
    } else {
        usage(argv[0]);
        return 2;
    }

    if (total_n > ncpu) {
        fprintf(stderr, "Requested %d workers exceeds hw.ncpu=%d\n", total_n, ncpu);
        return 2;
    }

    uint64_t svl = 0;
    if (needs_sme) {
        if (!has_sme) { fprintf(stderr, "CPU '%s' does not expose FEAT_SME\n", brand); return 1; }
        if (!fp32 && !has_f64) { fprintf(stderr, "CPU '%s' does not expose FEAT_SME_F64F64\n", brand); return 1; }
        svl = sme_read_svl_bytes();
        if (svl < 16 || svl > 256 || svl % 16 != 0) { fprintf(stderr, "Invalid SVL %llu\n", (unsigned long long)svl); return 1; }
    }

    mach_timebase_info_data_t tb;
    if (mach_timebase_info(&tb) != KERN_SUCCESS || tb.numer == 0 || tb.denom == 0) return 1;
    kern_return_t rt_status = enable_realtime_coordinator(tb);

    void *op_buf = NULL;
    if (strcmp(mode, "random-operands") == 0) {
        size_t op_bytes = needs_sme ? (size_t)(8 * svl) : 64;
        op_buf = aligned_alloc(64, op_bytes);
        if (!op_buf) return 1;
        fill_operand_buf(op_buf, op_bytes, fp32, op_kind);
    }

    size_t wbytes = (size_t)total_n * sizeof(ctrl_worker_t);
    ctrl_worker_t *workers = aligned_alloc(128, wbytes);
    pthread_t *threads = calloc((size_t)total_n, sizeof(*threads));
    if (!workers || !threads) return 1;
    memset(workers, 0, wbytes);

    _Atomic int phase = PHASE_WARMING;
    self_election_t election = {.cpu_budget = total_n > 64 ? (unsigned)total_n : 64};
    unsigned detected_clusters = 0;
    if (self_elect) {
        atomic_init(&election.ready, false);
        for (int c = 0; c < MAX_CLUSTERS; ++c) atomic_init(&election.slots[c].busy, 0);
    }
    const uint64_t sust_sme_inner = sme_inner_override ? sme_inner_override
                                                       : (self_elect ? SME_SELF_INNER : SME_INNER);
    const uint64_t sust_neon_inner = neon_inner_override ? neon_inner_override
                                                         : (self_elect ? NEON_SELF_INNER : NEON_INNER);
    struct placement_clock pclock = {0, 0};
    uint64_t freq_hz = 0;
    if (trace_all) {
        freq_hz = read_cntfrq();
        if (freq_hz < MS_PER_SECOND || freq_hz > UINT32_MAX) return 1;
        pclock.ticks_per_ms = (freq_hz + MS_PER_SECOND - 1) / MS_PER_SECOND;
    }

    int idx = 0;
    if (strcmp(mode, "same-cluster") == 0) {
        for (int a = 0; a < anchor_ui; ++a, ++idx) {
            workers[idx].kind = WORK_NEON;
            workers[idx].qos = QOS_CLASS_USER_INTERACTIVE;
            workers[idx].role = "anchor_neon";
            workers[idx].inner_iters = NEON_DIAG_INNER;
        }
        if (strcmp(role, "sme1") == 0 || strcmp(role, "both") == 0) {
            workers[idx].kind = WORK_SME;
            workers[idx].qos = target_qos;
            workers[idx].role = "target_sme";
            workers[idx].inner_iters = SME_INNER;
            ++idx;
        }
        if (strcmp(role, "neon5") == 0 || strcmp(role, "both") == 0) {
            uint64_t neon_it = (target_qos == QOS_CLASS_BACKGROUND) ? NEON_BG_DIAG_INNER : NEON_DIAG_INNER;
            for (int k = 0; k < 5; ++k, ++idx) {
                workers[idx].kind = WORK_NEON;
                workers[idx].qos = target_qos;
                workers[idx].role = "target_neon";
                workers[idx].inner_iters = neon_it;
            }
        }
    } else if (strcmp(mode, "add-clock") == 0) {
        for (int a = 0; a < anchor_ui; ++a, ++idx) {
            workers[idx].kind = WORK_NEON;
            workers[idx].qos = QOS_CLASS_USER_INTERACTIVE;
            workers[idx].role = "anchor_neon";
            workers[idx].inner_iters = NEON_DIAG_INNER;
        }
        for (int s = 0; s < n_sme; ++s, ++idx) {
            workers[idx].kind = WORK_SME;
            workers[idx].qos = target_qos;
            workers[idx].role = "co_sme";
            workers[idx].inner_iters = SME_INNER;
        }
        for (int a = 0; a < n_add; ++a, ++idx) {
            workers[idx].kind = WORK_ADD;
            workers[idx].qos = target_qos;
            workers[idx].role = "add_clock";
            workers[idx].inner_iters = ADD_INNER;
        }
    } else if (strcmp(mode, "tile-sweep") == 0) {
        for (int a = 0; a < anchor_ui; ++a, ++idx) {
            workers[idx].kind = WORK_NEON;
            workers[idx].qos = QOS_CLASS_USER_INTERACTIVE;
            workers[idx].role = "anchor_neon";
            workers[idx].inner_iters = NEON_INNER;
        }
        for (int s = 0; s < n_sme; ++s, ++idx) {
            workers[idx].kind = WORK_SME_TILE;
            workers[idx].qos = target_qos;
            workers[idx].role = "sme_tile";
            workers[idx].tiles = tiles;
            workers[idx].inner_iters = SME_INNER;
        }
    } else if (strcmp(mode, "random-operands") == 0) {
        for (int k = 0; k < total_n; ++k, ++idx) {
            workers[idx].kind = needs_sme ? WORK_SME_MULTI : WORK_NEON_MULTI;
            workers[idx].qos = QOS_CLASS_USER_INTERACTIVE;
            workers[idx].role = op_kind;
            workers[idx].operand_buf = op_buf;
            workers[idx].inner_iters = needs_sme ? SME_INNER : NEON_INNER;
        }
    } else if (strcmp(mode, "sustained") == 0) {
        if (self_elect) {
            for (int k = 0; k < total_n; ++k, ++idx) {
                workers[idx].kind = WORK_SELF_ELECT_LIVE;
                workers[idx].qos = QOS_CLASS_USER_INTERACTIVE;
                workers[idx].role = "self-elect";
                workers[idx].election = &election;
                workers[idx].sme_inner = sust_sme_inner;
                workers[idx].neon_inner = sust_neon_inner;
            }
        } else {
            for (int s = 0; s < n_sme; ++s, ++idx) {
                workers[idx].kind = WORK_SME_LIVE;
                workers[idx].qos = QOS_CLASS_USER_INTERACTIVE;
                workers[idx].role = "sme";
                workers[idx].inner_iters = sust_sme_inner;
            }
            for (int m = 0; m < n_neon; ++m, ++idx) {
                workers[idx].kind = WORK_NEON_LIVE;
                workers[idx].qos = QOS_CLASS_USER_INTERACTIVE;
                workers[idx].role = "neon";
                workers[idx].inner_iters = sust_neon_inner;
            }
        }
    }

    for (int i = 0; i < total_n; ++i) {
        workers[i].phase = &phase;
        atomic_init(&workers[i].startup, STARTING);
        atomic_init(&workers[i].live_chunks, 0);
        atomic_init(&workers[i].live_sme_chunks, 0);
        atomic_init(&workers[i].live_neon_chunks, 0);
        workers[i].fp32 = fp32;
        if (trace_all) {
            workers[i].trace = calloc(1, sizeof(*workers[i].trace));
            if (!workers[i].trace) return 1;
            workers[i].trace->clock = &pclock;
        }
    }

    uint64_t startup_begin = mach_absolute_time();
    int created = 0;
    for (; created < total_n; ++created) {
        int rc = pthread_create(&threads[created], NULL, ctrl_worker_entry, &workers[created]);
        if (rc) { fprintf(stderr, "pthread_create %d: %s\n", created, strerror(rc)); break; }
    }

    bool ok = (created == total_n && wait_ready(workers, total_n, tb, startup_begin));
    uint64_t warm_start = mach_absolute_time();
    uint64_t readiness_ns = ticks_to_ns(tb, warm_start - startup_begin);
    if (ok && self_elect) {
        detected_clusters = probe_placement(workers, total_n, election.cpu_budget);
        if (detected_clusters == 0) {
            fprintf(stderr, "sustained self-elect: Darwin cluster placement probe failed\n");
            ok = false;
        } else {
            atomic_store_explicit(&election.ready, true, memory_order_release);
        }
    }
    uint64_t warmup_ns = 0, window_ns = 0, stop_cnt = 0, counter_win_ns = 0;
    uint64_t start_bracket_ns = 0, stop_bracket_ns = 0;

    /* For sustained mode, store 1-second samples */
    typedef struct {
        unsigned sec;
        uint64_t elapsed_ns;
        uint64_t interval_ns;
        double sme_gflops;
        double neon_gflops;
        double total_gflops;
    } ts_sample_t;
    ts_sample_t *ts_samples = NULL;
    uint64_t *prev_chunks = NULL;
    uint64_t *prev_neon_chunks = NULL;
    const uint64_t se_lanes = svl ? svl / (fp32 ? 4 : 8) : 0;
    const uint64_t se_sme_chunk_ops = sust_sme_inner * (fp32 ? 4 : 8) * 2 * se_lanes * se_lanes;
    const uint64_t se_neon_chunk_ops = sust_neon_inner * (uint64_t)NEON_ACCUMULATORS * (fp32 ? 8 : 4);

    if (ok) {
        if (mach_wait_until(warm_start + ns_to_ticks(tb, warm_ms * NS_PER_MS)) != KERN_SUCCESS) ok = false;
    }

    if (ok && strcmp(mode, "sustained") == 0) {
        ts_samples = calloc(sustained_s, sizeof(*ts_samples));
        prev_chunks = calloc((size_t)total_n, sizeof(*prev_chunks));
        prev_neon_chunks = calloc((size_t)total_n, sizeof(*prev_neon_chunks));
        if (!ts_samples || !prev_chunks || !prev_neon_chunks) ok = false;
        if (ok) {
            uint64_t sb = mach_absolute_time();
            atomic_store_explicit(&phase, PHASE_MEASURING, memory_order_release);
            uint64_t sa = mach_absolute_time();
            uint64_t start = sb + (sa - sb) / 2;
            uint64_t prev_t = start;
            start_bracket_ns = ticks_to_ns(tb, sa - sb);
            warmup_ns = ticks_to_ns(tb, start - warm_start);
            for (unsigned s = 1; s <= sustained_s; ++s) {
                uint64_t target_t = start + ns_to_ticks(tb, (uint64_t)s * NS_PER_SECOND);
                if (mach_wait_until(target_t) != KERN_SUCCESS) { ok = false; break; }
                uint64_t now = mach_absolute_time();
                uint64_t dt_ns = ticks_to_ns(tb, now - prev_t);
                uint64_t sme_ops = 0, neon_ops = 0;
                for (int i = 0; i < total_n; ++i) {
                    if (workers[i].kind == WORK_SELF_ELECT_LIVE) {
                        uint64_t cur_s = atomic_load_explicit(&workers[i].live_sme_chunks, memory_order_relaxed);
                        uint64_t cur_n = atomic_load_explicit(&workers[i].live_neon_chunks, memory_order_relaxed);
                        uint64_t ds = cur_s >= prev_chunks[i] ? cur_s - prev_chunks[i] : 0;
                        uint64_t dn = cur_n >= prev_neon_chunks[i] ? cur_n - prev_neon_chunks[i] : 0;
                        prev_chunks[i] = cur_s;
                        prev_neon_chunks[i] = cur_n;
                        sme_ops += ds * se_sme_chunk_ops;
                        neon_ops += dn * se_neon_chunk_ops;
                    } else {
                        uint64_t cur = atomic_load_explicit(&workers[i].live_chunks, memory_order_relaxed);
                        uint64_t dc = cur >= prev_chunks[i] ? cur - prev_chunks[i] : 0;
                        prev_chunks[i] = cur;
                        uint64_t dop = dc * ops_per_chunk(&workers[i], svl);
                        if (workers[i].kind == WORK_SME_LIVE) sme_ops += dop;
                        else neon_ops += dop;
                    }
                }
                ts_samples[s - 1].sec = s;
                ts_samples[s - 1].elapsed_ns = ticks_to_ns(tb, now - start);
                ts_samples[s - 1].interval_ns = dt_ns;
                ts_samples[s - 1].sme_gflops = dt_ns ? (double)sme_ops / (double)dt_ns : 0.0;
                ts_samples[s - 1].neon_gflops = dt_ns ? (double)neon_ops / (double)dt_ns : 0.0;
                ts_samples[s - 1].total_gflops = dt_ns ? (double)(sme_ops + neon_ops) / (double)dt_ns : 0.0;
                prev_t = now;
            }
            uint64_t eb = mach_absolute_time();
            atomic_store_explicit(&phase, PHASE_STOPPED, memory_order_release);
            uint64_t ea = mach_absolute_time();
            uint64_t stop = eb + (ea - eb) / 2;
            stop_bracket_ns = ticks_to_ns(tb, ea - eb);
            window_ns = ticks_to_ns(tb, stop - start);
        }
    } else if (ok) {
        uint64_t sb = mach_absolute_time();
        if (trace_all) pclock.start_counter = read_cntvct();
        atomic_store_explicit(&phase, PHASE_MEASURING, memory_order_release);
        uint64_t sa = mach_absolute_time();
        uint64_t start = sb + (sa - sb) / 2;
        kern_return_t wrc = mach_wait_until(start + ns_to_ticks(tb, meas_ms * NS_PER_MS));
        uint64_t eb = mach_absolute_time();
        atomic_store_explicit(&phase, PHASE_STOPPED, memory_order_release);
        if (trace_all) {
            __asm__ volatile("dsb ish" ::: "memory");
            uint64_t vis = read_cntvct();
            do { stop_cnt = read_cntvct(); } while (stop_cnt == vis);
        }
        uint64_t ea = mach_absolute_time();
        uint64_t stop = eb + (ea - eb) / 2;
        window_ns = ticks_to_ns(tb, stop - start);
        warmup_ns = ticks_to_ns(tb, start - warm_start);
        start_bracket_ns = ticks_to_ns(tb, sa - sb);
        stop_bracket_ns = ticks_to_ns(tb, ea - eb);
        if (wrc != KERN_SUCCESS || window_ns == 0) ok = false;
        if (trace_all && ok) {
            if (stop_cnt <= pclock.start_counter) ok = false;
            else counter_win_ns = (uint64_t)((__uint128_t)(stop_cnt - pclock.start_counter) * NS_PER_SECOND / freq_hz);
        }
    }

    if (!ok) atomic_store_explicit(&phase, PHASE_STOPPED, memory_order_release);
    for (int i = 0; i < created; ++i) {
        if (pthread_join(threads[i], NULL) != 0) exit(EXIT_FAILURE);
    }

    if (!ok) {
        fprintf(stderr, "control run failed\n");
        return 1;
    }

    uint64_t total_sme_ops = 0, total_neon_ops = 0;
    for (int i = 0; i < total_n; ++i) {
        if (workers[i].kind == WORK_SELF_ELECT_LIVE) {
            if (workers[i].invalid_placements) {
                fprintf(stderr, "sustained self-elect worker %d: unsupported Darwin placement encoding\n", i);
                return 1;
            }
            uint64_t sops = workers[i].self_sme_chunks * se_sme_chunk_ops;
            uint64_t nops = workers[i].self_neon_chunks * se_neon_chunk_ops;
            workers[i].ops = sops + nops;
            total_sme_ops += sops;
            total_neon_ops += nops;
        } else {
            workers[i].ops = workers[i].chunks * ops_per_chunk(&workers[i], svl);
            if (workers[i].kind == WORK_SME || workers[i].kind == WORK_SME_TILE ||
                workers[i].kind == WORK_SME_MULTI || workers[i].kind == WORK_SME_LIVE)
                total_sme_ops += workers[i].ops;
            else if (workers[i].kind != WORK_ADD)
                total_neon_ops += workers[i].ops;
        }
    }

    printf("{\n  \"cpu_brand\": ");
    print_json_string(brand);
    printf(",\n  \"ncpu\": %d,\n  \"mode\": \"%s\",\n  \"dtype\": \"%s\",\n  \"svl_bytes\": %llu,\n"
           "  \"qos\": \"%s\",\n  \"role\": \"%s\",\n  \"anchor_ui\": %d,\n  \"tiles\": %d,\n"
           "  \"operand_kind\": \"%s\",\n  \"backend\": \"%s\",\n"
           "  \"coordinator_rt_policy_status\": %d,\n  \"coordinator_rt_policy_applied\": %s,\n"
           "  \"readiness_ns\": %llu,\n  \"warmup_ns\": %llu,\n  \"window_ns\": %llu,\n"
           "  \"start_bracket_ns\": %llu,\n  \"stop_bracket_ns\": %llu,\n"
           "  \"sme_gflops\": %.9f,\n  \"neon_gflops\": %.9f,\n  \"total_gflops\": %.9f,\n",
           ncpu, mode, fp32 ? "FP32" : "FP64", (unsigned long long)svl,
           qos_str(target_qos), role, anchor_ui, tiles, op_kind, backend,
           (int)rt_status, rt_status == KERN_SUCCESS ? "true" : "false",
           (unsigned long long)readiness_ns, (unsigned long long)warmup_ns, (unsigned long long)window_ns,
           (unsigned long long)start_bracket_ns, (unsigned long long)stop_bracket_ns,
           (double)total_sme_ops / (double)window_ns,
           (double)total_neon_ops / (double)window_ns,
           (double)(total_sme_ops + total_neon_ops) / (double)window_ns);
    if (strcmp(mode, "sustained") == 0) {
        printf("  \"self_elect\": %s,\n", self_elect ? "true" : "false");
        if (self_elect) {
            printf("  \"startup_detected_clusters\": %u,\n", detected_clusters);
        }
    }
    printf("  \"threads\": [\n");

    for (int i = 0; i < total_n; ++i) {
        double rate = (double)workers[i].ops / (double)window_ns;
        if (workers[i].kind == WORK_SELF_ELECT_LIVE) {
            printf("    {\"index\": %d, \"mode\": \"self-elect\", \"role\": \"%s\", \"qos\": \"%s\", "
                   "\"sme_chunk_iterations\": %llu, \"neon_chunk_iterations\": %llu, "
                   "\"sme_chunks\": %llu, \"neon_chunks\": %llu, \"migration_releases\": %llu, "
                   "\"startup_placement\": %llu, \"chunks\": %llu, \"ops\": %llu, \"rate_g\": %.9f}%s\n",
                   i, workers[i].role ? workers[i].role : "", qos_str(workers[i].qos),
                   (unsigned long long)workers[i].sme_inner, (unsigned long long)workers[i].neon_inner,
                   (unsigned long long)workers[i].self_sme_chunks, (unsigned long long)workers[i].self_neon_chunks,
                   (unsigned long long)workers[i].changed_placements, (unsigned long long)workers[i].initial_placement,
                   (unsigned long long)workers[i].chunks, (unsigned long long)workers[i].ops,
                   rate, i + 1 < total_n ? "," : "");
        } else {
            printf("    {\"index\": %d, \"mode\": \"%s\", \"role\": \"%s\", \"qos\": \"%s\", "
                   "\"chunk_iterations\": %llu, \"chunks\": %llu, \"ops\": %llu, \"rate_g\": %.9f}%s\n",
                   i, work_kind_str(workers[i].kind), workers[i].role ? workers[i].role : "",
                   qos_str(workers[i].qos), (unsigned long long)workers[i].inner_iters,
                   (unsigned long long)workers[i].chunks, (unsigned long long)workers[i].ops,
                   rate, i + 1 < total_n ? "," : "");
        }
    }
    printf("  ]");

    if (trace_all) {
        print_placement_json(workers, total_n, &pclock, stop_cnt, freq_hz, counter_win_ns);
    }
    if (ts_samples) {
        printf(",\n  \"timeseries\": [\n");
        for (unsigned s = 0; s < sustained_s; ++s) {
            printf("    {\"sec\": %u, \"elapsed_ns\": %llu, \"interval_ns\": %llu, "
                   "\"sme_gflops\": %.6f, \"neon_gflops\": %.6f, \"total_gflops\": %.6f}%s\n",
                   ts_samples[s].sec,
                   (unsigned long long)ts_samples[s].elapsed_ns,
                   (unsigned long long)ts_samples[s].interval_ns,
                   ts_samples[s].sme_gflops, ts_samples[s].neon_gflops, ts_samples[s].total_gflops,
                   s + 1 < sustained_s ? "," : "");
        }
        printf("  ]");
    }
    printf("\n}\n");

    for (int i = 0; i < total_n; ++i) free(workers[i].trace);
    free(workers);
    free(threads);
    free(op_buf);
    free(ts_samples);
    free(prev_chunks);
    free(prev_neon_chunks);
    return 0;
}
