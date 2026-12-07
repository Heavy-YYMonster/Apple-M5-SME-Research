#include "bench_kernels.h"

#include <errno.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <mach/thread_policy.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <stdbool.h>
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

enum { MAX_CLUSTERS = 16, TPIDR_CPU_IDS = 4096 };

typedef struct {
    _Alignas(128) _Atomic int busy;
} cluster_slot_t;

_Static_assert(sizeof(cluster_slot_t) == 128, "SME slots must not share cache lines");

typedef struct {
    cluster_slot_t slots[MAX_CLUSTERS];
    atomic_bool ready;
    unsigned cpu_budget;
} self_election_t;

#ifdef BENCH_TESTING
static const char *test_fault;

static bool inject(const char *fault) {
    return test_fault && strcmp(test_fault, fault) == 0;
}
#endif

/* Positive startup values are pthread error codes. */
enum { STARTING = 0 };

/* Cache-line-aligned (128 B on Apple Silicon) to eliminate false sharing across workers. */
typedef struct {
    _Alignas(128) _Atomic int *phase;
    _Atomic int startup;
    bool sme;
    bool fp32;
    qos_class_t qos;
    uint64_t chunks;
    uint64_t flops;
    volatile double sink;
    struct placement_trace *trace;
    self_election_t *election;
    uint64_t initial_placement;
    uint64_t sme_inner;
    uint64_t neon_inner;
    uint64_t self_sme_chunks;
    uint64_t self_neon_chunks;
    uint64_t invalid_placements;
    uint64_t changed_placements;
} worker_t;

_Static_assert(sizeof(worker_t) % 128 == 0, "worker_t must span whole 128-byte Apple cache lines");

typedef struct {
    char id[32];
    char name[64];
    int n;
    int n_sme;
    int n_background;
    qos_class_t qos;
    bool self_elect;
    bool qos_tiered;
    int tier0_sme;
    int tier0_neon;
    int tier0_workers;
    qos_class_t tier1_qos;
    uint64_t sme_inner;
    uint64_t neon_inner;
    unsigned detected_clusters;
    worker_t *workers;
    uint64_t readiness_ns;
    uint64_t warmup_ns;
    uint64_t window_ns;
    uint64_t start_bracket_ns;
    uint64_t stop_bracket_ns;
    uint64_t stop_counter;
    uint64_t counter_frequency_hz;
    uint64_t counter_window_ns;
    uint64_t sme_flops;
    uint64_t neon_flops;
    struct placement_clock placement_clock;
} bench_case_t;

static uint64_t ticks_to_ns(mach_timebase_info_data_t tb, uint64_t ticks) {
    return (uint64_t)((__uint128_t)ticks * tb.numer / tb.denom);
}

static uint64_t ns_to_ticks(mach_timebase_info_data_t tb, uint64_t ns) {
    return (uint64_t)(((__uint128_t)ns * tb.denom + tb.numer - 1) / tb.numer);
}

/* The counter also sampled inside the streaming kernels in diagnostic mode. */
static uint64_t placement_counter(void) {
    uint64_t counter;
    __asm__ volatile("isb\n\tmrs %0, CNTVCT_EL0" : "=r"(counter) :: "memory");
    return counter;
}

static uint64_t placement_counter_frequency(void) {
    uint64_t frequency;
    __asm__ volatile("mrs %0, CNTFRQ_EL0" : "=r"(frequency));
    return frequency;
}

/* Elevate the coordinator to unprivileged real-time constraints to eliminate
 * macOS default 10 ms mach_wait_until() timer coalescing and priority inversion
 * under 18 saturated USER_INTERACTIVE worker threads. */
static kern_return_t enable_realtime_coordinator(mach_timebase_info_data_t tb) {
    uint64_t comp = ns_to_ticks(tb, 200000);  /* 200 us */
    uint64_t cons = ns_to_ticks(tb, 1000000); /* 1 ms */
    if (comp > UINT32_MAX || cons > UINT32_MAX) return KERN_INVALID_ARGUMENT;
    thread_time_constraint_policy_data_t policy;
    policy.period = 0; /* aperiodic */
    policy.computation = (uint32_t)comp;
    policy.constraint = (uint32_t)cons;
    policy.preemptible = 1;
    return thread_policy_set(pthread_mach_thread_np(pthread_self()),
                             THREAD_TIME_CONSTRAINT_POLICY,
                             (thread_policy_t)&policy, THREAD_TIME_CONSTRAINT_POLICY_COUNT);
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

static unsigned probe_placement(const bench_case_t *c, unsigned budget) {
    unsigned char seen[TPIDR_CPU_IDS] = {0};
    unsigned distinct = 0, clusters = 0;
    for (int i = 0; i < c->n; ++i) {
        unsigned cpu, cluster;
        if (!decode_placement(c->workers[i].initial_placement, budget, &cpu, &cluster)) return 0;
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

static void sample_self_election(worker_t *w, uint64_t entry, uint64_t *next_counter) {
    struct placement_trace *trace = w->trace;
    if (trace->count >= PLACEMENT_MAX_SAMPLES) return;
    uint64_t counter = placement_counter();
    if (counter < *next_counter || counter < trace->clock->start_counter) return;
    if (read_placement() != entry ||
        atomic_load_explicit(w->phase, memory_order_acquire) != PHASE_MEASURING) return;
    uint64_t ticks_per_ms = trace->clock->ticks_per_ms;
    uint64_t bucket = (counter - trace->clock->start_counter) / ticks_per_ms;
    trace->samples[trace->count++] = (struct placement_sample){bucket, counter, entry};
    *next_counter = trace->clock->start_counter + (bucket + 1) * ticks_per_ms;
}

static void self_elect_worker(worker_t *w) {
    self_election_t *election = w->election;
    w->initial_placement = read_placement();
    atomic_store_explicit(&w->startup, WORKER_READY, memory_order_release);
    while (!atomic_load_explicit(&election->ready, memory_order_acquire)) {
        if (atomic_load_explicit(w->phase, memory_order_acquire) == PHASE_STOPPED) return;
        sched_yield();
    }

    double sink = 0.0;
    int held = -1;
    uint64_t next_sample = 0;
    void (*sme_chunk)(uint64_t) = w->fp32 ? sme_fmopa_f32_chunk : sme_fmopa_f64_chunk;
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
        const uint64_t sme_warm = w->sme_inner >= 4 ? w->sme_inner / 4 : 1;
        const uint64_t neon_warm = w->neon_inner >= 4 ? w->neon_inner / 4 : 1;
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
            if (w->trace) sample_self_election(w, raw, &next_sample);
        } else {
            ++w->self_neon_chunks;
        }
    }
    drop_slot(election, &held);
    w->sink = sink;
    w->chunks = w->self_sme_chunks + w->self_neon_chunks;
}

static void *worker_entry(void *arg) {
    worker_t *w = arg;
    int rc = pthread_set_qos_class_self_np(w->qos, 0);
#ifdef BENCH_TESTING
    if (inject("qos")) rc = EPERM;
#endif
    if (rc) {
        atomic_store_explicit(&w->startup, rc, memory_order_release);
        return NULL;
    }
#ifdef BENCH_TESTING
    if (inject("delayed-ready") || inject("ready-timeout")) {
        mach_timebase_info_data_t tb;
        mach_timebase_info(&tb);
        mach_wait_until(mach_absolute_time() + ns_to_ticks(tb, 160 * NS_PER_MS));
    }
#endif
    const bool fp32_local = w->fp32;
    _Atomic int *const phase_ptr = w->phase;
    if (w->election) {
        self_elect_worker(w);
    } else if (w->sme) {
        w->chunks = fp32_local ? sme_fmopa_f32_loop(phase_ptr, &w->startup, w->sme_inner, w->trace)
                               : sme_fmopa_f64_loop(phase_ptr, &w->startup, w->sme_inner, w->trace);
    } else if (atomic_load_explicit(phase_ptr, memory_order_acquire) == PHASE_WARMING) {
        /* Hoist precision dispatch outside the measurement loop and accumulate
         * locally to avoid both the in-loop branch/call penalty on M-core FP64
         * and per-chunk volatile false sharing. */
        double sink_acc = 0.0;
        uint64_t chunks = 0;
        const uint64_t neon_inner = w->neon_inner;
        const uint64_t neon_warm = neon_inner >= 4 ? neon_inner / 4 : 1;
        if (fp32_local) {
            sink_acc += (double)neon_fma20_f32_chunk(neon_warm, 1.0f);
            atomic_store_explicit(&w->startup, WORKER_READY, memory_order_release);
            while (atomic_load_explicit(phase_ptr, memory_order_acquire) == PHASE_WARMING) {
                sink_acc += (double)neon_fma20_f32_chunk(neon_warm, 1.0f);
            }
            while (atomic_load_explicit(phase_ptr, memory_order_acquire) == PHASE_MEASURING) {
                sink_acc += (double)neon_fma20_f32_chunk(neon_inner, 1.0f);
#ifdef BENCH_TESTING
                if (inject("cross-stop")) {
                    while (atomic_load_explicit(phase_ptr, memory_order_acquire) == PHASE_MEASURING) {
                        sched_yield();
                    }
                    fprintf(stderr, "test hook crossed the stop boundary\n");
                }
#endif
                if (atomic_load_explicit(phase_ptr, memory_order_acquire) != PHASE_MEASURING) break;
                ++chunks;
            }
        } else {
            sink_acc += neon_fma20_f64_chunk(neon_warm, 1.0);
            atomic_store_explicit(&w->startup, WORKER_READY, memory_order_release);
            while (atomic_load_explicit(phase_ptr, memory_order_acquire) == PHASE_WARMING) {
                sink_acc += neon_fma20_f64_chunk(neon_warm, 1.0);
            }
            while (atomic_load_explicit(phase_ptr, memory_order_acquire) == PHASE_MEASURING) {
                sink_acc += neon_fma20_f64_chunk(neon_inner, 1.0);
#ifdef BENCH_TESTING
                if (inject("cross-stop")) {
                    while (atomic_load_explicit(phase_ptr, memory_order_acquire) == PHASE_MEASURING) {
                        sched_yield();
                    }
                    fprintf(stderr, "test hook crossed the stop boundary\n");
                }
#endif
                if (atomic_load_explicit(phase_ptr, memory_order_acquire) != PHASE_MEASURING) break;
                ++chunks;
            }
        }
        w->sink = sink_acc;
        w->chunks = chunks;
    }
#ifdef BENCH_TESTING
    if (inject("after-stop")) {
        mach_timebase_info_data_t tb;
        mach_timebase_info(&tb);
        mach_wait_until(mach_absolute_time() + ns_to_ticks(tb, 220 * NS_PER_MS));
    }
#endif
    return NULL;
}

static bool wait_ready(const bench_case_t *c, mach_timebase_info_data_t tb, uint64_t started) {
    uint64_t timeout_ns = 5000 * NS_PER_MS;
#ifdef BENCH_TESTING
    if (inject("ready-timeout")) timeout_ns = 60 * NS_PER_MS;
#endif
    const uint64_t deadline = started + ns_to_ticks(tb, timeout_ns);
    const uint64_t poll_ticks = ns_to_ticks(tb, NS_PER_MS / 4);
    for (;;) {
        int ready = 0;
        for (int i = 0; i < c->n; ++i) {
            int status = atomic_load_explicit(&c->workers[i].startup, memory_order_acquire);
            if (status > 0) {
                fprintf(stderr, "%s worker %d: pthread_set_qos_class_self_np: %s\n",
                        c->id, i, strerror(status));
                return false;
            }
            if (status == WORKER_READY) ++ready;
        }
        if (ready == c->n) return true;
        uint64_t now = mach_absolute_time();
        if (now >= deadline) {
            fprintf(stderr, "%s: worker readiness timed out (%d/%d ready)\n", c->id, ready, c->n);
            return false;
        }
        uint64_t next_poll = now + poll_ticks;
        if (mach_wait_until(next_poll < deadline ? next_poll : deadline) != KERN_SUCCESS) {
            fprintf(stderr, "%s: mach_wait_until failed waiting for readiness\n", c->id);
            return false;
        }
    }
}

static bool measure_window(bench_case_t *c, _Atomic int *phase, mach_timebase_info_data_t tb,
                           uint64_t warm_start, unsigned warm_ms, unsigned meas_ms, bool diagnose) {
    if (mach_wait_until(warm_start + ns_to_ticks(tb, warm_ms * NS_PER_MS)) != KERN_SUCCESS) {
        fprintf(stderr, "%s: mach_wait_until failed during warmup\n", c->id);
        return false;
    }
    uint64_t start_before = mach_absolute_time();
    if (diagnose) c->placement_clock.start_counter = placement_counter();
    atomic_store_explicit(phase, PHASE_MEASURING, memory_order_release);
    uint64_t start_after = mach_absolute_time();
    uint64_t start = start_before + (start_after - start_before) / 2;
    kern_return_t rc = mach_wait_until(start + ns_to_ticks(tb, meas_ms * NS_PER_MS));
    uint64_t stop_before = mach_absolute_time();
#ifdef BENCH_TESTING
    if (inject("publication-delay")) {
        mach_wait_until(stop_before + ns_to_ticks(tb, 15 * NS_PER_MS));
    }
#endif
    atomic_store_explicit(phase, PHASE_STOPPED, memory_order_release);
    if (diagnose) {
        /* Guarantee PHASE_STOPPED is visible across Inner Shareable clusters and wait
         * for CNTVCT_EL0 (read dynamically via CNTFRQ_EL0: 1 GHz / 1 ns per tick on
         * Apple M5 Pro; 24 MHz on earlier Apple Silicon) to advance strictly past the
         * visibility tick so no worker can record sample->counter == stop_counter. */
        __asm__ volatile("dsb ish" ::: "memory");
        uint64_t visible = placement_counter();
        uint64_t stop_cnt;
        do {
            stop_cnt = placement_counter();
        } while (stop_cnt == visible);
        c->stop_counter = stop_cnt;
    }
    uint64_t stop_after = mach_absolute_time();
    uint64_t stop = stop_before + (stop_after - stop_before) / 2;
    c->window_ns = ticks_to_ns(tb, stop - start);
    c->warmup_ns = ticks_to_ns(tb, start - warm_start);
    c->start_bracket_ns = ticks_to_ns(tb, start_after - start_before);
    c->stop_bracket_ns = ticks_to_ns(tb, stop_after - stop_before);
    if (rc != KERN_SUCCESS || c->window_ns == 0) {
        fprintf(stderr, "%s: measurement window failed (mach_wait_until status %d)\n", c->id, rc);
        return false;
    }
    /* Reject a phase transition whose position is uncertain by over 1% of the
     * target. Ordinary wakeup overruns still belong to the observed window. */
    if (c->start_bracket_ns + c->stop_bracket_ns > meas_ms * NS_PER_MS / 100) {
        fprintf(stderr, "%s: measurement phase publication timing was interrupted\n", c->id);
        return false;
    }
    return true;
}

static bool run_case(bench_case_t *c, mach_timebase_info_data_t tb, bool fp32, uint64_t svl,
                     unsigned warm_ms, unsigned meas_ms, bool diagnose) {
    if (diagnose) {
        /* CNTVCT_EL0 and mach_absolute_time() can advance at different rates. */
        uint64_t hz = placement_counter_frequency();
        if (hz < MS_PER_SECOND || hz > UINT32_MAX) {
            fprintf(stderr, "%s: invalid placement counter frequency (%llu Hz)\n",
                    c->id, (unsigned long long)hz);
            return false;
        }
        c->counter_frequency_hz = hz;
        c->placement_clock.ticks_per_ms = (hz + MS_PER_SECOND - 1) / MS_PER_SECOND;
    }
    _Atomic int phase = PHASE_WARMING;
    self_election_t election = {.cpu_budget = c->n > 64 ? (unsigned)c->n : 64};
    if (c->self_elect) {
        atomic_init(&election.ready, false);
        for (int i = 0; i < MAX_CLUSTERS; ++i) atomic_init(&election.slots[i].busy, 0);
    }
    size_t workers_bytes = (size_t)c->n * sizeof(*c->workers);
    c->workers = aligned_alloc(128, workers_bytes);
    if (c->workers) memset(c->workers, 0, workers_bytes);
    pthread_t *threads = calloc((size_t)c->n, sizeof(*threads));
    if (!c->workers || !threads) {
        fprintf(stderr, "%s: unable to allocate worker state\n", c->id);
        free(threads);
        return false;
    }
    uint64_t startup_begin = mach_absolute_time();
    int created = 0;
    for (; created < c->n; ++created) {
        worker_t *w = &c->workers[created];
        atomic_init(&w->startup, STARTING);
        w->phase = &phase;
        w->fp32 = fp32;
        w->sme = created < c->n_sme;
        if (c->qos_tiered) {
            bool is_tier0;
            if (c->self_elect) {
                is_tier0 = created < c->tier0_workers;
            } else if (w->sme) {
                is_tier0 = created < c->tier0_sme;
            } else {
                is_tier0 = (created - c->n_sme) < c->tier0_neon;
            }
            w->qos = is_tier0 ? c->qos : c->tier1_qos;
        } else {
            w->qos = created >= c->n - c->n_background ? QOS_CLASS_BACKGROUND : c->qos;
        }
        w->election = c->self_elect ? &election : NULL;
        w->sme_inner = c->sme_inner;
        w->neon_inner = c->neon_inner;
        if (diagnose && (w->sme || w->election)) {
            w->trace = calloc(1, sizeof(*w->trace));
            if (!w->trace) {
                fprintf(stderr, "%s worker %d: unable to allocate placement samples\n",
                        c->id, created);
                break;
            }
            w->trace->clock = &c->placement_clock;
        }
        pthread_attr_t attr;
        pthread_attr_t *attr_ptr = NULL;
        const char *create_step = "pthread_create";
        int rc = 0;
        if (c->qos_tiered) {
            rc = pthread_attr_init(&attr);
            if (rc) {
                create_step = "pthread_attr_init";
            } else {
                attr_ptr = &attr;
                rc = pthread_attr_set_qos_class_np(&attr, w->qos, 0);
                if (rc) create_step = "pthread_attr_set_qos_class_np";
            }
        }
        if (!rc) {
#ifdef BENCH_TESTING
            if (created == 1 && inject("create")) rc = EAGAIN;
            else
#endif
            rc = pthread_create(&threads[created], attr_ptr, worker_entry, w);
        }
        if (attr_ptr) pthread_attr_destroy(attr_ptr);
        if (rc) {
            fprintf(stderr, "%s worker %d: %s: %s\n", c->id, created, create_step, strerror(rc));
            break;
        }
    }

    bool ok = false;
    if (created == c->n && wait_ready(c, tb, startup_begin)) {
        uint64_t warm_start = mach_absolute_time();
        c->readiness_ns = ticks_to_ns(tb, warm_start - startup_begin);
        if (c->self_elect) {
            c->detected_clusters = probe_placement(c, election.cpu_budget);
            if (c->detected_clusters == 0) {
                fprintf(stderr, "%s: Darwin cluster placement probe failed\n", c->id);
            } else {
                atomic_store_explicit(&election.ready, true, memory_order_release);
            }
        }
        if (!c->self_elect || c->detected_clusters > 0) {
            ok = measure_window(c, &phase, tb, warm_start, warm_ms, meas_ms, diagnose);
        }
    }
    if (!ok) atomic_store_explicit(&phase, PHASE_STOPPED, memory_order_release);
    bool join_failed = false;
    for (int i = 0; i < created; ++i) {
        int rc = pthread_join(threads[i], NULL);
#ifdef BENCH_TESTING
        if (!rc && inject("join")) rc = EINVAL;
#endif
        if (rc) {
            fprintf(stderr, "%s worker %d: pthread_join: %s\n", c->id, i, strerror(rc));
            join_failed = true;
        }
    }
    /* A failed join leaves the worker's access to this stack frame unaccounted for. */
    if (join_failed) exit(EXIT_FAILURE);
    free(threads);
    if (!ok) return false;

    if (diagnose) {
        uint64_t start = c->placement_clock.start_counter;
        if (c->stop_counter <= start) {
            fprintf(stderr, "%s: placement counter did not advance\n", c->id);
            return false;
        }
        __uint128_t elapsed_ns = (__uint128_t)(c->stop_counter - start) * NS_PER_SECOND /
                                 c->counter_frequency_hz;
        if (elapsed_ns > UINT64_MAX) {
            fprintf(stderr, "%s: placement counter duration exceeds uint64_t\n", c->id);
            return false;
        }
        c->counter_window_ns = (uint64_t)elapsed_ns;
        uint64_t delta = c->counter_window_ns > c->window_ns
                        ? c->counter_window_ns - c->window_ns : c->window_ns - c->counter_window_ns;
        if (delta > 5 * NS_PER_MS) {
            fprintf(stderr, "%s: placement counter and measurement window disagree "
                    "(%llu ns at %llu Hz and %llu ns Mach time)\n", c->id,
                    (unsigned long long)c->counter_window_ns,
                    (unsigned long long)c->counter_frequency_hz,
                    (unsigned long long)c->window_ns);
            return false;
        }
    }

    const uint64_t lanes = svl / (fp32 ? 4 : 8);
    const uint64_t sme_chunk_flops = c->sme_inner * (fp32 ? 4 : 8) * 2 * lanes * lanes;
    const uint64_t neon_chunk_flops = c->neon_inner * (uint64_t)NEON_ACCUMULATORS * (fp32 ? 8 : 4);
    for (int i = 0; i < c->n; ++i) {
        worker_t *w = &c->workers[i];
        if (c->self_elect) {
            if (w->invalid_placements) {
                fprintf(stderr, "%s worker %d: unsupported Darwin placement encoding\n", c->id, i);
                return false;
            }
            uint64_t sme_flops = w->self_sme_chunks * sme_chunk_flops;
            uint64_t neon_flops = w->self_neon_chunks * neon_chunk_flops;
            w->flops = sme_flops + neon_flops;
            c->sme_flops += sme_flops;
            c->neon_flops += neon_flops;
        } else if (w->sme) {
            w->flops = w->chunks * sme_chunk_flops;
            c->sme_flops += w->flops;
        } else {
            w->flops = w->chunks * neon_chunk_flops;
            c->neon_flops += w->flops;
        }
    }
    return true;
}

static void set_case(bench_case_t *c, const char *id, int n, int n_sme, qos_class_t qos, int bg) {
    memset(c, 0, sizeof(*c));
    snprintf(c->id, sizeof(c->id), "%s", id);
    c->n = n;
    c->n_sme = n_sme;
    c->qos = qos;
    c->n_background = bg;
}

static bool parse_case(bench_case_t *c, const char *id, int ncpu, int p0) {
    const qos_class_t ui = QOS_CLASS_USER_INTERACTIVE;
    if (strcmp(id, "hybrid-self-elect") == 0) {
        if (ncpu < 2) return false;
        set_case(c, id, ncpu, 0, ui, 0);
        c->self_elect = true;
        snprintf(c->name, sizeof(c->name), "%d self-electing SME/NEON (UI)", ncpu);
        return true;
    }
    if (strcmp(id, "hybrid-self-elect-qos") == 0) {
        if (ncpu < 2) return false;
        int tier0_cpus = (p0 > 0 && p0 < ncpu) ? p0 : ncpu;
        set_case(c, id, ncpu, 0, ui, 0);
        c->self_elect = true;
        c->qos_tiered = true;
        c->tier0_workers = tier0_cpus;
        c->tier1_qos = QOS_CLASS_DEFAULT;
        snprintf(c->name, sizeof(c->name), "%d self-elect (%d UI + %d DF)",
                 ncpu, tier0_cpus, ncpu - tier0_cpus);
        return true;
    }
    if (strcmp(id, "sme-utility-1") == 0) {
        set_case(c, id, 1, 1, QOS_CLASS_UTILITY, 0);
        snprintf(c->name, sizeof(c->name), "SME 1x Utility");
        return true;
    }
    if (strcmp(id, "sme-background-1") == 0) {
        set_case(c, id, 1, 1, QOS_CLASS_BACKGROUND, 0);
        snprintf(c->name, sizeof(c->name), "SME 1x Background");
        return true;
    }
    if (strcmp(id, "sme-ui1-bg1") == 0 || strcmp(id, "sme-ui1-bg2") == 0) {
        int bg = id[strlen(id) - 1] - '0';
        if (ncpu < 1 + bg) return false;
        set_case(c, id, 1 + bg, 1 + bg, ui, bg);
        snprintf(c->name, sizeof(c->name), "SME 1x UI + %dx BG", bg);
        return true;
    }

    const struct {
        const char *prefix;
        const char *tag;
        qos_class_t tier0_qos;
        qos_class_t tier1_qos;
    } qos_hybrid[] = {
        {"hybrid-qos-in-df-", "IN/DF", QOS_CLASS_USER_INITIATED, QOS_CLASS_DEFAULT},
        {"hybrid-qos-ui-df-", "UI/DF", QOS_CLASS_USER_INTERACTIVE, QOS_CLASS_DEFAULT},
        {"hybrid-qos-in-ut-", "IN/UT", QOS_CLASS_USER_INITIATED, QOS_CLASS_UTILITY},
    };
    for (size_t i = 0; i < sizeof(qos_hybrid) / sizeof(qos_hybrid[0]); ++i) {
        size_t len = strlen(qos_hybrid[i].prefix);
        if (strncmp(id, qos_hybrid[i].prefix, len) != 0) continue;
        if (id[len] < '1' || id[len] > '9') return false;
        char *end = NULL;
        errno = 0;
        long count = strtol(id + len, &end, 10);
        if (errno || !end || *end || count < 2 || count >= ncpu) return false;
        int k = (int)count;
        int tier0_cpus = (p0 > 0 && p0 < ncpu) ? p0 : ncpu;
        int tier1_cpus = ncpu - tier0_cpus;
        int tier1_sme = (k - 1 <= tier1_cpus) ? (k - 1) : tier1_cpus;
        int tier0_sme = k - tier1_sme;
        int tier0_neon = tier0_cpus - tier0_sme;
        set_case(c, id, ncpu, k, qos_hybrid[i].tier0_qos, 0);
        c->qos_tiered = true;
        c->tier0_sme = tier0_sme;
        c->tier0_neon = tier0_neon;
        c->tier1_qos = qos_hybrid[i].tier1_qos;
        snprintf(c->name, sizeof(c->name), "%d+%d SME, %d+%d NEON (%s)",
                 tier0_sme, tier1_sme, tier0_neon, tier1_cpus - tier1_sme, qos_hybrid[i].tag);
        return true;
    }

    const char *prefixes[] = {"neon-ui-", "sme-ui-", "hybrid-sme-"};
    for (size_t i = 0; i < sizeof(prefixes) / sizeof(prefixes[0]); ++i) {
        size_t len = strlen(prefixes[i]);
        if (strncmp(id, prefixes[i], len) != 0) continue;
        if (id[len] < '1' || id[len] > '9') return false;
        char *end;
        long count = strtol(id + len, &end, 10);
        if (*end || count > ncpu || (i == 2 && count == ncpu)) return false;
        int n = (int)count;
        set_case(c, id, i == 2 ? ncpu : n, i == 0 ? 0 : n, ui, 0);
        if (i == 0) snprintf(c->name, sizeof(c->name), "NEON %dx all UI", n);
        if (i == 1) snprintf(c->name, sizeof(c->name), "SME %dx all UI", n);
        if (i == 2) snprintf(c->name, sizeof(c->name), "%dx SME + %dx NEON (UI)", n, ncpu - n);
        return true;
    }
    return false;
}

static bool add_numbered_case(bench_case_t *c, const char *prefix, int n, int ncpu, int p0) {
    char id[32];
    snprintf(id, sizeof(id), "%s%d", prefix, n);
    return parse_case(c, id, ncpu, p0);
}

static int default_cases(bench_case_t *cases, int ncpu, int p0) {
    int n = 0;
    if (add_numbered_case(&cases[n], "neon-ui-", 1, ncpu, p0)) ++n;
    if (p0 > 1 && p0 < ncpu && add_numbered_case(&cases[n], "neon-ui-", p0, ncpu, p0)) ++n;
    if (ncpu > 1 && add_numbered_case(&cases[n], "neon-ui-", ncpu, ncpu, p0)) ++n;
    if (add_numbered_case(&cases[n], "sme-ui-", 1, ncpu, p0)) ++n;
    if (parse_case(&cases[n], "sme-utility-1", ncpu, p0)) ++n;
    if (parse_case(&cases[n], "sme-background-1", ncpu, p0)) ++n;
    if (ncpu >= 2 && parse_case(&cases[n], "sme-ui1-bg1", ncpu, p0)) ++n;
    if (ncpu >= 3 && parse_case(&cases[n], "sme-ui1-bg2", ncpu, p0)) ++n;
    const int sme_counts[] = {2, 3, 6, 7, 12, 13, 18};
    for (size_t i = 0; i < sizeof(sme_counts) / sizeof(sme_counts[0]); ++i) {
        if (sme_counts[i] <= ncpu && add_numbered_case(&cases[n], "sme-ui-", sme_counts[i], ncpu, p0)) ++n;
    }
    if (ncpu >= 6) {
        if (add_numbered_case(&cases[n], "hybrid-sme-", 1, ncpu, p0)) ++n;
        if (add_numbered_case(&cases[n], "hybrid-sme-", 3, ncpu, p0)) ++n;
        if (add_numbered_case(&cases[n], "hybrid-sme-", 5, ncpu, p0)) ++n;
        if (ncpu > 6 && add_numbered_case(&cases[n], "hybrid-sme-", 6, ncpu, p0)) ++n;
    }
    return n;
}

static double gflops(uint64_t flops, const bench_case_t *c) {
    return (double)flops / (double)c->window_ns;
}

static const char *qos_name(qos_class_t qos) {
    if (qos == QOS_CLASS_BACKGROUND) return "background";
    if (qos == QOS_CLASS_UTILITY) return "utility";
    if (qos == QOS_CLASS_DEFAULT) return "default";
    if (qos == QOS_CLASS_USER_INITIATED) return "user-initiated";
    if (qos == QOS_CLASS_USER_INTERACTIVE) return "user-interactive";
    return "unspecified";
}

static void print_placement_json(const bench_case_t *c) {
    uint64_t start = c->placement_clock.start_counter;
    uint64_t period = c->placement_clock.ticks_per_ms;
    uint64_t buckets = 1 + (c->stop_counter - start - 1) / period;
    printf(",\n      \"placement\": {\"start_counter\": %llu, \"stop_counter\": %llu, "
           "\"counter_frequency_hz\": %llu, \"counter_window_ns\": %llu, "
           "\"counter_ticks_per_ms\": %llu, \"bucket_count\": %llu, \"sample_capacity\": %u, "
           "\"workers\": [\n",
           (unsigned long long)start, (unsigned long long)c->stop_counter,
           (unsigned long long)c->counter_frequency_hz, (unsigned long long)c->counter_window_ns,
           (unsigned long long)period, (unsigned long long)buckets, PLACEMENT_MAX_SAMPLES);
    const int workers = c->self_elect ? c->n : c->n_sme;
    for (int i = 0; i < workers; ++i) {
        const struct placement_trace *trace = c->workers[i].trace;
        printf("        {\"index\": %d, \"samples\": [", i);
        for (uint64_t j = 0; j < trace->count; ++j) {
            const struct placement_sample *sample = &trace->samples[j];
            printf("%s{\"bucket\": %llu, \"counter\": %llu, \"tpidr_el0\": %llu, "
                   "\"cpu\": %u, \"cluster\": %u}", j ? ", " : "",
                   (unsigned long long)sample->bucket, (unsigned long long)sample->counter,
                   (unsigned long long)sample->tpidr_el0, (unsigned)(sample->tpidr_el0 & 0xfff),
                   (unsigned)((sample->tpidr_el0 >> 12) & 0xff));
        }
        printf("]}%s\n", i + 1 < workers ? "," : "");
    }
    printf("      ]}");
}

static void print_case_json(const bench_case_t *c, bool comma, bool diagnose) {
    uint64_t total = c->sme_flops + c->neon_flops;
    printf("    {\"case_id\": \"%s\", \"name\": \"%s\", \"n_threads\": %d, "
           "\"readiness_ns\": %llu, \"warmup_ns\": %llu, \"window_ns\": %llu,\n"
           "      \"start_bracket_ns\": %llu, \"stop_bracket_ns\": %llu,\n"
           "      \"total_flops\": %llu, \"sme_flops\": %llu, \"neon_flops\": %llu, "
           "\"total_gflops\": %.9f, \"sme_gflops\": %.9f, \"neon_gflops\": %.9f,\n"
           "      \"per_thread_gflops\": [",
           c->id, c->name, c->n,
           (unsigned long long)c->readiness_ns, (unsigned long long)c->warmup_ns,
           (unsigned long long)c->window_ns,
           (unsigned long long)c->start_bracket_ns, (unsigned long long)c->stop_bracket_ns,
           (unsigned long long)total,
           (unsigned long long)c->sme_flops, (unsigned long long)c->neon_flops,
           gflops(total, c), gflops(c->sme_flops, c), gflops(c->neon_flops, c));
    for (int i = 0; i < c->n; ++i) printf("%s%.9f", i ? ", " : "", gflops(c->workers[i].flops, c));
    printf("],\n      \"threads\": [\n");
    for (int i = 0; i < c->n; ++i) {
        const worker_t *w = &c->workers[i];
        if (c->self_elect) {
            printf("        {\"index\": %d, \"mode\": \"self-elect\", \"qos\": \"%s\", "
                   "\"sme_chunk_iterations\": %llu, \"neon_chunk_iterations\": %llu, "
                   "\"sme_chunks\": %llu, \"neon_chunks\": %llu, \"migration_releases\": %llu, "
                   "\"startup_placement\": %llu, \"chunks\": %llu, \"flops\": %llu, "
                   "\"gflops\": %.9f}%s\n",
                   i, qos_name(w->qos), (unsigned long long)c->sme_inner,
                   (unsigned long long)c->neon_inner, (unsigned long long)w->self_sme_chunks,
                   (unsigned long long)w->self_neon_chunks, (unsigned long long)w->changed_placements,
                   (unsigned long long)w->initial_placement, (unsigned long long)w->chunks,
                   (unsigned long long)w->flops, gflops(w->flops, c), i + 1 < c->n ? "," : "");
        } else {
            printf("        {\"index\": %d, \"mode\": \"%s\", \"qos\": \"%s\", "
                   "\"chunk_iterations\": %llu, \"chunks\": %llu, \"flops\": %llu, \"gflops\": %.9f}%s\n",
                   i, w->sme ? "sme" : "neon", qos_name(w->qos),
                   (unsigned long long)(w->sme ? c->sme_inner : c->neon_inner),
                   (unsigned long long)w->chunks, (unsigned long long)w->flops, gflops(w->flops, c),
                   i + 1 < c->n ? "," : "");
        }
    }
    printf("      ]");
    if (c->self_elect) printf(", \"startup_detected_clusters\": %u", c->detected_clusters);
    if (diagnose) print_placement_json(c);
    printf("}%s\n", comma ? "," : "");
}

static void print_case_text(const bench_case_t *c, bool diagnose) {
    printf("%-28s total=%7.1f GF/s  (SME=%6.1f, NEON=%6.1f)  [",
           c->name, gflops(c->sme_flops + c->neon_flops, c),
           gflops(c->sme_flops, c), gflops(c->neon_flops, c));
    for (int i = 0; i < c->n && i < 10; ++i) printf("%s%.0f", i ? "," : "", gflops(c->workers[i].flops, c));
    if (c->n > 10) printf(",...");
    printf("]  %.3f ms\n", (double)c->window_ns / NS_PER_MS);
    if (diagnose) {
        for (int i = 0; i < (c->self_elect ? c->n : c->n_sme); ++i) {
            printf("  Placement worker %d: %llu sampled buckets (use --json for the trace)\n",
                   i, (unsigned long long)c->workers[i].trace->count);
        }
    }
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

static void free_cases(bench_case_t *cases, int n_cases) {
    for (int i = 0; i < n_cases; ++i) {
        if (cases[i].workers) {
            for (int j = 0; j < cases[i].n; ++j) free(cases[i].workers[j].trace);
            free(cases[i].workers);
        }
    }
    free(cases);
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

static void usage(const char *program) {
    fprintf(stderr,
            "Usage: %s [--fp32] [--json] [--quick] [--window-ms N] [--case CASE] [--diagnose-placement]\n"
            "          [--sme-inner N] [--neon-inner N]\n"
            "Cases: neon-ui-N, sme-ui-N, sme-utility-1, sme-background-1, sme-ui1-bg1,\n"
            "       sme-ui1-bg2, hybrid-self-elect, hybrid-self-elect-qos,\n"
            "       hybrid-sme-N (1 <= N < hw.ncpu for hybrid; N <= hw.ncpu otherwise),\n"
            "       hybrid-qos-{in-df,ui-df,in-ut}-N (2 <= N < hw.ncpu)\n",
            program);
}

int main(int argc, char **argv) {
#ifdef BENCH_TESTING
    test_fault = getenv("BENCH_TEST_FAULT");
#endif
    bool fp32 = false, json = false, diagnose = false;
    unsigned warm_ms = 80, meas_ms = 250, window_ms_override = 0;
    uint64_t sme_inner_override = 0, neon_inner_override = 0;
    int ncpu = sysctl_int("hw.ncpu");
    int p0 = sysctl_int("hw.perflevel0.physicalcpu");
    int p1 = sysctl_int("hw.perflevel1.physicalcpu");
    if (ncpu < 1) {
        fprintf(stderr, "Unable to read hw.ncpu\n");
        return 1;
    }
#ifdef BENCH_TESTING
    const char *test_p0 = getenv("BENCH_TEST_P0");
    if (test_p0) {
        uint64_t forced_p0 = 0;
        if (parse_u64_range(test_p0, &forced_p0, 0, (uint64_t)ncpu)) {
            p0 = (int)forced_p0;
            p1 = ncpu - p0;
        }
    }
#endif
    bench_case_t *cases = calloc((size_t)argc + 32, sizeof(*cases));
    if (!cases) {
        fprintf(stderr, "Unable to allocate case list\n");
        return 1;
    }
    int status = 1, n_cases = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--fp32") == 0) fp32 = true;
        else if (strcmp(argv[i], "--json") == 0) json = true;
        else if (strcmp(argv[i], "--quick") == 0) { warm_ms = 50; meas_ms = 120; }
        else if (strcmp(argv[i], "--window-ms") == 0 && i + 1 < argc) {
            uint64_t win = 0;
            if (!parse_u64_range(argv[++i], &win, 10, 600000)) {
                fprintf(stderr, "Invalid --window-ms '%s'\n", argv[i]);
                status = 2;
                goto done;
            }
            window_ms_override = (unsigned)win;
        } else if (strcmp(argv[i], "--diagnose-placement") == 0) diagnose = true;
        else if (strcmp(argv[i], "--sme-inner") == 0 && i + 1 < argc) {
            if (!parse_u64_range(argv[++i], &sme_inner_override, 1, UINT64_C(100000000))) {
                fprintf(stderr, "Invalid --sme-inner '%s'\n", argv[i]);
                status = 2;
                goto done;
            }
        } else if (strcmp(argv[i], "--neon-inner") == 0 && i + 1 < argc) {
            if (!parse_u64_range(argv[++i], &neon_inner_override, 1, UINT64_C(100000000))) {
                fprintf(stderr, "Invalid --neon-inner '%s'\n", argv[i]);
                status = 2;
                goto done;
            }
        } else if (strcmp(argv[i], "--case") == 0 && i + 1 < argc) {
            if (!parse_case(&cases[n_cases], argv[++i], ncpu, p0)) {
                fprintf(stderr, "Invalid case '%s' for %d CPUs\n", argv[i], ncpu);
                status = 2;
                goto done;
            }
            ++n_cases;
        } else {
            usage(argv[0]);
            status = 2;
            goto done;
        }
    }
    if (window_ms_override) meas_ms = window_ms_override;
    if (diagnose && (n_cases != 1 || (!cases[0].self_elect && cases[0].n_sme == 0))) {
        fprintf(stderr, "--diagnose-placement requires one explicit case with SME workers\n");
        status = 2;
        goto done;
    }
    if (diagnose && meas_ms > PLACEMENT_MAX_SAMPLES - 64) {
        fprintf(stderr, "--diagnose-placement supports --window-ms up to %u ms\n",
                (unsigned)(PLACEMENT_MAX_SAMPLES - 64));
        status = 2;
        goto done;
    }
    if (n_cases == 0) n_cases = default_cases(cases, ncpu, p0);
    bool needs_sme = false;
    for (int i = 0; i < n_cases; ++i) {
        cases[i].sme_inner = sme_inner_override ? sme_inner_override
                                                : (cases[i].self_elect ? SME_SELF_INNER : SME_INNER);
        cases[i].neon_inner = neon_inner_override ? neon_inner_override
                                                  : (cases[i].self_elect ? NEON_SELF_INNER : NEON_INNER);
        needs_sme |= cases[i].self_elect || cases[i].n_sme != 0;
    }

    char brand[128] = "unknown";
    size_t brand_size = sizeof(brand);
    if (sysctlbyname("machdep.cpu.brand_string", brand, &brand_size, NULL, 0) != 0) {
        snprintf(brand, sizeof(brand), "unknown");
    }
    brand[sizeof(brand) - 1] = '\0';
    int has_sme = sysctl_int("hw.optional.arm.FEAT_SME");
    int has_sme2 = sysctl_int("hw.optional.arm.FEAT_SME2");
    int has_f64 = sysctl_int("hw.optional.arm.FEAT_SME_F64F64");
    uint64_t svl = 0;
    if (needs_sme) {
        if (!has_sme) {
            fprintf(stderr, "CPU '%s' does not expose FEAT_SME\n", brand);
            goto done;
        }
        if (!fp32 && !has_f64) {
            fprintf(stderr, "CPU '%s' does not expose FEAT_SME_F64F64 (try --fp32)\n", brand);
            goto done;
        }
        svl = sme_read_svl_bytes();
        if (svl < 16 || svl > 256 || svl % 16 != 0) {
            fprintf(stderr, "Invalid streaming vector length: %llu bytes\n", (unsigned long long)svl);
            goto done;
        }
    }
    mach_timebase_info_data_t tb;
    if (mach_timebase_info(&tb) != KERN_SUCCESS || tb.numer == 0 || tb.denom == 0) {
        fprintf(stderr, "Unable to read the monotonic timebase\n");
        goto done;
    }
    kern_return_t rt_policy_status = enable_realtime_coordinator(tb);

    for (int i = 0; i < n_cases; ++i) {
        if (!run_case(&cases[i], tb, fp32, svl, warm_ms, meas_ms, diagnose)) goto done;
    }
    const char *dtype = fp32 ? "FP32" : "FP64";
    if (json) {
        printf("{\n  \"cpu_brand\": ");
        print_json_string(brand);
        printf(",\n  \"ncpu\": %d,\n  \"perflevel0_cpus\": %d,\n  \"perflevel1_cpus\": %d,\n"
               "  \"feat_sme\": %d,\n  \"feat_sme2\": %d,\n  \"feat_sme_f64f64\": %d,\n"
               "  \"svl_bytes\": %llu,\n  \"neon_accumulators\": %d,\n  \"dtype\": \"%s\",\n  \"window_ms\": %u,\n"
               "  \"warmup_ms\": %u,\n  \"diagnose_placement\": %s,\n"
               "  \"coordinator_rt_policy_status\": %d,\n  \"coordinator_rt_policy_applied\": %s,\n"
               "  \"results\": [\n",
               ncpu, p0, p1, has_sme, has_sme2, has_f64, (unsigned long long)svl, NEON_ACCUMULATORS, dtype,
               meas_ms, warm_ms, diagnose ? "true" : "false",
               (int)rt_policy_status, rt_policy_status == KERN_SUCCESS ? "true" : "false");
        for (int i = 0; i < n_cases; ++i) print_case_json(&cases[i], i + 1 < n_cases, diagnose);
        printf("  ]\n}\n");
    } else {
        printf("=== Apple Silicon SME & NEON Cluster Microbenchmark (%s) ===\n", dtype);
        printf("CPU: %s | ncpu=%d (perflevel0=%d, perflevel1=%d) | SVL=%llu B (%llu-bit) | SME=%d SME2=%d F64=%d\n\n",
               brand, ncpu, p0, p1, (unsigned long long)svl, (unsigned long long)(svl * 8),
               has_sme, has_sme2, has_f64);
        for (int i = 0; i < n_cases; ++i) print_case_text(&cases[i], diagnose);
    }
    status = 0;
done:
    free_cases(cases, n_cases);
    return status;
}
