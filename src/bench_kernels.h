#ifndef BENCH_KERNELS_H
#define BENCH_KERNELS_H

#define PLACEMENT_MAX_SAMPLES 4096
#define PLACEMENT_CLOCK_OFFSET 0
#define PLACEMENT_COUNT_OFFSET 8
#define PLACEMENT_SAMPLES_OFFSET 16
#define PLACEMENT_START_OFFSET 0
#define PLACEMENT_PERIOD_OFFSET 8
#define PLACEMENT_SAMPLE_SIZE 24

#define WORKER_READY (-1)
#define PHASE_WARMING 0
#define PHASE_MEASURING 1
#define PHASE_STOPPED 2

#ifndef __ASSEMBLER__
#include <stddef.h>
#include <stdatomic.h>
#include <stdint.h>

struct placement_clock {
    uint64_t start_counter;
    uint64_t ticks_per_ms;
};

struct placement_sample {
    uint64_t bucket;
    uint64_t counter;
    uint64_t tpidr_el0;
};

struct placement_trace {
    const struct placement_clock *clock;
    uint64_t count;
    struct placement_sample samples[PLACEMENT_MAX_SAMPLES];
};

_Static_assert(ATOMIC_INT_LOCK_FREE == 2 && sizeof(_Atomic int) == 4,
               "SME loops use 32-bit atomic loads and stores");
_Static_assert(offsetof(struct placement_clock, start_counter) == PLACEMENT_START_OFFSET &&
               offsetof(struct placement_clock, ticks_per_ms) == PLACEMENT_PERIOD_OFFSET &&
               offsetof(struct placement_trace, clock) == PLACEMENT_CLOCK_OFFSET &&
               offsetof(struct placement_trace, count) == PLACEMENT_COUNT_OFFSET &&
               offsetof(struct placement_trace, samples) == PLACEMENT_SAMPLES_OFFSET &&
               sizeof(struct placement_sample) == PLACEMENT_SAMPLE_SIZE,
               "placement layout shared with sme_kernels.S");

#define NEON_ACCUMULATORS 20

uint64_t sme_read_svl_bytes(void);
uint64_t sme_fmopa_f64_loop(_Atomic int *phase, _Atomic int *ready, uint64_t inner_iters,
                           struct placement_trace *trace);
uint64_t sme_fmopa_f32_loop(_Atomic int *phase, _Atomic int *ready, uint64_t inner_iters,
                           struct placement_trace *trace);
void sme_fmopa_f64_chunk(uint64_t iters);
void sme_fmopa_f32_chunk(uint64_t iters);
double neon_fma20_f64_chunk(uint64_t iters, double seed);
float neon_fma20_f32_chunk(uint64_t iters, float seed);
#endif

#endif
