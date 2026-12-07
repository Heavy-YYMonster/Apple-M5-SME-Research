#include "../src/bench_kernels.h"
#include "../src/controls_kernels.h"

#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include <time.h>

typedef uint64_t (*kernel_fn)(_Atomic int *, _Atomic int *, uint64_t, struct placement_trace *);

struct za_save_block {
    void *buffer;
    uint16_t slices;
    uint8_t reserved[6];
};

_Static_assert(sizeof(struct za_save_block) == 16, "AAPCS64 TPIDR2 block");

extern int probe_sme_abi(kernel_fn kernel, _Atomic int *phase, _Atomic int *ready,
                         uint64_t inner_iters, struct za_save_block *block);

extern int probe_sme_chunk_abi(void (*kernel)(uint64_t), uint64_t inner_iters,
                               struct za_save_block *block);

static bool test_sme_chunk(void (*kernel)(uint64_t), uint64_t svl, uint64_t iters) {
    struct za_save_block block = {.buffer = calloc((size_t)svl, (size_t)svl), .slices = (uint16_t)svl};
    if (!block.buffer) return false;
    const int status = probe_sme_chunk_abi(kernel, iters, &block);
    const unsigned char *bytes = block.buffer;
    bool valid = status == 0;
    for (uint64_t i = 0; i < svl; ++i) valid &= bytes[i] == (iters ? 0x5a : 0);
    free(block.buffer);
    if (!valid) fprintf(stderr, "standalone SME ABI test failed (%d)\n", status);
    return valid;
}

struct probe_context {
    kernel_fn kernel;
    _Atomic int phase;
    _Atomic int ready;
    uint64_t inner_iters;
    struct za_save_block block;
    int rc;
};

static void *call_probe(void *arg) {
    struct probe_context *ctx = arg;
    ctx->rc = probe_sme_abi(ctx->kernel, &ctx->phase, &ctx->ready, ctx->inner_iters, &ctx->block);
    return NULL;
}

static bool test_sme(kernel_fn kernel, const char *name, uint64_t svl, uint64_t inner_iters) {
    struct probe_context ctx = {
        .kernel = kernel,
        .phase = PHASE_WARMING,
        .ready = 0,
        .inner_iters = inner_iters,
        .block = {.buffer = calloc((size_t)svl, (size_t)svl), .slices = (uint16_t)svl},
    };
    if (!ctx.block.buffer) return false;

    bool ready = false;
    if (inner_iters == 0) {
        call_probe(&ctx);
    } else {
        pthread_t thread;
        int rc = pthread_create(&thread, NULL, call_probe, &ctx);
        if (rc) {
            fprintf(stderr, "%s ABI test pthread_create: %s\n", name, strerror(rc));
            free(ctx.block.buffer);
            return false;
        }
        const struct timespec pause = {.tv_nsec = 1000000};
        for (int i = 0; i < 1000; ++i) {
            if (atomic_load_explicit(&ctx.ready, memory_order_acquire) == WORKER_READY) {
                ready = true;
                break;
            }
            nanosleep(&pause, NULL);
        }
        atomic_store_explicit(&ctx.phase, PHASE_STOPPED, memory_order_release);
        rc = pthread_join(thread, NULL);
        if (rc) {
            fprintf(stderr, "%s ABI test pthread_join: %s\n", name, strerror(rc));
            exit(EXIT_FAILURE);
        }
    }

    const unsigned char *buffer = ctx.block.buffer;
    const unsigned char first_slice = inner_iters == 0 ? 0 : 0x5a;
    bool saved = true;
    for (uint64_t i = 0; i < svl; ++i) saved &= buffer[i] == first_slice;
    free(ctx.block.buffer);
    if (ctx.rc || !saved || (inner_iters != 0 && !ready) ||
        (inner_iters == 0 && atomic_load_explicit(&ctx.ready, memory_order_relaxed) != 0)) {
        fprintf(stderr, "%s ABI test failed (iterations %llu, probe code %d, ready %d, saved %d)\n",
                name, (unsigned long long)inner_iters, ctx.rc, ready, saved);
        return false;
    }
    return true;
}

static bool has_feature(const char *sysctl_name) {
    int flag = 0;
    size_t len = sizeof(flag);
    return sysctlbyname(sysctl_name, &flag, &len, NULL, 0) == 0 && flag;
}

int main(void) {
    /* Zero iterations verifies all 20 accumulators are seeded and reduced:
     * 2 lanes * sum(1..20) = 420.0 (FP64), 4 lanes * sum(1..20) = 840.0 (FP32). */
    double fp64_zero = neon_fma20_f64_chunk(0, 1.0);
    float fp32_zero = neon_fma20_f32_chunk(0, 1.0f);
    double fp64_warm = neon_fma20_f64_chunk(25000, 1.0);
    float fp32_warm = neon_fma20_f32_chunk(25000, 1.0f);
    double fp64 = neon_fma20_f64_chunk(100000, 1.0);
    float fp32 = neon_fma20_f32_chunk(100000, 1.0f);
    if (fp64_zero != 420.0 || fp32_zero != 840.0f ||
        !isfinite(fp64_warm) || !isfinite(fp32_warm) || fp64_warm <= fp64_zero || fp32_warm <= fp32_zero ||
        !isfinite(fp64) || !isfinite(fp32) || fp64 <= fp64_warm || fp32 <= fp32_warm) {
        fprintf(stderr, "NEON bounded chunk test failed\n");
        return 1;
    }
    puts("NEON bounded chunk test passed");

    /* Verify add_chain64_loop zero-iteration and pre-stopped early-exit contracts. */
    _Atomic int add_phase = PHASE_WARMING;
    _Atomic int add_ready = 0;
    if (add_chain64_loop(&add_phase, &add_ready, 0, NULL) != 0 ||
        atomic_load_explicit(&add_ready, memory_order_relaxed) != 0) {
        fprintf(stderr, "ADD-chain zero-iteration test failed\n");
        return 1;
    }
    atomic_store_explicit(&add_phase, PHASE_STOPPED, memory_order_relaxed);
    if (add_chain64_loop(&add_phase, &add_ready, 16, NULL) != 0 ||
        atomic_load_explicit(&add_ready, memory_order_relaxed) != 0) {
        fprintf(stderr, "ADD-chain pre-stopped test failed\n");
        return 1;
    }
    puts("ADD-chain contract tests passed");

    if (!has_feature("hw.optional.arm.FEAT_SME")) {
        puts("SME ABI tests skipped (FEAT_SME unavailable)");
        return 0;
    }
    const uint64_t svl = sme_read_svl_bytes();
    /* inner_iters = 1 exercises the warmup clamp (1 >> 2 == 0 -> 1). */
    const struct { kernel_fn fn; const char *name; } f32_kernels[] = {
        {sme_fmopa_f32_loop, "FP32"},
        {(kernel_fn)(void (*)(void))sme_fmopa_f32_t1_loop, "FP32-T1"},
        {(kernel_fn)(void (*)(void))sme_fmopa_f32_t2_loop, "FP32-T2"},
        {(kernel_fn)(void (*)(void))sme_fmopa_f32_t4_loop, "FP32-T4"},
        {(kernel_fn)(void (*)(void))sme_fmopa_f32_multi_loop, "FP32-multi"},
        {(kernel_fn)(void (*)(void))sme_fmopa_f32_live_loop, "FP32-live"},
    };
    for (size_t i = 0; i < sizeof(f32_kernels) / sizeof(f32_kernels[0]); ++i) {
        if (!test_sme(f32_kernels[i].fn, f32_kernels[i].name, svl, 0) ||
            !test_sme(f32_kernels[i].fn, f32_kernels[i].name, svl, 1) ||
            !test_sme(f32_kernels[i].fn, f32_kernels[i].name, svl, 64)) return 1;
    }
    if (!test_sme_chunk(sme_fmopa_f32_chunk, svl, 0) ||
        !test_sme_chunk(sme_fmopa_f32_chunk, svl, 16)) return 1;
    puts("SME FP32 ABI, zero-iteration, warmup-clamp, and lazy ZA save tests passed (all kernels)");
    if (has_feature("hw.optional.arm.FEAT_SME_F64F64")) {
        const struct { kernel_fn fn; const char *name; } f64_kernels[] = {
            {sme_fmopa_f64_loop, "FP64"},
            {(kernel_fn)(void (*)(void))sme_fmopa_f64_t1_loop, "FP64-T1"},
            {(kernel_fn)(void (*)(void))sme_fmopa_f64_t2_loop, "FP64-T2"},
            {(kernel_fn)(void (*)(void))sme_fmopa_f64_t4_loop, "FP64-T4"},
            {(kernel_fn)(void (*)(void))sme_fmopa_f64_t8_loop, "FP64-T8"},
            {(kernel_fn)(void (*)(void))sme_fmopa_f64_multi_loop, "FP64-multi"},
            {(kernel_fn)(void (*)(void))sme_fmopa_f64_live_loop, "FP64-live"},
        };
        for (size_t i = 0; i < sizeof(f64_kernels) / sizeof(f64_kernels[0]); ++i) {
            if (!test_sme(f64_kernels[i].fn, f64_kernels[i].name, svl, 0) ||
                !test_sme(f64_kernels[i].fn, f64_kernels[i].name, svl, 1) ||
                !test_sme(f64_kernels[i].fn, f64_kernels[i].name, svl, 64)) return 1;
        }
        if (!test_sme_chunk(sme_fmopa_f64_chunk, svl, 0) ||
            !test_sme_chunk(sme_fmopa_f64_chunk, svl, 16)) return 1;
        puts("SME FP64 ABI, zero-iteration, warmup-clamp, and lazy ZA save tests passed (all kernels)");
    }
    return 0;
}
