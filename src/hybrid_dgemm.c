#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE
#endif

#include "hybrid_dgemm.h"
#include "hybrid_dgemm_internal.h"

#if defined(__APPLE__) && defined(__aarch64__)
#include <arm_neon.h>
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdbool.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include <time.h>
#include <unistd.h>

/* Packed native IEEE-754 FP64 SME + NEON DGEMM worker pool. */
#pragma STDC FP_CONTRACT OFF

enum {
    TILE_M = 32,
    TILE_N = 128,
    PANEL_K = 512,
    SHARED_K_BLOCK = 4096,
    NEON_KC = 128,
    NEON_TAIL_RESERVE = 14,
    NEON_MR = 4,
    NEON_NR = 8,
    SME_MR = 16,
    SME_NR = 16,
    DEFAULT_SME = 6,
    DEFAULT_NEON = 12,
    MAX_WORKERS = 64,
    SHARED_B_BYTES = 64 * 1024 * 1024,
    SHARED_A_BYTES = 128 * 1024 * 1024,
};


_Static_assert(TILE_M % SME_MR == 0 && TILE_N % SME_NR == 0,
               "invalid output tile dimensions");
_Static_assert(SHARED_K_BLOCK % PANEL_K == 0,
               "shared K block must be a multiple of pack chunk PANEL_K");

typedef struct {
    int order, trans_a, trans_b;
    int m, n, k;
    double alpha;
    const double *a;
    int lda;
    const double *b;
    int ldb;
    double beta;
    double *c;
    int ldc;
} dgemm_matrix_t;

typedef struct sme_pool sme_pool_t;

typedef struct {
    uintptr_t first, end;
    size_t count, width, step;
} active_intervals_t;

typedef struct {
    size_t row, col;
} strides_t;

typedef struct {
    _Alignas(128) atomic_size_t next;
    size_t end;
} tile_queue_t;

typedef struct {
    _Alignas(128) atomic_int busy;
} cluster_sme_slot_t;

_Static_assert(sizeof(cluster_sme_slot_t) == 128 && _Alignof(cluster_sme_slot_t) == 128,
               "each SME slot must occupy a whole Apple Silicon cache line");

typedef enum {
    CLUSTER_STATIC,
    CLUSTER_PER_TILE,
    CLUSTER_STICKY,
} cluster_mode_t;

typedef enum {
    PACK_INPUTS,
    COMPUTE_C,
    PIPELINED_GEMM,
} gemm_stage_t;

typedef struct {
    _Alignas(128) atomic_size_t chunks_claimed;
    atomic_size_t chunks_done;
} a_slot_t;

typedef struct {
    _Alignas(128) atomic_size_t active_tc;
    atomic_size_t chunks_claimed;
    atomic_size_t chunks_done;
    atomic_size_t tiles_done;
} b_slot_t;

typedef struct {
    dgemm_matrix_t matrix;
    strides_t a, b;
    double *shared_a, *shared_b;
    a_slot_t *a_slots;
    b_slot_t *b_slots;
    size_t pack_a_tasks;
    size_t tile_rows, tile_cols, k_panels, k_block;
    size_t row_slab_start, slab_start, slab_cols, b_slot_count;
    gemm_stage_t stage;
    _Alignas(128) atomic_size_t a_pack_cursor;
    _Alignas(128) atomic_size_t b_pack_cursor;
} gemm_job_t;

typedef struct {
    double a[TILE_M * PANEL_K];
    double b[TILE_N * PANEL_K];
    double acc[TILE_M * TILE_N];
} tile_scratch_t;


typedef struct {
    struct sme_pool *pool;
    pthread_t thread;
    tile_scratch_t *scratch;
    size_t queue;
    bool use_sme;
    uint64_t startup_placement;
#ifdef HYBRID_DGEMM_STATS
    uint64_t sme_tiles;
    uint64_t cluster_sme_tiles[HYBRID_MAX_CLUSTERS];
    uint64_t cluster_neon_tiles[HYBRID_MAX_CLUSTERS];
    uint64_t cluster_events[4];
#endif
} gemm_worker_t;

struct sme_pool {
    int sme_threads, neon_threads;
    int worker_count, pending;
    pthread_mutex_t mutex;
    pthread_cond_t available, finished;
    bool stopping;
    cluster_mode_t requested_cluster_mode;
    bool requested_static_qos;
    cluster_mode_t cluster_mode;
    bool sampling_placement;
    atomic_bool placement_failed;
    atomic_bool startup_abort;
    atomic_int startup_arrived;
#ifdef HYBRID_DGEMM_STATS
    bool inject_failed_placement;
#endif
    int sampled_workers;
    unsigned cpu_budget, detected_clusters;
    bool tiered_qos_active;
    uint32_t qos_set_failures;
    uint32_t tier0_qos_applied;
    uint32_t tier1_qos_applied;
    cluster_sme_slot_t cluster_sme[HYBRID_MAX_CLUSTERS];
    size_t generation;
    gemm_stage_t stage;
    gemm_job_t *job;
    tile_queue_t shared_queue;
    size_t tail_reserve;
    double *shared_a, *shared_b;
    size_t shared_a_bytes, shared_b_bytes;
    a_slot_t *a_slots;
    b_slot_t *b_slots;
    size_t a_slots_cap, b_slots_cap;
    gemm_worker_t workers[];
};

static size_t smaller(size_t a, size_t b)
{
    return a < b ? a : b;
}

static bool has_product(const dgemm_matrix_t *mat)
{
    return mat->k != 0 && mat->alpha != 0.0;
}

static bool active_intervals(const double *p, int count, int width, int ld,
                             active_intervals_t *result)
{
    const uintptr_t begin = (uintptr_t)p;
    if (!p || begin % _Alignof(double) != 0 || ld < width) return false;

    const size_t max_elements = (size_t)PTRDIFF_MAX / sizeof(double);
    if ((size_t)ld > max_elements ||
        (size_t)(count - 1) > (max_elements - (size_t)width) / (size_t)ld) {
        return false;
    }
    const size_t bytes = ((size_t)(count - 1) * (size_t)ld + (size_t)width) * sizeof(double);
    if (bytes > UINTPTR_MAX - begin) return false;

    result->first = begin;
    result->end = begin + bytes;
    result->count = (size_t)count;
    result->width = (size_t)width * sizeof(double);
    result->step = (size_t)ld * sizeof(double);
    if (width == ld) {
        result->count = 1;
        result->width = bytes;
        result->step = bytes;
    }
    return true;
}

static bool intervals_overlap(const active_intervals_t *a, const active_intervals_t *b)
{
    if (a->first >= b->end || b->first >= a->end) return false;

    if (a->step == b->step && a->count > 1 && b->count > 1) {
        if (b->first < a->first) {
            const active_intervals_t *tmp = a;
            a = b;
            b = tmp;
        }
        const size_t offset = (size_t)(b->first - a->first);
        const size_t lane = offset % a->step;
        return lane < a->width ||
               (b->width > a->step - lane && offset / a->step + 1 < a->count);
    }

    /* Test each interval in the smaller set against its two neighboring slices. */
    if (b->count < a->count) {
        const active_intervals_t *tmp = a;
        a = b;
        b = tmp;
    }
    size_t first = 0;
    if (b->first > a->first && b->first - a->first >= a->width) {
        first = (size_t)(b->first - a->first - a->width) / a->step + 1;
    }
    const size_t end = smaller(a->count, (size_t)(b->end - 1 - a->first) / a->step + 1);
    for (size_t i = first; i < end; ++i) {
        const uintptr_t lo = a->first + i * a->step;
        if (lo <= b->first) return true;
        const size_t offset = (size_t)(lo - b->first);
        const size_t index = offset / b->step;
        const size_t lane = offset % b->step;
        if (lane < b->width || (index + 1 < b->count && a->width > b->step - lane)) {
            return true;
        }
    }
    return false;
}

static int validate_dgemm(const dgemm_matrix_t *mat)
{
    if ((mat->order != HYBRID_ROW_MAJOR && mat->order != HYBRID_COL_MAJOR) ||
        (mat->trans_a != HYBRID_NO_TRANS && mat->trans_a != HYBRID_TRANS) ||
        (mat->trans_b != HYBRID_NO_TRANS && mat->trans_b != HYBRID_TRANS) ||
        mat->m < 0 || mat->n < 0 || mat->k < 0) {
        return -1;
    }
    if (mat->m == 0 || mat->n == 0) return 0;

    const bool c_row = mat->order == HYBRID_ROW_MAJOR;
    const int c_width = c_row ? mat->n : mat->m;
    active_intervals_t c;
    if (!active_intervals(mat->c, c_row ? mat->m : mat->n, c_width, mat->ldc, &c)) {
        return -1;
    }
    if (!has_product(mat)) return 0;

    const bool a_row = c_row == (mat->trans_a == HYBRID_NO_TRANS);
    const bool b_row = c_row == (mat->trans_b == HYBRID_NO_TRANS);
    const int a_width = a_row ? mat->k : mat->m;
    const int b_width = b_row ? mat->n : mat->k;
    active_intervals_t a, b;
    if (!active_intervals(mat->a, a_row ? mat->m : mat->k, a_width, mat->lda, &a) ||
        !active_intervals(mat->b, b_row ? mat->k : mat->n, b_width, mat->ldb, &b) ||
        intervals_overlap(&c, &a) || intervals_overlap(&c, &b)) {
        return -1;
    }
    return 0;
}

static strides_t matrix_strides(bool row_major, int ld)
{
    const strides_t strides = {
        .row = row_major ? (size_t)ld : 1,
        .col = row_major ? 1 : (size_t)ld,
    };
    return strides;
}

/*
 * Pack one cache panel in k-major micro-panels with strip K stride strip_k.
 * Only live vector lanes are packed; partial microtiles use bounded-read kernels.
 */
static inline void pack_panel_strided(const double *src, size_t vec_stride, size_t k_stride,
                                      size_t vectors, size_t kc, size_t width,
                                      size_t strip_k, double *packed)
{
    for (size_t start = 0; start < vectors; start += width) {
        const size_t live = smaller(width, vectors - start);
        const double *block = src + start * vec_stride;
        double *out = packed + start * strip_k;
        if (vec_stride == 1) {
            if (width == 16 && live == 16) {
                for (size_t p = 0; p < kc; ++p) {
                    const double *s = block + p * k_stride;
                    double *d = out + p * 16;
                    const float64x2_t v0 = vld1q_f64(s + 0);
                    const float64x2_t v1 = vld1q_f64(s + 2);
                    const float64x2_t v2 = vld1q_f64(s + 4);
                    const float64x2_t v3 = vld1q_f64(s + 6);
                    const float64x2_t v4 = vld1q_f64(s + 8);
                    const float64x2_t v5 = vld1q_f64(s + 10);
                    const float64x2_t v6 = vld1q_f64(s + 12);
                    const float64x2_t v7 = vld1q_f64(s + 14);
                    vst1q_f64(d + 0, v0);
                    vst1q_f64(d + 2, v1);
                    vst1q_f64(d + 4, v2);
                    vst1q_f64(d + 6, v3);
                    vst1q_f64(d + 8, v4);
                    vst1q_f64(d + 10, v5);
                    vst1q_f64(d + 12, v6);
                    vst1q_f64(d + 14, v7);
                }
            } else {
                for (size_t p = 0; p < kc; ++p) {
                    const double *slice = block + p * k_stride;
                    for (size_t v = 0; v + 1 < live; v += 2) {
                        vst1q_f64(out + p * width + v, vld1q_f64(slice + v));
                    }
                    if (live % 2 != 0) out[p * width + live - 1] = slice[live - 1];
                }
            }
        } else {
            /* The other matrix axis is contiguous. Transpose two K records
             * at a time, leaving any odd vector or K tail in the scalar loop. */
            size_t p = 0;
            for (; p + 1 < kc; p += 2) {
                for (size_t v = 0; v + 1 < live; v += 2) {
                    const float64x2_t a = vld1q_f64(block + v * vec_stride + p);
                    const float64x2_t b = vld1q_f64(block + (v + 1) * vec_stride + p);
                    vst1q_f64(out + p * width + v, vtrn1q_f64(a, b));
                    vst1q_f64(out + (p + 1) * width + v, vtrn2q_f64(a, b));
                }
                if (live % 2 != 0) {
                    const double *tail = block + (live - 1) * vec_stride + p;
                    out[p * width + live - 1] = tail[0];
                    out[(p + 1) * width + live - 1] = tail[1];
                }
            }
            if (p < kc) {
                for (size_t v = 0; v < live; ++v) {
                    out[p * width + v] = block[v * vec_stride + p];
                }
            }
        }
    }
}

static void scalar_edge(size_t mr, size_t nr, size_t kc, const double *a, size_t a_step,
                        const double *b, size_t b_step, double *acc, bool continuation)
{
    for (size_t i = 0; i < mr; ++i) {
        double *row = acc + i * TILE_N;
        for (size_t j = 0; j < nr; ++j) {
            double value = continuation ? row[j] : 0.0;
            for (size_t p = 0; p < kc; ++p) {
                value = fma(a[p * a_step + i], b[p * b_step + j], value);
            }
            row[j] = value;
        }
    }
}

/* Dispatch hand-tuned AArch64 NEON .S microkernels (5+5+6 across each 16-row
 * SME strip to center on the k_acc=20 plateau and avoid 4x8 on full tiles). */
static void update_microtile(size_t mr, size_t nr, size_t kc,
                             const double *a, size_t a_step, const double *b, size_t b_step,
                             double *acc, bool continuation)
{
    size_t i = 0;
    while (i < mr) {
        const size_t rows_left = mr - i;
        size_t live_m;
        if (rows_left == 6 || rows_left == 12) {
            live_m = 6;
        } else if (rows_left == 5 || rows_left == 7 || rows_left == 9 ||
                   rows_left == 10 || rows_left == 11 || rows_left >= 13) {
            live_m = 5;
        } else if (rows_left >= NEON_MR) {
            live_m = NEON_MR;
        } else {
            live_m = rows_left;
        }
        for (size_t j = 0; j < nr; j += NEON_NR) {
            const size_t live_n = smaller(NEON_NR, nr - j);
            double *micro = acc + i * TILE_N + j;
            if (live_m == 5 && live_n == NEON_NR && a_step == SME_MR && b_step == SME_NR) {
                hybrid_neon_f64_5x8(kc, a + i, b + j, micro, TILE_N, continuation);
            } else if (live_m == 6 && live_n == NEON_NR && a_step == SME_MR && b_step == SME_NR) {
                hybrid_neon_f64_6x8(kc, a + i, b + j, micro, TILE_N, continuation);
            } else if (live_m == NEON_MR && live_n == NEON_NR &&
                       a_step == SME_MR && b_step == SME_NR) {
                hybrid_neon_f64_4x8(kc, a + i, b + j, micro, TILE_N, continuation);
            } else {
                scalar_edge(live_m, live_n, kc, a + i, a_step, b + j, b_step, micro, continuation);
            }
        }
        i += live_m;
    }
}

static inline void store_line(double *dst, const double *acc, size_t acc_step,
                              size_t count, double alpha, double beta)
{
    if (beta == 0.0) {
        for (size_t i = 0; i < count; ++i) dst[i] = alpha * acc[i * acc_step];
    } else if (beta == 1.0) {
        for (size_t i = 0; i < count; ++i) dst[i] = alpha * acc[i * acc_step] + dst[i];
    } else {
        for (size_t i = 0; i < count; ++i) dst[i] = alpha * acc[i * acc_step] + beta * dst[i];
    }
}

static void store_colmajor_tile(double *dst, size_t ld, const double *acc,
                                size_t rows, size_t cols, double alpha, double beta)
{
    const float64x2_t av = vdupq_n_f64(alpha);
    const float64x2_t bv = vdupq_n_f64(beta);
    size_t col = 0;
    for (; col + 1 < cols; col += 2) {
        double *left = dst + col * ld;
        double *right = left + ld;
        size_t row = 0;
        for (; row + 1 < rows; row += 2) {
            const double *top = acc + row * TILE_N + col;
            const float64x2_t a = vld1q_f64(top);
            const float64x2_t b = vld1q_f64(top + TILE_N);
            float64x2_t x = vmulq_f64(av, vtrn1q_f64(a, b));
            float64x2_t y = vmulq_f64(av, vtrn2q_f64(a, b));
            if (beta != 0.0) {
                float64x2_t old_x = vld1q_f64(left + row);
                float64x2_t old_y = vld1q_f64(right + row);
                if (beta != 1.0) {
                    old_x = vmulq_f64(bv, old_x);
                    old_y = vmulq_f64(bv, old_y);
                }
                x = vaddq_f64(x, old_x);
                y = vaddq_f64(y, old_y);
            }
            vst1q_f64(left + row, x);
            vst1q_f64(right + row, y);
        }
        if (row < rows) {
            const double *tail = acc + row * TILE_N + col;
            store_line(left + row, tail, TILE_N, 1, alpha, beta);
            store_line(right + row, tail + 1, TILE_N, 1, alpha, beta);
        }
    }
    if (col < cols) store_line(dst + col * ld, acc + col, TILE_N, rows, alpha, beta);
}

static void store_rowmajor_tile(double *dst, size_t ld, const double *acc,
                                size_t rows, size_t cols, double alpha, double beta)
{
    const float64x2_t av = vdupq_n_f64(alpha);
    const float64x2_t bv = vdupq_n_f64(beta);
    for (size_t row = 0; row < rows; ++row) {
        double *out = dst + row * ld;
        const double *in = acc + row * TILE_N;
        size_t col = 0;
        if (beta == 0.0) {
            for (; col + 1 < cols; col += 2) {
                vst1q_f64(out + col, vmulq_f64(av, vld1q_f64(in + col)));
            }
        } else if (beta == 1.0) {
            for (; col + 1 < cols; col += 2) {
                const float64x2_t x = vmulq_f64(av, vld1q_f64(in + col));
                vst1q_f64(out + col, vaddq_f64(x, vld1q_f64(out + col)));
            }
        } else {
            for (; col + 1 < cols; col += 2) {
                const float64x2_t x = vmulq_f64(av, vld1q_f64(in + col));
                const float64x2_t old = vmulq_f64(bv, vld1q_f64(out + col));
                vst1q_f64(out + col, vaddq_f64(x, old));
            }
        }
        if (col < cols) store_line(out + col, in + col, 1, cols - col, alpha, beta);
    }
}

static void pack_b_panel_strided(const gemm_job_t *job, size_t j0, size_t k0, size_t kc,
                                 size_t strip_k, double *dst)
{
    const dgemm_matrix_t *mat = &job->matrix;
    const size_t cols = smaller(TILE_N, (size_t)mat->n - j0);
    const double *b = mat->b + k0 * job->b.row + j0 * job->b.col;
    pack_panel_strided(b, job->b.col, job->b.row, cols, kc, SME_NR, strip_k, dst);
}

static void pack_b_panel(const gemm_job_t *job, size_t j0, size_t k0, size_t kc, double *dst)
{
    pack_b_panel_strided(job, j0, k0, kc, kc, dst);
}

static size_t packed_offset(size_t tile, size_t k0, size_t k, size_t width)
{
    return (tile * k + k0) * width;
}

static void pack_a_panel_strided(const gemm_job_t *job, size_t i0, size_t k0, size_t kc,
                                 size_t strip_k, double *dst)
{
    const dgemm_matrix_t *mat = &job->matrix;
    const size_t rows = smaller(TILE_M, (size_t)mat->m - i0);
    const double *a = mat->a + i0 * job->a.row + k0 * job->a.col;
    pack_panel_strided(a, job->a.row, job->a.col, rows, kc, SME_MR, strip_k, dst);
}

static void pack_a_panel(const gemm_job_t *job, size_t i0, size_t k0, size_t kc, double *dst)
{
    pack_a_panel_strided(job, i0, k0, kc, kc, dst);
}

static void pack_a_chunk(const gemm_job_t *job, size_t tile_row, size_t k_idx)
{
    const size_t k0 = k_idx * PANEL_K;
    const size_t k = (size_t)job->matrix.k;
    const size_t k_blk = (k0 / job->k_block) * job->k_block;
    const size_t kb = smaller(job->k_block, k - k_blk);
    const size_t k_off = k0 - k_blk;
    double *block = job->shared_a + packed_offset(tile_row, k_blk, k, TILE_M);
    pack_a_panel_strided(job, (job->row_slab_start + tile_row) * TILE_M, k0,
                         smaller(PANEL_K, k - k0), kb, block + k_off * SME_MR);
}

static void pack_b_chunk(const gemm_job_t *job, size_t tile_col, size_t slot_idx, size_t k_idx)
{
    const size_t k0 = k_idx * PANEL_K;
    const size_t k = (size_t)job->matrix.k;
    const size_t k_blk = (k0 / job->k_block) * job->k_block;
    const size_t kb = smaller(job->k_block, k - k_blk);
    const size_t k_off = k0 - k_blk;
    double *block = job->shared_b + packed_offset(slot_idx, k_blk, k, TILE_N);
    pack_b_panel_strided(job, tile_col * TILE_N, k0, smaller(PANEL_K, k - k0), kb,
                         block + k_off * SME_NR);
}

static void pack_shared_b(const gemm_job_t *job, size_t task)
{
    const size_t tile_col = task / job->k_panels;
    const size_t k_idx = task % job->k_panels;
    pack_b_chunk(job, job->slab_start + tile_col, tile_col, k_idx);
}

static void pack_shared_inputs(const gemm_job_t *job, size_t task)
{
    if (task >= job->pack_a_tasks) {
        pack_shared_b(job, task - job->pack_a_tasks);
        return;
    }
    pack_a_chunk(job, task / job->k_panels, task % job->k_panels);
}

static bool try_pack_a_row(gemm_job_t *job, size_t tr)
{
    a_slot_t *s = &job->a_slots[tr];
    size_t c = atomic_load_explicit(&s->chunks_claimed, memory_order_relaxed);
    while (c < job->k_panels) {
        if (atomic_compare_exchange_weak_explicit(&s->chunks_claimed, &c, c + 1,
                                                  memory_order_relaxed, memory_order_relaxed)) {
            pack_a_chunk(job, tr, c);
            atomic_fetch_add_explicit(&s->chunks_done, 1, memory_order_release);
            return true;
        }
    }
    return false;
}

static bool try_pack_b_col(gemm_job_t *job, size_t tc)
{
    const size_t slot_idx = tc % job->b_slot_count;
    const size_t epoch = tc / job->b_slot_count;
    b_slot_t *s = &job->b_slots[slot_idx];
    if (atomic_load_explicit(&s->active_tc, memory_order_acquire) != tc) return false;
    const size_t base = epoch * job->k_panels;
    const size_t limit = base + job->k_panels;
    size_t c = atomic_load_explicit(&s->chunks_claimed, memory_order_relaxed);
    while (c < limit) {
        if (atomic_load_explicit(&s->active_tc, memory_order_acquire) != tc) return false;
        if (atomic_compare_exchange_weak_explicit(&s->chunks_claimed, &c, c + 1,
                                                  memory_order_relaxed, memory_order_relaxed)) {
            pack_b_chunk(job, tc, slot_idx, c - base);
            atomic_fetch_add_explicit(&s->chunks_done, 1, memory_order_release);
            return true;
        }
    }
    return false;
}

static bool wait_a_ready(gemm_job_t *job, size_t tr)
{
    a_slot_t *s = &job->a_slots[tr];
    bool waited = false;
    while (atomic_load_explicit(&s->chunks_done, memory_order_acquire) < job->k_panels) {
        waited = true;
        if (!try_pack_a_row(job, tr)) {
            __asm__ volatile("yield" ::: "memory");
        }
    }
    return waited;
}

static bool wait_b_ready(gemm_job_t *job, size_t tc)
{
    const size_t slot_idx = tc % job->b_slot_count;
    const size_t epoch = tc / job->b_slot_count;
    const size_t target = (epoch + 1) * job->k_panels;
    b_slot_t *s = &job->b_slots[slot_idx];
    bool waited = false;
    while (atomic_load_explicit(&s->chunks_done, memory_order_acquire) < target) {
        waited = true;
        if (!try_pack_b_col(job, tc)) {
            __asm__ volatile("yield" ::: "memory");
        }
    }
    return waited;
}

static void release_b_tile(gemm_job_t *job, size_t tc)
{
    const size_t slot_idx = tc % job->b_slot_count;
    const size_t epoch = tc / job->b_slot_count;
    b_slot_t *s = &job->b_slots[slot_idx];
    const size_t done = atomic_fetch_add_explicit(&s->tiles_done, 1, memory_order_acq_rel) + 1;
    if (done == (epoch + 1) * job->tile_rows && tc + job->b_slot_count < job->tile_cols) {
        atomic_store_explicit(&s->active_tc, tc + job->b_slot_count, memory_order_release);
    }
}

static bool neon_help_pack(sme_pool_t *pool, gemm_job_t *job, size_t tail_reserve)
{
    /* Priority 1a: ensure current compute column's B panel is packed first. */
    const size_t cur_tile = atomic_load_explicit(&pool->shared_queue.next, memory_order_relaxed);
    const size_t cur_tc = smaller(job->tile_cols, cur_tile / job->tile_rows);
    size_t b_cur = atomic_load_explicit(&job->b_pack_cursor, memory_order_relaxed);
    while (b_cur <= cur_tc && b_cur < job->tile_cols) {
        if (try_pack_b_col(job, b_cur)) return true;
        const size_t slot_idx = b_cur % job->b_slot_count;
        const size_t epoch = b_cur / job->b_slot_count;
        if (atomic_load_explicit(&job->b_slots[slot_idx].chunks_claimed,
                                 memory_order_relaxed) < (epoch + 1) * job->k_panels) {
            break;
        }
        if (atomic_compare_exchange_strong_explicit(&job->b_pack_cursor, &b_cur, b_cur + 1,
                                                    memory_order_relaxed, memory_order_relaxed)) {
            ++b_cur;
        }
    }
    /* Priority 2: pack all A rows in ascending order so SME compute never waits for A. */
    size_t a_cur = atomic_load_explicit(&job->a_pack_cursor, memory_order_relaxed);
    while (a_cur < job->tile_rows) {
        if (try_pack_a_row(job, a_cur)) return true;
        atomic_compare_exchange_weak_explicit(&job->a_pack_cursor, &a_cur, a_cur + 1,
                                              memory_order_relaxed, memory_order_relaxed);
    }
    /* Priority 1b: pre-pack next B column just-in-time (keeps B hot in L2/SLC).
     * Once in the SME tail reserve, pre-pack any freed remaining B slots before exiting. */
    b_cur = atomic_load_explicit(&job->b_pack_cursor, memory_order_relaxed);
    const size_t lookahead =
        (tail_reserve > 0 && cur_tile + tail_reserve >= pool->shared_queue.end)
            ? job->tile_cols
            : smaller(job->tile_cols, cur_tc + 2);
    for (size_t tc = b_cur; tc < lookahead; ++tc) {
        if (try_pack_b_col(job, tc)) return true;
        const size_t slot_idx = tc % job->b_slot_count;
        const size_t epoch = tc / job->b_slot_count;
        if (tc == b_cur &&
            atomic_load_explicit(&job->b_slots[slot_idx].chunks_claimed,
                                 memory_order_relaxed) >= (epoch + 1) * job->k_panels) {
            if (atomic_compare_exchange_strong_explicit(&job->b_pack_cursor, &b_cur, tc + 1,
                                                        memory_order_relaxed, memory_order_relaxed)) {
                b_cur = tc + 1;
            }
        }
    }
    return false;
}

static void compute_tile(gemm_worker_t *worker, const gemm_job_t *job, size_t tile, bool use_sme)
{
    const dgemm_matrix_t *mat = &job->matrix;
    const bool row_major = mat->order == HYBRID_ROW_MAJOR;
    /* Always traverse tile_col outer, tile_row inner so all workers share one 4MB B column in L2. */
    const size_t tile_col = tile / job->tile_rows;
    const size_t tile_row = tile % job->tile_rows;
    const size_t b_idx = job->b_slot_count ? (tile_col % job->b_slot_count) : tile_col;
    const size_t i0 = (job->row_slab_start + tile_row) * TILE_M;
    const size_t j0 = (job->slab_start + tile_col) * TILE_N;
    const size_t rows = smaller(TILE_M, (size_t)mat->m - i0);
    const size_t cols = smaller(TILE_N, (size_t)mat->n - j0);
    size_t full_sme_rows = 0, full_sme_cols = 0;
    if (use_sme) {
        full_sme_rows = rows / SME_MR;
        full_sme_cols = cols / SME_NR;
    }
    tile_scratch_t *scratch = worker->scratch;

    const size_t k = (size_t)mat->k;
    const size_t k_block = job->k_block;
#ifdef HYBRID_DGEMM_STATS
    size_t k_blocks_done = 0;
#endif
    for (size_t k0 = 0; k0 < k; k0 += k_block) {
#ifdef HYBRID_DGEMM_STATS
        ++k_blocks_done;
#endif
        const size_t kc = smaller(k_block, k - k0);
        const double *a = scratch->a;
        if (job->shared_a) {
            a = job->shared_a + packed_offset(tile_row, k0, k, TILE_M);
        } else {
            pack_a_panel(job, i0, k0, kc, scratch->a);
        }

        const double *b = scratch->b;
        if (job->shared_b) {
            b = job->shared_b + packed_offset(b_idx, k0, k, TILE_N);
        } else {
            pack_b_panel(job, j0, k0, kc, scratch->b);
        }

        if (k <= k_block && rows % SME_MR == 0 && cols % SME_NR == 0 &&
            full_sme_rows != 0 && full_sme_cols != 0) {
            const int beta_mode = mat->beta == 0.0 ? 0 : mat->beta == 1.0 ? 1 : 2;
            if (row_major) {
                double *c = mat->c + i0 * (size_t)mat->ldc + j0;
                hybrid_sme_f64_rowmajor(kc, a, b, c, full_sme_rows, full_sme_cols,
                                        (size_t)mat->ldc, beta_mode, mat->alpha, mat->beta);
            } else {
                double *c = mat->c + j0 * (size_t)mat->ldc + i0;
                hybrid_sme_f64_colmajor(kc, a, b, c, full_sme_rows, full_sme_cols,
                                        (size_t)mat->ldc, beta_mode, mat->alpha, mat->beta);
            }
#ifdef HYBRID_DGEMM_STATS
            worker->sme_tiles += full_sme_rows * full_sme_cols;
#endif
            return;
        }

        /* Resume the same accumulator in K order across cache blocks. */
        if (full_sme_rows != 0 && full_sme_cols != 0) {
            hybrid_sme_f64_macro(kc, a, b, scratch->acc,
                                 full_sme_rows, full_sme_cols, TILE_N, k0 != 0);
        }
        /* Sub-block NEON K to NEON_KC so 16KB A strip + 16KB B strip stay resident in 64KB M-core L1D. */
        if (full_sme_rows * SME_MR < rows || full_sme_cols * SME_NR < cols) {
            for (size_t kk = 0; kk < kc; kk += NEON_KC) {
                const size_t k_sub = smaller(NEON_KC, kc - kk);
                const bool cont = (k0 != 0) || (kk != 0);
                for (size_t i = 0; i < rows; i += SME_MR) {
                    const size_t first_col = i < full_sme_rows * SME_MR ? full_sme_cols * SME_NR : 0;
                    const double *ai = a + i * kc + kk * SME_MR;
                    const size_t live_m = smaller(SME_MR, rows - i);
                    for (size_t j = first_col; j < cols; j += SME_NR) {
                        update_microtile(live_m, smaller(SME_NR, cols - j), k_sub,
                                         ai, SME_MR, b + j * kc + kk * SME_NR, SME_NR,
                                         scratch->acc + i * TILE_N + j, cont);
                    }
                }
            }
        }
    }

    if (row_major) {
        double *row = mat->c + i0 * (size_t)mat->ldc + j0;
        store_rowmajor_tile(row, (size_t)mat->ldc, scratch->acc,
                            rows, cols, mat->alpha, mat->beta);
    } else {
        double *col = mat->c + j0 * (size_t)mat->ldc + i0;
        store_colmajor_tile(col, (size_t)mat->ldc, scratch->acc,
                            rows, cols, mat->alpha, mat->beta);
    }
#ifdef HYBRID_DGEMM_STATS
    worker->sme_tiles += full_sme_rows * full_sme_cols * k_blocks_done;
#endif
}

static bool claim_tile(tile_queue_t *queue, size_t *task, size_t reserve)
{
    const size_t limit = queue->end > reserve ? queue->end - reserve : 0;
    size_t next = atomic_load_explicit(&queue->next, memory_order_relaxed);
    while (next < limit) {
        if (atomic_compare_exchange_weak_explicit(&queue->next, &next, next + 1,
                                                  memory_order_relaxed, memory_order_relaxed)) {
            *task = next;
            return true;
        }
    }
    return false;
}

#ifdef HYBRID_DGEMM_STATS
static _Atomic uint64_t completed_sme_tiles;
#endif


static inline uint64_t read_tpidr_el0_raw(void)
{
    uint64_t raw;
    __asm__ volatile("isb\n\tmrs %0, TPIDR_EL0" : "=r"(raw) :: "memory");
    return raw;
}

static inline uint64_t read_cntvct_el0(void)
{
    uint64_t ticks;
    __asm__ volatile("isb\n\tmrs %0, CNTVCT_EL0" : "=r"(ticks) :: "memory");
    return ticks;
}

static inline uint64_t read_cntfrq_el0(void)
{
    uint64_t freq;
    __asm__ volatile("mrs %0, CNTFRQ_EL0" : "=r"(freq));
    return freq;
}

static inline void release_cluster(sme_pool_t *pool, int *held_cluster)
{
    if (*held_cluster >= 0) {
        atomic_store_explicit(&pool->cluster_sme[*held_cluster].busy, 0, memory_order_seq_cst);
        *held_cluster = -1;
    }
}

static bool elect_tile_kernel(gemm_worker_t *worker, int *held_cluster, uint64_t raw,
                              unsigned *cluster_out)
{
    sme_pool_t *pool = worker->pool;
    if (cluster_out) *cluster_out = HYBRID_MAX_CLUSTERS;
    if (atomic_load_explicit(&pool->placement_failed, memory_order_acquire)) {
        release_cluster(pool, held_cluster);
#ifdef HYBRID_DGEMM_STATS
        ++worker->cluster_events[3];
#endif
        return worker->use_sme;
    }
    unsigned cpu, cluster;
    if (!hybrid_sme_decode_placement(raw, pool->cpu_budget, &cpu, &cluster)) {
        atomic_store_explicit(&pool->placement_failed, true, memory_order_release);
        release_cluster(pool, held_cluster);
#ifdef HYBRID_DGEMM_STATS
        ++worker->cluster_events[2];
#endif
        return worker->use_sme;
    }
    if (*held_cluster >= 0 && *held_cluster != (int)cluster) {
        release_cluster(pool, held_cluster);
#ifdef HYBRID_DGEMM_STATS
        ++worker->cluster_events[1];
#endif
    }
    if (*held_cluster < 0) {
        int available = 0;
        atomic_int *busy = &pool->cluster_sme[cluster].busy;
        if (atomic_load_explicit(busy, memory_order_seq_cst) == 0 &&
            atomic_compare_exchange_strong_explicit(busy, &available, 1, memory_order_seq_cst,
                                                     memory_order_relaxed)) {
            *held_cluster = (int)cluster;
        }
#ifdef HYBRID_DGEMM_STATS
        else {
            ++worker->cluster_events[0];
        }
#endif
    }
    /* A different worker may have disabled election during the CAS. */
    if (atomic_load_explicit(&pool->placement_failed, memory_order_acquire)) {
        release_cluster(pool, held_cluster);
#ifdef HYBRID_DGEMM_STATS
        ++worker->cluster_events[3];
#endif
        return worker->use_sme;
    }
    if (cluster_out) *cluster_out = cluster;
    return *held_cluster >= 0;
}

static bool dynamic_tile_kernel(gemm_worker_t *worker, int *held_cluster, unsigned *cluster_out)
{
    uint64_t raw = read_tpidr_el0_raw();
#ifdef HYBRID_DGEMM_STATS
    if (worker->pool->inject_failed_placement &&
        (*held_cluster >= 0 ||
         (worker->pool->cluster_mode == CLUSTER_PER_TILE && worker->sme_tiles > 0))) {
        raw = UINT64_MAX;
    }
#endif
    return elect_tile_kernel(worker, held_cluster, raw, cluster_out);
}

static inline size_t active_tail_reserve(const sme_pool_t *pool, cluster_mode_t mode,
                                         bool use_sme, size_t tail_reserve)
{
    if (use_sme || tail_reserve == 0) return 0;
    /* If placement failed mid-stage, static SME workers may have already exited
     * the tail; drop the reserve so surviving workers drain all remaining tiles. */
    if ((mode == CLUSTER_PER_TILE || mode == CLUSTER_STICKY) &&
        atomic_load_explicit(&pool->placement_failed, memory_order_acquire)) {
        return 0;
    }
    return tail_reserve;
}


/* Pick SME or NEON for the next tile: fixed role (static) or placement-aware claim
 * (per-tile / sticky). */
static inline bool choose_tile_kernel(gemm_worker_t *worker, cluster_mode_t mode,
                                      int *held_cluster, unsigned *cluster)
{
    if (mode == CLUSTER_STATIC) return worker->use_sme;
    return dynamic_tile_kernel(worker, held_cluster, cluster);
}

/* Compute one claimed tile and update the per-worker statistics. */
static void run_claimed_tile(gemm_worker_t *worker, const gemm_job_t *job, size_t task,
                             cluster_mode_t mode, bool use_sme, unsigned cluster,
                             size_t tail_reserve)
{
#ifdef HYBRID_DGEMM_STATS
    if ((mode == CLUSTER_PER_TILE || mode == CLUSTER_STICKY) && cluster < HYBRID_MAX_CLUSTERS) {
        ++(use_sme ? worker->cluster_sme_tiles : worker->cluster_neon_tiles)[cluster];
    }
#else
    (void)cluster;
#endif
    (void)mode;
    (void)tail_reserve;
    compute_tile(worker, job, task, use_sme);
}

static void *worker_main(void *opaque)
{
    gemm_worker_t *worker = opaque;
    sme_pool_t *pool = worker->pool;
    size_t generation = 0;
    if (pool->sampling_placement) {
        const int expected = pool->sme_threads + pool->neon_threads;
        atomic_fetch_add_explicit(&pool->startup_arrived, 1, memory_order_acq_rel);
        if (expected >= 2) {
            /* Wait up to 10 ms for all workers to start, then spin concurrently for
             * ~500 us so Darwin spreads runnable threads across all physical clusters. */
            const uint64_t freq = read_cntfrq_el0();
            const uint64_t wait_until = read_cntvct_el0() + (freq >= 100 ? freq / 100 : 100000);
            while (atomic_load_explicit(&pool->startup_arrived, memory_order_acquire) < expected &&
                   !atomic_load_explicit(&pool->startup_abort, memory_order_acquire) &&
                   read_cntvct_el0() < wait_until) {
                __asm__ volatile("yield" ::: "memory");
            }
            const uint64_t spread_until = read_cntvct_el0() + (freq >= 2000 ? freq / 2000 : 1000);
            while (!atomic_load_explicit(&pool->startup_abort, memory_order_acquire) &&
                   read_cntvct_el0() < spread_until) {
                __asm__ volatile("yield" ::: "memory");
            }
        }
        worker->startup_placement = read_tpidr_el0_raw();
    }
    pthread_mutex_lock(&pool->mutex);
    if (pool->sampling_placement && ++pool->sampled_workers == pool->sme_threads + pool->neon_threads) {
        pthread_cond_signal(&pool->finished);
    }
    for (;;) {
        while (generation == pool->generation && !pool->stopping) {
            pthread_cond_wait(&pool->available, &pool->mutex);
        }
        if (pool->stopping) break;
        generation = pool->generation;
        gemm_job_t *job = pool->job;
        const gemm_stage_t stage = pool->stage;
        const size_t tail_reserve = pool->tail_reserve;
        pthread_mutex_unlock(&pool->mutex);

        int held_cluster = -1;
        /* A placement-aware pool whose TPIDR_EL0 decoding failed runs as a static pool. */
        const bool claims_sme = pool->cluster_mode == CLUSTER_PER_TILE ||
            pool->cluster_mode == CLUSTER_STICKY;
        const cluster_mode_t mode =
            claims_sme && atomic_load_explicit(&pool->placement_failed, memory_order_acquire)
            ? CLUSTER_STATIC : pool->cluster_mode;
        if (stage == PACK_INPUTS) {
            size_t task;
            while (claim_tile(&pool->shared_queue, &task, 0)) {
                pack_shared_inputs(job, task);
            }
        } else {
            const bool pipelined = stage == PIPELINED_GEMM;
            for (;;) {
                unsigned cluster = HYBRID_MAX_CLUSTERS;
                bool use_sme = choose_tile_kernel(worker, mode, &held_cluster, &cluster);
                const size_t reserve = active_tail_reserve(pool, mode, use_sme, tail_reserve);
                if (pipelined && !use_sme && neon_help_pack(pool, job, reserve)) {
                    if (mode == CLUSTER_PER_TILE) release_cluster(pool, &held_cluster);
                    continue;
                }
                size_t task;
                if (!claim_tile(&pool->shared_queue, &task, reserve)) {
                    if (mode == CLUSTER_PER_TILE) release_cluster(pool, &held_cluster);
                    break;
                }
                const size_t tile_col = task / job->tile_rows;
                if (pipelined) {
                    const bool waited_b = wait_b_ready(job, tile_col);
                    const bool waited_a = wait_a_ready(job, task % job->tile_rows);
                    if ((waited_b || waited_a) &&
                        (mode == CLUSTER_PER_TILE || mode == CLUSTER_STICKY)) {
                        use_sme = dynamic_tile_kernel(worker, &held_cluster, &cluster);
                    }
                }
                run_claimed_tile(worker, job, task, mode, use_sme, cluster, tail_reserve);
                if (pipelined) release_b_tile(job, tile_col);
                if (mode == CLUSTER_PER_TILE) release_cluster(pool, &held_cluster);
            }
        }
        release_cluster(pool, &held_cluster);

        pthread_mutex_lock(&pool->mutex);
        /* Defense-in-depth: never let the final exiting worker finish a compute stage
         * with unclaimed tiles still sitting in the shared queue. */
        while (pool->pending == 1 && (stage == PIPELINED_GEMM || stage == COMPUTE_C) &&
               atomic_load_explicit(&pool->shared_queue.next, memory_order_acquire) <
                   pool->shared_queue.end) {
            pthread_mutex_unlock(&pool->mutex);
            bool drain_sme = worker->use_sme;
            size_t task;
            while (claim_tile(&pool->shared_queue, &task, 0)) {
                if (stage == PIPELINED_GEMM) {
                    const size_t tile_col = task / job->tile_rows;
                    const size_t tile_row = task % job->tile_rows;
                    wait_b_ready(job, tile_col);
                    wait_a_ready(job, tile_row);
                    compute_tile(worker, job, task, drain_sme);
                    release_b_tile(job, tile_col);
                } else {
                    compute_tile(worker, job, task, drain_sme);
                }
            }
            pthread_mutex_lock(&pool->mutex);
        }
#ifdef HYBRID_DGEMM_STATS
        if (worker->sme_tiles != 0) {
            atomic_fetch_add_explicit(&completed_sme_tiles, worker->sme_tiles,
                                      memory_order_relaxed);
            worker->sme_tiles = 0;
        }
#endif
        if (--pool->pending == 0) pthread_cond_broadcast(&pool->finished);
    }
    pthread_mutex_unlock(&pool->mutex);
    return NULL;
}

static int sysctl_int(const char *name)
{
    int value = 0;
    size_t size = sizeof(value);
    if (sysctlbyname(name, &value, &size, NULL, 0) != 0 || size != sizeof(value)) {
        return 0;
    }
    return value > 0 ? value : 0;
}

/* Match the process that loaded this image. A post-fork child can inherit a
 * locked mutex and no workers. Reject it before probing or touching the pool.
 * Avoid pthread_atfork callbacks because they can outlive a dlclosed dylib. */
static pid_t owner_pid;
static pthread_mutex_t submission = PTHREAD_MUTEX_INITIALIZER;
static sme_pool_t *active_pool;
static bool cleanup_registered;
static atomic_bool shutting_down = false;
static atomic_int cached_svl = -1;

__attribute__((constructor))
static void remember_owner_process(void)
{
    owner_pid = getpid();
}

static int streaming_vector_bytes(void)
{
    if (getpid() != owner_pid || atomic_load_explicit(&shutting_down, memory_order_relaxed)) {
        return 0;
    }
    int svl = atomic_load_explicit(&cached_svl, memory_order_relaxed);
    if (svl >= 0) return svl;

    svl = 0;
    if (sysctl_int("hw.optional.arm.FEAT_SME") == 1 &&
        sysctl_int("hw.optional.arm.FEAT_SME_F64F64") == 1) {
        svl = (int)hybrid_sme_f64_svl();
    }
    atomic_store_explicit(&cached_svl, svl, memory_order_relaxed);
    return svl;
}

int hybrid_dgemm_available(void)
{
    return streaming_vector_bytes() == 64;
}

/* A negative result requests the topology-based default. Limit overrides to
 * the active CPU budget, including when both overrides are present. */
static int requested_threads(const char *name)
{
    const char *value = getenv(name);
    if (!value || *value < '0' || *value > '9') return -1;
    char *end = NULL;
    errno = 0;
    const long count = strtol(value, &end, 10);
    if (*end != '\0') return -1;
    return errno == ERANGE || count > MAX_WORKERS ? MAX_WORKERS : (int)count;
}

static bool perflevel_name_is(unsigned level, const char *name)
{
    const char *key = level == 0 ? "hw.perflevel0.name" : "hw.perflevel1.name";
    char value[32];
    size_t bytes = sizeof(value);
    return sysctlbyname(key, value, &bytes, NULL, 0) == 0 &&
        bytes == strlen(name) + 1 && memcmp(value, name, bytes) == 0;
}

static bool static_qos_requested(void)
{
    const char *value = getenv("HYBRID_SME_STATIC_QOS");
    return value && strcmp(value, "1") == 0;
}


/* Mode precedence (highest to lowest):
 *   1. Valid HYBRID_SME_THREADS / HYBRID_NEON_THREADS -> CLUSTER_STATIC
 *   2. HYBRID_SME_STATIC_QOS=1                        -> CLUSTER_STATIC (QoS-tiered)
 *   3. HYBRID_SME_DYNAMIC_CLUSTER=1                   -> CLUSTER_PER_TILE / CLUSTER_STICKY
 *   4. Default                                        -> CLUSTER_STATIC (uniform) */
static cluster_mode_t requested_cluster_mode(void)
{
    if (requested_threads("HYBRID_SME_THREADS") >= 0 ||
        requested_threads("HYBRID_NEON_THREADS") >= 0 ||
        static_qos_requested()) {
        return CLUSTER_STATIC;
    }
    const char *choice = getenv("HYBRID_SME_DYNAMIC_CLUSTER");
    if (choice && strcmp(choice, "1") == 0) {
        const char *schedule = getenv("HYBRID_SME_CLUSTER_SCHEDULE");
        return schedule && strcmp(schedule, "per-tile") == 0 ? CLUSTER_PER_TILE : CLUSTER_STICKY;
    }
    return CLUSTER_STATIC;
}

static bool has_super_perf_tiers(size_t *perf_out, size_t *secondary_out)
{
    const size_t perf = smaller(MAX_WORKERS, (size_t)sysctl_int("hw.perflevel0.physicalcpu"));
    const size_t secondary = smaller(MAX_WORKERS, (size_t)sysctl_int("hw.perflevel1.physicalcpu"));
    if (perf_out) *perf_out = perf;
    if (secondary_out) *secondary_out = secondary;
    return perf > 0 && secondary > 0 &&
        perflevel_name_is(0, "Super") && perflevel_name_is(1, "Performance");
}

static size_t tier_clusters(size_t cpus, const char *cpusperl2_key, size_t fallback_per_cluster)
{
    if (cpus == 0) return 0;
    const int per_l2 = sysctl_int(cpusperl2_key);
    const size_t width = per_l2 > 0 ? (size_t)per_l2 : fallback_per_cluster;
    return width > 0 ? (cpus + width - 1) / width : 1;
}

static void default_config(int *sme_threads, int *neon_threads)
{
    size_t perf = 0, secondary = 0;
    const bool two_tier = has_super_perf_tiers(&perf, &secondary);
    const int online = sysctl_int("hw.activecpu");
    const size_t topology = perf + secondary;
    const size_t budget = smaller(MAX_WORKERS, online > 0 ? (size_t)online :
                                    (topology > 0 ? topology : DEFAULT_SME + DEFAULT_NEON));
    const int requested_sme = requested_threads("HYBRID_SME_THREADS");
    const int requested_neon = requested_threads("HYBRID_NEON_THREADS");
    size_t sme_default = perf > 0 ? smaller(DEFAULT_SME, perf) : DEFAULT_SME;
    /* Uniform static keeps all workers at high QoS so Darwin balances across
     * Super and Performance tiers. Opt-in HYBRID_SME_STATIC_QOS=1 uses
     * documented QoS tiering (USER_INTERACTIVE on Super + DEFAULT on Performance)
     * and sizes the SME worker count to the physical L2 cluster count per tier
     * (3+15 on 18-core M5 Pro), leaving intra-tier cluster placement to the OS
     * scheduler. */
    size_t neon_default = two_tier ? secondary : DEFAULT_NEON;
    const bool qos_static = two_tier && static_qos_requested();
    if (qos_static) {
        const size_t super_clusters = tier_clusters(perf, "hw.perflevel0.cpusperl2", perf);
        const size_t perf_clusters = tier_clusters(secondary, "hw.perflevel1.cpusperl2", 6);
        sme_default = smaller(budget, super_clusters + perf_clusters);
        neon_default = budget > sme_default ? budget - sme_default : 0;
    }

    size_t sme, neon;
    if (requested_sme < 0 && requested_neon >= 0) {
        neon = smaller((size_t)requested_neon, budget);
        sme = smaller(sme_default, budget - neon);
    } else {
        sme = smaller(requested_sme < 0 ? sme_default : (size_t)requested_sme, budget);
        const size_t neon_fallback = (qos_static && requested_sme >= 0) ? (budget - sme) : neon_default;
        neon = smaller(requested_neon < 0 ? neon_fallback : (size_t)requested_neon, budget - sme);
    }
    if (sme + neon == 0) sme = 1;
    *sme_threads = (int)sme;
    *neon_threads = (int)neon;
}

int hybrid_dgemm_get_config(int *svl_bytes, int *sme_threads, int *neon_threads)
{
    const int svl = streaming_vector_bytes();
    int sme = 0, neon = 0;
    if (svl == 64 && (sme_threads || neon_threads)) {
        pthread_mutex_lock(&submission);
        if (active_pool) {
            sme = active_pool->sme_threads;
            neon = active_pool->neon_threads;
        } else {
            default_config(&sme, &neon);
        }
        pthread_mutex_unlock(&submission);
    }
    if (svl_bytes) *svl_bytes = svl;
    if (sme_threads) *sme_threads = sme;
    if (neon_threads) *neon_threads = neon;
    return svl == 64;
}

static void destroy_pool(sme_pool_t *pool)
{
    if (!pool) return;
    atomic_store_explicit(&pool->startup_abort, true, memory_order_release);
    pthread_mutex_lock(&pool->mutex);
    pool->stopping = true;
    pthread_cond_broadcast(&pool->available);
    pthread_mutex_unlock(&pool->mutex);
    for (int i = 0; i < pool->worker_count; ++i) {
        pthread_join(pool->workers[i].thread, NULL);
        free(pool->workers[i].scratch);
    }
    pthread_cond_destroy(&pool->finished);
    pthread_cond_destroy(&pool->available);
    pthread_mutex_destroy(&pool->mutex);
    free(pool->shared_a);
    free(pool->shared_b);
    free(pool->a_slots);
    free(pool->b_slots);
    free(pool);
}

static void cleanup_pool(void)
{
    if (getpid() != owner_pid) return;
    pthread_mutex_lock(&submission);
    atomic_store_explicit(&shutting_down, true, memory_order_relaxed);
    destroy_pool(active_pool);
    active_pool = NULL;
    pthread_mutex_unlock(&submission);
}


static unsigned probe_dynamic_cluster_sme(sme_pool_t *pool)
{
    uint64_t samples[MAX_WORKERS];
    pthread_mutex_lock(&pool->mutex);
    while (pool->sampled_workers != pool->worker_count) {
        pthread_cond_wait(&pool->finished, &pool->mutex);
    }
    for (int i = 0; i < pool->worker_count; ++i) samples[i] = pool->workers[i].startup_placement;
    pthread_mutex_unlock(&pool->mutex);
    return hybrid_sme_probe_placement(samples, (size_t)pool->worker_count, pool->cpu_budget);
}

/* The caller holds the process-wide submission lock. Publish the pool only
 * after every thread has started; failure unwinds all partial allocations. */
static sme_pool_t *create_pool(int sme, int neon)
{
    const size_t total = (size_t)sme + (size_t)neon;
    const size_t bytes = sizeof(sme_pool_t) + total * sizeof(gemm_worker_t);
    void *storage = NULL;
    if (posix_memalign(&storage, _Alignof(sme_pool_t), bytes) != 0) return NULL;
    sme_pool_t *pool = storage;
    memset(pool, 0, bytes);
    pool->sme_threads = sme;
    pool->neon_threads = neon;
    const cluster_mode_t mode = requested_cluster_mode();
    pool->requested_cluster_mode = mode;
    pool->requested_static_qos = (mode == CLUSTER_STATIC && static_qos_requested());
    const bool tpidr_dynamic = (mode == CLUSTER_PER_TILE || mode == CLUSTER_STICKY);
    pool->sampling_placement = tpidr_dynamic;
    atomic_init(&pool->placement_failed, false);
    atomic_init(&pool->startup_abort, false);
    atomic_init(&pool->startup_arrived, 0);
    atomic_init(&pool->shared_queue.next, 0);
#ifdef HYBRID_DGEMM_STATS
    pool->inject_failed_placement = getenv("HYBRID_SME_CLUSTER_INJECT_INVALID") != NULL;
#endif
    if (pool->sampling_placement) {
        const int active_cpus = sysctl_int("hw.activecpu");
        pool->cpu_budget = active_cpus > 64 ? (unsigned)active_cpus : 64;
        for (int i = 0; i < HYBRID_MAX_CLUSTERS; ++i) atomic_init(&pool->cluster_sme[i].busy, 0);
    }

    if (pthread_mutex_init(&pool->mutex, NULL) != 0) goto fail_pool;
    if (pthread_cond_init(&pool->available, NULL) != 0) goto fail_mutex;
    if (pthread_cond_init(&pool->finished, NULL) != 0) goto fail_available;

    size_t perf = 0, secondary = 0;
    const bool two_tier = has_super_perf_tiers(&perf, &secondary);
    const bool tiered_qos = two_tier && (mode != CLUSTER_STATIC || static_qos_requested());
    /* Hold Super QoS identical (USER_INTERACTIVE) across all QoS-tiered modes
     * so comparisons isolate cluster scheduling rather than QoS tier differences. */
    const qos_class_t tier0_qos = QOS_CLASS_USER_INTERACTIVE;
    const qos_class_t tier1_qos = tiered_qos ? QOS_CLASS_DEFAULT : QOS_CLASS_USER_INTERACTIVE;
    pool->tiered_qos_active = tiered_qos;
    pool->tier0_qos_applied = (uint32_t)tier0_qos;
    pool->tier1_qos_applied = (uint32_t)tier1_qos;

    size_t tier0_sme = 0, tier0_neon = 0;
    if (tiered_qos) {
        const size_t super_clusters = tier_clusters(perf, "hw.perflevel0.cpusperl2", perf);
        tier0_sme = sme > 0 ? smaller((size_t)sme, super_clusters) : 0;
        tier0_neon = perf > tier0_sme ? smaller(perf - tier0_sme, (size_t)neon) : 0;
    }

    pthread_attr_t attr;
    if (pthread_attr_init(&attr) != 0) goto fail_finished;
    for (size_t i = 0; i < total; ++i) {
        qos_class_t qos = QOS_CLASS_USER_INTERACTIVE;
        bool init_sme = i < (size_t)sme;
        if (tiered_qos) {
            const bool is_tier0 = i < (size_t)sme
                ? (i < tier0_sme)
                : ((i - (size_t)sme) < tier0_neon);
            qos = is_tier0 ? tier0_qos : QOS_CLASS_DEFAULT;
        }
        if (pthread_attr_set_qos_class_np(&attr, qos, 0) != 0) {
            ++pool->qos_set_failures;
        }
        gemm_worker_t *worker = &pool->workers[i];
        worker->pool = pool;
        worker->queue = i;
        worker->use_sme = init_sme;
        void *scratch = NULL;
        if (posix_memalign(&scratch, 64, sizeof(tile_scratch_t)) != 0) break;
        worker->scratch = scratch;
        if (pthread_create(&worker->thread, &attr, worker_main, worker) != 0) {
            free(scratch);
            break;
        }
        ++pool->worker_count;
    }
    pthread_attr_destroy(&attr);
    if ((size_t)pool->worker_count == total) {
        if (pool->sampling_placement) {
            pool->detected_clusters = probe_dynamic_cluster_sme(pool);
            if (pool->detected_clusters > 0) {
                pool->cluster_mode = mode;
            } else {
                atomic_store_explicit(&pool->placement_failed, true, memory_order_release);
            }
        }
        return pool;
    }
    destroy_pool(pool);
    return NULL;

fail_finished:
    pthread_cond_destroy(&pool->finished);
fail_available:
    pthread_cond_destroy(&pool->available);
fail_mutex:
    pthread_mutex_destroy(&pool->mutex);
fail_pool:
    free(pool);
    return NULL;
}

/* Called with the pool mutex held after the previous stage has completed. */
static void run_stage(sme_pool_t *pool, size_t tasks, gemm_stage_t stage)
{
    const bool claims_sme = (pool->cluster_mode == CLUSTER_PER_TILE ||
                             pool->cluster_mode == CLUSTER_STICKY) &&
        !atomic_load_explicit(&pool->placement_failed, memory_order_acquire);
    atomic_store_explicit(&pool->shared_queue.next, 0, memory_order_relaxed);
    pool->shared_queue.end = tasks;
    size_t reserve = 0;
    if (stage == COMPUTE_C || stage == PIPELINED_GEMM) {
        if (claims_sme) {
            reserve = NEON_TAIL_RESERVE;
        } else if (pool->sme_threads > 0) {
            reserve = smaller(NEON_TAIL_RESERVE, (size_t)pool->sme_threads * 4);
        }
        /* Clamp tail reserve proportionally on small matrices so NEON threads are not stranded. */
        reserve = smaller(reserve, tasks / 8);
    }
    pool->tail_reserve = reserve;
    pool->stage = stage;
    if (pool->job) pool->job->stage = stage;
    pool->pending = pool->worker_count;
    ++pool->generation;
    pthread_cond_broadcast(&pool->available);
    while (pool->pending != 0) pthread_cond_wait(&pool->finished, &pool->mutex);
}

static double *prepare_shared_panel(double **panel, size_t *capacity, size_t bytes)
{
    if (bytes > *capacity) {
        /* Release the old slab before growing so peak scratch stays bounded. */
        free(*panel);
        *panel = NULL;
        *capacity = 0;
        void *storage = NULL;
        if (posix_memalign(&storage, 64, bytes) != 0) return NULL;
        *panel = storage;
        *capacity = bytes;
    }
    return *panel;
}

static void *prepare_slots(void **buf, size_t *cap, size_t count, size_t elem_size)
{
    if (count > *cap) {
        free(*buf);
        *buf = NULL;
        *cap = 0;
        void *storage = NULL;
        if (posix_memalign(&storage, 128, count * elem_size) != 0) return NULL;
        *buf = storage;
        *cap = count;
    }
    return *buf;
}

static void run_dgemm(sme_pool_t *pool, gemm_job_t *job, size_t tile_cols)
{
    pthread_mutex_lock(&pool->mutex);
    pool->job = job;
    job->tile_cols = tile_cols;
    const size_t total_tile_rows = job->tile_rows;
    const size_t k = (size_t)job->matrix.k;
    const size_t a_capacity = SHARED_A_BYTES / sizeof(double) / TILE_M / k;
    const size_t b_capacity = SHARED_B_BYTES / sizeof(double) / TILE_N / k;

    /* Partition M into balanced slabs when A exceeds SHARED_A_BYTES so large M/K
     * matrices stay on the pipelined direct-to-C path within the same scratch cap. */
    size_t m_slab_step = total_tile_rows;
    if (tile_cols > 1 && a_capacity > 0 && total_tile_rows > a_capacity) {
        const size_t n_slabs = (total_tile_rows + a_capacity - 1) / a_capacity;
        m_slab_step = (total_tile_rows + n_slabs - 1) / n_slabs;
    }

    for (size_t r_start = 0; r_start < total_tile_rows; r_start += m_slab_step) {
        job->row_slab_start = r_start;
        job->tile_rows = smaller(m_slab_step, total_tile_rows - r_start);
        job->shared_a = NULL;
        job->shared_b = NULL;
        job->a_slots = NULL;
        job->b_slots = NULL;
        job->pack_a_tasks = 0;

        if (tile_cols > 1 && job->tile_rows <= a_capacity) {
            job->shared_a = prepare_shared_panel(&pool->shared_a, &pool->shared_a_bytes,
                                                 job->tile_rows * k * TILE_M * sizeof(double));
            if (job->shared_a) job->pack_a_tasks = job->tile_rows * job->k_panels;
        }
        size_t shared_cols = smaller(tile_cols, b_capacity);
        if (job->tile_rows > 1 && shared_cols > 0) {
            job->shared_b = prepare_shared_panel(&pool->shared_b, &pool->shared_b_bytes,
                                                 shared_cols * k * TILE_N * sizeof(double));
        }
        if (!job->shared_b) shared_cols = tile_cols;
        job->k_block = (job->shared_a && job->shared_b) ? SHARED_K_BLOCK : PANEL_K;

        if (job->shared_a && job->shared_b && shared_cols > 0) {
            job->a_slots = prepare_slots((void **)&pool->a_slots, &pool->a_slots_cap,
                                         job->tile_rows, sizeof(a_slot_t));
            job->b_slots = prepare_slots((void **)&pool->b_slots, &pool->b_slots_cap,
                                         shared_cols, sizeof(b_slot_t));
        }

        if (job->a_slots && job->b_slots &&
            (pool->cluster_mode != CLUSTER_STATIC || pool->neon_threads > 0)) {
            /* Single barrier-free pipelined pass across all tile columns using monotonic ring slots. */
            job->slab_start = 0;
            job->slab_cols = tile_cols;
            job->b_slot_count = shared_cols;
            atomic_init(&job->a_pack_cursor, 0);
            atomic_init(&job->b_pack_cursor, 0);
            for (size_t tr = 0; tr < job->tile_rows; ++tr) {
                atomic_init(&job->a_slots[tr].chunks_claimed, 0);
                atomic_init(&job->a_slots[tr].chunks_done, 0);
            }
            for (size_t s = 0; s < shared_cols; ++s) {
                atomic_init(&job->b_slots[s].active_tc, s);
                atomic_init(&job->b_slots[s].chunks_claimed, 0);
                atomic_init(&job->b_slots[s].chunks_done, 0);
                atomic_init(&job->b_slots[s].tiles_done, 0);
            }
            run_stage(pool, tile_cols * job->tile_rows, PIPELINED_GEMM);
        } else {
            job->b_slot_count = 0;
            for (size_t start = 0; start < tile_cols; start += shared_cols) {
                job->slab_start = start;
                job->slab_cols = smaller(shared_cols, tile_cols - start);
                const size_t b_tasks = job->shared_b ? job->slab_cols * job->k_panels : 0;
                const size_t packing_tasks = job->pack_a_tasks + b_tasks;
                if (packing_tasks > 0) run_stage(pool, packing_tasks, PACK_INPUTS);
                job->pack_a_tasks = 0;
                run_stage(pool, job->slab_cols * job->tile_rows, COMPUTE_C);
            }
        }
    }
    pool->job = NULL;
    pthread_mutex_unlock(&pool->mutex);
}

static int hybrid_scale_c(int order, int m, int n, double beta, double *c, int ldc)
{
    if ((order != HYBRID_ROW_MAJOR && order != HYBRID_COL_MAJOR) || m < 0 || n < 0) return -1;
    if (m == 0 || n == 0) return 0;
    const int outer = (order == HYBRID_ROW_MAJOR) ? m : n;
    const int inner = (order == HYBRID_ROW_MAJOR) ? n : m;
    if (!c || ldc < inner) return -1;
    if (beta == 1.0) return 0;
    const size_t stride = (size_t)ldc;
    if (beta == 0.0) {
        /* Never read C when beta == 0.0 (safe on NaN-initialized C). */
        for (int o = 0; o < outer; ++o) {
            memset(c + (size_t)o * stride, 0, (size_t)inner * sizeof(double));
        }
        return 0;
    }
    for (int o = 0; o < outer; ++o) {
        double *row = c + (size_t)o * stride;
        for (int i = 0; i < inner; ++i) row[i] *= beta;
    }
    return 0;
}

int hybrid_dgemm(int order, int trans_a, int trans_b, int m, int n, int k,
                            double alpha, const double *a, int lda,
                            const double *b, int ldb, double beta, double *c, int ldc)
{
    if (!hybrid_dgemm_available()) return -1;
    const dgemm_matrix_t mat = {
        .order = order, .trans_a = trans_a, .trans_b = trans_b, .m = m, .n = n, .k = k,
        .alpha = alpha, .a = a, .lda = lda, .b = b, .ldb = ldb,
        .beta = beta, .c = c, .ldc = ldc,
    };
    if (validate_dgemm(&mat) != 0) return -1;
    if (m == 0 || n == 0) return 0;
    if (!has_product(&mat)) return hybrid_scale_c(order, m, n, beta, c, ldc);

    const bool c_row = order == HYBRID_ROW_MAJOR;
    const size_t tile_cols = ((size_t)n + TILE_N - 1) / TILE_N;
    gemm_job_t job = {
        .matrix = mat,
        .a = matrix_strides(c_row == (trans_a == HYBRID_NO_TRANS), lda),
        .b = matrix_strides(c_row == (trans_b == HYBRID_NO_TRANS), ldb),
        .tile_rows = ((size_t)m + TILE_M - 1) / TILE_M,
        .k_panels = ((size_t)k + PANEL_K - 1) / PANEL_K,
    };
    if (job.tile_rows > SIZE_MAX / tile_cols || job.k_panels > SIZE_MAX / tile_cols) return -1;

    /* Serialize submissions and retain the caller's stack job until the final
     * worker completes, including when another thread requests cancellation. */
    int previous_cancel_state;
    pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &previous_cancel_state);
    pthread_mutex_lock(&submission);
    if (!active_pool && !atomic_load_explicit(&shutting_down, memory_order_relaxed)) {
        if (!cleanup_registered) cleanup_registered = atexit(cleanup_pool) == 0;
        if (cleanup_registered) {
            int sme, neon;
            default_config(&sme, &neon);
            active_pool = create_pool(sme, neon);
        }
    }
    const int rc = active_pool ? 0 : -1;
    if (active_pool) run_dgemm(active_pool, &job, tile_cols);
    pthread_mutex_unlock(&submission);
    pthread_setcancelstate(previous_cancel_state, NULL);
    return rc;
}

static const char *cluster_mode_to_name(cluster_mode_t mode, bool tiered_qos)
{
    switch (mode) {
    case CLUSTER_PER_TILE: return "per-tile";
    case CLUSTER_STICKY:   return "sticky";
    case CLUSTER_STATIC:
    default:
        return tiered_qos ? "static_qos" : "static";
    }
}


static const char *pool_requested_mode_name(const sme_pool_t *pool)
{
    if (!pool) return "uninit";
    return cluster_mode_to_name(pool->requested_cluster_mode, pool->requested_static_qos);
}

static const char *pool_active_mode_name(const sme_pool_t *pool)
{
    if (!pool) return "uninit";
    if (pool->cluster_mode == CLUSTER_PER_TILE || pool->cluster_mode == CLUSTER_STICKY) {
        if (atomic_load_explicit(&pool->placement_failed, memory_order_acquire)) {
            return pool->tiered_qos_active ? "static_qos" : "static";
        }
        return cluster_mode_to_name(pool->cluster_mode, pool->tiered_qos_active);
    }
    return pool->tiered_qos_active ? "static_qos" : "static";
}

static void copy_mode_field(char dst[16], const char *src)
{
    const size_t n = strlen(src);
    const size_t lim = n < 15 ? n : 15;
    memcpy(dst, src, lim);
    dst[lim] = '\0';
}

static uint32_t count_active_sme_workers(const sme_pool_t *pool)
{
    if (!pool) return 0;
    return pool->sme_threads > 0 ? (uint32_t)pool->sme_threads : 0u;
}

int hybrid_dgemm_runtime_status(hybrid_dgemm_status_t *out)
{
    if (!out) return 0;
    memset(out, 0, sizeof(*out));
    if (getpid() != owner_pid) {
        copy_mode_field(out->active_mode, "uninit");
        copy_mode_field(out->requested_mode, "uninit");
        return 0;
    }
    pthread_mutex_lock(&submission);
    const sme_pool_t *pool = active_pool;
    copy_mode_field(out->active_mode, pool_active_mode_name(pool));
    copy_mode_field(out->requested_mode, pool_requested_mode_name(pool));
    int initialized = 0;
    if (pool) {
        initialized = 1;
        out->sme_threads = pool->sme_threads;
        out->neon_threads = pool->neon_threads;
        out->detected_clusters = pool->detected_clusters;
        out->placement_failed =
            atomic_load_explicit(&pool->placement_failed, memory_order_acquire) ? 1u : 0u;
        out->qos_set_failures = pool->qos_set_failures;
        out->tier0_qos = pool->tier0_qos_applied;
        out->tier1_qos = pool->tier1_qos_applied;
        out->active_sme_count = count_active_sme_workers(pool);
    }
    pthread_mutex_unlock(&submission);
    return initialized;
}

#ifdef HYBRID_DGEMM_STATS
uint64_t hybrid_sme_neon_bench_tiles(void)
{
    if (getpid() != owner_pid) return 0;
    return atomic_load_explicit(&completed_sme_tiles, memory_order_relaxed);
}

int hybrid_sme_neon_cluster_stats(uint64_t *sme, uint64_t *neon, uint64_t *events)
{
    if (getpid() != owner_pid) return 0;
    pthread_mutex_lock(&submission);
    if (active_pool) {
        for (int i = 0; i < active_pool->worker_count; ++i) {
            const gemm_worker_t *worker = &active_pool->workers[i];
            for (int c = 0; c < HYBRID_MAX_CLUSTERS; ++c) {
                sme[c] += worker->cluster_sme_tiles[c];
                neon[c] += worker->cluster_neon_tiles[c];
            }
            for (int j = 0; j < 4; ++j) events[j] += worker->cluster_events[j];
        }
        if (active_pool->detected_clusters) {
            for (int c = 0; c < HYBRID_MAX_CLUSTERS; ++c) {
                events[4] += (uint64_t)atomic_load_explicit(&active_pool->cluster_sme[c].busy,
                                                          memory_order_relaxed);
            }
        }
    }
    const int clusters = active_pool ? (int)active_pool->detected_clusters : 0;
    pthread_mutex_unlock(&submission);
    return clusters;
}


static sme_pool_t *alloc_test_pool(size_t n_workers)
{
    const size_t bytes = sizeof(sme_pool_t) + n_workers * sizeof(gemm_worker_t);
    void *storage = NULL;
    if (posix_memalign(&storage, _Alignof(sme_pool_t), bytes) != 0) return NULL;
    sme_pool_t *pool = storage;
    memset(pool, 0, bytes);
    pool->worker_count = (int)n_workers;
    atomic_init(&pool->placement_failed, false);
    atomic_init(&pool->startup_abort, false);
    atomic_init(&pool->startup_arrived, 0);
    atomic_init(&pool->shared_queue.next, 0);
    for (int c = 0; c < HYBRID_MAX_CLUSTERS; ++c) atomic_init(&pool->cluster_sme[c].busy, 0);
    for (size_t i = 0; i < n_workers; ++i) {
        pool->workers[i].pool = pool;
        pool->workers[i].queue = i;
    }
    return pool;
}


static sme_pool_t *swap_active_pool_for_test(sme_pool_t *replacement)
{
    pthread_mutex_lock(&submission);
    sme_pool_t *prev = active_pool;
    active_pool = replacement;
    pthread_mutex_unlock(&submission);
    return prev;
}

int hybrid_sme_neon_test_placement_failure(void)
{
    bool ok = true;
    for (int tiered = 0; tiered <= 1 && ok; ++tiered) {
        sme_pool_t *pool = alloc_test_pool(2);
        if (!pool) return 0;
        pool->cpu_budget = 64;
        pool->sme_threads = 1;
        pool->neon_threads = 1;
        pool->detected_clusters = 3;
        pool->requested_cluster_mode = CLUSTER_STICKY;
        pool->cluster_mode = CLUSTER_STICKY;
        pool->tiered_qos_active = tiered != 0;
        pool->workers[0].use_sme = false;
        pool->workers[1].use_sme = true;

        sme_pool_t *saved = swap_active_pool_for_test(pool);
        int slot_a = -1, slot_b = -1;
        hybrid_dgemm_status_t st;

        if (!elect_tile_kernel(&pool->workers[0], &slot_a, 0x1001, NULL) || slot_a != 1) ok = false;
        if (elect_tile_kernel(&pool->workers[1], &slot_b, 0x1002, NULL) || slot_b != -1) ok = false;
        if (!elect_tile_kernel(&pool->workers[1], &slot_b, 0x2002, NULL) || slot_b != 2) ok = false;

        /* Before decode failure: active_mode and requested_mode both report "sticky". */
        if (!hybrid_dgemm_runtime_status(&st) ||
            st.placement_failed != 0 ||
            strcmp(st.requested_mode, "sticky") != 0 ||
            strcmp(st.active_mode, "sticky") != 0) {
            ok = false;
        }

        /* Inject UINT64_MAX: triggers permanent fallback to static/static_qos. */
        if (elect_tile_kernel(&pool->workers[0], &slot_a, UINT64_MAX, NULL) || slot_a != -1) ok = false;
        if (elect_tile_kernel(&pool->workers[0], &slot_a, 0x1001, NULL) || slot_a != -1) ok = false;
        if (!elect_tile_kernel(&pool->workers[1], &slot_b, 0x1002, NULL) || slot_b != -1) ok = false;
        for (int c = 0; c < HYBRID_MAX_CLUSTERS; ++c) {
            if (atomic_load_explicit(&pool->cluster_sme[c].busy, memory_order_relaxed)) ok = false;
        }
        if (!atomic_load_explicit(&pool->placement_failed, memory_order_relaxed) ||
            pool->workers[0].cluster_events[2] != 1 ||
            pool->workers[1].cluster_events[0] != 1 ||
            active_tail_reserve(pool, CLUSTER_STICKY, false, NEON_TAIL_RESERVE) != 0) {
            ok = false;
        }

        /* After decode failure: runtime_status MUST report placement_failed=1,
         * requested_mode="sticky", and active_mode="static" or "static_qos" (!= "sticky"). */
        const char *expect_fallback = tiered ? "static_qos" : "static";
        if (!hybrid_dgemm_runtime_status(&st) ||
            st.placement_failed != 1 ||
            strcmp(st.requested_mode, "sticky") != 0 ||
            strcmp(st.active_mode, "sticky") == 0 ||
            strcmp(st.active_mode, expect_fallback) != 0) {
            ok = false;
        }

        /* Also verify per-tile fallback status reporting. */
        pool->requested_cluster_mode = CLUSTER_PER_TILE;
        pool->cluster_mode = CLUSTER_PER_TILE;
        if (!hybrid_dgemm_runtime_status(&st) ||
            st.placement_failed != 1 ||
            strcmp(st.requested_mode, "per-tile") != 0 ||
            strcmp(st.active_mode, expect_fallback) != 0) {
            ok = false;
        }


        /* Single-tier static_qos request truthfully distinguishes requested vs active mode. */
        pool->requested_cluster_mode = CLUSTER_STATIC;
        pool->requested_static_qos = true;
        pool->cluster_mode = CLUSTER_STATIC;
        pool->tiered_qos_active = false;
        if (!hybrid_dgemm_runtime_status(&st) ||
            strcmp(st.requested_mode, "static_qos") != 0 ||
            strcmp(st.active_mode, "static") != 0) {
            ok = false;
        }

        swap_active_pool_for_test(saved);
        free(pool);
    }
    return ok ? 1 : 0;
}


int hybrid_sme_neon_test_mode_precedence(void)
{
    static const char *const keys[] = {
        "HYBRID_SME_THREADS",
        "HYBRID_NEON_THREADS",
        "HYBRID_SME_STATIC_QOS",
        "HYBRID_SME_DYNAMIC_CLUSTER",
        "HYBRID_SME_CLUSTER_SCHEDULE",
    };
    enum { N_KEYS = (int)(sizeof keys / sizeof keys[0]) };
    char *saved[N_KEYS] = {NULL};
    for (int i = 0; i < N_KEYS; ++i) {
        const char *v = getenv(keys[i]);
        if (v) {
            saved[i] = strdup(v);
            if (!saved[i]) {
                for (int j = 0; j < i; ++j) {
                    if (saved[j]) {
                        setenv(keys[j], saved[j], 1);
                        free(saved[j]);
                    }
                }
                return 0;
            }
        }
        unsetenv(keys[i]);
    }

    bool ok = true;
    /* Default -> CLUSTER_STATIC */
    if (requested_cluster_mode() != CLUSTER_STATIC) ok = false;

    /* Non-"1" DYNAMIC_CLUSTER values must stay CLUSTER_STATIC */
    setenv("HYBRID_SME_DYNAMIC_CLUSTER", "0", 1);
    if (requested_cluster_mode() != CLUSTER_STATIC) ok = false;
    setenv("HYBRID_SME_DYNAMIC_CLUSTER", "true", 1);
    if (requested_cluster_mode() != CLUSTER_STATIC) ok = false;

    /* DYNAMIC_CLUSTER=1 -> sticky by default, per-tile on request */
    setenv("HYBRID_SME_DYNAMIC_CLUSTER", "1", 1);
    if (requested_cluster_mode() != CLUSTER_STICKY) ok = false;
    setenv("HYBRID_SME_CLUSTER_SCHEDULE", "per-tile", 1);
    if (requested_cluster_mode() != CLUSTER_PER_TILE) ok = false;
    unsetenv("HYBRID_SME_CLUSTER_SCHEDULE");

    /* Invalid thread overrides and explicit STATIC_QOS=0 do NOT override DYNAMIC_CLUSTER */
    setenv("HYBRID_SME_THREADS", "abc", 1);
    if (requested_cluster_mode() != CLUSTER_STICKY) ok = false;
    setenv("HYBRID_SME_THREADS", "", 1);
    if (requested_cluster_mode() != CLUSTER_STICKY) ok = false;
    unsetenv("HYBRID_SME_THREADS");
    setenv("HYBRID_NEON_THREADS", "xyz", 1);
    if (requested_cluster_mode() != CLUSTER_STICKY) ok = false;
    unsetenv("HYBRID_NEON_THREADS");
    setenv("HYBRID_SME_STATIC_QOS", "0", 1);
    if (requested_cluster_mode() != CLUSTER_STICKY) ok = false;

    /* STATIC_QOS=1 overrides DYNAMIC_CLUSTER */
    setenv("HYBRID_SME_STATIC_QOS", "1", 1);
    if (requested_cluster_mode() != CLUSTER_STATIC) ok = false;
    unsetenv("HYBRID_SME_STATIC_QOS");

    /* Explicit valid HYBRID_SME_THREADS / HYBRID_NEON_THREADS overrides DYNAMIC_CLUSTER */
    setenv("HYBRID_SME_THREADS", "4", 1);
    if (requested_cluster_mode() != CLUSTER_STATIC) ok = false;
    unsetenv("HYBRID_SME_THREADS");
    setenv("HYBRID_NEON_THREADS", "8", 1);
    if (requested_cluster_mode() != CLUSTER_STATIC) ok = false;
    unsetenv("HYBRID_NEON_THREADS");
    unsetenv("HYBRID_SME_DYNAMIC_CLUSTER");

    for (int i = 0; i < N_KEYS; ++i) {
        if (saved[i]) {
            setenv(keys[i], saved[i], 1);
            free(saved[i]);
        } else {
            unsetenv(keys[i]);
        }
    }
    return ok ? 1 : 0;
}
#endif

#else

#include <string.h>

int hybrid_dgemm_available(void)
{
    return 0;
}

int hybrid_dgemm_get_config(int *svl_bytes, int *sme_threads, int *neon_threads)
{
    if (svl_bytes) *svl_bytes = 0;
    if (sme_threads) *sme_threads = 0;
    if (neon_threads) *neon_threads = 0;
    return 0;
}

int hybrid_dgemm(int order, int trans_a, int trans_b, int m, int n, int k,
                            double alpha, const double *a, int lda,
                            const double *b, int ldb, double beta, double *c, int ldc)
{
    (void)order; (void)trans_a; (void)trans_b; (void)m; (void)n; (void)k;
    (void)alpha; (void)a; (void)lda; (void)b; (void)ldb; (void)beta; (void)c; (void)ldc;
    return -1;
}

int hybrid_dgemm_runtime_status(hybrid_dgemm_status_t *out)
{
    if (out) {
        memset(out, 0, sizeof(*out));
        memcpy(out->active_mode, "uninit", 7);
        memcpy(out->requested_mode, "uninit", 7);
    }
    return 0;
}

#ifdef HYBRID_DGEMM_STATS
uint64_t hybrid_sme_neon_bench_tiles(void)
{
    return 0;
}

int hybrid_sme_neon_cluster_stats(uint64_t *sme, uint64_t *neon, uint64_t *events)
{
    (void)sme;
    (void)neon;
    (void)events;
    return 0;
}

#endif

#endif
