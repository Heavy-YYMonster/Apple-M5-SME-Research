#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE
#endif

#include "../src/hybrid_dgemm.h"
#include "../src/hybrid_dgemm_internal.h"

#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(__APPLE__) && defined(__aarch64__)
#include <sys/mman.h>
#include <sys/sysctl.h>
#include <unistd.h>
#endif

static void fill_pattern(double *p, size_t n, uint64_t seed)
{
    uint64_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        p[i] = ((double)((int64_t)(s >> 11)) / (double)(1ULL << 52)) - 0.5;
    }
}

static bool test_sme_abi_probes(void)
{
    const size_t max_kc = 65;
    double *pa = NULL, *pb = NULL, *acc = NULL;
    if (posix_memalign((void **)&pa, 64, 4 * 16 * max_kc * sizeof(double)) != 0 ||
        posix_memalign((void **)&pb, 64, 2 * 16 * max_kc * sizeof(double)) != 0 ||
        posix_memalign((void **)&acc, 64, 64 * 64 * sizeof(double)) != 0) {
        free(pa); free(pb); free(acc);
        return false;
    }
    fill_pattern(pa, 4 * 16 * max_kc, 101);
    fill_pattern(pb, 2 * 16 * max_kc, 202);
    memset(acc, 0, 64 * 64 * sizeof(double));

    const size_t kcs[] = {0, 1, 2, 3, 4, 5, 16, 65};
    const size_t ags[] = {0, 1, 2, 3, 4};
    const size_t bgs[] = {0, 1, 2};
    bool ok = true;
    for (size_t ki = 0; ki < sizeof(kcs) / sizeof(kcs[0]) && ok; ++ki) {
        for (size_t ai = 0; ai < sizeof(ags) / sizeof(ags[0]) && ok; ++ai) {
            for (size_t bi = 0; bi < sizeof(bgs) / sizeof(bgs[0]) && ok; ++bi) {
                for (int cont = 0; cont <= 1 && ok; ++cont) {
                    int rc = hybrid_sme_f64_test_macro_abi(kcs[ki], pa, pb, acc,
                                                           ags[ai], bgs[bi], 64, cont);
                    if (rc != 0) {
                        fprintf(stderr, "macro ABI probe failed rc=%d kc=%zu ag=%zu bg=%zu cont=%d\n",
                                rc, kcs[ki], ags[ai], bgs[bi], cont);
                        ok = false;
                    }
                }
                for (int bm = 0; bm <= 2 && ok; ++bm) {
                    int rc1 = hybrid_sme_f64_test_colmajor_abi(kcs[ki], pa, pb, acc,
                                                               ags[ai], bgs[bi], 64, bm, -0.75, 0.5);
                    int rc2 = hybrid_sme_f64_test_rowmajor_abi(kcs[ki], pa, pb, acc,
                                                               ags[ai], bgs[bi], 64, bm, -0.75, 0.5);
                    if (rc1 != 0 || rc2 != 0) {
                        fprintf(stderr, "direct ABI probe failed rc=(%d,%d) kc=%zu ag=%zu bg=%zu bm=%d\n",
                                rc1, rc2, kcs[ki], ags[ai], bgs[bi], bm);
                        ok = false;
                    }
                }
            }
        }
    }
    free(pa); free(pb); free(acc);
    return ok;
}

static bool test_error_and_degenerate_paths(void)
{
    double buf[64] = {0};
    if (hybrid_dgemm(999, HYBRID_NO_TRANS, HYBRID_NO_TRANS, 4, 4, 4,
                     1.0, buf, 4, buf, 4, 0.0, buf + 32, 4) == 0) return false;
    if (hybrid_dgemm(HYBRID_COL_MAJOR, 999, HYBRID_NO_TRANS, 4, 4, 4,
                     1.0, buf, 4, buf, 4, 0.0, buf + 32, 4) == 0) return false;
    if (hybrid_dgemm(HYBRID_COL_MAJOR, HYBRID_NO_TRANS, HYBRID_NO_TRANS, -1, 4, 4,
                     1.0, buf, 4, buf, 4, 0.0, buf + 32, 4) == 0) return false;
    if (hybrid_dgemm(HYBRID_COL_MAJOR, HYBRID_NO_TRANS, HYBRID_NO_TRANS, 4, 4, 4,
                     1.0, buf, 4, buf, 4, 0.0, buf, 4) == 0) return false;
    if (hybrid_dgemm(HYBRID_COL_MAJOR, HYBRID_NO_TRANS, HYBRID_NO_TRANS, 0, 4, 4,
                     1.0, NULL, 1, NULL, 1, 0.0, NULL, 1) != 0) return false;
    if (hybrid_dgemm(HYBRID_COL_MAJOR, HYBRID_NO_TRANS, HYBRID_NO_TRANS, 4, 0, 4,
                     1.0, NULL, 1, NULL, 1, 0.0, NULL, 1) != 0) return false;

    double cnan[16];
    for (int i = 0; i < 16; ++i) cnan[i] = NAN;
    if (hybrid_dgemm(HYBRID_COL_MAJOR, HYBRID_NO_TRANS, HYBRID_NO_TRANS, 4, 4, 0,
                     1.0, NULL, 1, NULL, 1, 0.0, cnan, 4) != 0) return false;
    for (int i = 0; i < 16; ++i) {
        if (cnan[i] != 0.0) return false;
    }
    double anan[16], bnan[16];
    for (int i = 0; i < 16; ++i) {
        anan[i] = NAN;
        bnan[i] = NAN;
        cnan[i] = 3.0;
    }
    if (hybrid_dgemm(HYBRID_ROW_MAJOR, HYBRID_NO_TRANS, HYBRID_NO_TRANS, 4, 4, 4,
                     0.0, anan, 4, bnan, 4, 2.0, cnan, 4) != 0) return false;
    for (int i = 0; i < 16; ++i) {
        if (cnan[i] != 6.0) return false;
    }
    if (hybrid_dgemm(HYBRID_COL_MAJOR, HYBRID_NO_TRANS, HYBRID_NO_TRANS, 4, 4, 4,
                     0.0, anan, 4, bnan, 4, 1.0, cnan, 4) != 0) return false;
    for (int i = 0; i < 16; ++i) {
        if (cnan[i] != 6.0) return false;
    }
    return true;
}

static double mat_get(const double *p, bool row_major, int ld, int r, int c)
{
    return row_major ? p[(size_t)r * (size_t)ld + (size_t)c]
                     : p[(size_t)c * (size_t)ld + (size_t)r];
}

static bool verify_case(int order, int ta, int tb, int m, int n, int k,
                        int pad_a, int pad_b, int pad_c,
                        double alpha, double beta, uint64_t seed, bool full_check)
{
    const bool c_row = order == HYBRID_ROW_MAJOR;
    const bool a_row = c_row == (ta == HYBRID_NO_TRANS);
    const bool b_row = c_row == (tb == HYBRID_NO_TRANS);
    const int lda = (a_row ? k : m) + pad_a;
    const int ldb = (b_row ? n : k) + pad_b;
    const int ldc = (c_row ? n : m) + pad_c;
    const size_t a_outer = a_row ? (size_t)m : (size_t)k;
    const size_t b_outer = b_row ? (size_t)k : (size_t)n;
    const size_t c_outer = c_row ? (size_t)m : (size_t)n;
    const size_t c_inner = c_row ? (size_t)n : (size_t)m;

    double *a = malloc(a_outer * (size_t)lda * sizeof(double));
    double *b = malloc(b_outer * (size_t)ldb * sizeof(double));
    double *c0 = malloc(c_outer * (size_t)ldc * sizeof(double));
    double *c = malloc(c_outer * (size_t)ldc * sizeof(double));
    if (!a || !b || !c0 || !c) {
        free(a); free(b); free(c0); free(c);
        return false;
    }
    fill_pattern(a, a_outer * (size_t)lda, seed + 1000);
    fill_pattern(b, b_outer * (size_t)ldb, seed + 2000);
    fill_pattern(c0, c_outer * (size_t)ldc, seed + 3000);

    const double sentinel = 987654.321098;
    for (size_t o = 0; o < c_outer; ++o) {
        for (int idx = 0; idx < ldc; ++idx) {
            if ((size_t)idx >= c_inner) {
                c0[o * (size_t)ldc + (size_t)idx] = sentinel;
                c[o * (size_t)ldc + (size_t)idx] = sentinel;
            } else {
                c[o * (size_t)ldc + (size_t)idx] =
                    (beta == 0.0) ? NAN : c0[o * (size_t)ldc + (size_t)idx];
            }
        }
    }

    if (hybrid_dgemm(order, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc) != 0) {
        fprintf(stderr, "hybrid_dgemm failed (%d,%d,%d) order=%d ta=%d tb=%d\n",
                m, n, k, order, ta, tb);
        free(a); free(b); free(c0); free(c);
        return false;
    }

    for (size_t o = 0; o < c_outer; ++o) {
        for (size_t idx = 0; idx < c_inner; ++idx) {
            if (!isfinite(c[o * (size_t)ldc + idx])) {
                fprintf(stderr, "non-finite output (possible dropped tile) (%d,%d,%d) order=%d outer=%zu idx=%zu\n",
                        m, n, k, order, o, idx);
                free(a); free(b); free(c0); free(c);
                return false;
            }
        }
        for (int idx = (int)c_inner; idx < ldc; ++idx) {
            if (c[o * (size_t)ldc + (size_t)idx] != sentinel) {
                fprintf(stderr, "padding overwrite (%d,%d,%d) order=%d outer=%zu idx=%d\n",
                        m, n, k, order, o, idx);
                free(a); free(b); free(c0); free(c);
                return false;
            }
        }
    }

    const int r_step = m > 16 ? m / 8 : 1;
    const int c_step = n > 16 ? n / 8 : 1;
    for (int r = 0; r < m; ++r) {
        if (!full_check && r > 1 && r < m - 2 && (r % r_step) != 0 && (r % 32) != 0) continue;
        for (int col = 0; col < n; ++col) {
            if (!full_check && col > 1 && col < n - 2 && (col % c_step) != 0 && (col % 128) != 0) continue;
            double sum = 0.0, denom = 0.0;
            for (int p = 0; p < k; ++p) {
                const double av = mat_get(a, a_row, lda, r, p);
                const double bv = mat_get(b, b_row, ldb, p, col);
                sum = fma(av, bv, sum);
                denom += fabs(av * bv);
            }
            const double c_init = beta == 0.0 ? 0.0 : mat_get(c0, c_row, ldc, r, col);
            const double ref = alpha * sum + (beta == 0.0 ? 0.0 : beta * c_init);
            const double obs = mat_get(c, c_row, ldc, r, col);
            const double scale = fmax(1.0, fabs(alpha) * denom + fabs(beta * c_init));
            if (!isfinite(obs) || fabs(obs - ref) / scale > 1e-13) {
                fprintf(stderr, "mismatch (%d,%d,%d) order=%d ta=%d tb=%d beta=%g at (%d,%d): obs=%g ref=%g\n",
                        m, n, k, order, ta, tb, beta, r, col, obs, ref);
                free(a); free(b); free(c0); free(c);
                return false;
            }
        }
    }

    free(a); free(b); free(c0); free(c);
    return true;
}

static bool test_numerical_shapes(void)
{
    const struct { int m, n, k; } shapes[] = {
        {1, 1, 1}, {15, 17, 3}, {16, 16, 1}, {16, 16, 2}, {16, 16, 3},
        {32, 16, 5}, {48, 32, 7}, {77, 133, 513}, {96, 256, 600},
    };
    const int orders[] = {HYBRID_COL_MAJOR, HYBRID_ROW_MAJOR};
    const int trans[] = {HYBRID_NO_TRANS, HYBRID_TRANS};
    const struct { double alpha, beta; } scales[] = {{-0.75, 0.0}, {1.1, 1.0}, {0.4, -0.6}};

    for (size_t si = 0; si < sizeof(shapes) / sizeof(shapes[0]); ++si) {
        const int m = shapes[si].m, n = shapes[si].n, k = shapes[si].k;
        const bool full = (size_t)m * (size_t)n <= 2048;
        for (size_t oi = 0; oi < 2; ++oi) {
            for (size_t tai = 0; tai < 2; ++tai) {
                for (size_t tbi = 0; tbi < 2; ++tbi) {
                    for (size_t bi = 0; bi < 3; ++bi) {
                        const int pad = (bi == 2) ? 7 : 0;
                        if (!verify_case(orders[oi], trans[tai], trans[tbi], m, n, k,
                                         pad, pad, pad ? 11 : 0,
                                         scales[bi].alpha, scales[bi].beta,
                                         si * 32 + oi * 16 + tai * 8 + tbi * 4 + bi, full)) {
                            return false;
                        }
                    }
                }
            }
        }
    }

    /* Regression: compact col-major m=32, k=512, lda=32 (second 16-row strip
     * reaches exact array end on last K step — verifies zero past-end UB). */
    if (!verify_case(HYBRID_COL_MAJOR, HYBRID_NO_TRANS, HYBRID_NO_TRANS,
                     32, 32, 512, 0, 0, 0, -0.75, 0.0, 8990, true) ||
        !verify_case(HYBRID_COL_MAJOR, HYBRID_NO_TRANS, HYBRID_NO_TRANS,
                     32, 128, 512, 0, 0, 0, 1.1, 0.5, 8991, true) ||
        !verify_case(HYBRID_COL_MAJOR, HYBRID_NO_TRANS, HYBRID_NO_TRANS,
                     32, 128, 512, 7, 5, 11, -0.75, 0.0, 8992, true)) {
        return false;
    }

    /* Exercise K > SHARED_K_BLOCK (4096) and K > 8192 on both layouts with padded strides. */
    if (!verify_case(HYBRID_COL_MAJOR, HYBRID_NO_TRANS, HYBRID_NO_TRANS,
                     128, 256, 4097, 5, 7, 11, -0.75, 0.0, 9000, false) ||
        !verify_case(HYBRID_COL_MAJOR, HYBRID_NO_TRANS, HYBRID_NO_TRANS,
                     128, 256, 8193, 7, 9, 13, -0.75, 0.0, 9001, false) ||
        !verify_case(HYBRID_ROW_MAJOR, HYBRID_TRANS, HYBRID_NO_TRANS,
                     128, 256, 8193, 7, 9, 13, 0.5, -0.6, 9002, false)) {
        return false;
    }
    return true;
}

typedef struct {
    int tid;
    bool ok;
} concurrent_arg_t;

static void *concurrent_caller(void *opaque)
{
    concurrent_arg_t *arg = opaque;
    arg->ok = true;
    for (int iter = 0; iter < 4 && arg->ok; ++iter) {
        const int order = (arg->tid + iter) % 2 ? HYBRID_ROW_MAJOR : HYBRID_COL_MAJOR;
        const int m = 48 + 19 * arg->tid;
        const int n = 160 + 23 * iter;
        const int k = 257 + 17 * arg->tid;
        arg->ok = verify_case(order, HYBRID_NO_TRANS, HYBRID_TRANS, m, n, k,
                              5, 7, 9, -0.75, iter % 2 ? 0.0 : 0.4,
                              (uint64_t)(5000 + arg->tid * 16 + iter), false);
    }
    return NULL;
}

static bool test_concurrent_callers(void)
{
    pthread_t threads[4];
    concurrent_arg_t args[4];
    for (int i = 0; i < 4; ++i) {
        args[i].tid = i;
        args[i].ok = false;
        if (pthread_create(&threads[i], NULL, concurrent_caller, &args[i]) != 0) {
            for (int j = 0; j < i; ++j) pthread_join(threads[j], NULL);
            return false;
        }
    }
    bool ok = true;
    for (int i = 0; i < 4; ++i) {
        pthread_join(threads[i], NULL);
        if (!args[i].ok) ok = false;
    }
    return ok;
}

static bool test_tail_fault_drain(void)
{
    const struct { int m, n, k; } shapes[] = {
        {64, 256, 64},   /* 4 tiles (clamped tail_reserve = 0) */
        {128, 512, 64},  /* 16 tiles (tail_reserve = 2) */
        {64, 1152, 64},  /* 18 tiles (tail_reserve = 2) */
        {64, 1280, 64},  /* 20 tiles (tail_reserve = 2) */
        {256, 1280, 64}, /* 80 tiles (tail_reserve = 10) */
        {384, 1280, 64}, /* 120 tiles (full NEON_TAIL_RESERVE = 14) */
    };
    for (size_t si = 0; si < sizeof(shapes) / sizeof(shapes[0]); ++si) {
        if (!verify_case(HYBRID_COL_MAJOR, HYBRID_NO_TRANS, HYBRID_NO_TRANS,
                         shapes[si].m, shapes[si].n, shapes[si].k,
                         0, 0, 0, -0.75, 0.0, 7000 + si, shapes[si].m * shapes[si].n <= 81920)) {
            return false;
        }
    }
    uint64_t sme[HYBRID_MAX_CLUSTERS] = {0}, neon[HYBRID_MAX_CLUSTERS] = {0}, ev[5] = {0};
    const int det = hybrid_sme_neon_cluster_stats(sme, neon, ev);
    if (getenv("HYBRID_SME_CLUSTER_INJECT_INVALID") != NULL) {
        hybrid_dgemm_status_t st = {0};
        const int has_st = hybrid_dgemm_runtime_status(&st);
        if (det <= 0 || ev[2] == 0 || ev[4] != 0 ||
            !has_st || st.placement_failed != 1 ||
            (strcmp(st.active_mode, "static") != 0 && strcmp(st.active_mode, "static_qos") != 0) ||
            (strcmp(st.requested_mode, "sticky") != 0 && strcmp(st.requested_mode, "per-tile") != 0)) {
            fprintf(stderr, "fault-injection check failed: det=%d ev=[%llu,%llu,%llu,%llu,%llu] active=%s req=%s pf=%u\n",
                    det, ev[0], ev[1], ev[2], ev[3], ev[4], st.active_mode, st.requested_mode, st.placement_failed);
            return false;
        }
    }
    const char *static_qos = getenv("HYBRID_SME_STATIC_QOS");
    if (static_qos && strcmp(static_qos, "1") == 0 && det != 0) {
        fprintf(stderr, "HYBRID_SME_STATIC_QOS=1 unexpectedly probed TPIDR_EL0 (det=%d)\n", det);
        return false;
    }
    return true;
}

static bool test_config_override_check(const char *expect_mode)
{
    int svl = 0, sme = 0, neon = 0;
    if (!hybrid_dgemm_get_config(&svl, &sme, &neon) || svl != 64) {
        fprintf(stderr, "config check (%s): get_config failed\n", expect_mode);
        return false;
    }
    if (!verify_case(HYBRID_COL_MAJOR, HYBRID_NO_TRANS, HYBRID_NO_TRANS,
                     64, 128, 64, 0, 0, 0, -0.75, 0.0, 8100, true)) {
        return false;
    }
    uint64_t csme[HYBRID_MAX_CLUSTERS] = {0}, cneon[HYBRID_MAX_CLUSTERS] = {0}, ev[5] = {0};
    const int det = hybrid_sme_neon_cluster_stats(csme, cneon, ev);
    hybrid_dgemm_status_t status;
    if (!hybrid_dgemm_runtime_status(&status)) {
        fprintf(stderr, "config check (%s): runtime_status returned 0\n", expect_mode);
        return false;
    }
    if (status.qos_set_failures != 0) {
        fprintf(stderr, "config check (%s): qos_set_failures=%u\n",
                expect_mode, status.qos_set_failures);
        return false;
    }
#if defined(__APPLE__) && defined(__aarch64__)
    int active_cpu = 0;
    size_t sz = sizeof(active_cpu);
    if (sysctlbyname("hw.activecpu", &active_cpu, &sz, NULL, 0) != 0 || active_cpu <= 0) {
        active_cpu = sme + neon;
    }
#else
    const int active_cpu = sme + neon;
#endif
    if (strcmp(expect_mode, "qos-default") == 0) {
        if (det != 0 ||
            strcmp(status.requested_mode, "static_qos") != 0 ||
            sme < 1 || (sme + neon) < 1 || (sme + neon) > active_cpu) {
            fprintf(stderr, "config check (qos-default) failed: sme=%d neon=%d active=%d det=%d mode=%s req=%s\n",
                    sme, neon, active_cpu, det, status.active_mode, status.requested_mode);
            return false;
        }
#if defined(__APPLE__) && defined(__aarch64__)
        if (status.tier0_qos != (uint32_t)QOS_CLASS_USER_INTERACTIVE) {
            fprintf(stderr, "config check (qos-default) expected USER_INTERACTIVE tier0_qos, got 0x%x\n",
                    status.tier0_qos);
            return false;
        }
#endif
    } else if (strcmp(expect_mode, "qos-s0") == 0) {
        if (det != 0 || sme != 0 || neon < 1 || neon > active_cpu) {
            fprintf(stderr, "config check (qos-s0) failed: sme=%d neon=%d active=%d det=%d\n",
                    sme, neon, active_cpu, det);
            return false;
        }
#if defined(__APPLE__) && defined(__aarch64__)
        char p0[32] = {0}, p1[32] = {0};
        size_t s0 = sizeof(p0), s1 = sizeof(p1);
        if (sysctlbyname("hw.perflevel0.name", p0, &s0, NULL, 0) == 0 &&
            sysctlbyname("hw.perflevel1.name", p1, &s1, NULL, 0) == 0 &&
            strcmp(p0, "Super") == 0 && strcmp(p1, "Performance") == 0 &&
            neon != active_cpu) {
            fprintf(stderr, "config check (qos-s0 two-tier) failed: neon=%d active=%d\n",
                    neon, active_cpu);
            return false;
        }
#endif
    } else if (strcmp(expect_mode, "qos-s0-n0") == 0) {
        if (det != 0 || sme != 1 || neon != 0) {
            fprintf(stderr, "config check (qos-s0-n0) failed: sme=%d neon=%d det=%d\n",
                    sme, neon, det);
            return false;
        }
    } else if (strcmp(expect_mode, "qos-all-sme") == 0) {
        if (det != 0 || sme != active_cpu || neon != 0) {
            fprintf(stderr, "config check (qos-all-sme) failed: sme=%d neon=%d active=%d det=%d\n",
                    sme, neon, active_cpu, det);
            return false;
        }
    } else if (strcmp(expect_mode, "dyn-invalid-override") == 0) {
        if (det <= 0 || ev[4] != 0) {
            fprintf(stderr, "config check (dyn-invalid-override) failed: det=%d leaked=%llu mode=%s\n",
                    det, ev[4], status.active_mode);
            return false;
        }
    } else {
        fprintf(stderr, "unknown --config-check mode: %s\n", expect_mode);
        return false;
    }
    return true;
}


#if defined(__APPLE__) && defined(__aarch64__)
static bool test_neon_microkernels(void)
{
    const size_t kcs[] = {0, 1, 2, 3, 4, 5, 17, 128, 129};
    const size_t max_kc = 129;
    const size_t acc_ld = 128;
    double *a = NULL, *b = NULL, *acc = NULL, *ref = NULL;
    if (posix_memalign((void **)&a, 64, 16 * max_kc * sizeof(double)) != 0 ||
        posix_memalign((void **)&b, 64, 16 * max_kc * sizeof(double)) != 0 ||
        posix_memalign((void **)&acc, 64, 16 * acc_ld * sizeof(double)) != 0 ||
        posix_memalign((void **)&ref, 64, 16 * acc_ld * sizeof(double)) != 0) {
        free(a); free(b); free(acc); free(ref);
        return false;
    }
    fill_pattern(a, 16 * max_kc, 301);
    fill_pattern(b, 16 * max_kc, 501);

    const double sentinel = 123456.789;
    bool ok = true;
    for (size_t ki = 0; ki < sizeof(kcs) / sizeof(kcs[0]) && ok; ++ki) {
        const size_t kc = kcs[ki];
        for (int cont = 0; cont <= 1 && ok; ++cont) {
            for (int kind = 0; kind < 3 && ok; ++kind) {
                const size_t mr = (kind == 0) ? 5 : (kind == 1 ? 6 : 4);
                const size_t nr = 8;
                const size_t a_off = 16 - mr; /* exact end of 16-double strip */
                const size_t b_off = 8;
                for (size_t i = 0; i < 16 * acc_ld; ++i) acc[i] = ref[i] = sentinel;
                for (size_t r = 0; r < mr; ++r) {
                    for (size_t c = 0; c < nr; ++c) {
                        const double init = cont ? (double)(r * 17 + c) * 0.25 - 1.5 : NAN;
                        acc[r * acc_ld + c] = init;
                        double v = cont ? init : 0.0;
                        for (size_t p = 0; p < kc; ++p) {
                            v = fma(a[p * 16 + a_off + r], b[p * 16 + b_off + c], v);
                        }
                        ref[r * acc_ld + c] = v;
                    }
                }
                int abi_rc = 0;
                if (kind == 0) {
                    abi_rc = hybrid_neon_f64_test_5x8_abi(kc, a + a_off, b + b_off, acc, acc_ld, cont);
                } else if (kind == 1) {
                    abi_rc = hybrid_neon_f64_test_6x8_abi(kc, a + a_off, b + b_off, acc, acc_ld, cont);
                } else {
                    abi_rc = hybrid_neon_f64_test_4x8_abi(kc, a + a_off, b + b_off, acc, acc_ld, cont);
                }
                if (abi_rc != 0) {
                    fprintf(stderr, "neon ABI probe failed kind=%d kc=%zu cont=%d rc=%d\n",
                            kind, kc, cont, abi_rc);
                    ok = false;
                }
                for (size_t r = 0; r < 16 && ok; ++r) {
                    for (size_t c = 0; c < acc_ld && ok; ++c) {
                        const double o = acc[r * acc_ld + c];
                        const double e = ref[r * acc_ld + c];
                        if (r >= mr || c >= nr) {
                            if (o != sentinel) {
                                fprintf(stderr, "neon kind=%d kc=%zu cont=%d overwrote (%zu,%zu)\n",
                                        kind, kc, cont, r, c);
                                ok = false;
                            }
                        } else if (!isfinite(o) || fabs(o - e) > 1e-12 * fmax(1.0, fabs(e))) {
                            fprintf(stderr, "neon kind=%d kc=%zu cont=%d (%zu,%zu): obs=%.17g ref=%.17g\n",
                                    kind, kc, cont, r, c, o, e);
                            ok = false;
                        }
                    }
                }
            }
        }
    }
    free(a); free(b); free(acc); free(ref);
    if (!ok) return false;

    /* Guard-page exact-boundary read/write verification for 5x8, 6x8, and 4x8. */
    const long page_sz_raw = sysconf(_SC_PAGESIZE);
    if (page_sz_raw <= 0) return false;
    const size_t page_sz = (size_t)page_sz_raw;
    const size_t valid = 4 * page_sz;
    char *ma = mmap(NULL, valid + page_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    char *mb = mmap(NULL, valid + page_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    char *mc = mmap(NULL, valid + page_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (ma == MAP_FAILED || mb == MAP_FAILED || mc == MAP_FAILED) {
        if (ma != MAP_FAILED) munmap(ma, valid + page_sz);
        if (mb != MAP_FAILED) munmap(mb, valid + page_sz);
        if (mc != MAP_FAILED) munmap(mc, valid + page_sz);
        return false;
    }
    if (mprotect(ma + valid, page_sz, PROT_NONE) != 0 ||
        mprotect(mb + valid, page_sz, PROT_NONE) != 0 ||
        mprotect(mc + valid, page_sz, PROT_NONE) != 0) {
        munmap(ma, valid + page_sz);
        munmap(mb, valid + page_sz);
        munmap(mc, valid + page_sz);
        return false;
    }
    for (size_t ki = 0; ki < sizeof(kcs) / sizeof(kcs[0]) && ok; ++ki) {
        const size_t kc = kcs[ki];
        for (int cont = 0; cont <= 1 && ok; ++cont) {
            for (int kind = 0; kind < 3 && ok; ++kind) {
                const size_t mr = (kind == 0) ? 5 : (kind == 1 ? 6 : 4);
                const size_t a_bytes = (kc > 0 ? ((kc - 1) * 16 + mr) : 0) * sizeof(double);
                const size_t b_bytes = (kc > 0 ? ((kc - 1) * 16 + 8) : 0) * sizeof(double);
                const size_t c_bytes = mr * 8 * sizeof(double);
                double *ga = (double *)(ma + valid - a_bytes);
                double *gb = (double *)(mb + valid - b_bytes);
                double *gc = (double *)(mc + valid - c_bytes);
                for (size_t i = 0; i < a_bytes / sizeof(double); ++i) ga[i] = 0.25;
                for (size_t i = 0; i < b_bytes / sizeof(double); ++i) gb[i] = 0.5;
                for (size_t i = 0; i < mr * 8; ++i) gc[i] = cont ? 1.0 : NAN;
                if (kind == 0) hybrid_neon_f64_5x8(kc, ga, gb, gc, 8, cont);
                else if (kind == 1) hybrid_neon_f64_6x8(kc, ga, gb, gc, 8, cont);
                else hybrid_neon_f64_4x8(kc, ga, gb, gc, 8, cont);
                const double expect = (cont ? 1.0 : 0.0) + (double)kc * 0.125;
                for (size_t i = 0; i < mr * 8 && ok; ++i) {
                    if (!isfinite(gc[i]) || fabs(gc[i] - expect) > 1e-12) {
                        fprintf(stderr, "neon guard-page mismatch kind=%d kc=%zu cont=%d\n",
                                kind, kc, cont);
                        ok = false;
                    }
                }
            }
        }
    }
    munmap(ma, valid + page_sz);
    munmap(mb, valid + page_sz);
    munmap(mc, valid + page_sz);
    return ok;
}
#endif

int main(int argc, char **argv)
{
#if defined(__APPLE__) && defined(__aarch64__)
    if (!hybrid_sme_neon_test_placement_failure()) {
        fprintf(stderr, "hybrid_sme_neon_test_placement_failure failed\n");
        return 1;
    }
    if (!hybrid_sme_neon_test_mode_precedence()) {
        fprintf(stderr, "hybrid_sme_neon_test_mode_precedence failed\n");
        return 1;
    }
    if (!test_neon_microkernels()) {
        fprintf(stderr, "test_neon_microkernels failed\n");
        return 1;
    }
#endif
    if (argc > 1 && strcmp(argv[1], "--tail-fault-check") == 0) {
        if (!hybrid_dgemm_available()) {
            puts("DGEMM tail fault-drain test skipped (FEAT_SME_F64F64 unavailable)");
            return 0;
        }
        if (!test_tail_fault_drain()) return 1;
        puts("DGEMM tail fault-drain verification passed (zero dropped tiles, zero leaked slots)");
        return 0;
    }
    if (argc > 2 && strcmp(argv[1], "--config-check") == 0) {
        if (!hybrid_dgemm_available()) {
            puts("DGEMM config override test skipped (FEAT_SME_F64F64 unavailable)");
            return 0;
        }
        if (!test_config_override_check(argv[2])) return 1;
        printf("DGEMM config override verification passed (%s)\n", argv[2]);
        return 0;
    }
    puts("DGEMM placement failure and mode precedence unit tests passed");

    if (!hybrid_dgemm_available()) {
        puts("DGEMM SME runtime tests skipped (FEAT_SME_F64F64 unavailable)");
        return 0;
    }
    if (!test_sme_abi_probes()) return 1;
    puts("DGEMM SME ABI probes passed (macro, colmajor, rowmajor)");
    if (!test_error_and_degenerate_paths()) {
        fprintf(stderr, "DGEMM error/degenerate path tests failed\n");
        return 1;
    }
    puts("DGEMM error, overlap, empty-matrix, and NaN beta=0 tests passed");
    if (!test_numerical_shapes()) return 1;
    puts("DGEMM numerical verification passed (col/row x NN/NT/TN/TT x padded strides x K>8192)");
    if (!test_concurrent_callers()) return 1;
    puts("DGEMM concurrent multi-thread caller verification passed");
    return 0;
}
