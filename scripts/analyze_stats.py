#!/usr/bin/env python3
"""Reproducible statistical analysis for Apple M5 Pro SME & NEON archives.

Computes:
  - Generic timer frequency (CNTFRQ_EL0) and Mach-vs-CNTVCT window duration differences
  - OLS regression of loaded R_P and R_M (with 95% bootstrap CIs) vs light-load values
  - Zero-parameter accounting relation Eq.(1) vs n-only linear & per-n mean baselines
  - Precision-separated and pooled hybrid P_occ / P_3c deviations with 95% bootstrap CIs
  - Core-composition-adjusted NEON retention (per-k medians, CIs, and single-run extremes)
  - Headline effect sizes (n=12->13 cliff, BG QoS factor, hybrid gaps to analytical ceiling)
  - Optional Phase 2 supplemental controls integration (--controls)

Pure Python standard library only; deterministic bootstrap RNG seed.
"""

import argparse
from collections import Counter
import gzip
import json
import math
from pathlib import Path
import random
from statistics import mean, median, quantiles


BOOTSTRAP_SEED = 20261129
BOOTSTRAP_ITERS = 10000
PURE_UI_PL_CASES = tuple(f"sme-ui-{n}" for n in (1, 2, 3, 11, 12, 13, 14, 18))
HYBRID_CASES = tuple(f"hybrid-sme-{k}" for k in range(1, 8))


def p_occ_theory(k):
    return 1.0 - (math.comb(12, k) / math.comb(18, k) if k <= 12 else 0.0)


def p_3c_theory(k):
    c12 = math.comb(12, k) / math.comb(18, k) if k <= 12 else 0.0
    c6 = math.comb(6, k) / math.comb(18, k) if k <= 6 else 0.0
    return 1.0 - 3.0 * c12 + 3.0 * c6


def coeff_det(y, yhat):
    my = mean(y)
    ss_tot = sum((a - my) ** 2 for a in y)
    ss_res = sum((a - b) ** 2 for a, b in zip(y, yhat))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0


def pearson_r2(x, y):
    mx, my = mean(x), mean(y)
    cov = sum((a - mx) * (b - my) for a, b in zip(x, y))
    vx = sum((a - mx) ** 2 for a in x)
    vy = sum((b - my) ** 2 for b in y)
    return (cov ** 2) / (vx * vy) if vx > 0 and vy > 0 else 0.0


def rmse(y, yhat):
    return math.sqrt(mean((a - b) ** 2 for a, b in zip(y, yhat)))


def mape_pct(y, yhat):
    return mean(abs(a - b) / a for a, b in zip(y, yhat)) * 100.0


def pct_ci(samples, alpha=0.05):
    ordered = sorted(samples)
    n = len(ordered)
    lo_idx = max(0, min(n - 1, int(math.floor((alpha / 2.0) * n))))
    hi_idx = max(0, min(n - 1, int(math.ceil((1.0 - alpha / 2.0) * n)) - 1))
    return [ordered[lo_idx], ordered[hi_idx]]


def dist_stats(values):
    ordered = sorted(values)
    n = len(ordered)
    if n < 2:
        q1 = q3 = ordered[0]
    else:
        q1, _, q3 = quantiles(ordered, n=4, method="inclusive")
    p95 = ordered[min(n - 1, int(math.ceil(0.95 * n)) - 1)]
    return {
        "n": n,
        "min": ordered[0],
        "q1": q1,
        "median": median(ordered),
        "mean": mean(ordered),
        "q3": q3,
        "p95": p95,
        "max": ordered[-1],
    }


def ols_2var_no_intercept(x1, x2, y):
    """Exact closed-form OLS for y = b1 * x1 + b2 * x2."""
    s11 = sum(a * a for a in x1)
    s12 = sum(a * b for a, b in zip(x1, x2))
    s22 = sum(b * b for b in x2)
    sy1 = sum(a * c for a, c in zip(x1, y))
    sy2 = sum(b * c for b, c in zip(x2, y))
    det = s11 * s22 - s12 * s12
    if abs(det) < 1e-18:
        raise ValueError("Singular OLS design matrix")
    b1 = (s22 * sy1 - s12 * sy2) / det
    b2 = (s11 * sy2 - s12 * sy1) / det
    return b1, b2


def ols_3var_no_intercept(x1, x2, x3, y):
    """Exact 3x3 Gaussian elimination for y = b1*x1 + b2*x2 + b3*x3."""
    xs = [x1, x2, x3]
    A = [[sum(xs[i][k] * xs[j][k] for k in range(len(y))) for j in range(3)] for i in range(3)]
    b = [sum(xs[i][k] * y[k] for k in range(len(y))) for i in range(3)]
    # Forward elimination with partial pivoting
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(A[r][col]))
        A[col], A[piv] = A[piv], A[col]
        b[col], b[piv] = b[piv], b[col]
        for r in range(col + 1, 3):
            fac = A[r][col] / A[col][col]
            for c in range(col, 3):
                A[r][c] -= fac * A[col][c]
            b[r] -= fac * b[col]
    sol = [0.0, 0.0, 0.0]
    for r in range(2, -1, -1):
        sol[r] = (b[r] - sum(A[r][c] * sol[c] for c in range(r + 1, 3))) / A[r][r]
    return tuple(sol)


def ols_1var_with_intercept(x, y):
    mx, my = mean(x), mean(y)
    vx = sum((a - mx) ** 2 for a in x)
    slope = sum((a - mx) * (b - my) for a, b in zip(x, y)) / vx
    intercept = my - slope * mx
    return intercept, slope


def bootstrap_stat(values, fn, rng, iters=BOOTSTRAP_ITERS):
    n = len(values)
    out = []
    for _ in range(iters):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        out.append(fn(sample))
    return pct_ci(out)


def bucket_metrics(res):
    cap = res["placement"]
    full_b = (cap["stop_counter"] - cap["start_counter"]) // cap["counter_ticks_per_ms"]
    nb = max(1, full_b)
    b_clusters = [set() for _ in range(nb)]
    b_counts = [{0: 0, 1: 0, 2: 0} for _ in range(nb)]
    norm_nP = 0.0
    norm_nM0 = 0.0
    norm_nM1 = 0.0
    for w in cap["workers"]:
        w_cnt = {0: 0, 1: 0, 2: 0}
        for s in w["samples"]:
            b = s["bucket"]
            if b < nb:
                cl = s["cluster"]
                b_clusters[b].add(cl)
                b_counts[b][cl] += 1
                w_cnt[cl] += 1
        w_tot = w_cnt[0] + w_cnt[1] + w_cnt[2]
        if w_tot > 0:
            norm_nP += w_cnt[2] / w_tot
            norm_nM0 += w_cnt[0] / w_tot
            norm_nM1 += w_cnt[1] / w_tot
    fP = sum(1 for cs in b_clusters if 2 in cs) / nb
    fM0 = sum(1 for cs in b_clusters if 0 in cs) / nb
    fM1 = sum(1 for cs in b_clusters if 1 in cs) / nb
    p_occ = (fP + fM0 + fM1) / 3.0
    p_3c = sum(1 for cs in b_clusters if len(cs) == 3) / nb
    mean_nP_sme = sum(bc[2] for bc in b_counts) / nb
    mean_nM0_sme = sum(bc[0] for bc in b_counts) / nb
    mean_nM1_sme = sum(bc[1] for bc in b_counts) / nb
    return {
        "full_b": nb,
        "fP": fP,
        "fM0": fM0,
        "fM1": fM1,
        "p_occ": p_occ,
        "p_3c": p_3c,
        "mean_nP_sme": mean_nP_sme,
        "mean_nM_sme": mean_nM0_sme + mean_nM1_sme,
        "mean_nP_sme_norm": norm_nP,
        "mean_nM_sme_norm": norm_nM0 + norm_nM1,
    }


def analyze_primary(evidence_dir, iters=BOOTSTRAP_ITERS):
    rng = random.Random(BOOTSTRAP_SEED)
    summary = json.loads((evidence_dir / "summary.json").read_text(encoding="utf-8"))
    tp_acc = [
        r for line in (evidence_dir / "throughput.jsonl").open(encoding="utf-8")
        if not (r := json.loads(line))["rejected"]
    ]
    pl_acc = [
        r for line in gzip.open(evidence_dir / "placement.jsonl.gz", "rt", encoding="utf-8")
        if not (r := json.loads(line))["rejected"]
    ]
    tp = summary["throughput"]

    # 1. Counter frequency & Mach-vs-CNTVCT window duration differences
    freqs = sorted({r["benchmark"]["results"][0]["placement"]["counter_frequency_hz"] for r in pl_acc})
    win_diffs_ns = [
        abs(r["benchmark"]["results"][0]["placement"]["counter_window_ns"]
            - r["benchmark"]["results"][0]["window_ns"])
        for r in pl_acc
    ]
    signed_diffs_ns = [
        r["benchmark"]["results"][0]["placement"]["counter_window_ns"]
        - r["benchmark"]["results"][0]["window_ns"]
        for r in pl_acc
    ]
    total_samples = sum(
        len(w["samples"])
        for r in pl_acc
        for w in r["benchmark"]["results"][0]["placement"]["workers"]
    )
    tp_windows_ms = [r["benchmark"]["results"][0]["window_ns"] / 1e6 for r in tp_acc]
    unattr_cores = [
        r["context"]["batch_unattributed_cpu_s"] / r["context"]["batch_wall_s"]
        for r in (tp_acc + pl_acc)
    ]

    timer_audit = {
        "placement_runs": len(pl_acc),
        "throughput_runs": len(tp_acc),
        "total_el0_samples": total_samples,
        "counter_frequency_hz_unique": freqs,
        "mach_vs_cntvct_abs_diff_ns": dist_stats(win_diffs_ns),
        "mach_vs_cntvct_signed_diff_ns": dist_stats(signed_diffs_ns),
        "throughput_window_ms": dist_stats(tp_windows_ms),
        "max_unattributed_cores": max(unattr_cores),
    }

    # 2. Light-load R_P / R_M and OLS regression on the 96 pure-UI placement runs
    ols_results = {}
    eq1_vs_baselines = {}
    light_load = {}
    for p in ("FP64", "FP32"):
        r_p_ll = tp[p]["sme-ui-1"]["total"]["median"]
        s2_runs = [r["benchmark"]["results"][0] for r in tp_acc if r["precision"] == p and r["case_id"] == "sme-ui-2"]
        s3_runs = [r["benchmark"]["results"][0] for r in tp_acc if r["precision"] == p and r["case_id"] == "sme-ui-3"]
        clean_s2 = [x for x in s2_runs if max(x["per_thread_gflops"]) >= r_p_ll * 0.99 and x["total_gflops"] >= r_p_ll * 1.24]
        clean_s3 = [x for x in s3_runs if max(x["per_thread_gflops"]) >= r_p_ll * 0.98 and x["total_gflops"] >= r_p_ll * 1.45]
        solo_m_tp = [min(x["per_thread_gflops"]) for x in clean_s2]
        for x in clean_s3:
            solo_m_tp.extend(sorted(x["per_thread_gflops"])[:2])
        r_m_ll = median(solo_m_tp)

        # EL0-verified solo-M placement runs
        solo_m_pl = []
        for r in pl_acc:
            if r["precision"] == p and r["case_id"] in ("sme-ui-2", "sme-ui-3"):
                res = r["benchmark"]["results"][0]
                cap = res["placement"]
                full_b = (cap["stop_counter"] - cap["start_counter"]) // cap["counter_ticks_per_ms"]
                for wi, w in enumerate(cap["workers"]):
                    cls = {s["cluster"] for s in w["samples"] if s["bucket"] < full_b}
                    if cls in ({0}, {1}):
                        other = {s["cluster"] for oj, ow in enumerate(cap["workers"]) if oj != wi
                                 for s in ow["samples"] if s["bucket"] < full_b}
                        if not (cls & other):
                            solo_m_pl.append(res["per_thread_gflops"][wi])

        light_load[p] = {
            "R_P": r_p_ll,
            "R_M": r_m_ll,
            "R_M_tp_n": len(solo_m_tp),
            "R_M_pl_samples": sorted(solo_m_pl),
            "R_P_over_R_M": r_p_ll / r_m_ll,
            "uncontended_3c": r_p_ll + 2.0 * r_m_ll,
        }

        # Collect the 48 pure-UI placement runs for precision p
        rows = []
        for r in pl_acc:
            if r["precision"] == p and r["case_id"] in PURE_UI_PL_CASES:
                res = r["benchmark"]["results"][0]
                bm = bucket_metrics(res)
                n_thr = res["n_threads"]
                rows.append({
                    "n": n_thr,
                    "fP": bm["fP"],
                    "fM0": bm["fM0"],
                    "fM1": bm["fM1"],
                    "fM": bm["fM0"] + bm["fM1"],
                    "y": res["total_gflops"],
                })
        assert len(rows) == 48, f"Expected 48 pure-UI placement runs for {p}, got {len(rows)}"

        fP_v = [row["fP"] for row in rows]
        fM_v = [row["fM"] for row in rows]
        fM0_v = [row["fM0"] for row in rows]
        fM1_v = [row["fM1"] for row in rows]
        n_v = [row["n"] for row in rows]
        y_v = [row["y"] for row in rows]

        rp_ols, rm_ols = ols_2var_no_intercept(fP_v, fM_v, y_v)
        rp_3, rm0_3, rm1_3 = ols_3var_no_intercept(fP_v, fM0_v, fM1_v, y_v)

        # Bootstrap 95% CIs on the 48 runs
        b_rp, b_rm, b_ratio, b_sum = [], [], [], []
        for _ in range(iters):
            samp = [rows[rng.randrange(len(rows))] for _ in range(len(rows))]
            try:
                rp_b, rm_b = ols_2var_no_intercept(
                    [s["fP"] for s in samp], [s["fM"] for s in samp], [s["y"] for s in samp]
                )
            except ValueError:
                continue
            b_rp.append(rp_b)
            b_rm.append(rm_b)
            b_ratio.append(rp_b / rm_b)
            b_sum.append(rp_b + 2.0 * rm_b)

        # Leave-one-out OLS predictions
        loo_ols_yhat = []
        for idx in range(len(rows)):
            tr = [rows[j] for j in range(len(rows)) if j != idx]
            rp_i, rm_i = ols_2var_no_intercept(
                [s["fP"] for s in tr], [s["fM"] for s in tr], [s["y"] for s in tr]
            )
            loo_ols_yhat.append(rp_i * rows[idx]["fP"] + rm_i * rows[idx]["fM"])

        ols_results[p] = {
            "n_runs": len(rows),
            "R_P_ols": rp_ols,
            "R_P_ci95": pct_ci(b_rp),
            "R_M_ols": rm_ols,
            "R_M_ci95": pct_ci(b_rm),
            "ratio_P_over_M": rp_ols / rm_ols,
            "ratio_ci95": pct_ci(b_ratio),
            "R_P_plus_2R_M_ols": rp_ols + 2.0 * rm_ols,
            "R_P_plus_2R_M_ci95": pct_ci(b_sum),
            "three_cluster_symmetry_ols": {"R_P": rp_3, "R_M0": rm0_3, "R_M1": rm1_3},
        }

        # Compare Eq.(1) (zero-param light-load & OLS) against n-only baselines
        yhat_ll = [row["fP"] * r_p_ll + row["fM"] * r_m_ll for row in rows]
        yhat_ols = [row["fP"] * rp_ols + row["fM"] * rm_ols for row in rows]
        a_lin, b_lin = ols_1var_with_intercept(n_v, y_v)
        yhat_n_lin = [a_lin + b_lin * x for x in n_v]

        # Per-n group mean baseline (in-sample upper bound of ANY function of n alone) & LOO per-n mean
        by_n = {}
        for row in rows:
            by_n.setdefault(row["n"], []).append(row["y"])
        yhat_n_mean = [mean(by_n[row["n"]]) for row in rows]
        yhat_n_loo = [(sum(by_n[row["n"]]) - row["y"]) / (len(by_n[row["n"]]) - 1) for row in rows]

        # Within-n variance (residual variance that NO function of n can explain)
        within_ss = sum((row["y"] - mean(by_n[row["n"]])) ** 2 for row in rows)
        # How much of within-n residual variance does zero-param Eq.(1) explain on multimodal cases?
        multimodal_rows = [row for row in rows if row["n"] in (2, 3, 11, 12)]
        mm_y = [row["y"] for row in multimodal_rows]
        mm_yhat_ll = [row["fP"] * r_p_ll + row["fM"] * r_m_ll for row in multimodal_rows]
        mm_yhat_ols = [row["fP"] * rp_ols + row["fM"] * rm_ols for row in multimodal_rows]
        mm_yhat_nmean = [mean(by_n[row["n"]]) for row in multimodal_rows]
        mm_yhat_nlin = [a_lin + b_lin * row["n"] for row in multimodal_rows]

        eq1_vs_baselines[p] = {
            "eq1_zero_param_light_load": {
                "R2": coeff_det(y_v, yhat_ll),
                "pearson_r2": pearson_r2(yhat_ll, y_v),
                "rmse_gflops": rmse(y_v, yhat_ll),
                "mape_pct": mape_pct(y_v, yhat_ll),
                "mean_signed_bias_pct": mean((yh - y) / y for y, yh in zip(y_v, yhat_ll)) * 100.0,
            },
            "eq1_ols_loaded": {
                "R2": coeff_det(y_v, yhat_ols),
                "loo_R2": coeff_det(y_v, loo_ols_yhat),
                "rmse_gflops": rmse(y_v, yhat_ols),
                "mape_pct": mape_pct(y_v, yhat_ols),
            },
            "baseline_n_linear": {
                "intercept": a_lin,
                "slope": b_lin,
                "R2": coeff_det(y_v, yhat_n_lin),
                "rmse_gflops": rmse(y_v, yhat_n_lin),
                "mape_pct": mape_pct(y_v, yhat_n_lin),
            },
            "baseline_n_group_mean": {
                "R2_insample": coeff_det(y_v, yhat_n_mean),
                "R2_loo": coeff_det(y_v, yhat_n_loo),
                "rmse_insample_gflops": rmse(y_v, yhat_n_mean),
                "rmse_loo_gflops": rmse(y_v, yhat_n_loo),
                "unexplained_within_n_ss": within_ss,
            },
            "multimodal_subset_n_2_3_11_12": {
                "n_runs": len(multimodal_rows),
                "eq1_zero_param_R2": coeff_det(mm_y, mm_yhat_ll),
                "eq1_ols_R2": coeff_det(mm_y, mm_yhat_ols),
                "n_linear_R2": coeff_det(mm_y, mm_yhat_nlin),
                "n_group_mean_R2": coeff_det(mm_y, mm_yhat_nmean),
            },
        }

    # 3. Precision-separated and pooled P_occ & P_3c deviations with 95% bootstrap CIs
    pocc_by_precision = {"FP64": {}, "FP32": {}, "pooled": {}}
    for k in range(1, 8):
        cid = f"hybrid-sme-{k}"
        th_occ = p_occ_theory(k) * 100.0
        th_3c = p_3c_theory(k) * 100.0
        vals = {"FP64": [], "FP32": []}
        vals_3c = {"FP64": [], "FP32": []}
        for r in pl_acc:
            if r["case_id"] == cid:
                bm = bucket_metrics(r["benchmark"]["results"][0])
                vals[r["precision"]].append(bm["p_occ"] * 100.0)
                vals_3c[r["precision"]].append(bm["p_3c"] * 100.0)
        for grp, occ_list, c3_list in (
            ("FP64", vals["FP64"], vals_3c["FP64"]),
            ("FP32", vals["FP32"], vals_3c["FP32"]),
            ("pooled", vals["FP64"] + vals["FP32"], vals_3c["FP64"] + vals_3c["FP32"]),
        ):
            m_occ = mean(occ_list)
            m_3c = mean(c3_list)
            ci_occ = bootstrap_stat(occ_list, mean, rng, iters)
            ci_3c = bootstrap_stat(c3_list, mean, rng, iters)
            pocc_by_precision[grp][cid] = {
                "k": k,
                "n_runs": len(occ_list),
                "obs_p_occ_pct": m_occ,
                "obs_p_occ_ci95": ci_occ,
                "theory_p_occ_pct": th_occ,
                "diff_p_occ_pp": m_occ - th_occ,
                "abs_diff_p_occ_pp": abs(m_occ - th_occ),
                "theory_within_ci95": ci_occ[0] <= th_occ <= ci_occ[1],
                "obs_p_3c_pct": m_3c,
                "obs_p_3c_ci95": ci_3c,
                "theory_p_3c_pct": th_3c,
                "diff_p_3c_pp": m_3c - th_3c,
            }

    pocc_max_abs_pp = {
        grp: max(row["abs_diff_p_occ_pp"] for row in pocc_by_precision[grp].values())
        for grp in ("FP64", "FP32", "pooled")
    }

    # 4. Core-composition-adjusted NEON retention (placement runs) AND unadjusted (throughput runs)
    neon_retention = {"FP64": {}, "FP32": {}}
    for p in ("FP64", "FP32"):
        r_neon6 = tp[p]["neon-ui-6"]["total"]["median"]
        r_neon18 = tp[p]["neon-ui-18"]["total"]["median"]
        r_P_core = r_neon6 / 6.0
        r_M_core = (r_neon18 - r_neon6) / 12.0
        r_avg_core = r_neon18 / 18.0

        pl_per_k = {}
        pl_all_adj = []
        tp_per_k = {}
        tp_all_unadj = []
        for k in range(1, 8):
            cid = f"hybrid-sme-{k}"
            # Placement runs: exact core-composition adjustment using EL0 SME cluster counts
            adj_runs = []
            unadj_pl_runs = []
            for r in pl_acc:
                if r["precision"] == p and r["case_id"] == cid:
                    res = r["benchmark"]["results"][0]
                    bm = bucket_metrics(res)
                    exp_neon = (6.0 - bm["mean_nP_sme_norm"]) * r_P_core + (12.0 - bm["mean_nM_sme_norm"]) * r_M_core
                    ret_adj = res["neon_gflops"] / exp_neon * 100.0
                    ret_unadj = (res["neon_gflops"] / (18 - k)) / r_avg_core * 100.0
                    adj_runs.append(ret_adj)
                    unadj_pl_runs.append(ret_unadj)
            pl_all_adj.extend(adj_runs)
            pl_per_k[cid] = {
                "k": k,
                "n_runs": len(adj_runs),
                "adjusted_median_pct": median(adj_runs),
                "adjusted_mean_pct": mean(adj_runs),
                "adjusted_ci95_pct": bootstrap_stat(adj_runs, median, rng, iters),
                "adjusted_min_pct": min(adj_runs),
                "adjusted_max_pct": max(adj_runs),
                "unadjusted_median_pct": median(unadj_pl_runs),
                "unadjusted_min_pct": min(unadj_pl_runs),
            }

            # Throughput runs: unadjusted per-core NEON retention (10 runs per k)
            tp_runs = [
                (r["benchmark"]["results"][0]["neon_gflops"] / (18 - k)) / r_avg_core * 100.0
                for r in tp_acc if r["precision"] == p and r["case_id"] == cid
            ]
            tp_all_unadj.extend(tp_runs)
            tp_per_k[cid] = {
                "k": k,
                "n_runs": len(tp_runs),
                "unadjusted_median_pct": median(tp_runs),
                "unadjusted_ci95_pct": bootstrap_stat(tp_runs, median, rng, iters),
                "unadjusted_min_pct": min(tp_runs),
                "unadjusted_max_pct": max(tp_runs),
            }

        pl_meds = [row["adjusted_median_pct"] for row in pl_per_k.values()]
        tp_meds = [row["unadjusted_median_pct"] for row in tp_per_k.values()]
        neon_retention[p] = {
            "placement_core_composition_adjusted": {
                "per_k": pl_per_k,
                "median_range_across_k_pct": [min(pl_meds), max(pl_meds)],
                "overall_median_pct": median(pl_all_adj),
                "overall_ci95_pct": bootstrap_stat(pl_all_adj, median, rng, iters),
                "single_run_min_pct": min(pl_all_adj),
                "single_run_max_pct": max(pl_all_adj),
            },
            "throughput_unadjusted": {
                "per_k": tp_per_k,
                "median_range_across_k_pct": [min(tp_meds), max(tp_meds)],
                "overall_median_pct": median(tp_all_unadj),
                "single_run_min_pct": min(tp_all_unadj),
                "single_run_max_pct": max(tp_all_unadj),
            },
        }

    # 5. Headline effect sizes with bootstrap 95% CIs
    headlines = {}
    for p in ("FP64", "FP32"):
        s12 = [r["benchmark"]["results"][0]["total_gflops"] for r in tp_acc if r["precision"] == p and r["case_id"] == "sme-ui-12"]
        s13 = [r["benchmark"]["results"][0]["total_gflops"] for r in tp_acc if r["precision"] == p and r["case_id"] == "sme-ui-13"]
        bg1 = [r["benchmark"]["results"][0]["total_gflops"] for r in tp_acc if r["precision"] == p and r["case_id"] == "sme-background-1"]
        best_cid = "hybrid-sme-4" if p == "FP64" else "hybrid-sme-6"
        best_vals = [r["benchmark"]["results"][0]["total_gflops"] for r in tp_acc if r["precision"] == p and r["case_id"] == best_cid]

        # Bootstrap n=12 -> 13 relative jump
        jump_boots = []
        for _ in range(iters):
            m12 = median(s12[rng.randrange(len(s12))] for _ in range(len(s12)))
            m13 = median(s13[rng.randrange(len(s13))] for _ in range(len(s13)))
            jump_boots.append((m13 / m12 - 1.0) * 100.0)

        r_neon18 = tp[p]["neon-ui-18"]["total"]["median"]
        r_sme_sat = tp[p]["sme-ui-13"]["total"]["median"]
        pinned_uncont = light_load[p]["uncontended_3c"] + (5.0 / 6.0) * r_neon18
        pinned_sat = r_sme_sat + (5.0 / 6.0) * r_neon18
        pinned_ols = ols_results[p]["R_P_plus_2R_M_ols"] + (5.0 / 6.0) * r_neon18
        best_med = median(best_vals)

        gap_uncont_boots = [
            (1.0 - median(best_vals[rng.randrange(len(best_vals))] for _ in range(len(best_vals))) / pinned_uncont) * 100.0
            for _ in range(iters)
        ]

        headlines[p] = {
            "n12_median_gflops": median(s12),
            "n13_median_gflops": median(s13),
            "n12_to_n13_jump_pct": (median(s13) / median(s12) - 1.0) * 100.0,
            "n12_to_n13_jump_ci95_pct": pct_ci(jump_boots),
            "bg_median_gflops": median(bg1),
            "msme_ui_over_bg_light_load": light_load[p]["R_M"] / median(bg1),
            "msme_ui_over_bg_ols": ols_results[p]["R_M_ols"] / median(bg1),
            "best_hybrid_case": best_cid,
            "best_hybrid_median_gflops": best_med,
            "best_hybrid_ci95_gflops": bootstrap_stat(best_vals, median, rng, iters),
            "analytical_pinned_uncontended_gflops": pinned_uncont,
            "analytical_pinned_saturated_gflops": pinned_sat,
            "analytical_pinned_ols_gflops": pinned_ols,
            "gap_to_pinned_uncontended_pct": (1.0 - best_med / pinned_uncont) * 100.0,
            "gap_to_pinned_uncontended_ci95_pct": pct_ci(gap_uncont_boots),
            "gap_to_pinned_saturated_pct": (1.0 - best_med / pinned_sat) * 100.0,
            "gap_to_pinned_ols_pct": (1.0 - best_med / pinned_ols) * 100.0,
        }

    return {
        "evidence_dir": str(evidence_dir),
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_iters": iters,
        "timer_audit": timer_audit,
        "light_load": light_load,
        "ols_loaded_96_placement": ols_results,
        "eq1_vs_n_only_baselines": eq1_vs_baselines,
        "pocc_precision_separated": pocc_by_precision,
        "pocc_max_abs_diff_pp": pocc_max_abs_pp,
        "neon_retention": neon_retention,
        "headlines": headlines,
    }


def print_human_summary(report):
    ta = report["timer_audit"]
    print("=== 1. Timer & Counter Audit ===")
    print(f"  Placement runs: {ta['placement_runs']} ({ta['total_el0_samples']:,} samples)")
    print(f"  CNTFRQ_EL0 unique Hz: {ta['counter_frequency_hz_unique']}")
    d = ta["mach_vs_cntvct_abs_diff_ns"]
    print(f"  |Mach - CNTVCT| window duration diff (ns): median={d['median']:.1f}, q1={d['q1']:.1f}, q3={d['q3']:.1f}, p95={d['p95']:.1f}, max={d['max']:.1f}")

    print("\n=== 2. Loaded OLS R_P / R_M (96 pure-UI placement runs) vs Light-Load ===")
    for p in ("FP64", "FP32"):
        ll = report["light_load"][p]
        o = report["ols_loaded_96_placement"][p]
        print(f"  {p} Light-load: R_P={ll['R_P']:.2f}, R_M={ll['R_M']:.2f} (n={ll['R_M_tp_n']} TP, EL0={ll['R_M_pl_samples']}), ratio={ll['R_P_over_R_M']:.3f}:1")
        print(f"  {p} OLS loaded: R_P={o['R_P_ols']:.2f} [{o['R_P_ci95'][0]:.2f}, {o['R_P_ci95'][1]:.2f}], "
              f"R_M={o['R_M_ols']:.2f} [{o['R_M_ci95'][0]:.2f}, {o['R_M_ci95'][1]:.2f}], "
              f"ratio={o['ratio_P_over_M']:.3f}:1 [{o['ratio_ci95'][0]:.3f}, {o['ratio_ci95'][1]:.3f}]")

    print("\n=== 3. Eq.(1) Accounting Relation vs n-only Baselines ===")
    for p in ("FP64", "FP32"):
        eb = report["eq1_vs_n_only_baselines"][p]
        print(f"  {p}: Eq.(1) zero-param R2={eb['eq1_zero_param_light_load']['R2']:.4f} (RMSE={eb['eq1_zero_param_light_load']['rmse_gflops']:.2f}), "
              f"Eq.(1) OLS LOO-R2={eb['eq1_ols_loaded']['loo_R2']:.4f}, "
              f"n-linear R2={eb['baseline_n_linear']['R2']:.4f} (RMSE={eb['baseline_n_linear']['rmse_gflops']:.2f}), "
              f"n-group-mean R2={eb['baseline_n_group_mean']['R2_insample']:.4f} (LOO={eb['baseline_n_group_mean']['R2_loo']:.4f})")
        mm = eb["multimodal_subset_n_2_3_11_12"]
        print(f"       Multimodal subset (n=2,3,11,12; {mm['n_runs']} runs): Eq.(1) R2={mm['eq1_zero_param_R2']:.4f}, "
              f"OLS R2={mm['eq1_ols_R2']:.4f}, n-linear R2={mm['n_linear_R2']:.4f}, n-group-mean R2={mm['n_group_mean_R2']:.4f}")

    print("\n=== 4. Precision-Separated P_occ Deviations (Hybrid k=1..7) ===")
    m = report["pocc_max_abs_diff_pp"]
    print(f"  Max |Obs - Eq.(2)|: FP64={m['FP64']:.2f} pp, FP32={m['FP32']:.2f} pp, Pooled={m['pooled']:.2f} pp")
    for grp in ("FP64", "FP32", "pooled"):
        worst = max(report["pocc_precision_separated"][grp].values(), key=lambda x: x["abs_diff_p_occ_pp"])
        print(f"    {grp} worst: k={worst['k']} obs={worst['obs_p_occ_pct']:.2f}% [{worst['obs_p_occ_ci95'][0]:.2f}, {worst['obs_p_occ_ci95'][1]:.2f}] vs theory={worst['theory_p_occ_pct']:.2f}% ({worst['diff_p_occ_pp']:+.2f} pp)")

    print("\n=== 5. Core-Composition-Adjusted NEON Retention (Hybrid k=1..7) ===")
    for p in ("FP64", "FP32"):
        adj = report["neon_retention"][p]["placement_core_composition_adjusted"]
        un = report["neon_retention"][p]["throughput_unadjusted"]
        print(f"  {p} Placement (core-comp adjusted): per-k medians={adj['median_range_across_k_pct'][0]:.2f}%..{adj['median_range_across_k_pct'][1]:.2f}%, "
              f"overall median={adj['overall_median_pct']:.2f}% [{adj['overall_ci95_pct'][0]:.2f}, {adj['overall_ci95_pct'][1]:.2f}], "
              f"single-run range={adj['single_run_min_pct']:.2f}%..{adj['single_run_max_pct']:.2f}%")
        print(f"  {p} Throughput (unadjusted):        per-k medians={un['median_range_across_k_pct'][0]:.2f}%..{un['median_range_across_k_pct'][1]:.2f}%, "
              f"single-run range={un['single_run_min_pct']:.2f}%..{un['single_run_max_pct']:.2f}%")

    print("\n=== 6. Headlines & Bootstrap 95% CIs ===")
    for p in ("FP64", "FP32"):
        h = report["headlines"][p]
        print(f"  {p}: n=12->13 jump = +{h['n12_to_n13_jump_pct']:.2f}% [{h['n12_to_n13_jump_ci95_pct'][0]:.2f}, {h['n12_to_n13_jump_ci95_pct'][1]:.2f}]%")
        print(f"       QoS UI/BG = {h['msme_ui_over_bg_light_load']:.2f}x (light-load) / {h['msme_ui_over_bg_ols']:.2f}x (OLS loaded)")
        print(f"       Peak {h['best_hybrid_case']} = {h['best_hybrid_median_gflops']:.1f} [{h['best_hybrid_ci95_gflops'][0]:.1f}, {h['best_hybrid_ci95_gflops'][1]:.1f}] GF/s; "
              f"gap to analytical pinned = {h['gap_to_pinned_uncontended_pct']:.2f}% [{h['gap_to_pinned_uncontended_ci95_pct'][0]:.2f}, {h['gap_to_pinned_uncontended_ci95_pct'][1]:.2f}]% "
              f"(sat: {h['gap_to_pinned_saturated_pct']:.2f}%, OLS: {h['gap_to_pinned_ols_pct']:.2f}%)")


def analyze_controls(controls_dir, iters=BOOTSTRAP_ITERS):
    rng = random.Random(BOOTSTRAP_SEED + 100)
    manifest = json.loads((controls_dir / "manifest.json").read_text(encoding="utf-8"))
    cpu_map = {item["cpu"]: item["cluster"] for item in manifest["cpu_map"]}

    def verify_trace(res, ctx_label):
        assert res["coordinator_rt_policy_status"] == 0, f"{ctx_label}: RT policy not applied"
        pl = res["placement"]
        assert pl["counter_frequency_hz"] == 1_000_000_000, f"{ctx_label}: unexpected CNTFRQ_EL0"
        start, stop = pl["start_counter"], pl["stop_counter"]
        ticks = pl["counter_ticks_per_ms"]
        for w in pl["workers"]:
            for s in w["samples"]:
                assert start <= s["counter"] < stop, f"{ctx_label}: sample outside window"
                assert cpu_map.get(s["cpu"]) == s["cluster"], f"{ctx_label}: IORegistry mismatch"
        return (stop - start) // ticks

    # 1. Direct same-cluster dual-sided placement controls
    sc_path = controls_dir / "same_cluster.jsonl.gz"
    sc_records = (
        [json.loads(line) for line in gzip.open(sc_path, "rt", encoding="utf-8")]
        if sc_path.exists()
        else []
    )
    sc_groups = {}
    for rec in sc_records:
        res = rec["result"]
        reg, prec, role = rec["regime"], rec["precision"], rec["role"]
        full_b = verify_trace(res, f"same-cluster {reg} {prec} {role} r{rec['round']}")
        pl = res["placement"]
        tw = [w for w in pl["workers"] if w["role"].startswith("target_")]
        aw = [w for w in pl["workers"] if w["role"].startswith("anchor_")]
        n_t = len(tw)
        b_sets = [set() for _ in range(full_b)]
        b_cnt = [0] * full_b
        tgt_cl_counts = Counter()
        for w in tw:
            for s in w["samples"]:
                b = s["bucket"]
                if b < full_b:
                    b_sets[b].add(s["cluster"])
                    b_cnt[b] += 1
                    tgt_cl_counts[s["cluster"]] += 1
        anc_cl_counts = Counter(
            s["cluster"] for w in aw for s in w["samples"] if s["bucket"] < full_b
        )
        cov_b = sum(1 for b in range(full_b) if b_cnt[b] == n_t)
        if reg == "super-ui":
            same_b = sum(1 for b in range(full_b) if b_cnt[b] == n_t and b_sets[b] == {2})
        else:
            same_b = sum(
                1 for b in range(full_b)
                if b_cnt[b] == n_t and (b_sets[b] == {0} or b_sets[b] == {1})
            )
        t_sme = sum(t["rate_g"] for t in res["threads"] if t["role"] == "target_sme")
        t_neon = sum(t["rate_g"] for t in res["threads"] if t["role"] == "target_neon")
        anc_neon = sum(t["rate_g"] for t in res["threads"] if t["role"] == "anchor_neon")
        # Fraction of target_neon samples sharing the exact same cluster & bucket as target_sme
        sme_b_map = {}
        for w in tw:
            if w["role"] == "target_sme":
                for s in w["samples"]:
                    if s["bucket"] < full_b:
                        sme_b_map[s["bucket"]] = s["cluster"]
        same_n_s = tot_n_s = 0
        for w in tw:
            if w["role"] == "target_neon":
                for s in w["samples"]:
                    if s["bucket"] in sme_b_map:
                        tot_n_s += 1
                        if s["cluster"] == sme_b_map[s["bucket"]]:
                            same_n_s += 1
        sc_groups.setdefault((reg, prec, role), []).append({
            "round": rec["round"],
            "full_b": full_b,
            "cov_pct": cov_b / max(1, full_b) * 100.0,
            "same_cluster_pct": same_b / max(1, full_b) * 100.0,
            "same_cluster_given_cov_pct": same_b / max(1, cov_b) * 100.0 if cov_b else 0.0,
            "neon_with_sme_pct": same_n_s / max(1, tot_n_s) * 100.0 if tot_n_s else 0.0,
            "t_sme": t_sme,
            "t_neon": t_neon,
            "anc_neon": anc_neon,
            "tgt_clusters": dict(tgt_cl_counts),
            "anc_clusters": dict(anc_cl_counts),
        })

    canonical_regimes = ("super-ui", "m-utility", "m-default", "m-bg")
    present_regimes = {k[0] for k in sc_groups}
    ordered_regimes = [r for r in canonical_regimes if r in present_regimes] + sorted(
        present_regimes - set(canonical_regimes)
    )
    same_cluster_summary = {}
    for reg in ordered_regimes:
        same_cluster_summary[reg] = {}
        for prec in ("FP64", "FP32"):
            r_n5 = sc_groups.get((reg, prec, "neon5"), [])
            r_s1 = sc_groups.get((reg, prec, "sme1"), [])
            r_bo = sc_groups.get((reg, prec, "both"), [])
            if not (r_n5 and r_s1 and r_bo):
                continue
            n5_vals = [x["t_neon"] for x in r_n5]
            s1_vals = [x["t_sme"] for x in r_s1]
            bo_neon = [x["t_neon"] for x in r_bo]
            bo_sme = [x["t_sme"] for x in r_bo]
            # Strictly >=95% confirmed same-cluster co-resident runs (conditioned on covered buckets
            # with >=90% bucket coverage, so 1.34 GHz BG chunk duration does not masquerade as migration)
            strict_bo = [
                x for x in r_bo
                if x["cov_pct"] >= 90.0 and x["same_cluster_given_cov_pct"] >= 95.0 and x["neon_with_sme_pct"] >= 95.0
            ]
            strict_n5 = [
                x for x in r_n5
                if x["cov_pct"] >= 90.0 and x["same_cluster_given_cov_pct"] >= 95.0
            ]
            strict_s1 = [
                x for x in r_s1
                if x["cov_pct"] >= 90.0 and x["same_cluster_given_cov_pct"] >= 95.0
            ]

            def ratio_boot(num_v, den_v):
                out = []
                for _ in range(iters):
                    a = median(num_v[rng.randrange(len(num_v))] for _ in range(len(num_v)))
                    b = median(den_v[rng.randrange(len(den_v))] for _ in range(len(den_v)))
                    out.append(a / b * 100.0)
                return pct_ci(out)

            entry = {
                "n_rounds": len(r_bo),
                "neon5_gflops": dist_stats(n5_vals),
                "sme1_gflops": dist_stats(s1_vals),
                "both_neon_gflops": dist_stats(bo_neon),
                "both_sme_gflops": dist_stats(bo_sme),
                "both_cov_pct_mean": mean(x["cov_pct"] for x in r_bo),
                "both_same_cluster_pct_mean": mean(x["same_cluster_pct"] for x in r_bo),
                "both_same_cluster_given_cov_pct_mean": mean(x["same_cluster_given_cov_pct"] for x in r_bo),
                "both_same_cluster_pct_median": median(x["same_cluster_pct"] for x in r_bo),
                "both_same_cluster_pct_min": min(x["same_cluster_pct"] for x in r_bo),
                "both_neon_with_sme_pct_mean": mean(x["neon_with_sme_pct"] for x in r_bo),
                "both_neon_with_sme_pct_max": max(x["neon_with_sme_pct"] for x in r_bo),
                "neon_retention_all_pct": median(bo_neon) / median(n5_vals) * 100.0,
                "neon_retention_all_ci95_pct": ratio_boot(bo_neon, n5_vals),
                "neon_retention_all_single_run_range_pct": [
                    min(bo_neon) / median(n5_vals) * 100.0,
                    max(bo_neon) / median(n5_vals) * 100.0,
                ],
                "sme_retention_all_pct": median(bo_sme) / median(s1_vals) * 100.0,
                "sme_retention_all_ci95_pct": ratio_boot(bo_sme, s1_vals),
                "sme_retention_all_single_run_range_pct": [
                    min(bo_sme) / median(s1_vals) * 100.0,
                    max(bo_sme) / median(s1_vals) * 100.0,
                ],
                "strict_ge95_counts": {"neon5": len(strict_n5), "sme1": len(strict_s1), "both": len(strict_bo)},
            }
            if strict_bo and strict_n5 and strict_s1:
                sn5 = [x["t_neon"] for x in strict_n5]
                ss1 = [x["t_sme"] for x in strict_s1]
                sbn = [x["t_neon"] for x in strict_bo]
                sbs = [x["t_sme"] for x in strict_bo]
                entry["strict_ge95_neon_with_sme_pct_mean"] = mean(x["neon_with_sme_pct"] for x in strict_bo)
                entry["strict_ge95_all6_given_cov_pct_mean"] = mean(x["same_cluster_given_cov_pct"] for x in strict_bo)
                entry["strict_ge95_neon_retention_pct"] = median(sbn) / median(sn5) * 100.0
                entry["strict_ge95_neon_retention_ci95_pct"] = ratio_boot(sbn, sn5)
                entry["strict_ge95_neon_single_run_range_pct"] = [
                    min(sbn) / median(sn5) * 100.0,
                    max(sbn) / median(sn5) * 100.0,
                ]
                entry["strict_ge95_sme_retention_pct"] = median(sbs) / median(ss1) * 100.0
                entry["strict_ge95_sme_retention_ci95_pct"] = ratio_boot(sbs, ss1)
                entry["strict_ge95_sme_single_run_range_pct"] = [
                    min(sbs) / median(ss1) * 100.0,
                    max(sbs) / median(ss1) * 100.0,
                ]
            same_cluster_summary[reg][prec] = entry

    # 2. Direct ADD-chain clocks (supports both .jsonl.gz and .jsonl)
    add_gz = controls_dir / "add_clock.jsonl.gz"
    add_raw = controls_dir / "add_clock.jsonl"
    if add_gz.exists():
        add_records = [json.loads(line) for line in gzip.open(add_gz, "rt", encoding="utf-8")]
    elif add_raw.exists():
        add_records = [json.loads(line) for line in add_raw.open(encoding="utf-8")]
    else:
        add_records = []
    add_groups = {}
    for rec in add_records:
        res = rec["result"]
        cid = rec["case_id"]
        full_b = verify_trace(res, f"add-clock {cid} r{rec['round']}")
        pl_by_idx = {w["index"]: w for w in res["placement"]["workers"]}
        flops_per_fmopa = 512.0 if res.get("dtype") == "FP32" else 128.0
        add_rates_by_cl = {}
        add_threads = []
        sme_threads = []
        for t in res["threads"]:
            w = pl_by_idx[t["index"]]
            bmap = {s["bucket"]: s["cluster"] for s in w["samples"] if s["bucket"] < full_b}
            dom_cl = Counter(bmap.values()).most_common(1)[0][0]
            if t["role"] == "add_clock":
                add_rates_by_cl.setdefault(dom_cl, []).append(t["rate_g"])
                add_threads.append((dom_cl, t["rate_g"], bmap))
            elif t["role"] == "co_sme":
                sme_threads.append((dom_cl, t["rate_g"], bmap))
        # Exact bucket-matched co-residency between co_sme and add_clock (>=95% shared cluster)
        colocated_pairs = []
        for _, srate, sbmap in sme_threads:
            matched_adds = []
            for _, arate, abmap in add_threads:
                shared = set(sbmap) & set(abmap)
                if shared:
                    same_frac = sum(1 for b in shared if sbmap[b] == abmap[b]) / len(shared)
                    if same_frac >= 0.95:
                        matched_adds.append(arate)
            if matched_adds:
                colocated_pairs.append((mean(matched_adds), srate, flops_per_fmopa))
        add_groups.setdefault(cid, []).append((add_rates_by_cl, sme_threads, colocated_pairs))

    add_clock_summary = {}
    for cid, runs in sorted(add_groups.items()):
        cl_all = {}
        sme_all = []
        coloc_add = []
        coloc_sme = []
        fmopa_per_cyc = []
        for by_cl, co_smes, coloc_pairs in runs:
            for cl, vals in by_cl.items():
                cl_all.setdefault(str(cl), []).extend(vals)
            for _, srate, _ in co_smes:
                sme_all.append(srate)
            for arate, srate, fpf in coloc_pairs:
                coloc_add.append(arate)
                coloc_sme.append(srate)
                fmopa_per_cyc.append(srate / (fpf * arate))
        entry = {
            "n_runs": len(runs),
            "ghz_by_cluster": {cl: dist_stats(vs) for cl, vs in sorted(cl_all.items())},
        }
        if sme_all:
            entry["co_sme_gflops"] = dist_stats(sme_all)
        if coloc_add:
            entry["colocated_runs"] = len(coloc_add)
            entry["colocated_add_ghz"] = dist_stats(coloc_add)
            entry["colocated_co_sme_gflops"] = dist_stats(coloc_sme)
            entry["measured_fmopa_per_cycle"] = dist_stats(fmopa_per_cyc)
        add_clock_summary[cid] = entry

    # 3. ZA tile-count sweep (supports both .jsonl.gz and .jsonl)
    tile_gz = controls_dir / "tile_sweep.jsonl.gz"
    tile_raw = controls_dir / "tile_sweep.jsonl"
    if tile_gz.exists():
        tile_records = [json.loads(line) for line in gzip.open(tile_gz, "rt", encoding="utf-8")]
    elif tile_raw.exists():
        tile_records = [json.loads(line) for line in tile_raw.open(encoding="utf-8")]
    else:
        tile_records = []
    tile_groups = {}
    tile_clusters = {}
    for rec in tile_records:
        res = rec["result"]
        key = (rec["regime"], rec["precision"], rec["tiles"])
        if "placement" in res:
            full_b = verify_trace(
                res, f"tile-sweep {rec['regime']} {rec['precision']} T={rec['tiles']} r{rec['round']}"
            )
            cl_cnt = tile_clusters.setdefault(key, Counter())
            for w in res["placement"]["workers"]:
                if w["role"] == "sme_tile":
                    for s in w["samples"]:
                        if s["bucket"] < full_b:
                            cl_cnt[str(s["cluster"])] += 1
        else:
            assert res["coordinator_rt_policy_status"] == 0
        tile_groups.setdefault(key, []).append(res["sme_gflops"])

    tile_summary = {}
    for (reg, prec, t), vals in sorted(tile_groups.items()):
        row = dist_stats(vals)
        cl_cnt = tile_clusters.get((reg, prec, t))
        if cl_cnt:
            tot_samples = sum(cl_cnt.values())
            m_samples = cl_cnt.get("0", 0) + cl_cnt.get("1", 0)
            row["sme_cluster_samples"] = {k: cl_cnt[k] for k in sorted(cl_cnt)}
            row["sme_m_cluster_pct"] = m_samples / tot_samples * 100.0
        tile_summary.setdefault(reg, {}).setdefault(prec, {})[str(t)] = row
    for reg, precs in tile_summary.items():
        for prec, tmap in precs.items():
            ref_t = "8" if prec == "FP64" else "4"
            ref_med = tmap[ref_t]["median"]
            for t_str, row in tmap.items():
                row["pct_of_max_tiles"] = row["median"] / ref_med * 100.0

    # 4. Random-operand controls
    rand_path = controls_dir / "random_operands.jsonl"
    rand_records = (
        [json.loads(line) for line in rand_path.open(encoding="utf-8")]
        if rand_path.exists()
        else []
    )
    rand_groups = {}
    for rec in rand_records:
        res = rec["result"]
        assert res["coordinator_rt_policy_status"] == 0
        key = (rec["precision"], rec["backend"], rec["n"], rec["operand_kind"])
        rand_groups.setdefault(key, []).append(res["total_gflops"])

    rand_summary = {}
    for (prec, bk, n, kind), vals in sorted(rand_groups.items()):
        cfg_key = f"{prec}_{bk}_n{n}"
        rand_summary.setdefault(cfg_key, {})[kind] = dist_stats(vals)
    for cfg_key, kmap in rand_summary.items():
        base = kmap["ones"]["median"]
        for kind, row in kmap.items():
            row["diff_vs_ones_pct"] = (row["median"] / base - 1.0) * 100.0

    # 5. 60-second sustained time series
    sust_path = controls_dir / "sustained_60s.jsonl"
    sust_records = (
        [json.loads(line) for line in sust_path.open(encoding="utf-8")]
        if sust_path.exists()
        else []
    )
    sust_summary = {}
    for rec in sust_records:
        res = rec["result"]
        assert res["coordinator_rt_policy_status"] == 0
        ts = res["timeseries"]
        tot = [row["total_gflops"] for row in ts]
        sme_ts = [row["sme_gflops"] for row in ts]
        neon_ts = [row["neon_gflops"] for row in ts]
        first5 = mean(tot[:5])
        last5 = mean(tot[-5:])
        first10 = mean(tot[:10])
        last10 = mean(tot[-10:])
        sust_summary[f"{rec['case_id']}_{rec['precision']}"] = {
            "case_id": rec["case_id"],
            "precision": rec["precision"],
            "seconds": rec["seconds"],
            "overall_gflops": res["total_gflops"],
            "overall_sme_gflops": res["sme_gflops"],
            "overall_neon_gflops": res["neon_gflops"],
            "per_sec_total": dist_stats(tot),
            "first5_mean": first5,
            "last5_mean": last5,
            "drift_last5_vs_first5_pct": (last5 / first5 - 1.0) * 100.0,
            "first10_mean": first10,
            "last10_mean": last10,
            "drift_last10_vs_first10_pct": (last10 / first10 - 1.0) * 100.0,
            "thermal_limited_before": rec["power_before"]["cpu_limited"],
            "thermal_limited_after": rec["power_after"]["cpu_limited"],
            "timeseries_total": tot,
            "timeseries_sme": sme_ts,
            "timeseries_neon": neon_ts,
        }

    return {
        "controls_dir": str(controls_dir),
        "manifest": {
            "source_sha": manifest["source_sha"],
            "binary_sha256": manifest["binary_sha256"],
            "os": manifest["os"],
            "os_build": manifest["os_build"],
            "elapsed_seconds": manifest.get("elapsed_seconds"),
        },
        "same_cluster": same_cluster_summary,
        "add_clock": add_clock_summary,
        "tile_sweep": tile_summary,
        "random_operands": rand_summary,
        "sustained_60s": sust_summary,
    }


def print_controls_summary(ctrl):
    print("\n=== 7. Direct Same-Cluster Dual-Sided Placement Controls ===")
    for reg, precs in ctrl["same_cluster"].items():
        for prec, row in precs.items():
            s_str = ""
            if "strict_ge95_neon_retention_pct" in row:
                s_str = (f" | strict>=95% (n={row['strict_ge95_counts']['both']}): "
                         f"NEON={row['strict_ge95_neon_retention_pct']:.2f}% "
                         f"[{row['strict_ge95_neon_retention_ci95_pct'][0]:.2f}, {row['strict_ge95_neon_retention_ci95_pct'][1]:.2f}], "
                         f"SME={row['strict_ge95_sme_retention_pct']:.2f}%")
            print(f"  {reg:10s} {prec}: cov={row['both_cov_pct_mean']:.1f}% same_cl={row['both_same_cluster_pct_mean']:.1f}% "
                  f"(med={row['both_same_cluster_pct_median']:.1f}%) | "
                  f"NEON ret={row['neon_retention_all_pct']:.2f}% [{row['neon_retention_all_ci95_pct'][0]:.2f}, {row['neon_retention_all_ci95_pct'][1]:.2f}] "
                  f"(1-run {row['neon_retention_all_single_run_range_pct'][0]:.2f}..{row['neon_retention_all_single_run_range_pct'][1]:.2f}%) | "
                  f"SME ret={row['sme_retention_all_pct']:.2f}%{s_str}")

    print("\n=== 8. Direct ADD-Chain Clocks ===")
    for cid, row in ctrl["add_clock"].items():
        cls = ", ".join(f"cl{k}={v['median']:.3f} GHz" for k, v in row["ghz_by_cluster"].items())
        extra = ""
        if "colocated_add_ghz" in row:
            extra = (f" | coloc({row['colocated_runs']}/{row['n_runs']}): "
                     f"add={row['colocated_add_ghz']['median']:.3f} GHz, "
                     f"co_sme={row['colocated_co_sme_gflops']['median']:.2f} GF/s, "
                     f"FMOPA/cyc={row['measured_fmopa_per_cycle']['median']:.4f}")
        elif "co_sme_gflops" in row:
            extra = f" | co_sme={row['co_sme_gflops']['median']:.2f} GF/s"
        print(f"  {cid:18s}: {cls}{extra}")

    print("\n=== 9. ZA Tile-Count Sweep ===")
    for reg, precs in ctrl["tile_sweep"].items():
        for prec, tmap in precs.items():
            parts = ", ".join(f"T={t}:{v['median']:.1f} ({v['pct_of_max_tiles']:.1f}%)" for t, v in sorted(tmap.items(), key=lambda kv: int(kv[0])))
            print(f"  {reg:12s} {prec}: {parts}")

    print("\n=== 10. Random-Operand Controls ===")
    for cfg, kmap in ctrl["random_operands"].items():
        print(f"  {cfg:14s}: ones={kmap['ones']['median']:.2f}, "
              f"nontrivial={kmap['nontrivial']['median']:.2f} ({kmap['nontrivial']['diff_vs_ones_pct']:+.2f}%), "
              f"random={kmap['random']['median']:.2f} ({kmap['random']['diff_vs_ones_pct']:+.2f}%)")

    print("\n=== 11. 60-Second Sustained Time Series ===")
    for key, row in ctrl["sustained_60s"].items():
        print(f"  {key:18s}: overall={row['overall_gflops']:.1f} GF/s, "
              f"first5={row['first5_mean']:.1f}, last5={row['last5_mean']:.1f} ({row['drift_last5_vs_first5_pct']:+.2f}%), "
              f"1s range=[{row['per_sec_total']['min']:.1f}, {row['per_sec_total']['max']:.1f}], "
              f"therm_limited={row['thermal_limited_after']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path, nargs="?", default=Path("results/m5-pro-20261129"))
    parser.add_argument("--controls", type=Path, default=None)
    parser.add_argument("--iters", type=int, default=BOOTSTRAP_ITERS)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    report = analyze_primary(args.evidence, iters=args.iters)
    if args.controls and args.controls.exists():
        report["controls"] = analyze_controls(args.controls, iters=args.iters)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if not args.quiet:
        print_human_summary(report)
        if "controls" in report:
            print_controls_summary(report["controls"])


if __name__ == "__main__":
    main()
