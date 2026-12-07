#!/usr/bin/env python3
"""Collect M5 Pro Table-II QoS-tiered static microbenchmark verification data.

Runs three coordinated measurement suites on an 18-core Apple M5 Pro:
  Part A: Same-batch 250 ms register-resident throughput (10 randomized rounds, FP64 & FP32)
  Part B: 1 ms cluster placement traces (--diagnose-placement, 5 rounds, FP64 & FP32)
  Part C: Sustained 15 s power & clock comparison with mactop (2 randomized rounds, FP64 & FP32)
"""

import argparse
from collections import Counter, defaultdict
import itertools
import json
import math
from pathlib import Path
import random
import statistics
import subprocess
import time

from bench_real_dgemm_runtime import Mactop, summarize_power
from collect_m5 import (
    HostLoad,
    command,
    jst_now,
    other_workloads,
    power_state,
    quiet_check,
    sha256,
    topology,
    wait_for_quiet,
)
from summarize_m5 import distribution

PART_A_CASES = (
    "hybrid-sme-3",
    "hybrid-sme-4",
    "hybrid-sme-6",
    "hybrid-qos-in-df-3",
    "hybrid-qos-in-df-4",
    "hybrid-qos-ui-df-3",
    "hybrid-qos-ui-df-4",
    "hybrid-qos-in-ut-3",
    "hybrid-self-elect",
    "hybrid-self-elect-qos",
)

PART_B_CASES = (
    "hybrid-sme-4",
    "hybrid-qos-in-df-3",
    "hybrid-qos-in-df-4",
    "hybrid-qos-in-ut-3",
    "hybrid-self-elect",
)

PART_C_CASES = {
    "FP64": (
        "hybrid-sme-4",
        "hybrid-qos-in-df-3",
        "hybrid-qos-in-df-4",
        "hybrid-qos-in-ut-3",
        "hybrid-self-elect",
    ),
    "FP32": (
        "hybrid-sme-6",
        "hybrid-qos-in-df-3",
        "hybrid-qos-in-df-4",
        "hybrid-qos-in-ut-3",
        "hybrid-self-elect",
    ),
}

PRECISIONS = ("FP64", "FP32")
SEED_BASE = 20261203
BATCH_SIZE = 8


def process_cpu_seconds():
    import resource

    total = 0.0
    for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN):
        ru = resource.getrusage(who)
        total += ru.ru_utime + ru.ru_stime
    return total


def expected_thread_layout(case_id, ncpu=18, p0=6):
    tier0 = p0 if 0 < p0 < ncpu else ncpu
    tier1 = ncpu - tier0
    if case_id == "hybrid-self-elect":
        return [("self-elect", "user-interactive")] * ncpu
    if case_id == "hybrid-self-elect-qos":
        return [("self-elect", "user-interactive")] * tier0 + [("self-elect", "default")] * tier1
    if case_id.startswith("hybrid-sme-"):
        k = int(case_id.removeprefix("hybrid-sme-"))
        return [("sme", "user-interactive")] * k + [("neon", "user-interactive")] * (ncpu - k)
    qos_specs = (
        ("hybrid-qos-in-df-", "user-initiated", "default"),
        ("hybrid-qos-ui-df-", "user-interactive", "default"),
        ("hybrid-qos-in-ut-", "user-initiated", "utility"),
    )
    for prefix, t0_qos, t1_qos in qos_specs:
        if case_id.startswith(prefix):
            k = int(case_id.removeprefix(prefix))
            t1_sme = min(k - 1, tier1)
            t0_sme = k - t1_sme
            t0_neon = tier0 - t0_sme
            t1_neon = tier1 - t1_sme
            return (
                [("sme", t0_qos)] * t0_sme
                + [("sme", t1_qos)] * t1_sme
                + [("neon", t0_qos)] * t0_neon
                + [("neon", t1_qos)] * t1_neon
            )
    raise ValueError(f"unexpected case_id: {case_id}")


def validate_benchmark_doc(doc, precision, case_id, expected_window_ms, diagnose, cpu_to_cluster):
    if doc.get("cpu_brand") != "Apple M5 Pro":
        raise ValueError(f"unexpected cpu_brand: {doc.get('cpu_brand')}")
    if doc.get("ncpu") != 18 or doc.get("perflevel0_cpus") != 6 or doc.get("perflevel1_cpus") != 12:
        raise ValueError(f"unexpected CPU topology in benchmark output: {doc.get('ncpu')}")
    if doc.get("dtype") != precision or doc.get("svl_bytes") != 64 or doc.get("neon_accumulators") != 20:
        raise ValueError(f"unexpected dtype/SVL/accumulators for {precision} {case_id}")
    if doc.get("window_ms") != expected_window_ms or doc.get("diagnose_placement") is not diagnose:
        raise ValueError(f"unexpected window_ms or diagnose_placement for {precision} {case_id}")
    if doc.get("coordinator_rt_policy_status") != 0 or doc.get("coordinator_rt_policy_applied") is not True:
        raise ValueError(f"RT coordinator policy failed for {precision} {case_id}")
    if len(doc.get("results", [])) != 1:
        raise ValueError(f"expected 1 result row for {precision} {case_id}")

    row = doc["results"][0]
    if row["case_id"] != case_id or row["n_threads"] != 18:
        raise ValueError(f"case_id/n_threads mismatch: {row['case_id']}, {row['n_threads']}")
    ns = row["window_ns"]
    if ns < expected_window_ms * 1_000_000 - 1000:
        raise ValueError(f"window_ns too short: {ns}")
    if row["warmup_ns"] < doc["warmup_ms"] * 1_000_000 - 1000:
        raise ValueError(f"warmup_ns too short: {row['warmup_ns']}")
    if row["start_bracket_ns"] + row["stop_bracket_ns"] > expected_window_ms * 10_000:
        raise ValueError(f"phase brackets too wide for {precision} {case_id}")

    layout = expected_thread_layout(case_id, 18, 6)
    threads = row["threads"]
    if len(threads) != 18 or len(row["per_thread_gflops"]) != 18:
        raise ValueError(f"expected 18 threads for {precision} {case_id}")

    fp32 = precision == "FP32"
    lanes = 16 if fp32 else 8
    sme_flops_per_iter = (4 if fp32 else 8) * 2 * lanes * lanes
    neon_flops_per_iter = 20 * (8 if fp32 else 4)
    sme_total = 0
    neon_total = 0
    for idx, (thr, (exp_mode, exp_qos), rate) in enumerate(zip(threads, layout, row["per_thread_gflops"])):
        if thr["index"] != idx or thr["mode"] != exp_mode or thr["qos"] != exp_qos:
            raise ValueError(
                f"{precision} {case_id} worker {idx}: got ({thr['mode']}, {thr['qos']}), "
                f"expected ({exp_mode}, {exp_qos})"
            )
        if exp_mode == "self-elect":
            raw = thr["startup_placement"]
            cpu, cluster = raw & 0xFFF, (raw >> 12) & 0xFF
            if raw >> 20 != 0 or cpu_to_cluster.get(cpu) != cluster:
                raise ValueError(f"{precision} {case_id} worker {idx}: invalid startup placement {raw}")
            sf = thr["sme_chunks"] * thr["sme_chunk_iterations"] * sme_flops_per_iter
            nf = thr["neon_chunks"] * thr["neon_chunk_iterations"] * neon_flops_per_iter
            if thr["chunks"] != thr["sme_chunks"] + thr["neon_chunks"] or thr["flops"] != sf + nf:
                raise ValueError(f"{precision} {case_id} worker {idx}: inconsistent self-elect FLOPs")
            sme_total += sf
            neon_total += nf
        else:
            fpi = sme_flops_per_iter if exp_mode == "sme" else neon_flops_per_iter
            expected_flops = thr["chunks"] * thr["chunk_iterations"] * fpi
            if thr["flops"] != expected_flops:
                raise ValueError(f"{precision} {case_id} worker {idx}: inconsistent FLOPs")
            if exp_mode == "sme":
                sme_total += expected_flops
            else:
                neon_total += expected_flops
        if rate != thr["gflops"] or not math.isclose(rate, thr["flops"] / ns, abs_tol=1e-8):
            raise ValueError(f"{precision} {case_id} worker {idx}: inconsistent gflops")

    if sme_total <= 0 or neon_total <= 0:
        raise ValueError(f"{precision} {case_id}: expected positive SME and NEON FLOPs")
    for name, val in (("sme", sme_total), ("neon", neon_total), ("total", sme_total + neon_total)):
        if row[f"{name}_flops"] != val or not math.isclose(row[f"{name}_gflops"], val / ns, abs_tol=1e-8):
            raise ValueError(f"{precision} {case_id}: inconsistent {name} aggregate")

    if ("placement" in row) != diagnose:
        raise ValueError(f"{precision} {case_id}: placement field presence mismatch")
    if diagnose:
        p = row["placement"]
        start, stop = p["start_counter"], p["stop_counter"]
        hz, ticks, count = p["counter_frequency_hz"], p["counter_ticks_per_ms"], p["bucket_count"]
        if not (0 < start < stop and hz >= 1000 and ticks == (hz + 999) // 1000):
            raise ValueError(f"{precision} {case_id}: invalid placement clock")
        dur_ns = (stop - start) * 1_000_000_000 // hz
        if dur_ns != p["counter_window_ns"] or abs(dur_ns - ns) > 5_000_000:
            raise ValueError(f"{precision} {case_id}: counter_window_ns mismatch")
        if count != (stop - start + ticks - 1) // ticks:
            raise ValueError(f"{precision} {case_id}: bucket_count mismatch")
        expected_workers = [i for i, (m, _) in enumerate(layout) if m in ("sme", "self-elect")]
        if [w["index"] for w in p["workers"]] != expected_workers:
            raise ValueError(f"{precision} {case_id}: placement worker indices mismatch")
        for w in p["workers"]:
            if len(w["samples"]) >= p["sample_capacity"]:
                raise ValueError(f"{precision} {case_id}: placement sample buffer saturated")
            last = -1
            for s in w["samples"]:
                b, cnt, raw, cpu, cl = s["bucket"], s["counter"], s["tpidr_el0"], s["cpu"], s["cluster"]
                if not (
                    start <= cnt < stop
                    and last < b < count
                    and (cnt - start) // ticks == b
                    and raw >> 20 == 0
                    and (raw & 0xFFF) == cpu
                    and ((raw >> 12) & 0xFF) == cl
                    and cpu_to_cluster.get(cpu) == cl
                ):
                    raise ValueError(f"{precision} {case_id}: invalid placement sample {s}")
                last = b
    return row


def run_bench(binary, precision, case_id, window_ms=250, diagnose=False):
    argv = [str(binary), "--json", "--case", case_id]
    if precision == "FP32":
        argv.append("--fp32")
    if window_ms != 250:
        argv += ["--window-ms", str(window_ms)]
    if diagnose:
        argv.append("--diagnose-placement")
    timeout_s = max(20, window_ms // 1000 + 30)
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s)
    if proc.returncode != 0:
        raise RuntimeError(f"{precision} {case_id} exited {proc.returncode}: {proc.stderr.strip()[:400]}")
    return json.loads(proc.stdout)


def run_quiet_batch(load, expected_power, binary, batch, window_ms, diagnose, cpu_to_cluster):
    before = wait_for_quiet(load, expected_power, 180)
    start_ticks = load.snapshot()
    start_cpu = process_cpu_seconds()
    wall_start = time.monotonic()
    rows = []
    aborted = False
    concurrent = []
    err_msg = None
    for precision, case_id in batch:
        try:
            doc = run_bench(binary, precision, case_id, window_ms=window_ms, diagnose=diagnose)
            row = validate_benchmark_doc(doc, precision, case_id, window_ms, diagnose, cpu_to_cluster)
            rows.append((precision, case_id, doc, row))
        except Exception as exc:
            aborted = True
            err_msg = str(exc)
            break
        concurrent = other_workloads()
        if concurrent:
            break
    wall = time.monotonic() - wall_start
    attributed = process_cpu_seconds() - start_cpu
    host_cpu = load.active_seconds(start_ticks, load.snapshot())
    after_reasons, after = quiet_check(load, expected_power)
    unrelated = max(0.0, host_cpu - attributed)
    reasons = sorted(set(after_reasons + [f"other-{g}" for g in concurrent]))
    if aborted:
        reasons.append("batch-aborted")
    if unrelated > max(0.35, wall * 0.35):
        reasons.append("overlapping-work")
    if aborted:
        raise RuntimeError(f"benchmark failed during batch: {err_msg}")
    return rows, reasons, {
        "before_idle": before["idle_fraction"],
        "after_idle": after["idle_fraction"],
        "batch_wall_s": wall,
        "batch_unattributed_cpu_s": unrelated,
    }


def collect_part_a(binary, load, expected_power, cpu_to_cluster, rounds=10, seed_base=SEED_BASE):
    print(f"\n=== Part A: 250 ms Throughput ({rounds} rounds x {len(PART_A_CASES)} cases x 2 precisions) ===", flush=True)
    roster = list(itertools.product(PRECISIONS, PART_A_CASES))
    collected = defaultdict(list)
    rejected_counter = Counter()
    batch_stats = []

    for rnd in range(1, rounds + 1):
        ordered = list(roster)
        random.Random(seed_base + rnd).shuffle(ordered)
        pending = list(ordered)
        retries = 0
        while pending:
            batch = pending[:BATCH_SIZE]
            rows, reasons, meta = run_quiet_batch(
                load, expected_power, binary, batch, window_ms=250, diagnose=False, cpu_to_cluster=cpu_to_cluster
            )
            if reasons:
                rejected_counter.update(reasons)
                retries += 1
                print(f"  [Part A r{rnd}] retry batch ({', '.join(reasons)})", flush=True)
                if retries > 12:
                    raise RuntimeError(f"Part A r{rnd} exceeded max batch retries: {reasons}")
                time.sleep(5)
                continue
            batch_stats.append({"round": rnd, **meta})
            for precision, case_id, _doc, row in rows:
                entry = {
                    "round": rnd,
                    "window_ns": row["window_ns"],
                    "total_gflops": row["total_gflops"],
                    "sme_gflops": row["sme_gflops"],
                    "neon_gflops": row["neon_gflops"],
                }
                if case_id.startswith("hybrid-self-elect"):
                    entry["migration_releases"] = sum(t["migration_releases"] for t in row["threads"])
                collected[(precision, case_id)].append(entry)
            del pending[:len(batch)]
        print(f"  Part A: completed round {rnd}/{rounds}", flush=True)

    summary = {"FP64": {}, "FP32": {}}
    for precision in PRECISIONS:
        for case_id in PART_A_CASES:
            trials = sorted(collected[(precision, case_id)], key=lambda x: x["round"])
            cell = {
                "total": distribution([t["total_gflops"] for t in trials]),
                "sme": distribution([t["sme_gflops"] for t in trials]),
                "neon": distribution([t["neon_gflops"] for t in trials]),
                "window_ms": distribution([t["window_ns"] / 1e6 for t in trials]),
                "per_round": trials,
            }
            if case_id.startswith("hybrid-self-elect"):
                cell["migration_releases"] = distribution([t["migration_releases"] for t in trials])
            summary[precision][case_id] = cell
    return {
        "protocol": {
            "window_ms": 250,
            "warmup_ms": 80,
            "rounds": rounds,
            "batch_size": BATCH_SIZE,
            "seed_base": seed_base,
            "cases": list(PART_A_CASES),
            "precisions": list(PRECISIONS),
        },
        "rejected_batch_reasons": dict(sorted(rejected_counter.items())),
        "accepted_batches": len(batch_stats),
        "summary": summary,
    }


def analyze_placement_run(row, p_cluster, m0_cluster, m1_cluster):
    p = row["placement"]
    bucket_count = p["bucket_count"]
    buckets = defaultdict(set)
    worker_cluster_counts = {}
    observed_cluster_changes = 0
    for w in p["workers"]:
        wc = Counter()
        prev_cluster = None
        for s in w["samples"]:
            cl = s["cluster"]
            buckets[s["bucket"]].add(cl)
            wc[cl] += 1
            if prev_cluster is not None and prev_cluster != cl:
                observed_cluster_changes += 1
            prev_cluster = cl
        worker_cluster_counts[w["index"]] = wc

    hist = Counter({0: bucket_count - len(buckets)}) + Counter(len(cs) for cs in buckets.values())
    p_buckets = sum(1 for cs in buckets.values() if p_cluster in cs)
    m0_buckets = sum(1 for cs in buckets.values() if m0_cluster in cs)
    m1_buckets = sum(1 for cs in buckets.values() if m1_cluster in cs)
    both_m_buckets = sum(1 for cs in buckets.values() if m0_cluster in cs and m1_cluster in cs)
    all3_buckets = hist[3]

    return {
        "bucket_count": bucket_count,
        "window_ns": row["window_ns"],
        "total_gflops": row["total_gflops"],
        "sme_gflops": row["sme_gflops"],
        "neon_gflops": row["neon_gflops"],
        "hist": dict(sorted(hist.items())),
        "p_buckets": p_buckets,
        "m0_buckets": m0_buckets,
        "m1_buckets": m1_buckets,
        "both_m_buckets": both_m_buckets,
        "all3_buckets": all3_buckets,
        "observed_cluster_changes": observed_cluster_changes,
        "worker_cluster_counts": {idx: dict(cnt) for idx, cnt in worker_cluster_counts.items()},
    }


def analytical_placement_prediction(case_id):
    if case_id in ("hybrid-qos-in-df-3", "hybrid-qos-ui-df-3", "hybrid-qos-in-ut-3"):
        # 1 SME on P (6 cores) + k_M = 2 SME uniformly among 12 M-cores (6 in M0, 6 in M1)
        p_occ_m = 1.0 - math.comb(6, 2) / math.comb(12, 2)  # 51/66 = 17/22 = 77.2727%
        p_both_m = (math.comb(6, 1) * math.comb(6, 1)) / math.comb(12, 2)  # 36/66 = 6/11 = 54.5455%
        return {
            "model": "2-tier hypergeometric (k_P=1 on 6 P-cores, k_M=2 on 12 M-cores)",
            "p_cluster_occ_pct": 100.0,
            "m_cluster_occ_pct": 100.0 * p_occ_m,
            "both_m_clusters_occ_pct": 100.0 * p_both_m,
            "all_3_clusters_pct": 100.0 * p_both_m,
            "expected_active_sme_clusters": 1.0 + 2.0 * p_occ_m,
        }
    if case_id in ("hybrid-qos-in-df-4", "hybrid-qos-ui-df-4"):
        # 1 SME on P (6 cores) + k_M = 3 SME uniformly among 12 M-cores
        p_occ_m = 1.0 - math.comb(6, 3) / math.comb(12, 3)  # 200/220 = 10/11 = 90.9091%
        p_both_m = 1.0 - 2.0 * math.comb(6, 3) / math.comb(12, 3)  # 9/11 = 81.8182%
        return {
            "model": "2-tier hypergeometric (k_P=1 on 6 P-cores, k_M=3 on 12 M-cores)",
            "p_cluster_occ_pct": 100.0,
            "m_cluster_occ_pct": 100.0 * p_occ_m,
            "both_m_clusters_occ_pct": 100.0 * p_both_m,
            "all_3_clusters_pct": 100.0 * p_both_m,
            "expected_active_sme_clusters": 1.0 + 2.0 * p_occ_m,
        }
    if case_id == "hybrid-sme-4":
        # Uniform random hypergeometric across all 18 cores (three 6-core clusters)
        p_occ_c = 1.0 - math.comb(12, 4) / math.comb(18, 4)
        p_all3 = 1.0 - 3.0 * math.comb(12, 4) / math.comb(18, 4) + 3.0 * math.comb(6, 4) / math.comb(18, 4)
        return {
            "model": "uniform hypergeometric (k=4 on 18 cores, 3x6 clusters)",
            "any_cluster_occ_pct": 100.0 * p_occ_c,
            "all_3_clusters_pct": 100.0 * p_all3,
            "expected_active_sme_clusters": 3.0 * p_occ_c,
        }
    if case_id == "hybrid-self-elect":
        return {
            "model": "cluster-aware self-election (1 SME per cluster)",
            "p_cluster_occ_pct": 100.0,
            "m_cluster_occ_pct": 100.0,
            "both_m_clusters_occ_pct": 100.0,
            "all_3_clusters_pct": 100.0,
            "expected_active_sme_clusters": 3.0,
        }
    return None


def collect_part_b(binary, load, expected_power, cpu_to_cluster, cluster_roles, rounds=5, seed_base=SEED_BASE + 100):
    print(f"\n=== Part B: 1 ms Placement Trace ({rounds} rounds x {len(PART_B_CASES)} cases x 2 precisions) ===", flush=True)
    p_cluster = cluster_roles["P"]
    m0_cluster = cluster_roles["M0"]
    m1_cluster = cluster_roles["M1"]

    roster = list(itertools.product(PRECISIONS, PART_B_CASES))
    collected = defaultdict(list)
    rejected_counter = Counter()

    for rnd in range(1, rounds + 1):
        ordered = list(roster)
        random.Random(seed_base + rnd).shuffle(ordered)
        pending = list(ordered)
        retries = 0
        while pending:
            batch = pending[:5]
            rows, reasons, _meta = run_quiet_batch(
                load, expected_power, binary, batch, window_ms=250, diagnose=True, cpu_to_cluster=cpu_to_cluster
            )
            if reasons:
                rejected_counter.update(reasons)
                retries += 1
                print(f"  [Part B r{rnd}] retry batch ({', '.join(reasons)})", flush=True)
                if retries > 12:
                    raise RuntimeError(f"Part B r{rnd} exceeded max batch retries: {reasons}")
                time.sleep(5)
                continue
            for precision, case_id, _doc, row in rows:
                collected[(precision, case_id)].append({
                    "round": rnd,
                    **analyze_placement_run(row, p_cluster, m0_cluster, m1_cluster),
                })
            del pending[:len(batch)]
        print(f"  Part B: completed round {rnd}/{rounds}", flush=True)

    summary = {"FP64": {}, "FP32": {}}
    for precision in PRECISIONS:
        for case_id in PART_B_CASES:
            runs = sorted(collected[(precision, case_id)], key=lambda x: x["round"])
            total_buckets = sum(r["bucket_count"] for r in runs)
            hist_total = Counter()
            for r in runs:
                for k, v in r["hist"].items():
                    hist_total[int(k)] += v
            p_tot = sum(r["p_buckets"] for r in runs)
            m0_tot = sum(r["m0_buckets"] for r in runs)
            m1_tot = sum(r["m1_buckets"] for r in runs)
            both_m_tot = sum(r["both_m_buckets"] for r in runs)
            all3_tot = sum(r["all3_buckets"] for r in runs)
            expected_active = sum(k * v for k, v in hist_total.items()) / total_buckets

            p_pct = 100.0 * p_tot / total_buckets
            m0_pct = 100.0 * m0_tot / total_buckets
            m1_pct = 100.0 * m1_tot / total_buckets
            m_mean_pct = 0.5 * (m0_pct + m1_pct)
            both_m_pct = 100.0 * both_m_tot / total_buckets
            all3_pct = 100.0 * all3_tot / total_buckets

            # Per-worker cluster residency (aggregated across 5 runs)
            worker_totals = defaultdict(Counter)
            for r in runs:
                for idx, cmap in r["worker_cluster_counts"].items():
                    for cl, cnt in cmap.items():
                        worker_totals[int(idx)][int(cl)] += cnt

            worker_residency = {}
            for idx in sorted(worker_totals):
                tot_s = sum(worker_totals[idx].values())
                if tot_s > 0:
                    worker_residency[str(idx)] = {
                        "samples": tot_s,
                        "P_pct": 100.0 * worker_totals[idx][p_cluster] / tot_s,
                        "M0_pct": 100.0 * worker_totals[idx][m0_cluster] / tot_s,
                        "M1_pct": 100.0 * worker_totals[idx][m1_cluster] / tot_s,
                    }

            tier_isolation = None
            if case_id.startswith("hybrid-qos-"):
                layout = expected_thread_layout(case_id, 18, 6)
                t0_qos = layout[0][1]
                t0_sme_indices = {i for i, (m, q) in enumerate(layout) if m == "sme" and q == t0_qos}
                t1_sme_indices = {i for i, (m, q) in enumerate(layout) if m == "sme" and q != t0_qos}
                t0_p = sum(worker_totals[i][p_cluster] for i in t0_sme_indices)
                t0_tot = sum(sum(worker_totals[i].values()) for i in t0_sme_indices)
                t1_p = sum(worker_totals[i][p_cluster] for i in t1_sme_indices)
                t1_m = sum(worker_totals[i][m0_cluster] + worker_totals[i][m1_cluster] for i in t1_sme_indices)
                t1_tot = t1_p + t1_m
                tier_isolation = {
                    "tier0_sme_on_p_pct": 100.0 * t0_p / t0_tot if t0_tot else None,
                    "tier1_sme_on_m_pct": 100.0 * t1_m / t1_tot if t1_tot else None,
                    "tier1_sme_on_p_leak_pct": 100.0 * t1_p / t1_tot if t1_tot else None,
                }

            per_run_brief = [
                {
                    "round": r["round"],
                    "buckets": r["bucket_count"],
                    "total_gflops": r["total_gflops"],
                    "p_cluster_occ_pct": 100.0 * r["p_buckets"] / r["bucket_count"],
                    "m0_cluster_occ_pct": 100.0 * r["m0_buckets"] / r["bucket_count"],
                    "m1_cluster_occ_pct": 100.0 * r["m1_buckets"] / r["bucket_count"],
                    "both_m_clusters_occ_pct": 100.0 * r["both_m_buckets"] / r["bucket_count"],
                    "all_3_clusters_pct": 100.0 * r["all3_buckets"] / r["bucket_count"],
                    "observed_cluster_changes": r["observed_cluster_changes"],
                }
                for r in runs
            ]

            summary[precision][case_id] = {
                "runs": len(runs),
                "total_buckets": total_buckets,
                "buckets_with_sme_samples_in_n_clusters": {str(k): hist_total[k] for k in sorted(hist_total)},
                "p_cluster_occ_pct": p_pct,
                "m0_cluster_occ_pct": m0_pct,
                "m1_cluster_occ_pct": m1_pct,
                "m_cluster_mean_occ_pct": m_mean_pct,
                "both_m_clusters_occ_pct": both_m_pct,
                "all_3_clusters_pct": all3_pct,
                "expected_active_sme_clusters": expected_active,
                "observed_cluster_changes_total": sum(r["observed_cluster_changes"] for r in runs),
                "tier_isolation": tier_isolation,
                "analytical_prediction": analytical_placement_prediction(case_id),
                "worker_cluster_residency": worker_residency if not case_id.startswith("hybrid-self-elect") else None,
                "per_run": per_run_brief,
            }

    return {
        "protocol": {
            "window_ms": 250,
            "warmup_ms": 80,
            "rounds": rounds,
            "seed_base": seed_base,
            "cases": list(PART_B_CASES),
            "precisions": list(PRECISIONS),
            "scope": (
                "Distinct clusters among SME chunk samples within each common 1 ms bucket. "
                "Denominator includes all buckets including missing, partial, and final buckets."
            ),
        },
        "rejected_batch_reasons": dict(sorted(rejected_counter.items())),
        "summary": summary,
    }


def collect_part_c(
    binary,
    mactop_path,
    mactop_version,
    load,
    expected_power,
    cpu_to_cluster,
    rounds=2,
    window_ms=15000,
    cooldown_s=15.0,
    seed_base=SEED_BASE + 200,
):
    print(
        f"\n=== Part C: Sustained Power & Clocks ({rounds} rounds x 10 trials, "
        f"{window_ms} ms window, {cooldown_s:.0f}s cooldown) ===",
        flush=True,
    )
    schedule = []
    for rnd in range(1, rounds + 1):
        round_items = [(prec, cid) for prec in PRECISIONS for cid in PART_C_CASES[prec]]
        random.Random(seed_base + rnd).shuffle(round_items)
        for order_idx, (prec, cid) in enumerate(round_items, 1):
            schedule.append((rnd, order_idx, prec, cid))

    collected = defaultdict(list)
    rejected_counter = Counter()
    total_runs = len(schedule)
    for run_idx, (rnd, order_idx, prec, cid) in enumerate(schedule, 1):
        retries = 0
        while True:
            before = wait_for_quiet(load, expected_power, 180)
            print(f"  [{run_idx}/{total_runs}] r{rnd} {prec} {cid} ({window_ms / 1000:.0f}s)...", flush=True)
            with Mactop(mactop_path) as sampler:
                wall_start = time.time()
                doc = run_bench(binary, prec, cid, window_ms=window_ms, diagnose=False)
                wall_stop = time.time()
            concurrent = other_workloads()
            after_power = power_state()
            reject_reasons = [f"other-{g}" for g in concurrent]
            if not after_power["ac"]:
                reject_reasons.append("not-on-ac")
            if after_power["cpu_limited"]:
                reject_reasons.append("cpu-limited")
            if after_power["mode"] != expected_power:
                reject_reasons.append("power-mode-changed")
            samples = sampler.interior(wall_start, wall_stop)
            row = validate_benchmark_doc(doc, prec, cid, window_ms, False, cpu_to_cluster)
            if not samples:
                reject_reasons.append("no-mactop-samples")
            if reject_reasons:
                rejected_counter.update(reject_reasons)
                retries += 1
                print(f"    retry ({', '.join(reject_reasons)})", flush=True)
                if retries > 3:
                    raise RuntimeError(f"Part C r{rnd} {prec} {cid} exceeded retries: {reject_reasons}")
                time.sleep(max(cooldown_s, 10.0))
                continue
            after = wait_for_quiet(load, expected_power, 180)
            pwr = summarize_power(samples, row["total_gflops"], mactop_version)
            if pwr["soc_w"] is None or pwr["super_mhz"] is None or pwr["performance_mhz"] is None:
                raise RuntimeError(f"Part C r{rnd} {prec} {cid}: incomplete mactop power/freq summary")
            break

        thermal_counts = Counter(str(s.get("thermal_state", "unknown")) for s in samples)
        s_freqs = [s["s_cluster_freq_mhz"] for s in samples if "s_cluster_freq_mhz" in s]
        m_freqs = [s["p_cluster_freq_mhz"] for s in samples if "p_cluster_freq_mhz" in s]
        rails = ("cpu_power", "gpu_power", "ane_power", "dram_power", "gpu_sram_power")
        soc_series = [
            sum(s[k] for k in rails)
            for s in samples
            if all(s.get(k, -1) >= 0 for k in rails) and s.get("cpu_power", 0) > 0
        ]
        half = len(soc_series) // 2

        trial_rec = {
            "round": rnd,
            "order_index": order_idx,
            "at_jst": jst_now(),
            "window_ns": row["window_ns"],
            "wall_s": wall_stop - wall_start,
            "total_gflops": row["total_gflops"],
            "sme_gflops": row["sme_gflops"],
            "neon_gflops": row["neon_gflops"],
            "before_idle": before["idle_fraction"],
            "after_idle": after["idle_fraction"],
            "sample_count": pwr["sample_count"],
            "soc_w": pwr["soc_w"],
            "smc_w": pwr["smc_w"],
            "gflops_per_soc_w": pwr["gflops_per_soc_w"],
            "super_mhz": pwr["super_mhz"],
            "m_mhz": pwr["performance_mhz"],
            "super_mhz_min": min(s_freqs) if s_freqs else None,
            "super_mhz_max": max(s_freqs) if s_freqs else None,
            "m_mhz_min": min(m_freqs) if m_freqs else None,
            "m_mhz_max": max(m_freqs) if m_freqs else None,
            "soc_w_first_half": statistics.fmean(soc_series[:half]) if half else None,
            "soc_w_second_half": statistics.fmean(soc_series[half:]) if half else None,
            "thermal_states": dict(sorted(thermal_counts.items())),
        }
        collected[(prec, cid)].append(trial_rec)
        print(
            f"    done: {row['total_gflops']:.1f} GF/s (SME={row['sme_gflops']:.1f}, NEON={row['neon_gflops']:.1f}) | "
            f"SoC={pwr['soc_w']:.1f} W ({pwr['gflops_per_soc_w']:.2f} GF/s/W) | "
            f"Super={pwr['super_mhz']:.0f} MHz, M={pwr['performance_mhz']:.0f} MHz (n={pwr['sample_count']})",
            flush=True,
        )
        if run_idx < total_runs and cooldown_s > 0:
            time.sleep(cooldown_s)

    summary = {"FP64": {}, "FP32": {}}
    for prec in PRECISIONS:
        for cid in PART_C_CASES[prec]:
            trials = sorted(collected[(prec, cid)], key=lambda x: x["round"])
            thermal_tot = Counter()
            for t in trials:
                thermal_tot.update(t["thermal_states"])
            summary[prec][cid] = {
                "runs": len(trials),
                "total_gflops_median": statistics.median([t["total_gflops"] for t in trials]),
                "sme_gflops_median": statistics.median([t["sme_gflops"] for t in trials]),
                "neon_gflops_median": statistics.median([t["neon_gflops"] for t in trials]),
                "soc_w_median": statistics.median([t["soc_w"] for t in trials]),
                "gflops_per_soc_w_median": statistics.median([t["gflops_per_soc_w"] for t in trials]),
                "super_mhz_median": statistics.median([t["super_mhz"] for t in trials]),
                "m_mhz_median": statistics.median([t["m_mhz"] for t in trials]),
                "thermal_states": dict(sorted(thermal_tot.items())),
                "per_round": trials,
            }
    return {
        "protocol": {
            "window_ms": window_ms,
            "warmup_ms": 80,
            "rounds": rounds,
            "cooldown_s": cooldown_s,
            "seed_base": seed_base,
            "mactop_version": mactop_version,
            "mactop_interval_ms": 125,
            "cases_by_precision": {k: list(v) for k, v in PART_C_CASES.items()},
            "frequency_note": (
                "mactop v2.1.6 reports the 6 Super cores (IORegistry cluster-type P) as "
                "s_cluster_freq_mhz (super_mhz) and the 12 Performance/M-cores (cluster-type M) "
                "as p_cluster_freq_mhz (m_mhz)."
            ),
        },
        "rejected_trial_reasons": dict(sorted(rejected_counter.items())),
        "summary": summary,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("build/bench_m5_sme_clusters"))
    parser.add_argument("--mactop", type=Path, default=Path("/opt/homebrew/bin/mactop"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-sha", default="working-tree")
    parser.add_argument("--part-a-rounds", type=int, default=10)
    parser.add_argument("--part-b-rounds", type=int, default=5)
    parser.add_argument("--part-c-rounds", type=int, default=2)
    parser.add_argument("--part-c-window-ms", type=int, default=15000)
    parser.add_argument("--part-c-cooldown", type=float, default=15.0)
    args = parser.parse_args()

    binary = args.binary.resolve(strict=True)
    mactop_path = args.mactop.resolve(strict=True)
    mactop_version = subprocess.check_output((mactop_path, "--version"), text=True).strip()

    brand = command("/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string")
    cpus = topology()
    cluster_types = defaultdict(list)
    for row in cpus:
        cluster_types[row["cluster"]].append(row["type"])
    if (
        brand != "Apple M5 Pro"
        or len({c["cpu"] for c in cpus}) != 18
        or sorted(cluster_types.values()) != [["M"] * 6, ["M"] * 6, ["P"] * 6]
    ):
        raise RuntimeError(f"expected 18-core Apple M5 Pro topology, found {brand}: {dict(cluster_types)}")

    cpu_to_cluster = {c["cpu"]: c["cluster"] for c in cpus}
    p_clusters = [cid for cid, types in cluster_types.items() if types[0] == "P"]
    m_clusters = sorted(cid for cid, types in cluster_types.items() if types[0] == "M")
    cluster_roles = {"P": p_clusters[0], "M0": m_clusters[0], "M1": m_clusters[1]}

    init_power = power_state()
    if not init_power["ac"] or init_power["cpu_limited"]:
        raise RuntimeError(f"host not on AC power or thermally limited: {init_power}")

    repo_root = Path(__file__).resolve().parent.parent
    source_files = (
        "src/bench_m5_sme_clusters.c",
        "src/bench_kernels.h",
        "src/neon_kernels.c",
        "src/sme_kernels.S",
    )
    source_file_sha256 = {
        rel: sha256(repo_root / rel)
        for rel in source_files
        if (repo_root / rel).is_file()
    }

    manifest = {
        "experiment": "microbench_qos_tiers_table2_verification",
        "started_jst": jst_now(),
        "base_commit": args.source_sha,
        "source_file_sha256": source_file_sha256,
        "binary_name": binary.name,
        "binary_sha256": sha256(binary),
        "cpu_brand": brand,
        "ncpu": 18,
        "perflevel0_cpus": 6,
        "perflevel1_cpus": 12,
        "cluster_roles": cluster_roles,
        "cpu_map": cpus,
        "os": command("/usr/bin/sw_vers", "-productVersion"),
        "os_build": command("/usr/bin/sw_vers", "-buildVersion"),
        "architecture": command("/usr/bin/uname", "-m"),
        "clang": command("/usr/bin/xcrun", "clang", "--version").splitlines()[:2],
        "sdk": command("/usr/bin/xcrun", "--show-sdk-version"),
        "features": {
            key: int(command("/usr/sbin/sysctl", "-n", f"hw.optional.arm.{key}"))
            for key in ("FEAT_SME", "FEAT_SME2", "FEAT_SME_F64F64")
        },
        "initial_power": init_power,
        "mactop_version": mactop_version,
    }

    load = HostLoad()
    expected_power = init_power["mode"]

    part_a = collect_part_a(binary, load, expected_power, cpu_to_cluster, rounds=args.part_a_rounds)
    part_b = collect_part_b(binary, load, expected_power, cpu_to_cluster, cluster_roles, rounds=args.part_b_rounds)
    part_c = collect_part_c(
        binary,
        mactop_path,
        mactop_version,
        load,
        expected_power,
        cpu_to_cluster,
        rounds=args.part_c_rounds,
        window_ms=args.part_c_window_ms,
        cooldown_s=args.part_c_cooldown,
    )

    manifest["finished_jst"] = jst_now()
    document = {
        "manifest": manifest,
        "part_a_throughput_250ms": part_a,
        "part_b_placement_1ms": part_b,
        "part_c_sustained_power_15s": part_c,
    }
    serialized = json.dumps(document, indent=2, allow_nan=False) + "\n"
    home_prefix = "/" + "Users/"
    if home_prefix in serialized or str(Path.home()) in serialized:
        raise RuntimeError("refusing to write output containing local home directory path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(serialized, encoding="utf-8")
    print(f"\nWrote verified results to {args.output} ({len(serialized)} bytes)", flush=True)


if __name__ == "__main__":
    main()
