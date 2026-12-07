#!/usr/bin/env python3
"""Collect P0-2 matched-chunk static controls and self-election chunk-size sweeps."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import gzip
import itertools
import json
import math
from pathlib import Path
import random
import statistics
import subprocess

from collect_m5 import HostLoad, command, power_state, sha256, topology, wait_for_quiet

JST = timezone(timedelta(hours=9))
DEFAULT_MATCHED_CASES = ("hybrid-sme-3", "hybrid-sme-4", "hybrid-sme-6", "hybrid-self-elect")
DEFAULT_STATIC_CASES = ("hybrid-sme-3", "hybrid-sme-4", "hybrid-sme-6")
DEFAULT_SWEEP_PAIRS = (
    (5000, 20000),
    (10000, 40000),
    (30000, 120000),
    (60000, 240000),
    (120000, 480000),
)
DEFAULT_PRECISIONS = ("FP64", "FP32")


def jst_now():
    return datetime.now(JST).isoformat(timespec="seconds")


def bootstrap_median_ci(values, seed=20261203, resamples=2000):
    vals = list(values)
    n = len(vals)
    if n == 0:
        return None
    if n == 1:
        return [vals[0], vals[0]]
    rng = random.Random(seed)
    meds = sorted(statistics.median(rng.choices(vals, k=n)) for _ in range(resamples))
    return [meds[int(0.025 * resamples)], meds[min(resamples - 1, int(0.975 * resamples))]]


def parse_sweep_pairs(spec):
    pairs = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        parts = item.split(":")
        if len(parts) != 2:
            raise ValueError(f"invalid chunk pair '{item}' (expected SME:NEON)")
        sme_it, neon_it = int(parts[0]), int(parts[1])
        if sme_it < 1 or neon_it < 1:
            raise ValueError(f"chunk iterations must be positive: '{item}'")
        pairs.append((sme_it, neon_it))
    if not pairs:
        raise ValueError("empty sweep pair list")
    return tuple(pairs)


def validate_case_result(doc, precision, case_id, sme_inner, neon_inner, diagnose):
    if doc.get("dtype") != precision:
        raise ValueError(f"dtype mismatch: expected {precision}, got {doc.get('dtype')}")
    if doc.get("coordinator_rt_policy_status") != 0 or doc.get("coordinator_rt_policy_applied") is not True:
        raise ValueError(f"RT coordinator policy failed: {doc.get('coordinator_rt_policy_status')}")
    results = doc.get("results", [])
    if len(results) != 1 or results[0]["case_id"] != case_id:
        raise ValueError(f"unexpected result case_id for {case_id}")
    row = results[0]
    if ("placement" in row) != diagnose:
        raise ValueError(f"placement trace mismatch for {case_id} (diagnose={diagnose})")

    fp32 = precision == "FP32"
    lanes = doc["svl_bytes"] // (4 if fp32 else 8) if doc.get("svl_bytes") else 0
    sme_per_iter = (4 if fp32 else 8) * 2 * lanes * lanes
    neon_per_iter = doc["neon_accumulators"] * (8 if fp32 else 4)
    win_ns = row["window_ns"]

    total_sme = total_neon = 0
    for th in row["threads"]:
        if th["mode"] == "self-elect":
            if th["sme_chunk_iterations"] != sme_inner or th["neon_chunk_iterations"] != neon_inner:
                raise ValueError(
                    f"chunk iteration mismatch: expected {sme_inner}/{neon_inner}, "
                    f"got {th['sme_chunk_iterations']}/{th['neon_chunk_iterations']}"
                )
            s_flops = th["sme_chunks"] * sme_inner * sme_per_iter
            n_flops = th["neon_chunks"] * neon_inner * neon_per_iter
            if th["flops"] != s_flops + n_flops or th["chunks"] != th["sme_chunks"] + th["neon_chunks"]:
                raise ValueError("self-elect worker FLOP accounting mismatch")
            total_sme += s_flops
            total_neon += n_flops
        elif th["mode"] == "sme":
            if th["chunk_iterations"] != sme_inner:
                raise ValueError(f"SME chunk_iterations mismatch: {th['chunk_iterations']} != {sme_inner}")
            flops = th["chunks"] * sme_inner * sme_per_iter
            if th["flops"] != flops:
                raise ValueError("SME worker FLOP accounting mismatch")
            total_sme += flops
        else:
            if th["chunk_iterations"] != neon_inner:
                raise ValueError(f"NEON chunk_iterations mismatch: {th['chunk_iterations']} != {neon_inner}")
            flops = th["chunks"] * neon_inner * neon_per_iter
            if th["flops"] != flops:
                raise ValueError("NEON worker FLOP accounting mismatch")
            total_neon += flops

    if row["sme_flops"] != total_sme or row["neon_flops"] != total_neon or row["total_flops"] != total_sme + total_neon:
        raise ValueError("aggregate FLOP mismatch")
    if not math.isclose(row["total_gflops"], row["total_flops"] / win_ns, abs_tol=1e-8):
        raise ValueError("total_gflops inconsistent with total_flops / window_ns")
    return row


def placement_bucket_histogram(row):
    p = row["placement"]
    count = p["bucket_count"]
    buckets = defaultdict(set)
    for w in p["workers"]:
        for sample in w["samples"]:
            buckets[sample["bucket"]].add(sample["cluster"])
    return Counter({0: count - len(buckets)}) + Counter(map(len, buckets.values()))


def summarize_matched_records(records):
    groups = defaultdict(list)
    for rec in records:
        key = (rec["precision"], rec["chunk_label"], rec["case_id"])
        groups[key].append(rec)

    summary = {}
    for (prec, chunk_label, cid), rows in sorted(groups.items()):
        totals = [r["result"]["results"][0]["total_gflops"] for r in rows]
        smes = [r["result"]["results"][0]["sme_gflops"] for r in rows]
        neons = [r["result"]["results"][0]["neon_gflops"] for r in rows]
        entry = {
            "runs": len(rows),
            "sme_inner": rows[0]["sme_inner"],
            "neon_inner": rows[0]["neon_inner"],
            "total_gflops": {
                "median": statistics.median(totals),
                "mean": statistics.fmean(totals),
                "min": min(totals),
                "max": max(totals),
                "ci95": bootstrap_median_ci(totals),
            },
            "sme_gflops_median": statistics.median(smes),
            "neon_gflops_median": statistics.median(neons),
        }
        summary.setdefault(prec, {}).setdefault(chunk_label, {})[cid] = entry
    return summary


def summarize_sweep_records(tp_records, pl_records):
    tp_groups = defaultdict(list)
    for rec in tp_records:
        tp_groups[(rec["precision"], rec["sme_inner"], rec["neon_inner"])].append(rec)

    pl_groups = defaultdict(list)
    for rec in pl_records:
        pl_groups[(rec["precision"], rec["sme_inner"], rec["neon_inner"])].append(rec)

    summary = {}
    all_keys = sorted(set(tp_groups.keys()) | set(pl_groups.keys()))
    for prec, sme_it, neon_it in all_keys:
        label = f"{sme_it}/{neon_it}"
        entry = {"sme_inner": sme_it, "neon_inner": neon_it}
        t_rows = tp_groups.get((prec, sme_it, neon_it), [])
        if t_rows:
            totals = [r["result"]["results"][0]["total_gflops"] for r in t_rows]
            smes = [r["result"]["results"][0]["sme_gflops"] for r in t_rows]
            neons = [r["result"]["results"][0]["neon_gflops"] for r in t_rows]
            migrations = [
                sum(t.get("migration_releases", 0) for t in r["result"]["results"][0]["threads"])
                for r in t_rows
            ]
            sme_chunks = [
                sum(t.get("sme_chunks", 0) for t in r["result"]["results"][0]["threads"])
                for r in t_rows
            ]
            neon_chunks = [
                sum(t.get("neon_chunks", 0) for t in r["result"]["results"][0]["threads"])
                for r in t_rows
            ]
            entry["throughput"] = {
                "runs": len(t_rows),
                "total_gflops": {
                    "median": statistics.median(totals),
                    "mean": statistics.fmean(totals),
                    "min": min(totals),
                    "max": max(totals),
                    "ci95": bootstrap_median_ci(totals),
                },
                "sme_gflops_median": statistics.median(smes),
                "neon_gflops_median": statistics.median(neons),
                "migration_releases_median": statistics.median(migrations),
                "sme_chunks_total_median": statistics.median(sme_chunks),
                "neon_chunks_total_median": statistics.median(neon_chunks),
            }
        p_rows = pl_groups.get((prec, sme_it, neon_it), [])
        if p_rows:
            hist = sum((placement_bucket_histogram(r["result"]["results"][0]) for r in p_rows), Counter())
            total_buckets = sum(hist.values())
            entry["placement"] = {
                "runs": len(p_rows),
                "buckets": total_buckets,
                "buckets_with_sme_samples_in_n_clusters": dict(sorted(hist.items())),
                "three_clusters_pct": 100.0 * hist[3] / total_buckets if total_buckets else 0.0,
            }
        summary.setdefault(prec, {})[label] = entry
    return summary


def run_bench_once(binary, precision, case_id, sme_inner, neon_inner, diagnose, quick=False):
    argv = [
        str(binary), "--json", "--case", case_id,
        "--sme-inner", str(sme_inner), "--neon-inner", str(neon_inner),
    ]
    if precision == "FP32":
        argv.append("--fp32")
    if diagnose:
        argv.append("--diagnose-placement")
    if quick:
        argv.append("--quick")
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=30)
    if proc.returncode != 0:
        raise RuntimeError(f"{case_id} ({precision}, {sme_inner}/{neon_inner}) failed: {proc.stderr.strip()[:400]}")
    doc = json.loads(proc.stdout)
    validate_case_result(doc, precision, case_id, sme_inner, neon_inner, diagnose)
    return argv[1:], doc


def build_manifest(args, binary):
    brand = command("/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string")
    try:
        cpus = topology()
    except Exception:
        if not args.allow_non_m5:
            raise
        cpus = []
    try:
        init_power = power_state()
    except Exception:
        if not args.allow_non_m5:
            raise
        init_power = None
    cluster_types = {
        cluster: [cpu["type"] for cpu in cpus if cpu["cluster"] == cluster]
        for cluster in {cpu["cluster"] for cpu in cpus}
    }
    if not args.allow_non_m5 and (
        brand != "Apple M5 Pro"
        or len({cpu["cpu"] for cpu in cpus}) != 18
        or sorted(cluster_types.values()) != [["M"] * 6, ["M"] * 6, ["P"] * 6]
    ):
        raise RuntimeError(f"expected the 18-core M5 Pro topology, found {brand}: {cluster_types}")
    return {
        "experiment": "chunk_controls_p0_2",
        "started_jst": jst_now(),
        "binary_sha256": sha256(binary),
        "cpu_brand": brand,
        "cpu_map": cpus,
        "os": command("/usr/bin/sw_vers", "-productVersion"),
        "os_build": command("/usr/bin/sw_vers", "-buildVersion"),
        "initial_power": init_power,
        "phase": args.phase,
        "precisions": args.precision_list,
        "matched_rounds": args.rounds,
        "sweep_rounds": args.rounds,
        "placement_rounds": args.placement_rounds,
        "sweep_pairs": [list(p) for p in args.sweep_pair_list],
        "seed": args.seed,
    }


def write_jsonl(path, records, compress=False):
    opener = gzip.open if compress else open
    with opener(path, "wt", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, allow_nan=False, separators=(",", ":")) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("build/bench_m5_sme_clusters"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--phase", choices=("matched", "sweep", "all"), default="all")
    parser.add_argument("--precisions", default=",".join(DEFAULT_PRECISIONS))
    parser.add_argument("--rounds", type=int, default=10,
                        help="throughput rounds for matched-chunk and sweep")
    parser.add_argument("--placement-rounds", type=int, default=4,
                        help="placement diagnostic rounds for chunk-size sweep")
    parser.add_argument("--sweep-pairs",
                        default=",".join(f"{s}:{n}" for s, n in DEFAULT_SWEEP_PAIRS),
                        help="comma-separated SME:NEON chunk iteration pairs")
    parser.add_argument("--quick", action="store_true", help="use --quick (120 ms window) for fast smoke tests")
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--quiet-wait", type=float, default=180.0)
    parser.add_argument("--no-quiet-gate", action="store_true")
    parser.add_argument("--allow-non-m5", action="store_true")
    args = parser.parse_args()

    args.precision_list = [p.strip().upper() for p in args.precisions.split(",") if p.strip()]
    if not args.precision_list or any(p not in ("FP64", "FP32") for p in args.precision_list):
        parser.error("--precisions must be a subset of FP64,FP32")
    args.sweep_pair_list = parse_sweep_pairs(args.sweep_pairs)
    if args.rounds < 1 or args.placement_rounds < 0:
        parser.error("invalid round counts")

    binary = args.binary.resolve(strict=True)
    binary_hash = sha256(binary)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest(args, binary)
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    load = None if args.no_quiet_gate else HostLoad()
    power_mode = None if args.no_quiet_gate else power_state()["mode"]

    matched_records = []
    sweep_tp_records = []
    sweep_pl_records = []

    if args.phase in ("matched", "all"):
        # Interleave matched-chunk (30k/120k) static + self-elect alongside same-session 10k/100k static anchors
        specs = (
            [("matched_30k_120k", cid, 30000, 120000) for cid in DEFAULT_MATCHED_CASES]
            + [("default_10k_100k", cid, 10000, 100000) for cid in DEFAULT_STATIC_CASES]
        )
        print(f"[matched-chunk] {args.rounds} rounds x {len(args.precision_list)} precisions x {len(specs)} configs", flush=True)
        for rnd in range(1, args.rounds + 1):
            before = None if args.no_quiet_gate else wait_for_quiet(load, power_mode, args.quiet_wait)
            trials = list(itertools.product(args.precision_list, specs))
            random.Random(args.seed + rnd).shuffle(trials)
            for prec, (chunk_label, cid, sme_it, neon_it) in trials:
                argv, doc = run_bench_once(binary, prec, cid, sme_it, neon_it, diagnose=False, quick=args.quick)
                matched_records.append({
                    "at_jst": jst_now(),
                    "round": rnd,
                    "precision": prec,
                    "chunk_label": chunk_label,
                    "case_id": cid,
                    "sme_inner": sme_it,
                    "neon_inner": neon_it,
                    "binary_sha256": binary_hash,
                    "argv": argv,
                    "quiet_before": before,
                    "result": doc,
                })
            print(f"  matched round {rnd}/{args.rounds} done", flush=True)
        write_jsonl(args.out_dir / "matched_chunk.jsonl", matched_records, compress=False)

    if args.phase in ("sweep", "all"):
        print(f"[chunk-sweep throughput] {args.rounds} rounds x {len(args.precision_list)} precisions x {len(args.sweep_pair_list)} sizes", flush=True)
        for rnd in range(1, args.rounds + 1):
            before = None if args.no_quiet_gate else wait_for_quiet(load, power_mode, args.quiet_wait)
            trials = list(itertools.product(args.precision_list, args.sweep_pair_list))
            random.Random(args.seed + 100 + rnd).shuffle(trials)
            for prec, (sme_it, neon_it) in trials:
                argv, doc = run_bench_once(
                    binary, prec, "hybrid-self-elect", sme_it, neon_it, diagnose=False, quick=args.quick
                )
                sweep_tp_records.append({
                    "at_jst": jst_now(),
                    "round": rnd,
                    "precision": prec,
                    "case_id": "hybrid-self-elect",
                    "sme_inner": sme_it,
                    "neon_inner": neon_it,
                    "binary_sha256": binary_hash,
                    "argv": argv,
                    "quiet_before": before,
                    "result": doc,
                })
            print(f"  sweep throughput round {rnd}/{args.rounds} done", flush=True)
        write_jsonl(args.out_dir / "sweep_throughput.jsonl", sweep_tp_records, compress=False)

        if args.placement_rounds > 0:
            print(f"[chunk-sweep placement] {args.placement_rounds} rounds x {len(args.precision_list)} precisions x {len(args.sweep_pair_list)} sizes", flush=True)
            for rnd in range(1, args.placement_rounds + 1):
                before = None if args.no_quiet_gate else wait_for_quiet(load, power_mode, args.quiet_wait)
                trials = list(itertools.product(args.precision_list, args.sweep_pair_list))
                random.Random(args.seed + 200 + rnd).shuffle(trials)
                for prec, (sme_it, neon_it) in trials:
                    argv, doc = run_bench_once(
                        binary, prec, "hybrid-self-elect", sme_it, neon_it, diagnose=True, quick=args.quick
                    )
                    sweep_pl_records.append({
                        "at_jst": jst_now(),
                        "round": rnd,
                        "precision": prec,
                        "case_id": "hybrid-self-elect",
                        "sme_inner": sme_it,
                        "neon_inner": neon_it,
                        "binary_sha256": binary_hash,
                        "argv": argv,
                        "quiet_before": before,
                        "result": doc,
                    })
                print(f"  sweep placement round {rnd}/{args.placement_rounds} done", flush=True)
            write_jsonl(args.out_dir / "sweep_placement.jsonl.gz", sweep_pl_records, compress=True)

    summary = {
        "generated_jst": jst_now(),
        "matched_chunk": summarize_matched_records(matched_records) if matched_records else None,
        "chunk_sweep": summarize_sweep_records(sweep_tp_records, sweep_pl_records) if (sweep_tp_records or sweep_pl_records) else None,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    if summary["matched_chunk"]:
        print("\n=== Matched-Chunk Static vs. Self-Elect Summary ===", flush=True)
        for prec, label_map in summary["matched_chunk"].items():
            for chunk_label, case_map in label_map.items():
                for cid, st in case_map.items():
                    tg = st["total_gflops"]
                    print(
                        f"  {prec:4s} {chunk_label:16s} {cid:18s}: "
                        f"median={tg['median']:7.1f} GF/s (SME={st['sme_gflops_median']:6.1f}, NEON={st['neon_gflops_median']:6.1f})",
                        flush=True,
                    )

    if summary["chunk_sweep"]:
        print("\n=== Self-Elect Chunk-Size Sensitivity Summary ===", flush=True)
        for prec, size_map in summary["chunk_sweep"].items():
            for label, st in size_map.items():
                tp = st.get("throughput")
                pl = st.get("placement")
                tp_s = (
                    f"median={tp['total_gflops']['median']:7.1f} GF/s, mig={tp['migration_releases_median']:.1f}"
                    if tp else "n/a"
                )
                pl_s = f", 3c_bkt={pl['three_clusters_pct']:.1f}%" if pl else ""
                print(f"  {prec:4s} {label:14s}: {tp_s}{pl_s}", flush=True)


if __name__ == "__main__":
    main()
