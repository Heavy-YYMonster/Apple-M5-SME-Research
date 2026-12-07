#!/usr/bin/env python3
"""Collect randomized interleaved sustained runs (with optional mactop v2.1.6 power)."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import itertools
import json
from pathlib import Path
import random
import re
import statistics
import subprocess
import time

from bench_real_dgemm_runtime import Mactop, summarize_power
from collect_m5 import HostLoad, command, power_state, sha256, topology, wait_for_quiet

JST = timezone(timedelta(hours=9))
DEFAULT_CASES = ("static-3+15", "static-4+14", "static-6+12", "self-elect")
DEFAULT_PRECISIONS = ("FP64", "FP32")
STATIC_RE = re.compile(r"^static-(\d+)\+(\d+)$")


def jst_now():
    return datetime.now(JST).isoformat(timespec="seconds")


def bootstrap_median_ci(values, seed=20261202, resamples=2000):
    vals = list(values)
    n = len(vals)
    if n == 0:
        return None
    if n == 1:
        return [vals[0], vals[0]]
    rng = random.Random(seed)
    meds = sorted(statistics.median(rng.choices(vals, k=n)) for _ in range(resamples))
    lo = meds[int(0.025 * resamples)]
    hi = meds[min(resamples - 1, int(0.975 * resamples))]
    return [lo, hi]


def parse_case_spec(case_id, ncpu):
    """Map a sustained case identifier to bench_m5_controls CLI arguments."""
    if case_id == "self-elect":
        if ncpu < 2:
            raise ValueError("self-elect requires at least 2 CPUs")
        return ["--self-elect", "--n", str(ncpu)]
    match = STATIC_RE.match(case_id)
    if not match:
        raise ValueError(f"unsupported sustained case '{case_id}' (expected self-elect or static-S+N)")
    n_sme, n_neon = int(match.group(1)), int(match.group(2))
    if n_sme + n_neon < 1 or n_sme + n_neon > ncpu:
        raise ValueError(f"case '{case_id}' requires 1..{ncpu} workers, got {n_sme + n_neon}")
    return ["--n-sme", str(n_sme), "--n-neon", str(n_neon)]


def summarize_timeseries(timeseries):
    totals = [row["total_gflops"] for row in timeseries]
    if not totals:
        return {
            "seconds": 0, "first_5s_gflops": None, "last_5s_gflops": None,
            "steady_gflops": None, "min_1s_gflops": None, "max_1s_gflops": None,
            "drift_pct": None,
        }
    k = min(5, len(totals))
    first_k = statistics.fmean(totals[:k])
    last_k = statistics.fmean(totals[-k:])
    steady = statistics.median(totals[5:]) if len(totals) >= 10 else statistics.median(totals)
    drift_pct = 100.0 * (last_k - first_k) / first_k if first_k > 0 else None
    return {
        "seconds": len(totals),
        "first_5s_gflops": first_k,
        "last_5s_gflops": last_k,
        "steady_gflops": steady,
        "min_1s_gflops": min(totals),
        "max_1s_gflops": max(totals),
        "drift_pct": drift_pct,
    }


def summarize_power_trajectory(power_summary):
    if not power_summary or not power_summary.get("samples"):
        return None
    samples = power_summary["samples"]
    rail_names = ("cpu_power", "gpu_power", "ane_power", "dram_power", "gpu_sram_power")
    soc_series = [
        sum(s[name] for name in rail_names)
        for s in samples
        if all(s.get(name, -1) >= 0 for name in rail_names) and s.get("cpu_power", 0) > 0
    ]
    thermal_counts = Counter(str(s.get("thermal_state", "unknown")) for s in samples)
    k = min(10, len(soc_series)) if soc_series else 0
    return {
        "first_10s_soc_w": statistics.fmean(soc_series[:k]) if k else None,
        "last_10s_soc_w": statistics.fmean(soc_series[-k:]) if k else None,
        "min_soc_w": min(soc_series) if soc_series else None,
        "max_soc_w": max(soc_series) if soc_series else None,
        "thermal_states": dict(sorted(thermal_counts.items())),
    }


def summarize_sustained_records(records):
    """Aggregate accepted sustained records by (precision, case_id)."""
    groups = defaultdict(list)
    for rec in records:
        groups[(rec["precision"], rec["case_id"])].append(rec)

    out = {}
    for (precision, case_id), rows in sorted(groups.items()):
        overall = [r["result"]["total_gflops"] for r in rows]
        sme = [r["result"]["sme_gflops"] for r in rows]
        neon = [r["result"]["neon_gflops"] for r in rows]
        ts_summaries = [r["timeseries_summary"] for r in rows]
        first5 = [t["first_5s_gflops"] for t in ts_summaries if t["first_5s_gflops"] is not None]
        last5 = [t["last_5s_gflops"] for t in ts_summaries if t["last_5s_gflops"] is not None]
        steady = [t["steady_gflops"] for t in ts_summaries if t["steady_gflops"] is not None]
        drifts = [t["drift_pct"] for t in ts_summaries if t["drift_pct"] is not None]

        entry = {
            "runs": len(rows),
            "overall_gflops": {
                "median": statistics.median(overall),
                "mean": statistics.fmean(overall),
                "min": min(overall),
                "max": max(overall),
                "ci95": bootstrap_median_ci(overall),
            },
            "sme_gflops_median": statistics.median(sme),
            "neon_gflops_median": statistics.median(neon),
            "first_5s_gflops_median": statistics.median(first5) if first5 else None,
            "last_5s_gflops_median": statistics.median(last5) if last5 else None,
            "steady_gflops_median": statistics.median(steady) if steady else None,
            "drift_pct": {
                "median": statistics.median(drifts),
                "min": min(drifts),
                "max": max(drifts),
            } if drifts else None,
        }

        power_rows = [r["power"] for r in rows if r.get("power")]
        if power_rows:
            soc_w = [p["soc_w"] for p in power_rows if p.get("soc_w") is not None]
            smc_w = [p["smc_w"] for p in power_rows if p.get("smc_w") is not None]
            eff_soc = [p["gflops_per_soc_w"] for p in power_rows if p.get("gflops_per_soc_w") is not None]
            super_mhz = [p["super_mhz"] for p in power_rows if p.get("super_mhz") is not None]
            perf_mhz = [p["performance_mhz"] for p in power_rows if p.get("performance_mhz") is not None]
            thermal_total = Counter()
            for r in rows:
                pt = r.get("power_trajectory") or {}
                thermal_total.update(pt.get("thermal_states", {}))
            entry["power"] = {
                "runs_with_power": len(power_rows),
                "soc_w_mean": statistics.fmean(soc_w) if soc_w else None,
                "soc_w_median": statistics.median(soc_w) if soc_w else None,
                "smc_w_mean": statistics.fmean(smc_w) if smc_w else None,
                "gflops_per_soc_w_median": statistics.median(eff_soc) if eff_soc else None,
                "gflops_per_soc_w_mean": statistics.fmean(eff_soc) if eff_soc else None,
                "super_mhz_mean": statistics.fmean(super_mhz) if super_mhz else None,
                "performance_mhz_mean": statistics.fmean(perf_mhz) if perf_mhz else None,
                "thermal_states": dict(sorted(thermal_total.items())),
            }
        out.setdefault(precision, {})[case_id] = entry
    return out


def build_manifest(args, binary, ncpu):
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
        "experiment": "sustained_power_interleaved",
        "started_jst": jst_now(),
        "binary_sha256": sha256(binary),
        "cpu_brand": brand,
        "ncpu": ncpu,
        "cpu_map": cpus,
        "os": command("/usr/bin/sw_vers", "-productVersion"),
        "os_build": command("/usr/bin/sw_vers", "-buildVersion"),
        "initial_power": init_power,
        "cases": args.case_list,
        "precisions": args.precision_list,
        "rounds": args.rounds,
        "seconds": args.seconds,
        "warmup_ms": args.warmup_ms,
        "cooldown_s": args.cooldown,
        "sme_inner": args.sme_inner,
        "neon_inner": args.neon_inner,
        "seed": args.seed,
        "mactop": str(args.mactop) if args.mactop else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("build/bench_m5_controls"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--mactop", type=Path, help="optional mactop v2.1.6 executable")
    parser.add_argument("--cases", default=",".join(DEFAULT_CASES),
                        help="comma-separated cases: static-S+N or self-elect")
    parser.add_argument("--precisions", default=",".join(DEFAULT_PRECISIONS),
                        help="comma-separated precisions: FP64,FP32")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--warmup-ms", type=int, default=80)
    parser.add_argument("--cooldown", type=float, default=15.0,
                        help="cool-down sleep in seconds between consecutive trials")
    parser.add_argument("--sme-inner", type=int, help="optional override for SME chunk iterations")
    parser.add_argument("--neon-inner", type=int, help="optional override for NEON chunk iterations")
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--quiet-wait", type=float, default=180.0)
    parser.add_argument("--no-quiet-gate", action="store_true",
                        help="skip idle/AC/thermal wait gate (for local testing only)")
    parser.add_argument("--allow-non-m5", action="store_true",
                        help="allow running on non-M5 Pro hosts (for local testing only)")
    parser.add_argument("--resume", action="store_true",
                        help="resume into existing out-dir skipping completed (round, precision, case)")
    args = parser.parse_args()

    args.case_list = [c.strip() for c in args.cases.split(",") if c.strip()]
    args.precision_list = [p.strip().upper() for p in args.precisions.split(",") if p.strip()]
    if not args.case_list or not args.precision_list:
        parser.error("must specify at least one case and one precision")
    if any(p not in ("FP64", "FP32") for p in args.precision_list):
        parser.error("--precisions must be a subset of FP64,FP32")
    if args.rounds < 1 or args.seconds < 1 or args.seconds > 600 or args.cooldown < 0:
        parser.error("invalid rounds, seconds, or cooldown")

    binary = args.binary.resolve(strict=True)
    binary_hash = sha256(binary)
    ncpu = int(command("/usr/sbin/sysctl", "-n", "hw.ncpu"))
    case_argvs = {cid: parse_case_spec(cid, ncpu) for cid in args.case_list}

    mactop_path = args.mactop.resolve(strict=True) if args.mactop else None
    mactop_version = (
        subprocess.check_output((mactop_path, "--version"), text=True).strip()
        if mactop_path else None
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.out_dir / "sustained_power.jsonl"
    manifest_path = args.out_dir / "manifest.json"
    summary_path = args.out_dir / "summary.json"

    existing_records = []
    completed = set()
    if log_path.exists():
        if not args.resume:
            raise SystemExit(f"{log_path} already exists; pass --resume or pick a new --out-dir")
        with log_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    existing_records.append(rec)
                    completed.add((rec["round"], rec["precision"], rec["case_id"]))

    if not manifest_path.exists():
        manifest = build_manifest(args, binary, ncpu)
        manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    load = None if args.no_quiet_gate else HostLoad()
    power_mode = None if args.no_quiet_gate else power_state()["mode"]

    schedule = []
    for rnd in range(1, args.rounds + 1):
        round_items = list(itertools.product(args.precision_list, args.case_list))
        random.Random(args.seed + rnd).shuffle(round_items)
        for order_idx, (prec, cid) in enumerate(round_items, 1):
            schedule.append((rnd, order_idx, prec, cid))

    records = list(existing_records)
    total_runs = len(schedule)
    for run_idx, (rnd, order_idx, prec, cid) in enumerate(schedule, 1):
        if (rnd, prec, cid) in completed:
            print(f"[{run_idx}/{total_runs}] skip completed r{rnd} {prec} {cid}", flush=True)
            continue

        before = None if args.no_quiet_gate else wait_for_quiet(load, power_mode, args.quiet_wait)
        argv = [
            str(binary), "--mode", "sustained", *case_argvs[cid],
            "--seconds", str(args.seconds), "--warmup-ms", str(args.warmup_ms),
        ]
        if args.sme_inner is not None:
            argv += ["--sme-inner", str(args.sme_inner)]
        if args.neon_inner is not None:
            argv += ["--neon-inner", str(args.neon_inner)]
        if prec == "FP32":
            argv.append("--fp32")

        print(f"[{run_idx}/{total_runs}] running r{rnd} {prec} {cid} ({args.seconds}s)...", flush=True)
        timeout_s = args.seconds + max(30, args.warmup_ms // 1000 + 20)
        if mactop_path:
            with Mactop(mactop_path) as sampler:
                wall_start = time.time()
                proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s)
                wall_stop = time.time()
            samples = sampler.interior(wall_start, wall_stop)
        else:
            wall_start = time.time()
            proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s)
            wall_stop = time.time()
            samples = []

        if proc.returncode != 0:
            raise RuntimeError(f"r{rnd} {prec} {cid} failed (exit {proc.returncode}): {proc.stderr.strip()[:400]}")
        res = json.loads(proc.stdout)
        if res.get("coordinator_rt_policy_status") != 0 or res.get("coordinator_rt_policy_applied") is not True:
            raise RuntimeError(f"r{rnd} {prec} {cid}: RT coordinator policy failed: {res.get('coordinator_rt_policy_status')}")
        if len(res.get("timeseries", [])) != args.seconds:
            raise RuntimeError(f"r{rnd} {prec} {cid}: expected {args.seconds} timeseries samples")
        if mactop_path and not samples:
            raise RuntimeError(f"r{rnd} {prec} {cid}: no mactop interior samples captured")

        after = None if args.no_quiet_gate else wait_for_quiet(load, power_mode, args.quiet_wait)
        ts_summary = summarize_timeseries(res["timeseries"])
        power_summary = (
            summarize_power(samples, res["total_gflops"], mactop_version)
            if mactop_path else None
        )
        power_traj = summarize_power_trajectory(power_summary) if power_summary else None

        rec = {
            "at_jst": jst_now(),
            "round": rnd,
            "order_index": order_idx,
            "precision": prec,
            "case_id": cid,
            "binary_sha256": binary_hash,
            "argv": argv[1:],
            "wall_start": wall_start,
            "wall_stop": wall_stop,
            "wall_s": wall_stop - wall_start,
            "quiet_before": before,
            "quiet_after": after,
            "timeseries_summary": ts_summary,
            "power": power_summary,
            "power_trajectory": power_traj,
            "result": res,
        }
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, allow_nan=False, separators=(",", ":")) + "\n")
            fh.flush()
        records.append(rec)

        soc_str = f" | SoC={power_summary['soc_w']:.1f}W ({power_summary['gflops_per_soc_w']:.1f} GF/s/W)" if (power_summary and power_summary.get("soc_w")) else ""
        drift_str = f"{ts_summary['drift_pct']:+.2f}%" if ts_summary["drift_pct"] is not None else "n/a"
        print(
            f"  done: total={res['total_gflops']:.1f} GF/s "
            f"(SME={res['sme_gflops']:.1f}, NEON={res['neon_gflops']:.1f}, drift={drift_str}){soc_str}",
            flush=True,
        )

        if run_idx < total_runs and args.cooldown > 0:
            time.sleep(args.cooldown)

    summary = {
        "generated_jst": jst_now(),
        "total_records": len(records),
        "seconds": args.seconds,
        "rounds": args.rounds,
        "by_precision": summarize_sustained_records(records),
    }
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("\n=== Sustained Power Summary ===", flush=True)
    for prec, cases_map in summary["by_precision"].items():
        for cid, st in cases_map.items():
            ov = st["overall_gflops"]
            dr = st["drift_pct"]
            pwr = st.get("power")
            p_str = (
                f" | SoC={pwr['soc_w_mean']:.1f}W | {pwr['gflops_per_soc_w_median']:.1f} GF/s/W"
                if pwr and pwr.get("soc_w_mean") else ""
            )
            d_str = f"{dr['median']:+.2f}%" if dr else "n/a"
            print(
                f"  {prec:4s} {cid:13s} (n={st['runs']}): "
                f"median={ov['median']:7.1f} GF/s (range {ov['min']:.1f}-{ov['max']:.1f}) "
                f"drift={d_str}{p_str}",
                flush=True,
            )


if __name__ == "__main__":
    main()
