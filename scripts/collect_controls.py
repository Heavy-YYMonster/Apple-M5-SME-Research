#!/usr/bin/env python3
"""Collect supplemental Apple M5 Pro control experiments into a reproducible archive.

Phases (run sequentially or selectively via --phase):
  1. same-cluster    : Dual-sided EL0-traced 5 NEON / 1 SME / 1 SME + 5 NEON on
                       Super (UI), M-cluster (full-clock Utility w/ 6 UI anchors), and M-cluster (BG)
  2. add-clock       : Direct 1-cycle integer ADD-chain clocks across UI, Utility, and BG
                       (solo and co-running with SME on the same cluster)
  3. tile-sweep      : ZA accumulator tile-count sweep (FP64: 1/2/4/8; FP32: 1/2/4) on
                       P-SME (UI), M-SME (Utility w/ 6 UI anchors), M-SME (BG), and 18-thread SME
  4. random-operands : Ones vs fixed non-trivial vs distinct xorshift64* random-lane operands
                       for SME (n=1, n=18) and NEON (n=18) in FP64 and FP32
  5. sustained       : 60-second continuous time series (1 s resolution) for sme-ui-1 (FP64),
                       sme-ui-18 (FP64), neon-ui-18 (FP64), hybrid-sme-4 (FP64), hybrid-sme-6 (FP32)
"""

import argparse
from datetime import datetime, timedelta, timezone
import gzip
import json
from pathlib import Path
import random
import subprocess
import time

from collect_m5 import HostLoad, command, power_state, sha256, topology, wait_for_quiet

JST = timezone(timedelta(hours=9))
SEED = 20261129


def jst_now():
    return datetime.now(JST).isoformat(timespec="seconds")


def run_ctrl(binary, argv, timeout=90):
    proc = subprocess.run([str(binary), *argv], capture_output=True, encoding="utf-8", timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"bench_m5_controls exit {proc.returncode}: {proc.stderr.strip()[:400]}")
    data = json.loads(proc.stdout)
    if data.get("cpu_brand") != "Apple M5 Pro":
        raise RuntimeError(f"unexpected cpu_brand: {data.get('cpu_brand')}")
    if data.get("coordinator_rt_policy_status") != 0:
        raise RuntimeError(f"RT policy not applied: status={data.get('coordinator_rt_policy_status')}")
    return data


def build_manifest(binary, source_sha):
    brand = command("/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string")
    cpus = topology()
    return {
        "source_sha": source_sha,
        "binary_sha256": sha256(binary),
        "cpu_brand": brand,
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
        "initial_power": power_state(),
        "seed": SEED,
        "start_jst": jst_now(),
    }


def write_jsonl(path, records, compress=False):
    if compress:
        with gzip.open(path, "wt", encoding="utf-8") as fh:
            for r in records:
                fh.write(json.dumps(r, allow_nan=False, separators=(",", ":")) + "\n")
    else:
        with path.open("w", encoding="utf-8") as fh:
            for r in records:
                fh.write(json.dumps(r, allow_nan=False, separators=(",", ":")) + "\n")


def collect_same_cluster(binary, load, power_mode, out_dir, rounds=10, regimes=None):
    if regimes is None:
        regimes = [
            ("super-ui", ["--qos", "ui", "--anchor-ui", "0"], False),
            ("m-utility", ["--qos", "utility", "--anchor-ui", "6"], False),
            ("m-bg", ["--qos", "bg", "--anchor-ui", "0"], True),
        ]
    print(
        f"[phase 1/5] same-cluster ({rounds} rounds x {len(regimes)} regimes x 2 precisions x 3 roles = {rounds*len(regimes)*6} runs)",
        flush=True,
    )
    records = []
    rng = random.Random(SEED + 1)
    for regime_id, r_args, is_bg in regimes:
        wait_for_quiet(load, power_mode, 300)
        if is_bg:
            time.sleep(1.0)
        for rnd in range(1, rounds + 1):
            trials = [(prec, role) for prec in ("FP64", "FP32") for role in ("neon5", "sme1", "both")]
            rng.shuffle(trials)
            for prec, role in trials:
                if is_bg:
                    time.sleep(0.25)
                argv = ["--mode", "same-cluster", "--role", role, *r_args, "--window-ms", "250", "--warmup-ms", "80"]
                if prec == "FP32":
                    argv.append("--fp32")
                res = run_ctrl(binary, argv)
                records.append({
                    "at_jst": jst_now(),
                    "regime": regime_id,
                    "precision": prec,
                    "role": role,
                    "round": rnd,
                    "argv": argv,
                    "result": res,
                })
        print(f"  same-cluster {regime_id}: {rounds * 6} runs done", flush=True)
    write_jsonl(out_dir / "same_cluster.jsonl.gz", records, compress=True)


def collect_add_clock(binary, load, power_mode, out_dir, rounds=6, cases=None):
    if cases is None:
        cases = [
            ("ui-1", ["--n-add", "1", "--qos", "ui"], False),
            ("ui-6", ["--n-add", "6", "--qos", "ui"], False),
            ("ui-18", ["--n-add", "18", "--qos", "ui"], False),
            ("ui-sme1-add1", ["--n-add", "1", "--n-sme", "1", "--qos", "ui"], False),
            ("util-1", ["--n-add", "1", "--qos", "utility"], False),
            ("m-util-add1", ["--n-add", "1", "--qos", "utility", "--anchor-ui", "6"], False),
            ("m-util-sme1-add1", ["--n-add", "1", "--n-sme", "1", "--qos", "utility", "--anchor-ui", "6"], False),
            ("bg-1", ["--n-add", "1", "--qos", "bg"], True),
            ("bg-6", ["--n-add", "6", "--qos", "bg"], True),
            ("bg-sme1-add1", ["--n-add", "1", "--n-sme", "1", "--qos", "bg"], True),
        ]
    print(f"[phase 2/5] add-clock ({rounds} rounds x {len(cases)} configs = {rounds*len(cases)} runs)", flush=True)
    records = []
    # Run non-BG cases first, then pause 1.5s before BG cases so M-cluster DVFS settles cleanly
    for group_bg in (False, True):
        group_cases = [c for c in cases if c[2] == group_bg]
        if not group_cases:
            continue
        wait_for_quiet(load, power_mode, 300)
        if group_bg:
            time.sleep(1.5)
        for rnd in range(1, rounds + 1):
            for cid, c_args, _ in group_cases:
                if group_bg:
                    time.sleep(0.35)
                argv = ["--mode", "add-clock", *c_args, "--window-ms", "250", "--warmup-ms", "80"]
                res = run_ctrl(binary, argv)
                records.append({
                    "at_jst": jst_now(),
                    "case_id": cid,
                    "round": rnd,
                    "argv": argv,
                    "result": res,
                })
    write_jsonl(out_dir / "add_clock.jsonl.gz", records, compress=True)
    print(f"  add-clock: {len(records)} runs done", flush=True)


def collect_tile_sweep(binary, load, power_mode, out_dir, rounds=6, regimes=None, trace=False):
    if regimes is None:
        regimes = [
            ("p-sme-ui", ["--n-sme", "1", "--qos", "ui"], False),
            ("m-sme-util", ["--n-sme", "1", "--qos", "utility", "--anchor-ui", "6"], False),
            ("all3-ui", ["--n-sme", "18", "--qos", "ui"], False),
            ("m-sme-bg", ["--n-sme", "1", "--qos", "bg"], True),
        ]
    tile_cfgs = [("FP64", t) for t in (1, 2, 4, 8)] + [("FP32", t) for t in (1, 2, 4)]
    print(
        f"[phase 3/5] tile-sweep ({rounds} rounds x {len(regimes)} regimes x {len(tile_cfgs)} tile configs = {rounds*len(regimes)*len(tile_cfgs)} runs)",
        flush=True,
    )
    records = []
    rng = random.Random(SEED + 3)
    for reg_id, r_args, is_bg in regimes:
        wait_for_quiet(load, power_mode, 300)
        if is_bg:
            time.sleep(1.5)
        for rnd in range(1, rounds + 1):
            order = list(tile_cfgs)
            rng.shuffle(order)
            for prec, t in order:
                if is_bg:
                    time.sleep(0.35)
                argv = ["--mode", "tile-sweep", "--tiles", str(t), *r_args, "--window-ms", "250", "--warmup-ms", "80"]
                if trace:
                    argv.append("--trace")
                if prec == "FP32":
                    argv.append("--fp32")
                res = run_ctrl(binary, argv)
                records.append({
                    "at_jst": jst_now(),
                    "regime": reg_id,
                    "precision": prec,
                    "tiles": t,
                    "round": rnd,
                    "argv": argv,
                    "result": res,
                })
        print(f"  tile-sweep {reg_id}: {rounds * len(tile_cfgs)} runs done", flush=True)
    if trace:
        write_jsonl(out_dir / "tile_sweep.jsonl.gz", records, compress=True)
    else:
        write_jsonl(out_dir / "tile_sweep.jsonl", records, compress=False)


def collect_random_operands(binary, load, power_mode, out_dir, rounds=6):
    print(f"[phase 4/5] random-operands ({rounds} rounds x 6 configs x 3 kinds = {rounds*18} runs)", flush=True)
    configs = [
        ("FP64", "sme", 1), ("FP64", "sme", 18), ("FP64", "neon", 18),
        ("FP32", "sme", 1), ("FP32", "sme", 18), ("FP32", "neon", 18),
    ]
    records = []
    rng = random.Random(SEED + 4)
    wait_for_quiet(load, power_mode, 300)
    for rnd in range(1, rounds + 1):
        for prec, bk, n in configs:
            kinds = ["ones", "nontrivial", "random"]
            rng.shuffle(kinds)
            for kind in kinds:
                argv = ["--mode", "random-operands", "--operand-kind", kind,
                        "--backend", bk, "--n", str(n), "--window-ms", "250", "--warmup-ms", "80"]
                if prec == "FP32":
                    argv.append("--fp32")
                res = run_ctrl(binary, argv)
                records.append({
                    "at_jst": jst_now(),
                    "precision": prec,
                    "backend": bk,
                    "n": n,
                    "operand_kind": kind,
                    "round": rnd,
                    "argv": argv,
                    "result": res,
                })
    write_jsonl(out_dir / "random_operands.jsonl", records, compress=False)
    print(f"  random-operands: {len(records)} runs done", flush=True)


def collect_sustained(binary, load, power_mode, out_dir, seconds=60):
    workloads = [
        ("sme-ui-1", "FP64", ["--n-sme", "1", "--n-neon", "0"]),
        ("sme-ui-18", "FP64", ["--n-sme", "18", "--n-neon", "0"]),
        ("neon-ui-18", "FP64", ["--n-sme", "0", "--n-neon", "18"]),
        ("hybrid-sme-4", "FP64", ["--n-sme", "4", "--n-neon", "14"]),
        ("hybrid-sme-6", "FP32", ["--n-sme", "6", "--n-neon", "12", "--fp32"]),
    ]
    print(f"[phase 5/5] sustained ({len(workloads)} workloads x {seconds} s)", flush=True)
    records = []
    for idx, (cid, prec, w_args) in enumerate(workloads):
        if idx > 0:
            time.sleep(15.0)
        before_ctx = wait_for_quiet(load, power_mode, 300)
        argv = ["--mode", "sustained", *w_args, "--seconds", str(seconds), "--warmup-ms", "80"]
        res = run_ctrl(binary, argv, timeout=seconds + 30)
        after_power = power_state()
        records.append({
            "at_jst": jst_now(),
            "case_id": cid,
            "precision": prec,
            "seconds": seconds,
            "argv": argv,
            "power_before": before_ctx["power"],
            "power_after": after_power,
            "result": res,
        })
        ts = [row["total_gflops"] for row in res["timeseries"]]
        print(f"  sustained {cid} ({prec}): overall={res['total_gflops']:.1f} GF/s "
              f"[first5={sum(ts[:5])/5:.1f}, last5={sum(ts[-5:])/5:.1f}, min={min(ts):.1f}, max={max(ts):.1f}] "
              f"therm_limited={after_power['cpu_limited']}", flush=True)
    write_jsonl(out_dir / "sustained_60s.jsonl", records, compress=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=Path("build/bench_m5_controls"))
    parser.add_argument("--source-sha", required=True)
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--only", choices=("all", "default-qos"), default="all")
    parser.add_argument("--add-rounds", type=int, default=6)
    parser.add_argument("--tile-rounds", type=int, default=6)
    args = parser.parse_args()

    if args.add_rounds < 1 or args.tile_rounds < 1:
        raise ValueError("--add-rounds and --tile-rounds must be >= 1")
    if args.only != "default-qos" and (args.add_rounds != 6 or args.tile_rounds != 6):
        raise ValueError("--add-rounds and --tile-rounds are only supported with --only default-qos")

    binary = args.binary.resolve(strict=True)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest(binary, args.source_sha)
    init_power = manifest["initial_power"]
    power_mode = init_power["mode"]
    if not init_power["ac"]:
        raise RuntimeError("M5 Pro must be on AC power")
    if power_mode.get("lowpowermode") == "1" or power_mode.get("powermode") == "1":
        raise RuntimeError(f"Low Power Mode must be disabled: {power_mode}")
    if init_power["cpu_limited"]:
        raise RuntimeError(f"Host thermal CPU limit already active: {init_power['thermal']}")
    if args.only != "all":
        manifest["only"] = args.only
        manifest["add_rounds"] = args.add_rounds
        manifest["tile_rounds"] = args.tile_rounds
        manifest["tile_trace"] = True
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    load = HostLoad()

    t0 = time.monotonic()
    if args.only == "default-qos":
        collect_same_cluster(
            binary,
            load,
            power_mode,
            args.output,
            rounds=10,
            regimes=[("m-default", ["--qos", "default", "--anchor-ui", "6"], False)],
        )
        collect_add_clock(
            binary,
            load,
            power_mode,
            args.output,
            rounds=args.add_rounds,
            cases=[
                ("default-1", ["--n-add", "1", "--qos", "default"], False),
                ("m-default-add1", ["--n-add", "1", "--qos", "default", "--anchor-ui", "6"], False),
                ("m-default-sme1-add1", ["--n-add", "1", "--n-sme", "1", "--qos", "default", "--anchor-ui", "6"], False),
            ],
        )
        collect_tile_sweep(
            binary,
            load,
            power_mode,
            args.output,
            rounds=args.tile_rounds,
            regimes=[("m-sme-default", ["--n-sme", "1", "--qos", "default", "--anchor-ui", "6"], False)],
            trace=True,
        )
    else:
        collect_same_cluster(binary, load, power_mode, args.output)
        collect_add_clock(binary, load, power_mode, args.output)
        collect_tile_sweep(binary, load, power_mode, args.output)
        collect_random_operands(binary, load, power_mode, args.output)
        collect_sustained(binary, load, power_mode, args.output, seconds=args.seconds)
    manifest["end_jst"] = jst_now()
    manifest["elapsed_seconds"] = round(time.monotonic() - t0, 1)
    manifest["final_power"] = power_state()
    if manifest["final_power"]["cpu_limited"]:
        print(f"WARNING: thermal CPU limit recorded at end: {manifest['final_power']['thermal']}", flush=True)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"ALL PHASES COMPLETE in {manifest['elapsed_seconds']} s -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
