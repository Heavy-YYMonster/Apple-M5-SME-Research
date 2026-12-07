#!/usr/bin/env python3
"""Collect reproducible M5 Pro benchmark runs on the target Mac."""

import argparse
import ctypes
from datetime import datetime, timedelta, timezone
import fcntl
import hashlib
import itertools
import json
import os
from pathlib import Path
import plistlib
import random
import re
import resource
import subprocess
import sys
import tempfile
import time


ORDER_SEED = 20261129
BATCH_SIZE = 8
JST = timezone(timedelta(hours=9))
QOS_CASES = ("sme-utility-1", "sme-background-1", "sme-ui1-bg1", "sme-ui1-bg2")
LEGACY_HYBRID_CASES = tuple(f"hybrid-sme-{n}" for n in (1, 3, 6))
HYBRID_CASES = tuple(f"hybrid-sme-{n}" for n in range(1, 8))
SELF_ELECTION_CASES = ("hybrid-sme-3", "hybrid-sme-4", "hybrid-sme-6", "hybrid-self-elect")
PROCESS_GROUPS = {
    "benchmark": re.compile(r"bench_m5_sme|collect_m5|matmul|dgemm|sgemm"),
    "profiler": re.compile(r"xctrace|instruments|ktrace|dtrace|powermetrics"),
}


def jst_now():
    return datetime.now(JST).isoformat(timespec="seconds")


def command(*args):
    return subprocess.check_output(args, encoding="utf-8", timeout=15).strip()


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def topology():
    data = subprocess.check_output(
        ("/usr/sbin/ioreg", "-a", "-l", "-p", "IODeviceTree", "-r", "-n", "cpus", "-d", "2"),
        timeout=15,
    )
    cpus = []
    for node in plistlib.loads(data)[0]["IORegistryEntryChildren"]:
        cpus.append({
            "cpu": int.from_bytes(node["cpu-id"], "little"),
            "cluster": int.from_bytes(node["cluster-id"], "little"),
            "type": node["cluster-type"].rstrip(b"\0").decode("ascii"),
        })
    return sorted(cpus, key=lambda row: row["cpu"])


def power_state():
    source = command("/usr/bin/pmset", "-g", "batt").splitlines()[0]
    settings = command("/usr/bin/pmset", "-g")
    mode = re.findall(r"^\s*((?:low)?powermode)\s+(\d+)", settings, re.M)
    status = command("/usr/bin/pmset", "-g", "therm")
    limits = {key: int(value) for key, value in re.findall(r"(CPU_\w+_Limit)\s*=\s*(\d+)", status)}
    return {
        "ac": "AC Power" in source,
        "mode": dict(mode),
        "thermal": status.splitlines(),
        "cpu_limited": any(value < 100 for value in limits.values()),
    }


def machine_manifest(args, binary):
    brand = command("/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string")
    cpus = topology()
    cluster_types = {
        cluster: [cpu["type"] for cpu in cpus if cpu["cluster"] == cluster]
        for cluster in {cpu["cluster"] for cpu in cpus}
    }
    if (brand != "Apple M5 Pro" or len({cpu["cpu"] for cpu in cpus}) != 18
            or sorted(cluster_types.values()) != [["M"] * 6, ["M"] * 6, ["P"] * 6]):
        raise RuntimeError(f"expected the 18-core M5 Pro topology, found {brand}: {cluster_types}")

    return {
        "source_sha": args.source_sha,
        "source_archive_sha256": args.archive_sha256,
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
        "order_seed": ORDER_SEED,
        "batch_size": args.batch_size,
        "hybrid_cases": list(SELF_ELECTION_CASES if args.self_election else HYBRID_CASES),
        "self_election": args.self_election,
        "sme_scaling": args.sme_scaling,
    }


class HostLoad:
    """Darwin ticks summed over all CPUs, excluding no processes."""

    def __init__(self):
        system = ctypes.CDLL(None)
        system.mach_host_self.restype = ctypes.c_uint32
        self.port = system.mach_host_self()
        self.read = system.host_statistics
        self.read.argtypes = (
            ctypes.c_uint32, ctypes.c_int, ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
        )
        self.read.restype = ctypes.c_int
        clock = command("/usr/sbin/sysctl", "-n", "kern.clockrate")
        self.hz = int(re.search(r"\bhz\s*=\s*(\d+)", clock).group(1))

    def snapshot(self):
        ticks = (ctypes.c_uint32 * 4)()
        size = ctypes.c_uint32(len(ticks))
        if self.read(self.port, 3, ticks, ctypes.byref(size)) or size.value != len(ticks):
            raise RuntimeError("host_statistics(HOST_CPU_LOAD_INFO) failed")
        return tuple(ticks)

    @staticmethod
    def delta(before, after):
        return [(end - start) & 0xFFFFFFFF for start, end in zip(before, after)]

    def idle(self):
        before = self.snapshot()
        time.sleep(0.75)
        delta = self.delta(before, self.snapshot())
        return delta[2] / sum(delta) if sum(delta) else 0.0

    def active_seconds(self, before, after):
        user, kernel, _, nice = self.delta(before, after)
        return (user + kernel + nice) / self.hz


def other_workloads():
    processes = command("/bin/ps", "-axo", "pid=,pcpu=,args=")
    workloads = set()
    for line in processes.splitlines():
        parts = line.split(maxsplit=2)
        if len(parts) < 3:
            continue
        pid, cpu, cmdline = parts
        if int(pid) == os.getpid():
            continue
        lowered = cmdline.lower()
        for group, pattern in PROCESS_GROUPS.items():
            if pattern.search(lowered) and (group == "profiler" or float(cpu) >= 10.0):
                workloads.add(group)
    return sorted(workloads)


def quiet_check(load, expected_power):
    idle = load.idle()
    power = power_state()
    workloads = other_workloads()
    reasons = [f"other-{group}" for group in workloads]
    if idle < 0.95:
        reasons.append("idle-below-95-percent")
    if not power["ac"] or power["mode"] != expected_power:
        reasons.append("power-changed")
    if power["cpu_limited"]:
        reasons.append("thermal-cpu-limit")
    return reasons, {"idle_fraction": idle, "power": power}


def wait_for_quiet(load, power_mode, wait_seconds):
    deadline = time.monotonic() + wait_seconds
    while True:
        reasons, context = quiet_check(load, power_mode)
        if not reasons:
            return context
        if time.monotonic() >= deadline:
            raise RuntimeError(f"M5 Pro remained busy or unavailable: {', '.join(reasons)}")
        print(f"waiting for M5 Pro ({', '.join(reasons)})", flush=True)
        time.sleep(min(15, max(0, deadline - time.monotonic())))


def cases_for(mode, hybrid_cases=HYBRID_CASES):
    if mode == "smoke":
        return [("FP64", "neon-ui-1"), ("FP64", "sme-ui-1"), ("FP32", "sme-ui-1"),
                ("FP64", "hybrid-sme-3"), ("FP32", "hybrid-sme-3")]
    if mode == "throughput":
        ui = tuple(f"{backend}-ui-{n}" for backend in ("neon", "sme") for n in range(1, 19))
    else:
        ui = tuple(f"sme-ui-{n}" for n in (1, 2, 3, 11, 12, 13, 14, 18))
    return list(itertools.product(("FP64", "FP32"), ui + QOS_CASES + tuple(hybrid_cases)))


def benchmark(binary, mode, precision, case_id, round_number):
    options = ["--json", "--case", case_id]
    if precision == "FP32":
        options.append("--fp32")
    if mode == "smoke":
        options.append("--quick")
    if mode == "placement":
        options.append("--diagnose-placement")

    record = {
        "at_jst": jst_now(), "round": round_number, "precision": precision,
        "case_id": case_id, "argv": options,
    }
    try:
        proc = subprocess.run((binary, *options), capture_output=True, encoding="utf-8", timeout=20)
        if proc.returncode:
            raise RuntimeError(f"benchmark exit {proc.returncode}: {proc.stderr.strip()[:500]}")
        result = json.loads(proc.stdout)
        if (result["cpu_brand"] != "Apple M5 Pro" or result["dtype"] != precision
                or len(result["results"]) != 1 or result["results"][0]["case_id"] != case_id):
            raise ValueError("benchmark returned an unexpected machine, precision or case")
        if ("placement" in result["results"][0]) != (mode == "placement"):
            raise ValueError("benchmark diagnostic state does not match the requested mode")
        record["benchmark"] = result
    except (KeyError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        record["benchmark_error"] = str(exc)
    return record


def process_seconds():
    seconds = 0.0
    for target in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN):
        usage = resource.getrusage(target)
        seconds += usage.ru_utime + usage.ru_stime
    return seconds


def run_batch(load, before, expected_power, binary, mode, pending, round_number, require_realtime=False):
    records = []
    concurrent_workloads = []
    aborted = realtime_rejected = False
    start_ticks = load.snapshot()
    start_cpu = process_seconds()
    start = time.monotonic()
    for precision, case_id in pending:
        record = benchmark(binary, mode, precision, case_id, round_number)
        records.append(record)
        if "benchmark_error" in record:
            aborted = True
            break
        if require_realtime:
            result = record["benchmark"]
            if result["coordinator_rt_policy_status"] != 0 or not result["coordinator_rt_policy_applied"]:
                realtime_rejected = True
                break
        concurrent_workloads = other_workloads()
        if concurrent_workloads:
            break
    wall = time.monotonic() - start
    attributed_cpu = process_seconds() - start_cpu
    host_cpu = load.active_seconds(start_ticks, load.snapshot())
    after_reasons, after = quiet_check(load, expected_power)
    unrelated = max(0.0, host_cpu - attributed_cpu)
    reasons = sorted(set(after_reasons + [f"other-{group}" for group in concurrent_workloads]))
    if aborted:
        reasons.append("batch-aborted")
    if realtime_rejected:
        reasons.append("realtime-policy-not-applied")
    # Keep overlap threshold core-independent (~0.35 cores): scaling with ncpu allows
    # a 0.5-0.9 core background burst to knock 1-thread turbo or M-cluster BG DVFS.
    if unrelated > max(0.35, wall * 0.35):
        reasons.append("overlapping-work")
    evidence = {
        "before": before, "after": after,
        "batch_wall_s": wall, "batch_host_cpu_s": host_cpu,
        "batch_collector_cpu_s": attributed_cpu, "batch_unattributed_cpu_s": unrelated,
    }
    for record in records:
        record["context"] = evidence
        record["rejected"] = reasons + (["benchmark-error"] if "benchmark_error" in record else [])
    return records, reasons


def phase_log_paths(directory, mode):
    raw = directory / f"{mode}.jsonl"
    return raw, raw.with_suffix(".jsonl.gz")


def unsealed_log(directory, mode):
    raw, archived = phase_log_paths(directory, mode)
    if archived.exists():
        raise RuntimeError(f"{archived} seals this collection phase; use a new --output directory")
    return raw


def run_collection(args, binary, load, manifest):
    outfile = unsealed_log(args.output, args.mode)
    accepted = set()
    if outfile.exists():
        with outfile.open(encoding="utf-8") as previous:
            accepted = {(x["round"], x["precision"], x["case_id"])
                        for line in previous if not (x := json.loads(line))["rejected"]}
    hybrid_cases = manifest.get("hybrid_cases", LEGACY_HYBRID_CASES)
    if args.self_election:
        roster = list(itertools.product(("FP64", "FP32"), hybrid_cases))
    elif args.sme_scaling:
        roster = list(itertools.product(("FP64", "FP32"), tuple(f"sme-ui-{n}" for n in range(1, 19))))
    else:
        roster = cases_for(args.mode, hybrid_cases)
    order_seed = manifest.get("order_seed", ORDER_SEED)
    batch_size = manifest.get("batch_size", BATCH_SIZE)
    rounds = 1 if args.mode == "smoke" else args.rounds
    power_mode = manifest["initial_power"]["mode"]
    with outfile.open("a", encoding="utf-8") as output:
        for round_number in range(1, rounds + 1):
            ordered = list(roster)
            if args.mode != "smoke":
                random.Random(order_seed + round_number).shuffle(ordered)
            pending = [key for key in ordered if (round_number, *key) not in accepted]
            if not pending:
                continue
            progress_deadline = time.monotonic() + args.wait_seconds
            while pending:
                batch = pending[:batch_size]
                time_left = progress_deadline - time.monotonic()
                if time_left <= 0:
                    raise RuntimeError("no uncontested batch completed before the wait limit")
                before = wait_for_quiet(load, power_mode, time_left)
                records, reasons = run_batch(
                    load, before, power_mode, binary, args.mode, batch, round_number,
                    require_realtime=args.self_election or args.sme_scaling,
                )
                for record in records:
                    output.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
                output.flush()
                for record in records:
                    if "benchmark_error" in record:
                        raise RuntimeError(record["benchmark_error"])
                if reasons:
                    print(f"retrying batch ({', '.join(reasons)})", flush=True)
                    time.sleep(min(15, max(0, progress_deadline - time.monotonic())))
                    continue
                del pending[:len(batch)]
                progress_deadline = time.monotonic() + args.wait_seconds
            print(f"{args.mode}: completed round {round_number}/{rounds} ({len(roster)} cases)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "throughput", "placement"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-sha", required=True)
    parser.add_argument("--archive-sha256", required=True)
    parser.add_argument("--binary", type=Path, default=Path("build/bench_m5_sme_clusters"))
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--self-election", action="store_true",
                        help="collect only hybrid-sme-3/4/6 and hybrid-self-elect")
    parser.add_argument("--sme-scaling", action="store_true",
                        help="collect only pure-UI SME scaling (sme-ui-1..18)")
    parser.add_argument("--wait-seconds", type=int, default=900)
    args = parser.parse_args()
    if not (re.fullmatch(r"[0-9a-f]{40}", args.source_sha)
            and re.fullmatch(r"[0-9a-f]{64}", args.archive_sha256)
            and args.rounds > 0 and args.batch_size > 0 and args.wait_seconds > 0):
        parser.error("expected full SHA identifiers, positive rounds, batch-size, and wait limit")

    if args.self_election and args.sme_scaling:
        parser.error("--self-election and --sme-scaling are mutually exclusive")
    if (args.self_election or args.sme_scaling) and args.mode == "smoke":
        parser.error("--self-election and --sme-scaling require throughput or placement mode")
    unsealed_log(args.output, args.mode)
    binary = args.binary.resolve(strict=True)
    path = Path(tempfile.gettempdir()) / "m5-pro-sme-research.lock"
    with path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        args.output.mkdir(parents=True, exist_ok=True)
        manifest_path = args.output / "manifest.json"
        current = machine_manifest(args, binary)
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            compat_keys = [k for k in current if k not in ("initial_power", "order_seed", "batch_size", "hybrid_cases")]
            if any(manifest.get(key, False) != current[key] for key in compat_keys):
                raise RuntimeError("existing evidence belongs to a different code or machine build")
        else:
            manifest = dict(current, start_jst=jst_now())
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        run_collection(args, binary, HostLoad(), manifest)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, subprocess.SubprocessError, ValueError) as error:
        sys.exit(f"collection stopped: {error}")
