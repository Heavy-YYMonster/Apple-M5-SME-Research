#!/usr/bin/env python3
"""Benchmark the packed FP64 SME+NEON DGEMM against Accelerate and OpenBLAS.

Hybrid modes: static (default 6+12), static_qos (QoS-tiered 3+15), d2 (placement-aware
claiming, cluster-sticky), d1 (claiming re-elected per tile), and fixed splits
static_4_14 / sme3_neon0.
"""
import argparse
from collections import defaultdict
import ctypes
from datetime import datetime
from fractions import Fraction
import glob
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import threading
import time

MODES = {
    "static": ("hybrid", {"HYBRID_SME_DYNAMIC_CLUSTER": "0"}),
    "static_4_14": ("hybrid", {"HYBRID_SME_DYNAMIC_CLUSTER": "0", "HYBRID_SME_THREADS": "4", "HYBRID_NEON_THREADS": "14"}),
    "static_qos": ("hybrid", {"HYBRID_SME_DYNAMIC_CLUSTER": "0", "HYBRID_SME_STATIC_QOS": "1"}),
    "sme3_neon0": ("hybrid", {"HYBRID_SME_DYNAMIC_CLUSTER": "0", "HYBRID_SME_THREADS": "3", "HYBRID_NEON_THREADS": "0"}),
    "d1": ("hybrid", {"HYBRID_SME_DYNAMIC_CLUSTER": "1", "HYBRID_SME_CLUSTER_SCHEDULE": "per-tile"}),
    "d2": ("hybrid", {"HYBRID_SME_DYNAMIC_CLUSTER": "1"}),
    "accelerate": ("accelerate", {}),
    "openblas": ("openblas", {"OPENBLAS_CORETYPE": "VORTEX"}),
}
DEFAULT_MODES = ("static", "d1", "d2", "accelerate", "openblas")
EXPECTED_ACTIVE_MODE = {
    "static": "static",
    "static_4_14": "static",
    "sme3_neon0": "static",
    "static_qos": "static_qos",
    "d1": "per-tile",
    "d2": "sticky",
}
# QoS-tiered hybrid modes (Super tier USER_INTERACTIVE), in paired-comparison order.
TIERED_MODES = (
    "static_qos",
    "d1",
    "d2",
)

QOS_CLASS_NAMES = {
    0x21: "user-interactive",
    0x19: "user-initiated",
    0x15: "default",
    0x11: "utility",
    0x09: "background",
    0x00: "unspecified",
}


class _HybridDgemmStatus(ctypes.Structure):
    _fields_ = [
        ("active_mode", ctypes.c_char * 16),
        ("requested_mode", ctypes.c_char * 16),
        ("sme_threads", ctypes.c_int32),
        ("neon_threads", ctypes.c_int32),
        ("detected_clusters", ctypes.c_uint32),
        ("placement_failed", ctypes.c_uint32),
        ("qos_set_failures", ctypes.c_uint32),
        ("tier0_qos", ctypes.c_uint32),
        ("tier1_qos", ctypes.c_uint32),
        ("active_sme_count", ctypes.c_uint32),
    ]
ACCELERATE_FRAMEWORK = "/System/Library/Frameworks/Accelerate.framework/Accelerate"
RAILS = ("cpu_power", "gpu_power", "ane_power", "dram_power", "gpu_sram_power")
METRICS = (*RAILS, "system_power", "total_power", "s_cluster_freq_mhz", "p_cluster_freq_mhz")


class Mactop:
    """Record only aggregate rails, cluster frequency and thermal state."""

    def __init__(self, path):
        self.path = path
        self.samples = []
        self.started = threading.Event()

    def collect(self):
        for line in self.proc.stdout:
            try:
                value = json.loads(line)
            except ValueError:
                continue
            for row in value if isinstance(value, list) else (value,):
                if not isinstance(row, dict) or "timestamp" not in row:
                    continue
                soc = row.get("soc_metrics", {})
                sample = {key: soc[key] for key in METRICS
                          if isinstance(soc.get(key), (int, float)) and math.isfinite(soc[key])}
                self.samples.append({"timestamp": row["timestamp"], "received": time.time(),
                                     "thermal_state": row.get("thermal_state"), **sample})
                self.started.set()

    def __enter__(self):
        self.proc = subprocess.Popen(
            (self.path, "--headless", "--format", "json", "--count", "0", "-i", "125"),
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        )
        self.reader = threading.Thread(target=self.collect)
        self.reader.start()
        if not self.started.wait(8):
            self.__exit__()
            raise RuntimeError("mactop did not return an initial sample")
        return self

    def __exit__(self, *_):
        if self.proc.poll() is None:
            self.proc.terminate()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.reader.join()
        self.proc.stdout.close()

    def interior(self, start, stop):
        # v2.1.6 exports a whole-second timestamp. Keep only inner seconds,
        # with at least one full sample interval after the beginning.
        result = []
        for sample in self.samples:
            stamp = datetime.fromisoformat(sample["timestamp"]).timestamp()
            if start + 0.125 <= stamp and stamp + 1 <= stop and sample["received"] <= stop:
                result.append(sample)
        return result


def summarize_power(samples, gflops, version):
    def mean(values):
        return statistics.fmean(values) if values else None

    confirmed = any(token.removeprefix("v") == "2.1.6" for token in version.split())
    rails = [sum(s[name] for name in RAILS) for s in samples
             if all(s.get(name, -1) >= 0 for name in RAILS) and s["cpu_power"] > 0]
    smc = [s["total_power"] for s in samples
           if 0 < s.get("system_power", 0) <= s.get("total_power", 0)]
    soc_w = mean(rails) if confirmed else None
    smc_w = mean(smc) if confirmed and len(smc) == len(samples) else None
    return {
        "mactop_version": version, "sample_count": len(samples),
        "soc_w": soc_w, "smc_confirmed_samples": len(smc), "smc_w": smc_w,
        "gflops_per_soc_w": gflops / soc_w if soc_w else None,
        "gflops_per_smc_w": gflops / smc_w if smc_w else None,
        "super_mhz": mean([s["s_cluster_freq_mhz"] for s in samples if "s_cluster_freq_mhz" in s]),
        "performance_mhz": mean([s["p_cluster_freq_mhz"] for s in samples if "p_cluster_freq_mhz" in s]),
        "samples": samples,
    }


def resolve_openblas_lib(explicit=None):
    if explicit:
        return Path(explicit).resolve(strict=True)
    env_path = os.environ.get("OPENBLAS_DYLIB")
    if env_path and Path(env_path).is_file():
        return Path(env_path).resolve(strict=True)
    try:
        import scipy_openblas32
        libs = [p for p in sorted(glob.glob(str(Path(scipy_openblas32.get_lib_dir()) / "*.dylib")))
                if "openblas64" not in p.lower()]
        if libs:
            return Path(libs[0]).resolve(strict=True)
    except Exception:
        pass
    for candidate in (
        Path("/opt/homebrew/opt/openblas/lib/libopenblas.dylib"),
        Path("/usr/local/opt/openblas/lib/libopenblas.dylib"),
    ):
        if candidate.is_file():
            return candidate.resolve(strict=True)
    return None


def _query_hybrid_status(lib):
    getter = getattr(lib, "hybrid_dgemm_runtime_status", None)
    if getter is None:
        return None
    getter.argtypes = [ctypes.POINTER(_HybridDgemmStatus)]
    getter.restype = ctypes.c_int
    st = _HybridDgemmStatus()
    if getter(ctypes.byref(st)) == 0:
        return None
    return {
        "active_mode": st.active_mode.decode("ascii", errors="replace"),
        "requested_mode": st.requested_mode.decode("ascii", errors="replace"),
        "sme_threads": int(st.sme_threads),
        "neon_threads": int(st.neon_threads),
        "detected_clusters": int(st.detected_clusters),
        "placement_failed": bool(st.placement_failed),
        "qos_set_failures": int(st.qos_set_failures),
        "tier0_qos": QOS_CLASS_NAMES.get(int(st.tier0_qos), hex(int(st.tier0_qos))),
        "tier1_qos": QOS_CLASS_NAMES.get(int(st.tier1_qos), hex(int(st.tier1_qos))),
        "active_sme_count": int(st.active_sme_count),
    }


def _require_zero_counter(runtime_status, key, mode):
    if key not in runtime_status:
        return False, f"missing '{key}' in runtime_status for mode '{mode}'"
    val = runtime_status[key]
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        return False, f"invalid {key}={val!r} for mode '{mode}'"
    if val != 0:
        return False, f"{key}={val} for mode '{mode}'"
    return True, None


def validate_runtime_status(mode, runtime_status):
    """Validate that a hybrid worker executed the expected scheduling mode cleanly."""
    provider = MODES.get(mode, (None, None))[0]
    if provider != "hybrid":
        return True, None
    expected = EXPECTED_ACTIVE_MODE.get(mode)
    if expected is None:
        return False, f"no expected active_mode mapped for hybrid mode '{mode}'"
    if not isinstance(runtime_status, dict):
        return False, f"missing hybrid_dgemm_runtime_status for mode '{mode}'"
    actual = runtime_status.get("active_mode")
    if actual != expected:
        return False, f"active_mode mismatch for mode '{mode}': expected '{expected}', got '{actual}'"
    req = runtime_status.get("requested_mode")
    if req != expected:
        return False, f"requested_mode mismatch for mode '{mode}': expected '{expected}', got '{req}'"
    if mode in ("d1", "d2"):
        pf = runtime_status.get("placement_failed")
        if not isinstance(pf, (bool, int)):
            return False, f"invalid or missing placement_failed={pf!r} for mode '{mode}'"
        if bool(pf):
            return False, f"placement_failed set for mode '{mode}'"
    if mode in TIERED_MODES:
        ok, err = _require_zero_counter(runtime_status, "qos_set_failures", mode)
        if not ok:
            return False, err
    if mode == "static_qos":
        if (runtime_status.get("tier0_qos") != "user-interactive" or
                runtime_status.get("tier1_qos") != "default"):
            return False, (
                f"unexpected QoS tiers for mode 'static_qos': "
                f"tier0={runtime_status.get('tier0_qos')!r}, tier1={runtime_status.get('tier1_qos')!r}"
            )
    return True, None


def _load_dgemm_fn(provider, args):
    ints = [ctypes.c_int] * 6
    dbl, ptr, i32 = ctypes.c_double, ctypes.c_void_p, ctypes.c_int
    argtypes = [*ints, dbl, ptr, i32, ptr, i32, dbl, ptr, i32]

    if provider == "hybrid":
        lib = ctypes.CDLL(str(args.dgemm_lib))
        fn = lib.hybrid_dgemm
        fn.argtypes = argtypes
        fn.restype = i32
        return fn, True, lib

    if provider == "accelerate":
        path = str(args.accelerate_lib) if args.accelerate_lib else ACCELERATE_FRAMEWORK
        lib = ctypes.CDLL(path)
        for sym in ("cblas_dgemm$NEWLAPACK", "cblas_dgemm"):
            try:
                fn = getattr(lib, sym)
                fn.argtypes = argtypes
                fn.restype = None
                return fn, False, lib
            except AttributeError:
                continue
        raise RuntimeError(f"cblas_dgemm not found in {path}")

    if provider == "openblas":
        ob_path = resolve_openblas_lib(args.openblas_lib)
        if not ob_path:
            raise RuntimeError("LP64 OpenBLAS dylib not found (pass --openblas-lib or install scipy-openblas32)")
        lib = ctypes.CDLL(str(ob_path))
        for sym in ("scipy_cblas_dgemm", "cblas_dgemm"):
            try:
                fn = getattr(lib, sym)
                fn.argtypes = argtypes
                fn.restype = None
                return fn, False, lib
            except AttributeError:
                continue
        raise RuntimeError(f"cblas_dgemm not found in {ob_path}")

    raise RuntimeError(f"unknown provider: {provider}")


def benchmark(args):
    import numpy as np

    m, n, k = args.shape
    rng = np.random.default_rng(args.seed)
    a = rng.random((k, m)).T - 0.5
    b = rng.random((n, k)).T - 0.5
    c = np.empty((m, n), dtype=np.float64, order="F")
    c.fill(1.0)
    provider = MODES[args.worker][0]
    dgemm, returns_status, lib = _load_dgemm_fn(provider, args)
    call = (102, 111, 111, m, n, k, -0.75, a.ctypes.data, m, b.ctypes.data, k, 0.0, c.ctypes.data, m)

    def run():
        rc = dgemm(*call)
        if returns_status and rc != 0:
            raise RuntimeError(f"{provider} DGEMM failed with status {rc}")

    run()

    def timed():
        start = time.time()
        deadline = time.perf_counter() + args.duration
        seconds = []
        while len(seconds) < 3 or time.perf_counter() < deadline:
            entered = time.perf_counter()
            run()
            seconds.append(time.perf_counter() - entered)
        return seconds, start, time.time()

    samples = []
    version = ""
    if args.mactop:
        version = subprocess.check_output((args.mactop, "--version"), text=True).strip()
        with Mactop(args.mactop) as telemetry:
            seconds, start, stop = timed()
        samples = telemetry.interior(start, stop)
        if not samples:
            raise RuntimeError("no mactop telemetry falls inside the DGEMM timing window")
    else:
        seconds, start, stop = timed()

    oracle = []
    points = np.random.default_rng(args.seed + 1).choice(m * n, size=12, replace=False)
    for p in points:
        row, col = divmod(int(p), n)
        terms = [Fraction(float(a[row, q])) * Fraction(float(b[q, col])) for q in range(k)]
        exact = Fraction(-3, 4) * sum(terms)
        denom = sum(map(abs, terms))
        observed = float(c[row, col])
        error = abs(Fraction(observed) - exact)
        oracle.append({"row": row, "column": col, "reference_hex": float(exact).hex(),
                       "observed_hex": observed.hex(), "denominator": str(denom),
                       "error_over_denominator": float(error / denom) if denom else None})
    errors = [row["error_over_denominator"] for row in oracle if row["error_over_denominator"] is not None]
    if any(error >= 1e-15 for error in errors):
        raise RuntimeError("a sampled Fraction error exceeded the DGEMM threshold")
    gflops = 2 * m * n * k / statistics.median(seconds) / 1e9
    runtime_status = _query_hybrid_status(lib) if provider == "hybrid" else None
    status_valid, status_error = validate_runtime_status(args.worker, runtime_status)
    return {
        "mode": args.worker, "seed": args.seed, "warmups": 1, "wall_start": start, "wall_stop": stop,
        "gflops": gflops, "ms": [seconds * 1e3 for seconds in seconds],
        "fraction_err_elem_max": max(errors, default=None), "oracle": oracle,
        "zero_denominator_count": len(oracle) - len(errors),
        "power": summarize_power(samples, gflops, version) if args.mactop else None,
        "runtime_status": runtime_status,
        "status_valid": status_valid,
        "status_error": status_error,
    }


def peaks(path):
    with path.open() as f:
        values = [row for line in f if not (row := json.loads(line))["rejected"] and row["precision"] == "FP64"]
    result = {}
    for case in sorted({row["case_id"] for row in values}):
        samples = [row["benchmark"]["results"][0]["total_gflops"] for row in values if row["case_id"] == case]
        result[case] = {"samples": len(samples), "max_gflops": max(samples), "median_gflops": statistics.median(samples)}
    return result


def bootstrap_median_ci(values, seed=58001, resamples=2000):
    vals = list(values)
    n = len(vals)
    if n == 0:
        return None
    if n == 1:
        return [vals[0], vals[0]]
    rng = random.Random(seed)
    meds = sorted(statistics.median(rng.choices(vals, k=n)) for _ in range(resamples))
    return [meds[int(0.025 * resamples)], meds[min(resamples - 1, int(0.975 * resamples))]]


def _metric_stats(values, with_ci=False):
    vals = list(values)
    if not vals:
        return None
    if len(vals) >= 4:
        q1, _, q3 = statistics.quantiles(vals, n=4, method="inclusive")
    else:
        ordered = sorted(vals)
        q1, q3 = ordered[0], ordered[-1]
    res = {
        "median": statistics.median(vals),
        "mean": statistics.fmean(vals),
        "min": min(vals),
        "max": max(vals),
        "q1": q1,
        "q3": q3,
    }
    if with_ci:
        res["ci95"] = bootstrap_median_ci(vals)
    return res


def summarize_dgemm_records(records):
    by_mode = defaultdict(list)
    rejected = []
    for row in records:
        mode = row["mode"]
        ok, err = validate_runtime_status(mode, row.get("runtime_status"))
        if row.get("status_valid") is False:
            ok = False
            err = row.get("status_error") or err or f"status_valid is False for mode '{mode}'"
        if not ok:
            rejected.append({
                "mode": mode,
                "round": row.get("round"),
                "status_error": err,
            })
            continue
        by_mode[mode].append(row)

    modes_out = {}
    ordered_modes = [m for m in MODES if m in by_mode] + sorted(m for m in by_mode if m not in MODES)
    for mode in ordered_modes:
        rows = by_mode[mode]
        gflops_vals = [r["gflops"] for r in rows]
        errs = [r["fraction_err_elem_max"] for r in rows if r.get("fraction_err_elem_max") is not None]
        entry = {
            "runs": len(rows),
            "gflops": _metric_stats(gflops_vals, with_ci=True),
            "fraction_err_elem_max": max(errs) if errs else None,
        }
        power_rows = [r["power"] for r in rows if r.get("power")]
        if power_rows:
            soc_w = [p["soc_w"] for p in power_rows if p.get("soc_w") is not None]
            smc_w = [p["smc_w"] for p in power_rows if p.get("smc_w") is not None]
            eff_soc = [p["gflops_per_soc_w"] for p in power_rows if p.get("gflops_per_soc_w") is not None]
            super_mhz = [p["super_mhz"] for p in power_rows if p.get("super_mhz") is not None]
            perf_mhz = [p["performance_mhz"] for p in power_rows if p.get("performance_mhz") is not None]
            entry["power"] = {
                "runs_with_power": len(power_rows),
                "soc_w": _metric_stats(soc_w),
                "smc_w": _metric_stats(smc_w),
                "gflops_per_soc_w": _metric_stats(eff_soc, with_ci=True),
                "super_mhz_mean": statistics.fmean(super_mhz) if super_mhz else None,
                "performance_mhz_mean": statistics.fmean(perf_mhz) if perf_mhz else None,
            }
        modes_out[mode] = entry

    # Paired comparisons: each fixed split against every tiered mode, and each
    # non-claiming tiered mode against the tiered modes after it.
    comparisons = {}
    bases = ("static", "static_4_14", *(m for m in TIERED_MODES if m not in ("d1", "d2")))
    for base in bases:
        if base in modes_out:
            s_med = modes_out[base]["gflops"]["median"]
            by_round_s = {r.get("round", idx): r["gflops"] for idx, r in enumerate(by_mode[base], 1)}
            targets = TIERED_MODES[TIERED_MODES.index(base) + 1:] if base in TIERED_MODES else TIERED_MODES
            for cand in targets:
                if cand in modes_out and cand != base:
                    d_med = modes_out[cand]["gflops"]["median"]
                    by_round_d = {r.get("round", idx): r["gflops"] for idx, r in enumerate(by_mode[cand], 1)}
                    common_rounds = sorted(set(by_round_s) & set(by_round_d))
                    paired_pct = [100.0 * (by_round_d[r] - by_round_s[r]) / by_round_s[r] for r in common_rounds]
                    comparisons[f"{cand}_vs_{base}"] = {
                        "median_diff_pct": 100.0 * (d_med - s_med) / s_med,
                        "paired_rounds": len(paired_pct),
                        "paired_diff_pct": _metric_stats(paired_pct, with_ci=True),
                    }
    if "accelerate" in modes_out:
        acc_med = modes_out["accelerate"]["gflops"]["median"]
        for ref in ("static", "static_4_14", *(m for m in TIERED_MODES if m not in ("d1", "d2")),
                    "sme3_neon0", "d1", "d2"):
            if ref in modes_out:
                comparisons[f"{ref}_vs_accelerate_ratio"] = modes_out[ref]["gflops"]["median"] / acc_med
    return {"modes": modes_out, "comparisons": comparisons, "rejected_samples": rejected}


def _file_sha256(path):
    if path and Path(path).is_file():
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dgemm-lib", type=Path, default=Path("build/libhybrid_dgemm.dylib"),
                   help="packed FP64 SME+NEON DGEMM dylib (build via `make dgemm`)")
    p.add_argument("--dynamic-lib", type=Path,
                   help="optional separate dylib for D1/D2 (defaults to --dgemm-lib)")
    p.add_argument("--accelerate-lib", type=Path,
                   help="optional dylib override for Apple Accelerate cblas_dgemm")
    p.add_argument("--openblas-lib", type=Path,
                   help="optional path to LP64 OpenBLAS dylib (auto-detected; uses OPENBLAS_CORETYPE=VORTEX)")
    p.add_argument("--microbench", type=Path, help="accepted throughput JSONL from collect_m5.py")
    p.add_argument("--mactop", type=Path, help="optional mactop v2.1.6 executable")
    p.add_argument("--shape", nargs=3, type=int, default=(4096, 4096, 4096))
    p.add_argument("--duration", type=float, default=4.75)
    p.add_argument("--seed", type=int, default=58001)
    p.add_argument("--rounds", type=int, default=1, help="number of interleaved rounds per mode")
    p.add_argument("--cooldown", type=float, default=0.0,
                   help="cool-down sleep in seconds between consecutive mode runs")
    p.add_argument("--randomize", action="store_true",
                   help="deterministically shuffle mode order independently in each round")
    p.add_argument("--modes", help="optional comma-separated subset of modes to run")
    p.add_argument("--quiet-wait", type=float, default=0.0,
                   help="if > 0, wait up to this many seconds for a quiet AC/thermal host before each run")
    p.add_argument("--out", type=Path, help="optional output JSON file path")
    p.add_argument("--progress-jsonl", type=Path,
                   help="optional JSONL file to append each completed run incrementally")
    p.add_argument("--worker", choices=MODES, help=argparse.SUPPRESS)
    args = p.parse_args()
    m, n, k = args.shape
    if min(m, n, k) < 1 or m * n < 12 or not math.isfinite(args.duration) or args.duration <= 0:
        p.error("expected positive dimensions/time and at least 12 output elements")
    if args.rounds < 1 or not math.isfinite(args.cooldown) or args.cooldown < 0:
        p.error("expected --rounds >= 1 and finite --cooldown >= 0")
    if not math.isfinite(args.quiet_wait) or args.quiet_wait < 0:
        p.error("expected finite --quiet-wait >= 0")
    if args.worker:
        if MODES[args.worker][0] == "hybrid":
            args.dgemm_lib = args.dgemm_lib.resolve(strict=True)
        print(json.dumps(benchmark(args), allow_nan=False), flush=True)
        return

    if args.modes:
        selected_modes = [tok.strip() for tok in args.modes.split(",") if tok.strip()]
        invalid = [tok for tok in selected_modes if tok not in MODES]
        if not selected_modes or invalid:
            p.error(f"invalid --modes entries: {invalid}")
    else:
        selected_modes = list(DEFAULT_MODES)
        if resolve_openblas_lib(args.openblas_lib) is None:
            selected_modes.remove("openblas")

    needs_hybrid = any(MODES[m][0] == "hybrid" for m in selected_modes)
    needs_openblas = any(MODES[m][0] == "openblas" for m in selected_modes)
    dgemm_lib = args.dgemm_lib.resolve(strict=True) if needs_hybrid else None
    dyn_lib = args.dynamic_lib.resolve(strict=True) if args.dynamic_lib else dgemm_lib
    accel_lib = args.accelerate_lib.resolve(strict=True) if args.accelerate_lib else None
    ob_lib = resolve_openblas_lib(args.openblas_lib) if needs_openblas else None
    if needs_openblas and ob_lib is None:
        p.error("OpenBLAS mode requested but no LP64 OpenBLAS library found (pass --openblas-lib)")

    load = power_mode = wait_fn = None
    if args.quiet_wait > 0:
        from collect_m5 import HostLoad, power_state, wait_for_quiet
        load = HostLoad()
        power_mode = power_state()["mode"]
        wait_fn = wait_for_quiet

    if args.progress_jsonl:
        args.progress_jsonl.parent.mkdir(parents=True, exist_ok=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)

    mactop_resolved = str(args.mactop.resolve(strict=True)) if args.mactop else None
    lib_hashes = {
        mode: _file_sha256(
            (dyn_lib if mode in ("d1", "d2") else dgemm_lib) if provider == "hybrid"
            else accel_lib if provider == "accelerate"
            else ob_lib
        )
        for mode, (provider, _) in MODES.items()
    }

    schedule = []
    for rnd in range(1, args.rounds + 1):
        order = list(selected_modes)
        if args.randomize:
            random.Random(args.seed + 1000 * rnd).shuffle(order)
        for order_idx, mode in enumerate(order, 1):
            schedule.append((rnd, order_idx, mode))

    records = []
    total_runs = len(schedule)
    verbose = args.rounds > 1 or args.cooldown > 0 or args.progress_jsonl is not None
    for run_idx, (rnd, order_idx, mode) in enumerate(schedule, 1):
        if wait_fn is not None:
            wait_fn(load, power_mode, args.quiet_wait)
        provider, overrides = MODES[mode]
        env = {key: value for key, value in os.environ.items()
               if key not in ("HYBRID_SME_THREADS", "HYBRID_NEON_THREADS", "HYBRID_SME_DYNAMIC_CLUSTER",
                              "HYBRID_SME_CLUSTER_SCHEDULE", "HYBRID_SME_STATIC_QOS",
                              "HYBRID_SME_CLUSTER_INJECT_INVALID",
                              "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                              "GOTO_NUM_THREADS", "OPENBLAS_CORETYPE")}
        env.update(overrides)
        cmd = [sys.executable, __file__, "--worker", mode,
               "--shape", *map(str, args.shape), "--duration", str(args.duration), "--seed", str(args.seed)]
        if provider == "hybrid":
            cmd += ["--dgemm-lib", str(dyn_lib if mode in ("d1", "d2") else dgemm_lib)]
        elif provider == "accelerate" and accel_lib:
            cmd += ["--accelerate-lib", str(accel_lib)]
        elif provider == "openblas" and ob_lib:
            cmd += ["--openblas-lib", str(ob_lib)]
        if mactop_resolved:
            cmd += ["--mactop", mactop_resolved]
        if verbose:
            print(f"[{run_idx}/{total_runs}] r{rnd} #{order_idx} {mode}...", file=sys.stderr, flush=True)
        row = json.loads(subprocess.check_output(cmd, env=env, text=True))
        row["round"] = rnd
        row["order_index"] = order_idx
        row["dylib_sha256"] = lib_hashes[mode]
        records.append(row)
        if args.progress_jsonl:
            with args.progress_jsonl.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
                fh.flush()
        if verbose:
            pwr = row.get("power") or {}
            pwr_s = f" | {pwr['soc_w']:.1f}W" if pwr.get("soc_w") else ""
            print(f"  -> {row['gflops']:.1f} GF/s{pwr_s}", file=sys.stderr, flush=True)
        if run_idx < total_runs and args.cooldown > 0:
            time.sleep(args.cooldown)

    summary = summarize_dgemm_records(records)
    output = {
        "shape": args.shape,
        "pinned_register_fp64_ceiling_gflops": 1676.2,
        "historical_best_static_register_fp64_gflops": 1473.9,
        "protocol": {
            "rounds": args.rounds,
            "cooldown_s": args.cooldown,
            "randomize": args.randomize,
            "seed": args.seed,
            "modes": selected_modes,
            "quiet_wait_s": args.quiet_wait,
        },
        "register_fp64": peaks(args.microbench) if args.microbench else None,
        "dgemm": records,
        "summary": summary,
    }
    payload = json.dumps(output, allow_nan=False, indent=2)
    if args.out:
        args.out.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    if summary["rejected_samples"]:
        for item in summary["rejected_samples"]:
            print(
                f"ERROR: rejected sample mode={item['mode']} round={item['round']}: {item['status_error']}",
                file=sys.stderr,
                flush=True,
            )
        sys.exit(1)


if __name__ == "__main__":
    main()
