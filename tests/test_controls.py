#!/usr/bin/env python3
"""Automated unit & contract tests for build/bench_m5_controls."""

import json
import math
from pathlib import Path
import subprocess
import sys


def run_json(binary, args):
    proc = subprocess.run([str(binary), *args], capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, f"{args}: exit {proc.returncode}: {proc.stderr}"
    doc = json.loads(proc.stdout)
    assert isinstance(doc.get("coordinator_rt_policy_status"), int), doc
    assert isinstance(doc.get("coordinator_rt_policy_applied"), bool), doc
    assert doc["coordinator_rt_policy_applied"] == (doc["coordinator_rt_policy_status"] == 0), doc
    return doc


def expect_fail(binary, args):
    proc = subprocess.run([str(binary), *args], capture_output=True, text=True, timeout=15)
    assert proc.returncode != 0, f"expected failure for {args}"
    assert not proc.stdout, proc.stdout


def verify_placement_trace(doc, expected_workers):
    pl = doc["placement"]
    assert pl["start_counter"] < pl["stop_counter"]
    hz = pl["counter_frequency_hz"]
    assert pl["counter_ticks_per_ms"] == (hz + 999) // 1000
    assert abs(pl["counter_window_ns"] - doc["window_ns"]) <= 5_000_000
    assert len(pl["workers"]) == expected_workers
    for w in pl["workers"]:
        assert w["samples"], w
        buckets = [s["bucket"] for s in w["samples"]]
        assert buckets == sorted(set(buckets)), buckets
        for s in w["samples"]:
            assert 0 <= s["bucket"] < pl["bucket_count"]
            assert pl["start_counter"] <= s["counter"] < pl["stop_counter"]
            assert s["cpu"] == (s["tpidr_el0"] & 0xFFF)
            assert s["cluster"] == ((s["tpidr_el0"] >> 12) & 0xFF)


def main():
    binary = Path(sys.argv[1])

    # Invalid arguments (including negative/zero bounds and non-numeric values)
    expect_fail(binary, [])
    expect_fail(binary, ["--mode", "unknown"])
    expect_fail(binary, ["--mode", "tile-sweep", "--tiles", "8", "--fp32"])
    expect_fail(binary, ["--mode", "same-cluster", "--role", "bad"])
    expect_fail(binary, ["--mode", "same-cluster", "--role", "neon5", "--anchor-ui", "-1"])
    expect_fail(binary, ["--mode", "same-cluster", "--role", "neon5", "--anchor-ui", "abc"])
    expect_fail(binary, ["--mode", "same-cluster", "--role", "neon5", "--window-ms", "0"])
    expect_fail(binary, ["--mode", "add-clock", "--n-add", "1", "--anchor-ui", "-2"])
    expect_fail(binary, ["--mode", "sustained", "--n-sme", "-1", "--n-neon", "1", "--seconds", "1"])
    expect_fail(binary, ["--mode", "sustained", "--n-sme", "0", "--n-neon", "1", "--seconds", "0"])
    expect_fail(binary, ["--mode", "sustained", "--self-elect", "--n-sme", "1", "--seconds", "1"])
    expect_fail(binary, ["--mode", "sustained", "--self-elect", "--n-neon", "1", "--seconds", "1"])
    expect_fail(binary, ["--mode", "sustained", "--self-elect", "--n", "1", "--seconds", "1"])
    expect_fail(binary, ["--mode", "sustained", "--n-sme", "0", "--n-neon", "2", "--neon-inner", "0", "--seconds", "1"])
    expect_fail(binary, ["--mode", "sustained", "--n-sme", "0", "--n-neon", "2", "--sme-inner", "abc", "--seconds", "1"])
    expect_fail(binary, ["--mode", "same-cluster", "--role", "neon5", "--self-elect"])
    expect_fail(binary, ["--mode", "same-cluster", "--role", "neon5", "--neon-inner", "50000"])
    expect_fail(binary, ["--mode", "random-operands", "--operand-kind", "bad"])
    expect_fail(binary, ["--mode", "tile-sweep", "--tiles", "1", "--n-sme", "1", "--trace", "--no-trace"])
    expect_fail(binary, ["--mode", "sustained", "--n-sme", "0", "--n-neon", "1", "--seconds", "1", "--trace"])

    # 1. ADD-chain clock (UI & BG)
    for qos in ("ui", "bg"):
        doc = run_json(binary, ["--mode", "add-clock", "--n-add", "1", "--qos", qos,
                                "--window-ms", "80", "--warmup-ms", "30"])
        assert doc["mode"] == "add-clock"
        assert len(doc["threads"]) == 1
        assert 0.3 <= doc["threads"][0]["rate_g"] <= 8.0, doc["threads"][0]
        verify_placement_trace(doc, 1)

    # 2. Same-cluster NEON dual-sided tracing (FP64 & FP32)
    for extra in ([], ["--fp32"]):
        doc = run_json(binary, ["--mode", "same-cluster", "--role", "neon5", "--qos", "ui",
                                "--window-ms", "80", "--warmup-ms", "30", *extra])
        assert len(doc["threads"]) == 5
        assert doc["neon_gflops"] > 0 and doc["sme_gflops"] == 0
        verify_placement_trace(doc, 5)

    # 3. Random operands (NEON)
    for kind in ("ones", "nontrivial", "random"):
        doc = run_json(binary, ["--mode", "random-operands", "--operand-kind", kind,
                                "--backend", "neon", "--n", "2", "--window-ms", "80", "--warmup-ms", "30"])
        assert doc["total_gflops"] > 0 and "placement" not in doc

    # 4. Sustained 1s time series (NEON, default and custom --neon-inner)
    doc = run_json(binary, ["--mode", "sustained", "--n-sme", "0", "--n-neon", "2",
                            "--seconds", "1", "--warmup-ms", "30"])
    assert doc["self_elect"] is False
    assert len(doc["timeseries"]) == 1
    assert doc["timeseries"][0]["total_gflops"] > 0
    assert math.isclose(doc["total_gflops"], doc["neon_gflops"], rel_tol=1e-6)

    doc_custom = run_json(binary, ["--mode", "sustained", "--n-sme", "0", "--n-neon", "2",
                                   "--neon-inner", "50000", "--seconds", "1", "--warmup-ms", "30"])
    assert doc_custom["self_elect"] is False
    assert all(th["chunk_iterations"] == 50000 for th in doc_custom["threads"])
    assert doc_custom["timeseries"][0]["total_gflops"] > 0

    # 5. SME modes if FEAT_SME is present on this host
    has_sme = subprocess.run(["sysctl", "-n", "hw.optional.arm.FEAT_SME"],
                             capture_output=True, text=True).stdout.strip() == "1"
    if not has_sme:
        proc = subprocess.run([str(binary), "--mode", "sustained", "--self-elect", "--seconds", "1"],
                              capture_output=True, text=True, timeout=15)
        assert proc.returncode != 0 and "does not expose FEAT_SME" in proc.stderr, proc.stderr
    else:
        doc = run_json(binary, ["--mode", "same-cluster", "--role", "both", "--qos", "ui",
                                "--window-ms", "80", "--warmup-ms", "30", "--fp32"])
        assert doc["sme_gflops"] > 0 and doc["neon_gflops"] > 0
        verify_placement_trace(doc, 6)
        for tiles in ("1", "2", "4"):
            tdoc = run_json(binary, ["--mode", "tile-sweep", "--tiles", tiles, "--n-sme", "1",
                                     "--qos", "ui", "--fp32", "--window-ms", "80", "--warmup-ms", "30"])
            assert tdoc["sme_gflops"] > 0 and "placement" not in tdoc
        tdoc_traced = run_json(binary, ["--mode", "tile-sweep", "--tiles", "1", "--n-sme", "1",
                                        "--qos", "default", "--fp32", "--trace",
                                        "--window-ms", "80", "--warmup-ms", "30"])
        assert tdoc_traced["sme_gflops"] > 0
        assert tdoc_traced["qos"] == "default"
        verify_placement_trace(tdoc_traced, 1)
        assert tdoc_traced["placement"]["workers"][0]["role"] == "sme_tile"
        rdoc = run_json(binary, ["--mode", "random-operands", "--operand-kind", "random",
                                 "--backend", "sme", "--n", "1", "--fp32", "--window-ms", "80", "--warmup-ms", "30"])
        assert rdoc["sme_gflops"] > 0
        sdoc = run_json(binary, ["--mode", "sustained", "--self-elect", "--seconds", "1",
                                 "--warmup-ms", "30", "--fp32"])
        assert sdoc["self_elect"] is True and sdoc["startup_detected_clusters"] > 0
        assert sdoc["sme_gflops"] > 0 and sdoc["neon_gflops"] > 0
        assert len(sdoc["timeseries"]) == 1 and sdoc["timeseries"][0]["total_gflops"] > 0
        assert all(th["mode"] == "self-elect" and th["sme_chunk_iterations"] == 30000
                   and th["neon_chunk_iterations"] == 120000 for th in sdoc["threads"])

    print("Controls binary CLI, placement-trace, clock, operand, and sustained tests passed")


if __name__ == "__main__":
    main()
