import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def run(command, *, fault=None, p0=None):
    env = os.environ.copy()
    env.pop("BENCH_TEST_FAULT", None)
    env.pop("BENCH_TEST_P0", None)
    if fault:
        env["BENCH_TEST_FAULT"] = fault
    if p0 is not None:
        env["BENCH_TEST_P0"] = str(p0)
    return subprocess.run(command, env=env, capture_output=True, text=True, timeout=20)


def load(proc):
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def expect_failure(proc, message):
    assert proc.returncode != 0, proc
    assert not proc.stdout, proc.stdout
    assert message in proc.stderr, proc.stderr


def verify_case(document, case):
    assert case["warmup_ns"] >= document["warmup_ms"] * 1_000_000 - 1000, case
    assert case["window_ns"] >= document["window_ms"] * 1_000_000 - 1000, case
    assert case["start_bracket_ns"] + case["stop_bracket_ns"] <= document["window_ms"] * 10_000
    assert len(case["threads"]) == case["n_threads"]
    assert case["per_thread_gflops"] == [thread["gflops"] for thread in case["threads"]]
    assert document.get("neon_accumulators") == 20, document
    assert isinstance(document.get("coordinator_rt_policy_status"), int), document
    assert isinstance(document.get("coordinator_rt_policy_applied"), bool), document
    assert document["coordinator_rt_policy_applied"] == (document["coordinator_rt_policy_status"] == 0), document
    fp32 = document["dtype"] == "FP32"
    mixed_sme = mixed_neon = 0
    for index, thread in enumerate(case["threads"]):
        assert thread["index"] == index
        lanes = document["svl_bytes"] // (4 if fp32 else 8)
        sme_flops = 2 * lanes**2 * (4 if fp32 else 8)
        neon_flops = document["neon_accumulators"] * (8 if fp32 else 4)
        if thread["mode"] == "self-elect":
            scale_sme = thread["sme_chunks"] * thread["sme_chunk_iterations"] * sme_flops
            scale_neon = thread["neon_chunks"] * thread["neon_chunk_iterations"] * neon_flops
            assert thread["chunks"] == thread["sme_chunks"] + thread["neon_chunks"]
            assert thread["flops"] == scale_sme + scale_neon
            mixed_sme += scale_sme
            mixed_neon += scale_neon
        else:
            flops_per_iter = sme_flops if thread["mode"] == "sme" else neon_flops
            assert thread["flops"] == thread["chunks"] * thread["chunk_iterations"] * flops_per_iter
        assert math.isclose(thread["gflops"], thread["flops"] / case["window_ns"], abs_tol=1e-8)
    for mode, mixed in (("neon", mixed_neon), ("sme", mixed_sme)):
        assert case[f"{mode}_flops"] == mixed + sum(t["flops"] for t in case["threads"] if t["mode"] == mode)
    assert case["total_flops"] == sum(thread["flops"] for thread in case["threads"])
    for part in ["total", "neon", "sme"]:
        assert math.isclose(case[f"{part}_gflops"], case[f"{part}_flops"] / case["window_ns"], abs_tol=1e-8)


def verify_placement(document):
    case, = document["results"]
    verify_case(document, case)
    trace = case["placement"]
    assert trace["start_counter"] < trace["stop_counter"]
    hz = trace["counter_frequency_hz"]
    raw_ticks = trace["stop_counter"] - trace["start_counter"]
    assert trace["counter_ticks_per_ms"] == (hz + 999) // 1000
    assert trace["counter_window_ns"] == raw_ticks * 1_000_000_000 // hz
    assert abs(trace["counter_window_ns"] - case["window_ns"]) <= 5_000_000
    self_elect = all(thread["mode"] == "self-elect" for thread in case["threads"])
    sme_indices = [thread["index"] for thread in case["threads"]
                   if thread["mode"] in ("sme", "self-elect")]
    if self_elect:
        assert any(worker["samples"] for worker in trace["workers"])
    assert [worker["index"] for worker in trace["workers"]] == sme_indices
    for worker in trace["workers"]:
        assert worker["samples"] or self_elect, worker
        buckets = [sample["bucket"] for sample in worker["samples"]]
        assert buckets == sorted(set(buckets)), buckets
        for sample in worker["samples"]:
            assert 0 <= sample["bucket"] < trace["bucket_count"]
            assert trace["start_counter"] <= sample["counter"] < trace["stop_counter"]
            assert sample["bucket"] == (sample["counter"] - trace["start_counter"]) // trace["counter_ticks_per_ms"]
            assert sample["cpu"] == sample["tpidr_el0"] & 0xfff
            assert sample["cluster"] == (sample["tpidr_el0"] >> 12) & 0xff


def main():
    production, injected = map(Path, sys.argv[1:])
    flags = ["--json", "--quick", "--case", "neon-ui-1"]
    normal = load(run([production, *flags], fault="qos"))
    case, = normal["results"]
    assert case["case_id"] == "neon-ui-1" and case["total_flops"] > 0, case
    assert normal["svl_bytes"] == 0 and "placement" not in case
    verify_case(normal, case)
    ncpu = normal["ncpu"]
    p0 = normal["perflevel0_cpus"]
    assert ncpu >= 2
    bad_cases = [
        "neon-ui-0", f"neon-ui-{ncpu+1}", f"hybrid-sme-{ncpu}", "sme-ui-1suffix",
        "hybrid-qos-in-df-", "hybrid-qos-in-df-0", "hybrid-qos-in-df-1",
        f"hybrid-qos-in-df-{ncpu}", f"hybrid-qos-in-df-{ncpu+1}",
        "hybrid-qos-in-df-3x", "hybrid-qos-in-df-03", "hybrid-qos-in-df-+3",
        "hybrid-qos-in-df--3", "hybrid-qos-in-df-99999999999999999999",
        "hybrid-qos-ui-df-0", "hybrid-qos-ui-df-1", f"hybrid-qos-ui-df-{ncpu}",
        "hybrid-qos-in-ut-0", "hybrid-qos-in-ut-1", f"hybrid-qos-in-ut-{ncpu}",
        "hybrid-self-elect-qos-extra",
    ]
    for bad in bad_cases:
        expect_failure(run([production, "--json", "--case", bad]), "Invalid case")
    for bad_inner in ("0", "-1", "abc", "100000001"):
        expect_failure(run([production, "--json", "--case", "neon-ui-1", "--neon-inner", bad_inner]), "Invalid --neon-inner")
        expect_failure(run([production, "--json", "--case", "neon-ui-1", "--sme-inner", bad_inner]), "Invalid --sme-inner")
    for bad_win in ("0", "9", "-1", "abc", "600001"):
        expect_failure(run([production, "--json", "--case", "neon-ui-1", "--window-ms", bad_win]), "Invalid --window-ms")
    expect_failure(run([production, "--json", "--case", "neon-ui-1", "--window-ms"]), "Usage:")
    for win_cmd in (
        [production, *flags, "--window-ms", "50"],
        [production, "--json", "--window-ms", "50", "--quick", "--case", "neon-ui-1"],
    ):
        custom_win = load(run(win_cmd))
        assert custom_win["window_ms"] == 50 and custom_win["warmup_ms"] == 50, custom_win
        verify_case(custom_win, custom_win["results"][0])
    expect_failure(
        run([production, "--json", "--case", "sme-ui-1", "--window-ms", "5000", "--diagnose-placement"]),
        "supports --window-ms up to",
    )
    custom_chunk = load(run([production, *flags, "--neon-inner", "40000"]))
    c_case, = custom_chunk["results"]
    assert c_case["threads"][0]["chunk_iterations"] == 40000, c_case
    verify_case(custom_chunk, c_case)
    expect_failure(run([production, *flags, "--diagnose-placement"]), "requires one explicit case")
    if normal["feat_sme"] == 0:
        sme_only_cases = ["sme-ui-1", "hybrid-self-elect", "hybrid-self-elect-qos"]
        if ncpu >= 3:
            sme_only_cases += [
                "hybrid-qos-in-df-2",
                "hybrid-qos-ui-df-2",
                "hybrid-qos-in-ut-2",
                f"hybrid-qos-in-df-{ncpu - 1}",
            ]
        if ncpu >= 4:
            sme_only_cases += ["hybrid-qos-in-df-3", "hybrid-qos-ui-df-3", "hybrid-qos-in-ut-3"]
        for case_id in dict.fromkeys(sme_only_cases):
            expect_failure(run([production, "--json", "--case", case_id]), "does not expose FEAT_SME")
        for forced_p0 in (0, ncpu):
            p0_neon = load(run([injected, *flags], p0=forced_p0))
            assert p0_neon["perflevel0_cpus"] == forced_p0, p0_neon
            for case_id in ("hybrid-self-elect-qos", "hybrid-qos-in-df-2", f"hybrid-qos-in-df-{ncpu - 1}"):
                if case_id != "hybrid-self-elect-qos" and ncpu < 3:
                    continue
                expect_failure(run([injected, "--json", "--case", case_id], p0=forced_p0), "does not expose FEAT_SME")

    with tempfile.TemporaryDirectory(prefix="m5-sme-json-") as scratch:
        document = load(run(["make", f"BUILD_DIR={scratch}/fresh", "json", "ARGS=--quick --fp32 --case neon-ui-1"]))
        assert document["dtype"] == "FP32"
        verify_case(document, document["results"][0])

    expect_failure(run([injected, "--quick", "--json", "--case", "neon-ui-2"], fault="create"), "worker 1: pthread_create")
    for fault, message in [
        ("qos", "pthread_set_qos_class_self_np"),
        ("ready-timeout", "worker readiness timed out"),
        ("publication-delay", "phase publication timing was interrupted"),
        ("join", "pthread_join"),
    ]:
        expect_failure(run([injected, *flags], fault=fault), message)

    delayed = load(run([injected, *flags], fault="delayed-ready"))
    case, = delayed["results"]
    verify_case(delayed, case)
    assert case["readiness_ns"] >= 159_000_000 and case["total_flops"] > 0, case

    for cross_flags in (flags, [*flags, "--fp32"]):
        crossing_proc = run([injected, *cross_flags], fault="cross-stop")
        crossing = load(crossing_proc)
        assert "test hook crossed the stop boundary" in crossing_proc.stderr
        case, = crossing["results"]
        verify_case(crossing, case)
        assert case["threads"][0]["chunks"] == case["total_flops"] == 0, case

    start = time.monotonic_ns()
    after = load(run([injected, *flags], fault="after-stop"))
    elapsed = time.monotonic_ns() - start
    case, = after["results"]
    verify_case(after, case)
    assert elapsed - case["readiness_ns"] - case["warmup_ns"] - case["window_ns"] >= 200_000_000, case

    if normal["feat_sme"]:
        sme = [production, "--fp32", "--json", "--quick"]
        placement = load(run([*sme, "--case", f"sme-ui-{min(ncpu, 3)}", "--diagnose-placement"]))
        verify_placement(placement)
        hybrid_place = load(run([*sme, "--case", "hybrid-sme-1", "--diagnose-placement"]))
        verify_placement(hybrid_place)
        mixed = load(run([*sme, "--case", "hybrid-sme-1"]))
        case, = mixed["results"]
        verify_case(mixed, case)
        assert "placement" not in case and case["n_threads"] == ncpu
        assert [thread["mode"] for thread in case["threads"]] == ["sme"] + ["neon"] * (ncpu - 1)
        if normal["cpu_brand"] == "Apple M5 Pro":
            dynamic = load(run([*sme, "--case", "hybrid-self-elect", "--diagnose-placement"]))
            verify_placement(dynamic)
            case, = dynamic["results"]
            assert case["n_threads"] == ncpu and case["startup_detected_clusters"] > 0
            assert case["sme_flops"] > 0 and case["neon_flops"] > 0
            assert all(thread["qos"] == "user-interactive" for thread in case["threads"])
            tier0 = p0 if 0 < p0 < ncpu else ncpu
            tier1 = ncpu - tier0
            dynamic_qos = load(run([*sme, "--case", "hybrid-self-elect-qos", "--diagnose-placement"]))
            verify_placement(dynamic_qos)
            dq_case, = dynamic_qos["results"]
            assert dq_case["n_threads"] == ncpu and dq_case["startup_detected_clusters"] > 0
            assert dq_case["sme_flops"] > 0 and dq_case["neon_flops"] > 0
            assert [t["qos"] for t in dq_case["threads"]] == ["user-interactive"] * tier0 + ["default"] * tier1
            matched = load(run([*sme, "--case", "hybrid-sme-1", "--sme-inner", "30000", "--neon-inner", "120000"]))
            mcase, = matched["results"]
            assert mcase["threads"][0]["chunk_iterations"] == 30000
            assert mcase["threads"][1]["chunk_iterations"] == 120000
            verify_case(matched, mcase)
            swept = load(run([*sme, "--case", "hybrid-self-elect", "--sme-inner", "10000", "--neon-inner", "40000"]))
            scase, = swept["results"]
            assert scase["threads"][0]["sme_chunk_iterations"] == 10000
            assert scase["threads"][0]["neon_chunk_iterations"] == 40000
            verify_case(swept, scase)
        if ncpu >= 5:
            tier0 = p0 if 0 < p0 < ncpu else ncpu
            tier1 = ncpu - tier0
            for case_id, k, t0_qos, t1_qos, diag in (
                ("hybrid-qos-in-df-2", 2, "user-initiated", "default", False),
                ("hybrid-qos-in-df-3", 3, "user-initiated", "default", True),
                ("hybrid-qos-ui-df-4", 4, "user-interactive", "default", False),
                ("hybrid-qos-in-ut-3", 3, "user-initiated", "utility", False),
                (f"hybrid-qos-in-df-{ncpu - 1}", ncpu - 1, "user-initiated", "default", False),
            ):
                cmd = [*sme, "--case", case_id]
                if diag:
                    cmd.append("--diagnose-placement")
                qdoc = load(run(cmd))
                if diag:
                    verify_placement(qdoc)
                qcase, = qdoc["results"]
                verify_case(qdoc, qcase)
                assert qcase["n_threads"] == ncpu
                assert qcase["sme_flops"] > 0 and qcase["neon_flops"] > 0
                assert [t["mode"] for t in qcase["threads"]] == ["sme"] * k + ["neon"] * (ncpu - k)
                t1_sme = min(k - 1, tier1)
                t0_sme = k - t1_sme
                t0_neon = tier0 - t0_sme
                t1_neon = tier1 - t1_sme
                expected_qos = [t0_qos] * t0_sme + [t1_qos] * t1_sme + [t0_qos] * t0_neon + [t1_qos] * t1_neon
                assert [t["qos"] for t in qcase["threads"]] == expected_qos, (case_id, qcase["threads"])
            for forced_p0 in (0, ncpu):
                fb_doc = load(run([injected, "--fp32", "--json", "--quick", "--case", "hybrid-qos-in-df-3"], p0=forced_p0))
                fb_case, = fb_doc["results"]
                verify_case(fb_doc, fb_case)
                assert [t["mode"] for t in fb_case["threads"]] == ["sme"] * 3 + ["neon"] * (ncpu - 3)
                assert [t["qos"] for t in fb_case["threads"]] == ["user-initiated"] * ncpu
                if normal["cpu_brand"] == "Apple M5 Pro":
                    fb_se = load(run([injected, "--fp32", "--json", "--quick", "--case", "hybrid-self-elect-qos"], p0=forced_p0))
                    fb_se_case, = fb_se["results"]
                    verify_case(fb_se, fb_se_case)
                    assert [t["qos"] for t in fb_se_case["threads"]] == ["user-interactive"] * ncpu
        if ncpu >= 6:
            mixed5 = load(run([*sme, "--case", "hybrid-sme-5"]))
            verify_case(mixed5, mixed5["results"][0])
        if normal["feat_sme_f64f64"]:
            sme64 = load(run([production, "--json", "--quick", "--case", "sme-ui-1", "--diagnose-placement"]))
            verify_placement(sme64)

    # Unit tests for scripts/collect_qos_tiers.py helpers (runs on all Apple Silicon Macs)
    scripts_dir = str(Path(__file__).resolve().parent.parent / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import collect_qos_tiers as qos_mod

    assert qos_mod.expected_thread_layout("hybrid-qos-in-df-3", 18, 6) == (
        [("sme", "user-initiated")] * 1
        + [("sme", "default")] * 2
        + [("neon", "user-initiated")] * 5
        + [("neon", "default")] * 10
    )
    assert qos_mod.expected_thread_layout("hybrid-qos-in-df-14", 18, 6) == (
        [("sme", "user-initiated")] * 2
        + [("sme", "default")] * 12
        + [("neon", "user-initiated")] * 4
    )
    assert qos_mod.expected_thread_layout("hybrid-qos-in-df-3", 8, 0) == (
        [("sme", "user-initiated")] * 3 + [("neon", "user-initiated")] * 5
    )
    assert qos_mod.expected_thread_layout("hybrid-self-elect-qos", 18, 6) == (
        [("self-elect", "user-interactive")] * 6 + [("self-elect", "default")] * 12
    )
    pred3 = qos_mod.analytical_placement_prediction("hybrid-qos-in-df-3")
    pred4 = qos_mod.analytical_placement_prediction("hybrid-qos-in-df-4")
    assert math.isclose(pred3["m_cluster_occ_pct"], 100.0 * 17 / 22, rel_tol=1e-9)
    assert math.isclose(pred3["all_3_clusters_pct"], 100.0 * 6 / 11, rel_tol=1e-9)
    assert math.isclose(pred4["m_cluster_occ_pct"], 100.0 * 10 / 11, rel_tol=1e-9)
    assert math.isclose(pred4["all_3_clusters_pct"], 100.0 * 9 / 11, rel_tol=1e-9)
    synth_row = {
        "window_ns": 250_000_000, "total_gflops": 1500.0, "sme_gflops": 700.0, "neon_gflops": 800.0,
        "placement": {
            "bucket_count": 4,
            "workers": [
                {"index": 0, "samples": [{"bucket": 0, "cluster": 2}, {"bucket": 1, "cluster": 2}, {"bucket": 2, "cluster": 2}]},
                {"index": 1, "samples": [{"bucket": 0, "cluster": 0}, {"bucket": 1, "cluster": 0}, {"bucket": 2, "cluster": 1}]},
                {"index": 2, "samples": [{"bucket": 0, "cluster": 1}, {"bucket": 1, "cluster": 0}, {"bucket": 2, "cluster": 1}]},
            ],
        },
    }
    pl = qos_mod.analyze_placement_run(synth_row, p_cluster=2, m0_cluster=0, m1_cluster=1)
    assert pl["p_buckets"] == 3 and pl["m0_buckets"] == 2 and pl["m1_buckets"] == 2
    assert pl["both_m_buckets"] == 1 and pl["all3_buckets"] == 1
    assert pl["observed_cluster_changes"] == 3 and pl["hist"] == {0: 1, 2: 2, 3: 1}, pl
    print("CLI, clean-build JSON, accounting, readiness, and failure-path tests passed")


if __name__ == "__main__":
    main()
