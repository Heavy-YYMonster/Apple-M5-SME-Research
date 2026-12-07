#!/usr/bin/env python3
"""Automated unit & end-to-end contract tests for P0-1, P0-2, and P0-3 scripts."""

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import bench_real_dgemm_runtime as dgemm_mod
import collect_chunk_controls as chunk_mod
import collect_sustained_power as sust_mod


def test_sustained_power_collector(controls_bin):
    # 1. Pure helper unit tests
    assert sust_mod.parse_case_spec("self-elect", 18) == ["--self-elect", "--n", "18"]
    assert sust_mod.parse_case_spec("static-4+14", 18) == ["--n-sme", "4", "--n-neon", "14"]
    for bad in ("static-10+10", "static-0+0", "bogus"):
        try:
            sust_mod.parse_case_spec(bad, 18)
            raise AssertionError(f"expected ValueError for {bad}")
        except ValueError:
            pass

    ts = [{"sec": s, "total_gflops": 1600.0 - s * 1.0} for s in range(1, 11)]
    ts_sum = sust_mod.summarize_timeseries(ts)
    assert ts_sum["seconds"] == 10
    assert math.isclose(ts_sum["first_5s_gflops"], 1597.0)
    assert math.isclose(ts_sum["last_5s_gflops"], 1592.0)
    assert ts_sum["drift_pct"] < 0

    synth_records = [
        {
            "precision": "FP64", "case_id": "self-elect", "round": r,
            "result": {"total_gflops": 1600.0 + r * 5.0, "sme_gflops": 970.0, "neon_gflops": 630.0 + r * 5.0},
            "timeseries_summary": {"first_5s_gflops": 1610.0, "last_5s_gflops": 1595.0, "steady_gflops": 1602.0, "drift_pct": -0.93},
            "power": {"soc_w": 80.0 + r, "smc_w": 85.0 + r, "gflops_per_soc_w": (1600.0 + r * 5.0) / (80.0 + r),
                      "super_mhz": 3950.0, "performance_mhz": 3250.0},
            "power_trajectory": {"thermal_states": {"Nominal": 58}},
        }
        for r in (1, 2, 3)
    ]
    agg = sust_mod.summarize_sustained_records(synth_records)
    se = agg["FP64"]["self-elect"]
    assert se["runs"] == 3
    assert math.isclose(se["overall_gflops"]["median"], 1610.0)
    assert se["power"]["runs_with_power"] == 3
    assert se["power"]["thermal_states"] == {"Nominal": 174}

    # 2. End-to-end live run (NEON-only static-0+2, works on any Apple Silicon Mac) + --resume check
    with tempfile.TemporaryDirectory(prefix="p0-sust-") as tmp:
        out_dir = Path(tmp) / "run1"
        cmd = [
            sys.executable, str(ROOT / "scripts/collect_sustained_power.py"),
            "--binary", str(controls_bin),
            "--out-dir", str(out_dir),
            "--cases", "static-0+2",
            "--precisions", "FP64",
            "--rounds", "2",
            "--seconds", "1",
            "--warmup-ms", "30",
            "--cooldown", "0",
            "--neon-inner", "50000",
            "--no-quiet-gate",
            "--allow-non-m5",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        assert proc.returncode == 0, proc.stderr + proc.stdout
        summary = json.loads((out_dir / "summary.json").read_text())
        assert summary["total_records"] == 2
        st = summary["by_precision"]["FP64"]["static-0+2"]
        assert st["runs"] == 2 and st["overall_gflops"]["median"] > 0

        # Resume should skip both completed trials and keep total_records == 2
        proc2 = subprocess.run([*cmd, "--resume"], capture_output=True, text=True, timeout=30)
        assert proc2.returncode == 0, proc2.stderr + proc2.stdout
        assert "skip completed" in proc2.stdout
        summary2 = json.loads((out_dir / "summary.json").read_text())
        assert summary2["total_records"] == 2


def test_chunk_controls_collector(bench_bin):
    assert chunk_mod.parse_sweep_pairs("5000:20000,30000:120000") == ((5000, 20000), (30000, 120000))
    for bad in ("", "5000", "0:20000", "5000:-1"):
        try:
            chunk_mod.parse_sweep_pairs(bad)
            raise AssertionError(f"expected ValueError for {bad}")
        except ValueError:
            pass

    # Live non-SME execution through run_bench_once validating --neon-inner accounting
    argv, doc = chunk_mod.run_bench_once(
        bench_bin, "FP64", "neon-ui-1", sme_inner=30000, neon_inner=40000, diagnose=False, quick=True
    )
    assert "--neon-inner" in argv and doc["results"][0]["threads"][0]["chunk_iterations"] == 40000

    # Synthetic self-elect validation + placement histogram + sweep summary
    lanes = 8
    sme_per_iter = 8 * 2 * lanes * lanes
    neon_per_iter = 20 * 4
    sme_inner, neon_inner = 10000, 40000
    s_flops = 5 * sme_inner * sme_per_iter
    n_flops = 10 * neon_inner * neon_per_iter
    win_ns = 250_000_000
    synth_doc = {
        "dtype": "FP64",
        "svl_bytes": 64,
        "neon_accumulators": 20,
        "coordinator_rt_policy_status": 0,
        "coordinator_rt_policy_applied": True,
        "results": [{
            "case_id": "hybrid-self-elect",
            "window_ns": win_ns,
            "sme_flops": s_flops,
            "neon_flops": n_flops,
            "total_flops": s_flops + n_flops,
            "sme_gflops": s_flops / win_ns,
            "neon_gflops": n_flops / win_ns,
            "total_gflops": (s_flops + n_flops) / win_ns,
            "threads": [{
                "index": 0, "mode": "self-elect", "qos": "user-interactive",
                "sme_chunk_iterations": sme_inner, "neon_chunk_iterations": neon_inner,
                "sme_chunks": 5, "neon_chunks": 10, "migration_releases": 2,
                "chunks": 15, "flops": s_flops + n_flops, "gflops": (s_flops + n_flops) / win_ns,
            }],
            "placement": {
                "bucket_count": 4,
                "workers": [
                    {"index": 0, "samples": [{"bucket": 0, "cluster": 0}, {"bucket": 1, "cluster": 0}]},
                    {"index": 1, "samples": [{"bucket": 0, "cluster": 1}, {"bucket": 1, "cluster": 1}]},
                    {"index": 2, "samples": [{"bucket": 0, "cluster": 2}]},
                ],
            },
        }],
    }
    row = chunk_mod.validate_case_result(synth_doc, "FP64", "hybrid-self-elect", sme_inner, neon_inner, diagnose=True)
    hist = chunk_mod.placement_bucket_histogram(row)
    assert hist[3] == 1 and hist[2] == 1 and hist[0] == 2, hist

    tp_rec = {"precision": "FP64", "sme_inner": sme_inner, "neon_inner": neon_inner, "result": synth_doc}
    sw = chunk_mod.summarize_sweep_records([tp_rec], [tp_rec])
    cell = sw["FP64"]["10000/40000"]
    assert cell["throughput"]["migration_releases_median"] == 2
    assert math.isclose(cell["placement"]["three_clusters_pct"], 25.0)


def test_dgemm_multiround(dgemm_lib):
    import ctypes

    # 0. Verify compiled libhybrid_dgemm.dylib exports and availability probe
    lib = ctypes.CDLL(str(dgemm_lib))
    lib.hybrid_dgemm_available.restype = ctypes.c_int
    avail = lib.hybrid_dgemm_available()
    has_sme = subprocess.run(["sysctl", "-n", "hw.optional.arm.FEAT_SME"],
                             capture_output=True, text=True).stdout.strip() == "1"
    has_f64 = subprocess.run(["sysctl", "-n", "hw.optional.arm.FEAT_SME_F64F64"],
                             capture_output=True, text=True).stdout.strip() == "1"
    assert avail == (1 if (has_sme and has_f64) else 0), (avail, has_sme, has_f64)

    # 1. Pure aggregation & paired comparison test (including Round 2 modes)
    assert set(("static", "static_4_14", "static_qos", "sme3_neon0", "d1", "d2", "accelerate", "openblas")) <= set(dgemm_mod.MODES)
    assert dgemm_mod.DEFAULT_MODES == ("static", "d1", "d2", "accelerate", "openblas")
    status_size = 64  # must match sizeof(hybrid_dgemm_status_t) in src/hybrid_dgemm_internal.h
    assert ctypes.sizeof(dgemm_mod._HybridDgemmStatus) == status_size

    def _valid_status(mode):
        exp = dgemm_mod.EXPECTED_ACTIVE_MODE[mode]
        return {
            "active_mode": exp,
            "requested_mode": exp,
            "sme_threads": 3,
            "neon_threads": 15,
            "detected_clusters": 3 if mode in ("d1", "d2") else 0,
            "placement_failed": False,
            "qos_set_failures": 0,
            "tier0_qos": "user-interactive",
            "tier1_qos": "default",
            "active_sme_count": 3,
        }

    recs = []
    for rnd in range(1, 6):
        recs.append({
            "mode": "static", "round": rnd, "gflops": 1000.0 + rnd * 2.0,
            "fraction_err_elem_max": 5e-17,
            "runtime_status": _valid_status("static"), "status_valid": True, "status_error": None,
            "power": {"soc_w": 80.0, "smc_w": 84.0, "gflops_per_soc_w": (1000.0 + rnd * 2.0) / 80.0,
                      "super_mhz": 4000.0, "performance_mhz": 3200.0},
        })
        recs.append({
            "mode": "static_4_14", "round": rnd, "gflops": 1010.0 + rnd * 2.0,
            "fraction_err_elem_max": 5e-17,
            "runtime_status": _valid_status("static_4_14"), "status_valid": True, "status_error": None,
            "power": {"soc_w": 81.0, "smc_w": 85.0, "gflops_per_soc_w": (1010.0 + rnd * 2.0) / 81.0,
                      "super_mhz": 4000.0, "performance_mhz": 3200.0},
        })
        recs.append({
            "mode": "static_qos", "round": rnd, "gflops": 1020.0 + rnd * 2.0,
            "fraction_err_elem_max": 5e-17,
            "runtime_status": _valid_status("static_qos"), "status_valid": True, "status_error": None,
            "power": {"soc_w": 79.0, "smc_w": 83.0, "gflops_per_soc_w": (1020.0 + rnd * 2.0) / 79.0,
                      "super_mhz": 3990.0, "performance_mhz": 3210.0},
        })
        recs.append({
            "mode": "sme3_neon0", "round": rnd, "gflops": 775.0,
            "fraction_err_elem_max": 5e-17,
            "runtime_status": _valid_status("sme3_neon0"), "status_valid": True, "status_error": None,
            "power": {"soc_w": 33.5, "smc_w": 36.0, "gflops_per_soc_w": 775.0 / 33.5,
                      "super_mhz": 4608.0, "performance_mhz": 4380.0},
        })
        recs.append({
            "mode": "d2", "round": rnd, "gflops": 1030.0 + rnd * 2.0,
            "fraction_err_elem_max": 6e-17,
            "runtime_status": _valid_status("d2"), "status_valid": True, "status_error": None,
            "power": {"soc_w": 78.0, "smc_w": 82.0, "gflops_per_soc_w": (1030.0 + rnd * 2.0) / 78.0,
                      "super_mhz": 3980.0, "performance_mhz": 3210.0},
        })
        recs.append({
            "mode": "accelerate", "round": rnd, "gflops": 600.0,
            "fraction_err_elem_max": 4e-17,
            "runtime_status": None, "status_valid": True, "status_error": None,
            "power": {"soc_w": 28.0, "smc_w": 31.0, "gflops_per_soc_w": 600.0 / 28.0,
                      "super_mhz": 4100.0, "performance_mhz": 3400.0},
        })
    s = dgemm_mod.summarize_dgemm_records(recs)
    assert s["rejected_samples"] == []
    assert s["modes"]["static"]["runs"] == 5
    assert s["modes"]["static_4_14"]["runs"] == 5
    assert s["modes"]["static_qos"]["runs"] == 5
    assert s["modes"]["sme3_neon0"]["runs"] == 5
    assert math.isclose(s["modes"]["d2"]["gflops"]["median"], 1036.0)
    assert s["comparisons"]["d2_vs_static"]["paired_rounds"] == 5
    assert s["comparisons"]["d2_vs_static"]["median_diff_pct"] > 2.5
    assert s["comparisons"]["static_qos_vs_static_4_14"]["paired_rounds"] == 5
    assert s["comparisons"]["d2_vs_static_qos"]["paired_rounds"] == 5
    assert math.isclose(s["comparisons"]["d2_vs_accelerate_ratio"], 1036.0 / 600.0)
    assert math.isclose(s["comparisons"]["static_qos_vs_accelerate_ratio"], 1026.0 / 600.0)
    assert math.isclose(s["comparisons"]["sme3_neon0_vs_accelerate_ratio"], 775.0 / 600.0)

    # 1b. Pure unit tests of runtime_status validation & summary exclusion
    bad_recs = [
        {"mode": "static", "round": 1, "gflops": 1000.0, "runtime_status": _valid_status("static")},
        {"mode": "d2", "round": 1, "gflops": 1000.0, "runtime_status": {**_valid_status("d2"), "placement_failed": True}},
        {"mode": "d2", "round": 2, "gflops": 1000.0, "runtime_status": {**_valid_status("d2"), "placement_failed": None}},
        {"mode": "d1", "round": 1, "gflops": 1000.0, "runtime_status": {**_valid_status("d1"), "active_mode": "static_qos"}},
        {"mode": "static_qos", "round": 1, "gflops": 1000.0, "runtime_status": {**_valid_status("static_qos"), "qos_set_failures": 2}},
        {"mode": "static_qos", "round": 2, "gflops": 1000.0, "runtime_status": {**_valid_status("static_qos"), "tier0_qos": "default", "tier1_qos": "user-interactive"}},
    ]
    bad_s = dgemm_mod.summarize_dgemm_records(bad_recs)
    assert list(bad_s["modes"].keys()) == ["static"]
    assert bad_s["comparisons"] == {}
    assert len(bad_s["rejected_samples"]) == len(bad_recs) - 1

    # 2. End-to-end subprocess tests with tiny compiled mock dylibs.
    #    If numpy is not installed in the system Python, inject a minimal stdlib
    #    column-major numpy shim into a temp PYTHONPATH so mock-dylib tests still execute.
    assert dgemm_mod.MODES["openblas"] == ("openblas", {"OPENBLAS_CORETYPE": "VORTEX"})
    try:
        import numpy  # noqa: F401
        has_real_numpy = True
    except ImportError:
        has_real_numpy = False

    with tempfile.TemporaryDirectory(prefix="p0-dgemm-") as tmp:
        tmp_path = Path(tmp)
        sub_env = dict(os.environ)
        if not has_real_numpy:
            shim_dir = tmp_path / "np_shim"
            shim_dir.mkdir()
            (shim_dir / "numpy.py").write_text(
                "import ctypes, random as _random\n"
                "float64 = float\n"
                "class _CtypesView:\n"
                "    def __init__(self, buf): self.data = ctypes.addressof(buf)\n"
                "class _Arr:\n"
                "    def __init__(self, rows, cols, data=None):\n"
                "        self._rows, self._cols = rows, cols\n"
                "        self._buf = (ctypes.c_double * (rows * cols))()\n"
                "        if data is not None:\n"
                "            for idx, val in enumerate(data): self._buf[idx] = val\n"
                "        self.ctypes = _CtypesView(self._buf)\n"
                "    @property\n"
                "    def T(self):\n"
                "        # C-major (r, c) stored as [r * cols + c] transposed to F-major (cols, r)\n"
                "        # has identical linear memory order: element (i, p) at [p * cols + i].\n"
                "        return _Arr(self._cols, self._rows, self._buf)\n"
                "    def __sub__(self, scalar):\n"
                "        return _Arr(self._rows, self._cols, (v - scalar for v in self._buf))\n"
                "    def fill(self, val):\n"
                "        for idx in range(len(self._buf)): self._buf[idx] = val\n"
                "    def __getitem__(self, key):\n"
                "        r, c = key\n"
                "        return self._buf[r + c * self._rows]\n"
                "class _Rng:\n"
                "    def __init__(self, seed): self._r = _random.Random(seed)\n"
                "    def random(self, shape):\n"
                "        r, c = shape\n"
                "        return _Arr(r, c, (self._r.random() for _ in range(r * c)))\n"
                "    def choice(self, n, size, replace=False):\n"
                "        return self._r.sample(range(n), size)\n"
                "class random:\n"
                "    @staticmethod\n"
                "    def default_rng(seed): return _Rng(seed)\n"
                "def empty(shape, dtype=float64, order='F'):\n"
                "    return _Arr(shape[0], shape[1])\n",
                encoding="utf-8",
            )
            old_pp = sub_env.get("PYTHONPATH", "")
            sub_env["PYTHONPATH"] = f"{shim_dir}{os.pathsep}{old_pp}" if old_pp else str(shim_dir)

        common_ref_c = (
            "#include <stddef.h>\n"
            "#include <stdint.h>\n"
            "#include <stdlib.h>\n"
            "#include <string.h>\n"
            "static int ref_dgemm(int order, int ta, int tb, int m, int n, int k,\n"
            "                     double alpha, const double *a, int lda,\n"
            "                     const double *b, int ldb, double beta, double *c, int ldc) {\n"
            "    (void)order; (void)ta; (void)tb;\n"
            "    for (int j = 0; j < n; ++j) {\n"
            "        for (int i = 0; i < m; ++i) {\n"
            "            double sum = 0.0;\n"
            "            for (int p = 0; p < k; ++p) sum += a[i + p * lda] * b[p + j * ldb];\n"
            "            c[i + j * ldc] = alpha * sum + beta * c[i + j * ldc];\n"
            "        }\n"
            "    }\n"
            "    return 0;\n"
            "}\n"
            "int hybrid_dgemm(int o, int ta, int tb, int m, int n, int k,\n"
            "    double al, const double *a, int lda, const double *b, int ldb, double be, double *c, int ldc) {\n"
            "    return ref_dgemm(o, ta, tb, m, n, k, al, a, lda, b, ldb, be, c, ldc);\n"
            "}\n"
            "void cblas_dgemm(int o, int ta, int tb, int m, int n, int k,\n"
            "    double al, const double *a, int lda, const double *b, int ldb, double be, double *c, int ldc) {\n"
            "    (void)ref_dgemm(o, ta, tb, m, n, k, al, a, lda, b, ldb, be, c, ldc);\n"
            "}\n"
            "void scipy_cblas_dgemm(int o, int ta, int tb, int m, int n, int k,\n"
            "    double al, const double *a, int lda, const double *b, int ldb, double be, double *c, int ldc) {\n"
            "    const char *ct = getenv(\"OPENBLAS_CORETYPE\");\n"
            "    if (!ct || strcmp(ct, \"VORTEX\") != 0) abort();\n"
            "    (void)ref_dgemm(o, ta, tb, m, n, k, al, a, lda, b, ldb, be, c, ldc);\n"
            "}\n"
        )
        # Mock hybrid_dgemm_status_t, generated from the ctypes layout the runner reads.
        c_types = {ctypes.c_int32: "int32_t", ctypes.c_uint32: "uint32_t", ctypes.c_uint64: "uint64_t"}
        status_fields = "".join(
            f"    char {name}[{ctype._length_}];\n" if hasattr(ctype, "_length_")
            else f"    {c_types[ctype]} {name};\n"
            for name, ctype in dgemm_mod._HybridDgemmStatus._fields_
        )
        status_struct_c = (
            "typedef struct {\n" + status_fields + "} status_t;\n"
            f"_Static_assert(sizeof(status_t) == {status_size}, \"status_t size mismatch\");\n"
        )

        # 2a. Valid mock dylib reporting exact requested/active mode per env vars
        c_src = tmp_path / "mock_hybrid_dgemm.c"
        dylib = tmp_path / "libmock_hybrid_dgemm.dylib"
        c_src.write_text(
            common_ref_c + status_struct_c +
            "int hybrid_dgemm_runtime_status(status_t *out) {\n"
            "    memset(out, 0, sizeof(*out));\n"
            "    const char *sq = getenv(\"HYBRID_SME_STATIC_QOS\");\n"
            "    const char *dc = getenv(\"HYBRID_SME_DYNAMIC_CLUSTER\");\n"
            "    const char *sc = getenv(\"HYBRID_SME_CLUSTER_SCHEDULE\");\n"
            "    const char *m = \"static\";\n"
            "    if (sq && strcmp(sq, \"1\") == 0) m = \"static_qos\";\n"
            "    else if (dc && strcmp(dc, \"1\") == 0) m = (sc && strcmp(sc, \"per-tile\") == 0) ? \"per-tile\" : \"sticky\";\n"
            "    memcpy(out->active_mode, m, strlen(m) + 1);\n"
            "    memcpy(out->requested_mode, m, strlen(m) + 1);\n"
            "    out->sme_threads = 3; out->neon_threads = 15; out->active_sme_count = 3;\n"
            "    out->detected_clusters = (dc && strcmp(dc, \"1\") == 0) ? 3 : 0;\n"
            "    out->tier0_qos = 0x21; out->tier1_qos = 0x15;\n"
            "    return 1;\n"
            "}\n",
            encoding="utf-8",
        )
        subprocess.run(["clang", "-O2", "-shared", "-fPIC", str(c_src), "-o", str(dylib)], check=True)
        out_json = tmp_path / "dgemm_out.json"
        prog_jsonl = tmp_path / "dgemm_prog.jsonl"
        modes_2a = [
            "static", "static_qos",
            "d1", "d2", "accelerate", "openblas",
        ]
        proc = subprocess.run([
            sys.executable, str(ROOT / "scripts/bench_real_dgemm_runtime.py"),
            "--dgemm-lib", str(dylib), "--accelerate-lib", str(dylib), "--openblas-lib", str(dylib),
            "--modes", ",".join(modes_2a),
            "--shape", "8", "8", "8",
            "--duration", "0.01",
            "--rounds", "2", "--cooldown", "0", "--randomize",
            "--out", str(out_json), "--progress-jsonl", str(prog_jsonl),
        ], capture_output=True, text=True, timeout=30, env=sub_env)
        assert proc.returncode == 0, proc.stderr + proc.stdout
        doc = json.loads(proc.stdout)
        assert doc == json.loads(out_json.read_text())
        assert len(doc["dgemm"]) == 2 * len(modes_2a)
        assert len(prog_jsonl.read_text().splitlines()) == 2 * len(modes_2a)
        assert doc["protocol"]["rounds"] == 2 and doc["protocol"]["randomize"] is True
        assert doc["summary"]["rejected_samples"] == []
        assert doc["summary"]["modes"]["static_qos"]["runs"] == 2
        assert doc["summary"]["modes"]["d1"]["runs"] == 2
        assert doc["summary"]["modes"]["d2"]["runs"] == 2
        assert doc["summary"]["modes"]["openblas"]["runs"] == 2
        assert doc["summary"]["comparisons"]["d1_vs_static"]["paired_rounds"] == 2
        assert doc["summary"]["comparisons"]["d2_vs_static"]["paired_rounds"] == 2
        assert all(r["status_valid"] is True for r in doc["dgemm"])

        # 2b. Counterexample (a): mock dylib MISSING hybrid_dgemm_runtime_status symbol
        c_nosym = tmp_path / "mock_no_status.c"
        dylib_nosym = tmp_path / "libmock_no_status.dylib"
        c_nosym.write_text(common_ref_c, encoding="utf-8")
        subprocess.run(["clang", "-O2", "-shared", "-fPIC", str(c_nosym), "-o", str(dylib_nosym)], check=True)
        proc_nosym = subprocess.run([
            sys.executable, str(ROOT / "scripts/bench_real_dgemm_runtime.py"),
            "--dgemm-lib", str(dylib_nosym),
            "--modes", "static,d2",
            "--shape", "8", "8", "8",
            "--duration", "0.01",
            "--rounds", "1",
        ], capture_output=True, text=True, timeout=30, env=sub_env)
        assert proc_nosym.returncode != 0, "expected non-zero exit when runtime_status symbol is missing"
        doc_nosym = json.loads(proc_nosym.stdout)
        assert all(r["runtime_status"] is None and r["status_valid"] is False for r in doc_nosym["dgemm"])
        assert "d2" not in doc_nosym["summary"]["modes"]
        assert "d2_vs_static" not in doc_nosym["summary"]["comparisons"]
        assert len(doc_nosym["summary"]["rejected_samples"]) == 2

        # 2c. Counterexample (b): mock dylib returning active_mode="static" when static_qos is requested
        c_static = tmp_path / "mock_always_static.c"
        dylib_static = tmp_path / "libmock_always_static.dylib"
        c_static.write_text(
            common_ref_c + status_struct_c +
            "int hybrid_dgemm_runtime_status(status_t *out) {\n"
            "    memset(out, 0, sizeof(*out));\n"
            "    memcpy(out->active_mode, \"static\", 7);\n"
            "    memcpy(out->requested_mode, \"static\", 7);\n"
            "    out->sme_threads = 6; out->neon_threads = 12; out->active_sme_count = 6;\n"
            "    out->tier0_qos = 0x21; out->tier1_qos = 0x21;\n"
            "    return 1;\n"
            "}\n",
            encoding="utf-8",
        )
        subprocess.run(["clang", "-O2", "-shared", "-fPIC", str(c_static), "-o", str(dylib_static)], check=True)
        proc_static = subprocess.run([
            sys.executable, str(ROOT / "scripts/bench_real_dgemm_runtime.py"),
            "--dgemm-lib", str(dylib_static),
            "--modes", "static,static_qos",
            "--shape", "8", "8", "8",
            "--duration", "0.01",
            "--rounds", "1",
        ], capture_output=True, text=True, timeout=30, env=sub_env)
        assert proc_static.returncode != 0, "expected non-zero exit when static_qos reports active_mode=static"
        doc_static = json.loads(proc_static.stdout)
        by_mode_s = {r["mode"]: r for r in doc_static["dgemm"]}
        assert by_mode_s["static"]["status_valid"] is True
        assert by_mode_s["static_qos"]["status_valid"] is False
        assert by_mode_s["static_qos"]["runtime_status"]["active_mode"] == "static"
        assert "static" in doc_static["summary"]["modes"]
        assert "static_qos" not in doc_static["summary"]["modes"]
        assert "static_qos_vs_static" not in doc_static["summary"]["comparisons"]
        assert len(doc_static["summary"]["rejected_samples"]) == 1

        # 2d. Fallback rejection: fallback statuses (e.g. d2 placement_failed) must be rejected
        c_fb = tmp_path / "mock_fallback.c"
        dylib_fb = tmp_path / "libmock_fallback.dylib"
        c_fb.write_text(
            common_ref_c + status_struct_c +
            "int hybrid_dgemm_runtime_status(status_t *out) {\n"
            "    memset(out, 0, sizeof(*out));\n"
            "    const char *dc = getenv(\"HYBRID_SME_DYNAMIC_CLUSTER\");\n"
            "    if (dc && strcmp(dc, \"1\") == 0) {\n"
            "        memcpy(out->active_mode, \"static_qos\", 11);\n"
            "        memcpy(out->requested_mode, \"sticky\", 7);\n"
            "        out->placement_failed = 1;\n"
            "    } else {\n"
            "        memcpy(out->active_mode, \"static\", 7);\n"
            "        memcpy(out->requested_mode, \"static\", 7);\n"
            "    }\n"
            "    out->sme_threads = 3; out->neon_threads = 15; out->active_sme_count = 3;\n"
            "    return 1;\n"
            "}\n",
            encoding="utf-8",
        )
        subprocess.run(["clang", "-O2", "-shared", "-fPIC", str(c_fb), "-o", str(dylib_fb)], check=True)
        fb_modes = [
            "static",
            "d2",
        ]
        proc_fb = subprocess.run([
            sys.executable, str(ROOT / "scripts/bench_real_dgemm_runtime.py"),
            "--dgemm-lib", str(dylib_fb),
            "--modes", ",".join(fb_modes),
            "--shape", "8", "8", "8",
            "--duration", "0.01",
            "--rounds", "1",
        ], capture_output=True, text=True, timeout=30, env=sub_env)
        assert proc_fb.returncode != 0, "expected non-zero exit on a fallback status"
        doc_fb = json.loads(proc_fb.stdout)
        assert list(doc_fb["summary"]["modes"].keys()) == ["static"]
        assert doc_fb["summary"]["comparisons"] == {}
        assert len(doc_fb["summary"]["rejected_samples"]) == len(fb_modes) - 1

    # 3. If running on SME FP64 hardware, also test the real libhybrid_dgemm.dylib on a 64x64x64 exact oracle
    if avail == 1 and has_real_numpy:
        modes_3 = [
            "static", "static_qos",
            "d1", "d2", "accelerate",
        ]
        proc = subprocess.run([
            sys.executable, str(ROOT / "scripts/bench_real_dgemm_runtime.py"),
            "--dgemm-lib", str(dgemm_lib),
            "--modes", ",".join(modes_3),
            "--shape", "64", "64", "64",
            "--duration", "0.02",
            "--rounds", "1",
        ], capture_output=True, text=True, timeout=30)
        assert proc.returncode == 0, proc.stderr + proc.stdout
        real_doc = json.loads(proc.stdout)
        assert len(real_doc["dgemm"]) == len(modes_3)
        assert all(row["fraction_err_elem_max"] < 1e-15 for row in real_doc["dgemm"])
        assert all(row["status_valid"] is True for row in real_doc["dgemm"])
        by_m = {row["mode"]: row for row in real_doc["dgemm"]}
        assert by_m["static_qos"]["runtime_status"]["tier0_qos"] == "user-interactive"
        assert by_m["d2"]["runtime_status"]["tier0_qos"] == "user-interactive"


def main():
    if len(sys.argv) == 4:
        bench_bin, controls_bin, dgemm_lib = map(Path, sys.argv[1:])
    else:
        bench_bin = ROOT / "build/bench_m5_sme_clusters"
        controls_bin = ROOT / "build/bench_m5_controls"
        dgemm_lib = ROOT / "build/libhybrid_dgemm.dylib"
    test_sustained_power_collector(controls_bin)
    test_chunk_controls_collector(bench_bin)
    test_dgemm_multiround(dgemm_lib)
    print("P0-1, P0-2, and P0-3 collector/runner unit and end-to-end tests passed")


if __name__ == "__main__":
    main()
