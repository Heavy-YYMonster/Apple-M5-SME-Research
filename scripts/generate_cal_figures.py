#!/usr/bin/env python3
"""Render the paper's vector PDF figures (Figs. 1-3) directly from the verified
M5 Pro archives. Only the figure files below are written.

Outputs:
  - doc/figures/cal_fig1_topology.pdf
  - doc/figures/cal_fig2_scaling_placement.pdf
  - doc/figures/cal_fig3_hybrid_selfelect.pdf
"""

import argparse
import gzip
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_stats import analyze_controls, analyze_primary  # noqa: E402
from summarize_m5 import SME_BAND_THRESHOLDS  # noqa: E402

DEFAULT_EVIDENCE = ROOT / "results" / "m5-pro-20261129"
DEFAULT_CONTROLS = ROOT / "results" / "m5-pro-controls-20261129"
DEFAULT_DEFAULT_QOS = ROOT / "results" / "m5-pro-default-qos-20261205-r2"
DEFAULT_SME_SCALING = ROOT / "results" / "m5-pro-sme-scaling-20261202"
DEFAULT_SELF_ELECT = ROOT / "results" / "m5-pro-self-elect-20261201"
FIG_DIR = ROOT / "doc" / "figures"
RENDERER_SRC = ROOT / "scripts" / "render_cal_figures.m"
MPL_RENDERER = ROOT / "scripts" / "render_cal_figures_mpl.py"


def p_occ_theory(k: int) -> float:
    return 1.0 - math.comb(12, k) / math.comb(18, k)


def load_accepted_throughput(directory: Path):
    gz_path = directory / "throughput.jsonl.gz"
    raw_path = directory / "throughput.jsonl"
    if gz_path.exists():
        opener = lambda: gzip.open(gz_path, "rt", encoding="utf-8")
    else:
        opener = lambda: raw_path.open("rt", encoding="utf-8")
    with opener() as fh:
        return [r for line in fh if not (r := json.loads(line)).get("rejected")]


def build_figure_spec(evidence_dir: Path, controls_dir: Path, sme_scaling_dir=None, self_elect_dir=None,
                      default_qos_dir=DEFAULT_DEFAULT_QOS):
    stats_cache = controls_dir / "stats_summary.json"
    if stats_cache.exists():
        cached = json.loads(stats_cache.read_text(encoding="utf-8"))
        stats = cached
    else:
        stats = analyze_primary(evidence_dir)
    summary = json.loads((evidence_dir / "summary.json").read_text(encoding="utf-8"))
    tp = summary["throughput"]

    sme_dir = sme_scaling_dir if (sme_scaling_dir is not None and sme_scaling_dir.exists()) else evidence_dir
    sme_summary = json.loads((sme_dir / "summary.json").read_text(encoding="utf-8"))
    sme_tp = sme_summary["throughput"]
    tp_acc = load_accepted_throughput(sme_dir)
    ev_acc = tp_acc if sme_dir == evidence_dir else load_accepted_throughput(evidence_dir)

    fig1 = {}
    mode_counts = {"FP64": {}, "FP32": {}}
    for prec in ("FP64", "FP32"):
        ll = stats["light_load"][prec]
        thr12, thr23 = SME_BAND_THRESHOLDS[prec]
        sme_list, neon_list = [], []
        for n in range(1, 19):
            srow = sme_tp[prec][f"sme-ui-{n}"]["total"]
            nrow = tp[prec][f"neon-ui-{n}"]["total"]
            pts = sorted(
                r["benchmark"]["results"][0]["total_gflops"]
                for r in tp_acc if r["precision"] == prec and r["case_id"] == f"sme-ui-{n}"
            )
            npts = [
                r["benchmark"]["results"][0]["total_gflops"]
                for r in ev_acc if r["precision"] == prec and r["case_id"] == f"neon-ui-{n}"
            ]
            mode_counts[prec][n] = {
                "1c": sum(v < thr12 for v in pts),
                "2c": sum(thr12 <= v < thr23 for v in pts),
                "3c": sum(v >= thr23 for v in pts),
            }
            sme_list.append({
                "n": n,
                "med": srow["median"],
                "mean": sum(pts) / len(pts) if pts else srow["median"],
                "q1": srow["q1"],
                "q3": srow["q3"],
                "pts": pts,
            })
            neon_list.append({
                "n": n,
                "med": nrow["median"],
                "mean": sum(npts) / len(npts) if npts else nrow["median"],
                "q1": nrow["q1"],
                "q3": nrow["q3"],
            })
        fig1[prec] = {
            "sme": sme_list,
            "neon": neon_list,
            "r1": ll["R_P"],
            "r2": ll["R_P"] + ll["R_M"],
            "r3": ll["uncontended_3c"],
            "crossover_y": neon_list[13]["mean"],
        }

    phases = []
    n12_2c = n12_tot = n13_3c = n13_tot = 0
    for n in range(1, 19):
        c1 = mode_counts["FP64"][n]["1c"] + mode_counts["FP32"][n]["1c"]
        c2 = mode_counts["FP64"][n]["2c"] + mode_counts["FP32"][n]["2c"]
        c3 = mode_counts["FP64"][n]["3c"] + mode_counts["FP32"][n]["3c"]
        tot = c1 + c2 + c3
        phases.append({"n": n, "f1": c1 / tot, "f2": c2 / tot, "f3": c3 / tot})
        if n == 12:
            n12_2c, n12_tot = c2, tot
        if n >= 13:
            n13_3c += c3
            n13_tot += tot
    fig1["phases"] = phases
    fig1["badge_n12"] = f"{n12_2c}/{n12_tot} 2c"
    fig1["badge_n13"] = f"{n13_3c}/{n13_tot} 3c"

    p_neon6_64 = tp["FP64"]["neon-ui-6"]["total"]["median"]
    p_neon6_32 = tp["FP32"]["neon-ui-6"]["total"]["median"]
    neon18_64 = tp["FP64"]["neon-ui-18"]["total"]["median"]
    neon18_32 = tp["FP32"]["neon-ui-18"]["total"]["median"]

    # Full-clock M-SME: Default QoS worker spilled onto M by six UI NEON anchors (Table I).
    dq_cache = default_qos_dir / "stats_summary.json"
    if dq_cache.exists():
        dq_ctrl = json.loads(dq_cache.read_text(encoding="utf-8"))["controls"]
    else:
        dq_ctrl = analyze_controls(default_qos_dir)
    m_sme_sc = dq_ctrl["same_cluster"]["m-default"]

    topology = {
        "p_sme_fp64": stats["light_load"]["FP64"]["R_P"],
        "p_sme_fp32": stats["light_load"]["FP32"]["R_P"],
        "m_sme_fp64": m_sme_sc["FP64"]["sme1_gflops"]["median"],
        "m_sme_fp32": m_sme_sc["FP32"]["sme1_gflops"]["median"],
        "p_neon_fp64": p_neon6_64 / 6.0,
        "p_neon_fp32": p_neon6_32 / 6.0,
        "m_neon_fp64": (neon18_64 - p_neon6_64) / 12.0,
        "m_neon_fp32": (neon18_32 - p_neon6_32) / 12.0,
    }

    se_dir = self_elect_dir if (self_elect_dir is not None and self_elect_dir.exists()) else DEFAULT_SELF_ELECT
    se_tp = json.loads((se_dir / "summary.json").read_text(encoding="utf-8"))["throughput"]
    fig3 = {}
    for prec in ("FP64", "FP32"):
        r_sme_sat = tp[prec]["sme-ui-13"]["total"]["median"]
        r_neon18 = tp[prec]["neon-ui-18"]["total"]["median"]
        pinned_3_15 = stats["headlines"][prec]["analytical_pinned_uncontended_gflops"]
        bars = []
        best_k, best_obs = 0, 0.0
        for k in range(0, 8):
            cid = "neon-ui-18" if k == 0 else f"hybrid-sme-{k}"
            row = tp[prec][cid]
            tmed, tq1, tq3 = row["total"]["median"], row["total"]["q1"], row["total"]["q3"]
            smed, nmed = row["sme"]["median"], row["neon"]["median"]
            denom = smed + nmed
            neon_scaled = tmed * (nmed / denom) if denom > 0 else 0.0
            bars.append({"k": k, "total_med": tmed, "total_q1": tq1, "total_q3": tq3, "neon_scaled": neon_scaled})
            if tmed > best_obs:
                best_k, best_obs = k, tmed
        se_row = se_tp[prec]["hybrid-self-elect"]
        se_tmed, se_q1, se_q3 = se_row["total"]["median"], se_row["total"]["q1"], se_row["total"]["q3"]
        se_smed, se_nmed = se_row["sme"]["median"], se_row["neon"]["median"]
        se_denom = se_smed + se_nmed
        se_bar = {
            "total_med": se_tmed,
            "total_q1": se_q1,
            "total_q3": se_q3,
            "neon_scaled": se_tmed * (se_nmed / se_denom) if se_denom > 0 else 0.0,
        }
        curve = [p_occ_theory(k) * r_sme_sat + ((18 - k) / 18.0) * r_neon18 for k in range(0, 8)]
        fig3[prec] = {
            "bars": bars,
            "self_elect": se_bar,
            "curve": curve,
            "pinned_ceiling": pinned_3_15,
            "best_k": best_k,
            "best_obs": best_obs,
        }

    return {"topology": topology, "fig1": fig1, "fig3": fig3}


def render_figures(spec, renderer: str):
    with tempfile.TemporaryDirectory(prefix="m5-cal-v2-fig-") as tmp:
        tmp_p = Path(tmp)
        spec_json = tmp_p / "spec.json"
        spec_json.write_text(json.dumps(spec), encoding="utf-8")
        use_cg = (renderer == "coregraphics") or (
            renderer == "auto" and sys.platform == "darwin" and shutil.which("clang") is not None
        )
        if use_cg:
            bin_path = tmp_p / "render_cal_figures"
            subprocess.run([
                "clang", "-O2", "-Wall", "-Wextra", "-Wno-unused-function", "-fobjc-arc",
                "-framework", "Foundation", "-framework", "CoreGraphics",
                "-framework", "CoreText", "-framework", "AppKit",
                str(RENDERER_SRC), "-o", str(bin_path),
            ], check=True)
            subprocess.run([str(bin_path), str(spec_json)], check=True)
        else:
            subprocess.run([sys.executable, str(MPL_RENDERER), str(spec_json)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=DEFAULT_EVIDENCE)
    parser.add_argument("--controls", type=Path, default=DEFAULT_CONTROLS)
    parser.add_argument("--default-qos-controls", type=Path, default=DEFAULT_DEFAULT_QOS)
    parser.add_argument("--sme-scaling", type=Path, default=DEFAULT_SME_SCALING)
    parser.add_argument("--self-elect", type=Path, default=DEFAULT_SELF_ELECT)
    parser.add_argument("--renderer", choices=("auto", "coregraphics", "mpl"), default="auto")
    args = parser.parse_args()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    figures = build_figure_spec(args.evidence, args.controls, args.sme_scaling, args.self_elect,
                                args.default_qos_controls)
    paths = {
        "fig1_topology": str(FIG_DIR / "cal_fig1_topology.pdf"),
        "fig2_scaling_placement": str(FIG_DIR / "cal_fig2_scaling_placement.pdf"),
        "fig3_hybrid_selfelect": str(FIG_DIR / "cal_fig3_hybrid_selfelect.pdf"),
    }
    render_figures({"figures": figures, "paths": paths}, args.renderer)


if __name__ == "__main__":
    main()
