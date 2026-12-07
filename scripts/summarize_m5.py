#!/usr/bin/env python3
"""Validate and summarize the raw M5 Pro collection and regenerate its figures."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path
from statistics import median, quantiles

from collect_m5 import LEGACY_HYBRID_CASES, cases_for, phase_log_paths


def checked(condition, detail):
    if not condition:
        raise ValueError(detail)


# Total-GF/s cut-offs separating 1-, 2- and 3-cluster SME placement in the pure-SME
# scaling sweep (Fig. 2c); scripts/generate_cal_figures.py imports these.
SME_BAND_THRESHOLDS = {"FP64": (610.0, 750.0), "FP32": (2450.0, 3000.0)}
SME_SCALING_ROUNDS = 50


def read_trials(directory, mode, expected_rounds, hybrid_cases, cases=None):
    raw, archived = phase_log_paths(directory, mode)
    open_log = open
    if archived.exists():
        checked(not raw.exists(), f"ambiguous {mode} logs: both {raw} and {archived} exist")
        raw, open_log = archived, gzip.open
    accepted = {}
    rejected = Counter()
    with open_log(raw, "rt", encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            trial = json.loads(line)
            if trial["rejected"]:
                rejected.update(trial["rejected"])
                continue
            key = trial["round"], trial["precision"], trial["case_id"]
            checked(key not in accepted, f"{raw.name}:{line_number} duplicate trial {key}")
            accepted[key] = trial
    if cases is None:
        cases = cases_for(mode, hybrid_cases)
    expected = {(n, *case) for n in range(1, expected_rounds + 1) for case in cases}
    checked(accepted.keys() == expected,
            f"{raw.name}: {len(expected - accepted.keys())} missing, "
            f"{len(accepted.keys() - expected)} unexpected trials")
    return list(accepted.values()), dict(rejected)


def decompose_case(case_id, ncpu):
    if case_id.startswith("sme-ui-"):
        return int(case_id.removeprefix("sme-ui-")), 0
    if case_id.startswith("neon-ui-"):
        return 0, int(case_id.removeprefix("neon-ui-"))
    if case_id.startswith("hybrid-sme-"):
        sme = int(case_id.removeprefix("hybrid-sme-"))
        return sme, ncpu - sme
    return {"sme-utility-1": (1, 0), "sme-background-1": (1, 0),
            "sme-ui1-bg1": (2, 0), "sme-ui1-bg2": (3, 0)}[case_id]


def checked_result(trial, manifest, mode):
    result = trial["benchmark"]
    row, = result["results"]
    key = f"{trial['precision']} {trial['case_id']} round {trial['round']}"
    ncpu = len(manifest["cpu_map"])
    sme, neon = decompose_case(trial["case_id"], ncpu)
    expected_window = 120 if mode == "smoke" else 250
    checked(result["cpu_brand"] == manifest["cpu_brand"] and result["ncpu"] == ncpu
            and result["dtype"] == trial["precision"] and result["window_ms"] == expected_window
            and row["case_id"] == trial["case_id"] and row["n_threads"] == sme + neon,
            f"{key}: machine, configuration or timing metadata mismatch")
    checked(("--diagnose-placement" in trial["argv"]) == (mode == "placement")
            and result["diagnose_placement"] == (mode == "placement")
            and ("placement" in row) == (mode == "placement"),
            f"{key}: instrumentation is in the wrong experiment")
    duration = row["window_ns"]
    workers = row["threads"]
    flops = [worker["flops"] for worker in workers]
    rates = row["per_thread_gflops"]
    checked(type(duration) is int and duration >= (expected_window - 1) * 1_000_000
            and row["warmup_ns"] >= (50 if mode == "smoke" else 80) * 1_000_000 - 1_000
            and 0 <= row["start_bracket_ns"] + row["stop_bracket_ns"] <= expected_window * 10_000
            and len(workers) == len(rates) == sme + neon
            and all(type(value) is int and value >= 0 for value in flops),
            f"{key}: invalid window or worker work counts")
    checked(sum(flops) > 0, f"{key}: no work completed")
    fp32 = trial["precision"] == "FP32"
    for index, (worker, observed) in enumerate(zip(workers, rates)):
        chunks, iterations = worker["chunks"], worker["chunk_iterations"]
        if index < sme:
            lanes = result["svl_bytes"] // (4 if fp32 else 8)
            flops_per_iteration = (4 if fp32 else 8) * 2 * lanes * lanes
        else:
            acc = result.get("neon_accumulators", 16)
            checked(type(acc) is int and acc > 0, f"{key}: invalid neon_accumulators")
            flops_per_iteration = acc * (8 if fp32 else 4)
        case = trial["case_id"]
        qos = "user-interactive"
        if case == "sme-utility-1":
            qos = "utility"
        if case == "sme-background-1" or (case in ("sme-ui1-bg1", "sme-ui1-bg2") and index > 0):
            qos = "background"
        operations = worker["flops"]
        checked(worker["index"] == index and worker["qos"] == qos
                and worker["mode"] == ("sme" if index < sme else "neon")
                and type(chunks) is int and chunks >= 0 and type(iterations) is int and iterations > 0
                and operations == chunks * iterations * flops_per_iteration,
                f"{key}: worker configuration or FLOP count")
        checked(math.isclose(observed, operations / duration, abs_tol=1e-8)
                and observed == worker["gflops"],
                f"{key}: worker GF/s inconsistent with exact work and duration")
    for mode_name, operations in (("total", sum(flops)), ("sme", sum(flops[:sme])),
                                  ("neon", sum(flops[sme:]))):
        checked(row[f"{mode_name}_flops"] == operations
                and math.isclose(row[f"{mode_name}_gflops"], operations / duration, abs_tol=1e-8),
                f"{key}: {mode_name} GF/s inconsistent with exact work and duration")
    if sme:
        checked(result["svl_bytes"] == 64, f"{key}: unexpected SVL")
    else:
        checked(result["svl_bytes"] == 0, f"{key}: unexpected non-zero SVL for pure NEON case")
    return row, sme


def distribution(values):
    ordered = sorted(values)
    if len(ordered) < 2:
        q1 = q3 = ordered[0]
    else:
        q1, _, q3 = quantiles(ordered, n=4, method="inclusive")
    return {"min": ordered[0], "q1": q1, "median": median(ordered), "q3": q3,
            "max": ordered[-1], "n": len(ordered)}


def throughput_summary(trials, manifest):
    groups = defaultdict(list)
    for trial in trials:
        row, _ = checked_result(trial, manifest, "throughput")
        groups[trial["precision"], trial["case_id"]].append(row)
    summary = {"FP64": {}, "FP32": {}}
    for (precision, case), rows in sorted(groups.items()):
        summary[precision][case] = {
            **{kind: distribution([row[f"{kind}_flops"] / row["window_ns"] for row in rows])
               for kind in ("total", "sme", "neon")},
            "window_ms": distribution([row["window_ns"] / 1e6 for row in rows]),
        }
    return summary


def placement_run(trial, manifest):
    row, sme = checked_result(trial, manifest, "placement")
    capture = row["placement"]
    workers = capture["workers"]
    topology = {item["cpu"]: item["cluster"] for item in manifest["cpu_map"]}
    start, stop = capture["start_counter"], capture["stop_counter"]
    ticks, count = capture["counter_ticks_per_ms"], capture["bucket_count"]
    frequency = capture["counter_frequency_hz"]
    timer_ns = capture["counter_window_ns"]
    key = f"{trial['precision']} {trial['case_id']} round {trial['round']}"
    checked(0 < start < stop and frequency >= 1_000 and ticks == (frequency + 999) // 1_000
            and timer_ns == (stop - start) * 1_000_000_000 // frequency
            and abs(timer_ns - row["window_ns"]) <= 5_000_000
            and count == (stop - start + ticks - 1) // ticks,
            f"{key}: invalid shared placement timeline")
    checked([worker["index"] for worker in workers] == list(range(sme)),
            f"{key}: missing or unexpected SME worker IDs")
    buckets = defaultdict(dict)
    worker_samples = {}
    migrations = 0
    for worker in workers:
        if "sample_capacity" in capture:
            checked(len(worker["samples"]) < capture["sample_capacity"],
                    f"{key}: worker {worker['index']} saturated placement sample buffer")
        previous_bucket = -1
        previous_cluster = None
        counts = Counter()
        for sample in worker["samples"]:
            bucket, counter, cpu, cluster = (sample["bucket"], sample["counter"],
                                             sample["cpu"], sample["cluster"])
            raw_id = sample["tpidr_el0"]
            checked(start <= counter < stop and previous_bucket < bucket < count
                    and (counter - start) // ticks == bucket, f"{key}: sample outside the common bucket")
            checked(cpu == (raw_id & 0xFFF) and cluster == ((raw_id >> 12) & 0xFF)
                    and topology.get(cpu) == cluster, f"{key}: CPU and cluster fail IORegistry cross-check")
            buckets[bucket][worker["index"]] = cluster
            counts[cluster] += 1
            migrations += int(previous_cluster is not None and previous_cluster != cluster)
            previous_bucket, previous_cluster = bucket, cluster
        worker_samples[worker["index"]] = counts
    histogram = Counter({0: count - len(buckets)})
    complete = 0
    for sample in buckets.values():
        histogram[len(set(sample.values()))] += 1
        complete += int(len(sample) == sme)
    return count, histogram, complete, worker_samples, migrations, buckets


def placement_summary(trials, manifest):
    summary = {"FP64": {}, "FP32": {}}
    for trial in trials:
        count, histogram, complete, samples, migrations, _ = placement_run(trial, manifest)
        row = summary[trial["precision"]].setdefault(trial["case_id"], {
            "runs": 0, "buckets": 0, "complete_worker_buckets": 0,
            "cluster_count_histogram": Counter(), "worker_cluster_samples": defaultdict(Counter),
            "observed_cluster_changes": 0, "runs_observing_two_clusters": 0,
            "runs_observing_three_clusters": 0,
        })
        row["runs"] += 1
        row["buckets"] += count
        row["complete_worker_buckets"] += complete
        row["cluster_count_histogram"].update(histogram)
        row["observed_cluster_changes"] += migrations
        row["runs_observing_two_clusters"] += int(histogram[2] + histogram[3] > 0)
        row["runs_observing_three_clusters"] += int(histogram[3] > 0)
        for worker, counts in samples.items():
            row["worker_cluster_samples"][worker].update(counts)
    return summary


def sme_band(value, precision):
    low, high = SME_BAND_THRESHOLDS[precision]
    return "1c" if value < low else "2c" if value < high else "3c"


def sme_scaling_summary(directory, manifest, rounds):
    """Summary of a collect_m5.py --sme-scaling archive (pure UI SME, n = 1-18)."""
    cases = [(precision, f"sme-ui-{n}") for precision in ("FP64", "FP32") for n in range(1, 19)]
    trials, rejected = read_trials(directory, "throughput", rounds, (), cases)
    bands = {"pooled": {}}
    for precision in ("FP64", "FP32"):
        bands[precision] = {}
        for n in range(1, 19):
            row = Counter({"1c": 0, "2c": 0, "3c": 0})
            for trial in trials:
                if trial["precision"] == precision and trial["case_id"] == f"sme-ui-{n}":
                    row[sme_band(trial["benchmark"]["results"][0]["total_gflops"], precision)] += 1
            row["n"] = sum(row.values())
            bands[precision][str(n)] = dict(row)
            bands["pooled"].setdefault(str(n), Counter()).update(row)
    bands["pooled"] = {n: dict(row) for n, row in bands["pooled"].items()}
    return {
        "source_sha": manifest["source_sha"], "source_archive_sha256": manifest["source_archive_sha256"],
        "binary_sha256": manifest["binary_sha256"], "rounds": rounds, "cases_per_round": len(cases),
        "accepted": {"throughput": len(trials)}, "rejected_reasons": rejected,
        "throughput": throughput_summary(trials, manifest), "cluster_bands": bands,
    }


def save_svg(figure, path):
    figure.savefig(path)
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")


def charts(summary, trials, manifest, directory, hybrid_cases):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import os

    os.environ.setdefault("SOURCE_DATE_EPOCH", "0")
    matplotlib.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "m5-pro-sme",
                                "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    directory.mkdir(parents=True, exist_ok=True)
    ncpu = len(manifest["cpu_map"])
    positions = list(range(1, ncpu + 1))
    colors = {"sme": "#095D9A", "neon": "#C14822"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for axis, precision in zip(axes, ("FP64", "FP32")):
        for backend in ("sme", "neon"):
            rows = [summary["throughput"][precision][f"{backend}-ui-{n}"]["total"] for n in positions]
            axis.fill_between(positions, [row["q1"] for row in rows], [row["q3"] for row in rows],
                              color=colors[backend], alpha=0.18)
            axis.plot(positions, [row["median"] for row in rows], ".-", color=colors[backend],
                      label=backend.upper())
        axis.set(title=precision, xlabel="UI worker count", ylabel="GFLOPS",
                 xticks=[1, 3, 6, 9, 12, 15, ncpu], xlim=(0.5, ncpu + 0.5), ylim=(0, None))
        axis.grid(axis="y", alpha=0.2)
        axis.legend(frameon=False, loc="lower right")
    fig.suptitle("Apple M5 Pro: native NEON and SME scaling (median and IQR)")
    save_svg(fig, directory / "M5-Pro-SME-Scaling.svg")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0), layout="constrained")
    configs = (f"neon-ui-{ncpu}", *hybrid_cases)
    labels = [f"0 + {ncpu}"] + [f"{sme} + {ncpu - sme}" for sme, _ in (decompose_case(c, ncpu) for c in hybrid_cases)]
    bar_colors = [colors["neon"]] + ["#7AA8C6" if i < len(hybrid_cases) - 1 else colors["sme"]
                                     for i in range(len(hybrid_cases))]
    for axis, precision in zip(axes, ("FP64", "FP32")):
        rows = [summary["throughput"][precision][case] for case in configs]
        total = [row["total"]["median"] for row in rows]
        error = [[rate - row["total"]["q1"] for rate, row in zip(total, rows)],
                 [row["total"]["q3"] - rate for rate, row in zip(total, rows)]]
        axis.bar(range(len(configs)), total, yerr=error, capsize=3, color=bar_colors)
        axis.set(title=precision, ylabel="GFLOPS",
                 xticks=range(len(configs)), xticklabels=labels,
                 xlabel="SME workers + NEON workers")
        axis.grid(axis="y", alpha=0.2)
    fig.suptitle(f"Apple M5 Pro: equal {ncpu}-worker budget (median and IQR)")
    save_svg(fig, directory / "M5-Pro-SME-Hybrid.svg")
    plt.close(fig)

    fig, axes = plt.subplots(3, 2, sharex=True, figsize=(11, 5.0), layout="constrained")
    cluster_types = {cpu["cluster"]: cpu["type"] for cpu in manifest["cpu_map"]}
    palette = dict(zip(sorted(cluster_types), ("#B65D15", "#6847A0", "#087983")))
    for n, pair in enumerate(axes, 1):
        for axis, precision in zip(pair, ("FP64", "FP32")):
            trial = next(t for t in trials if t["precision"] == precision
                         and t["case_id"] == f"sme-ui-{n}" and t["round"] == 1)
            _, _, _, _, _, buckets = placement_run(trial, manifest)
            for cluster, color in palette.items():
                points = [(x, y + 1) for x, items in buckets.items() for y, c in items.items() if c == cluster]
                if points:
                    x, y = zip(*points)
                    axis.scatter(x, y, marker="|", s=12, linewidths=0.8, color=color)
            axis.set(yticks=list(range(1, n + 1)), ylim=(0.55, n + 0.45),
                     title=f"{precision}: {n} UI SME worker" + ("s" if n > 1 else ""))
        pair[0].set_ylabel("Worker")
    for axis in axes[-1]:
        axis.set_xlabel("Shared time bucket (millisecond)")
    legend = [Line2D([0], [0], color=color, lw=3,
                     label=f"{'Super' if cluster_types[cluster] == 'P' else 'M'} {cluster}")
              for cluster, color in palette.items()]
    axes[0, 1].legend(handles=legend, loc="upper right", ncol=3, frameon=False)
    fig.suptitle("Apple M5 Pro: cluster samples from the first accepted round")
    save_svg(fig, directory / "M5-Pro-SME-Placement.svg")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--figures", type=Path)
    parser.add_argument("--throughput-rounds", type=int,
                        help=f"default: 10, or {SME_SCALING_ROUNDS} for an --sme-scaling archive")
    parser.add_argument("--placement-rounds", type=int, default=6)
    args = parser.parse_args()
    manifest = json.loads((args.evidence / "manifest.json").read_text())
    if manifest.get("sme_scaling"):
        checked(not args.figures, "--figures is not supported for an --sme-scaling archive")
        rounds = args.throughput_rounds or SME_SCALING_ROUNDS
        summary = sme_scaling_summary(args.evidence, manifest, rounds)
        print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
        return
    args.throughput_rounds = args.throughput_rounds or 10
    hybrid_cases = manifest.get("hybrid_cases", LEGACY_HYBRID_CASES)
    throughput, throughput_rejected = read_trials(args.evidence, "throughput", args.throughput_rounds, hybrid_cases)
    placement, placement_rejected = read_trials(args.evidence, "placement", args.placement_rounds, hybrid_cases)
    smoke, smoke_rejected = read_trials(args.evidence, "smoke", 1, hybrid_cases)
    for trial in smoke:
        checked_result(trial, manifest, "smoke")
    summary = {
        "source_sha": manifest["source_sha"], "binary_sha256": manifest["binary_sha256"],
        "accepted": {"throughput": len(throughput), "placement": len(placement), "smoke": len(smoke)},
        "rejected_reasons": {"throughput": throughput_rejected,
                             "placement": placement_rejected, "smoke": smoke_rejected},
        "throughput": throughput_summary(throughput, manifest),
        "placement": placement_summary(placement, manifest),
    }
    if args.figures:
        charts(summary, placement, manifest, args.figures, hybrid_cases)
    print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
