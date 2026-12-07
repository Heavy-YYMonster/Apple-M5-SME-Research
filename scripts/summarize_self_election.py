#!/usr/bin/env python3
"""Validate and summarize the separate M5 Pro self-election results."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path
import re

from collect_m5 import SELF_ELECTION_CASES, phase_log_paths
from summarize_m5 import checked, checked_result, distribution


def strict_json(text):
    def invalid(value):
        raise ValueError(f"non-finite JSON literal {value}")
    return json.loads(text, parse_constant=invalid)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def check_quiet(context, manifest):
    for name in ("before", "after"):
        row = context[name]
        power = row["power"]
        checked(row["idle_fraction"] >= 0.95 and power["ac"] is True and not power["cpu_limited"]
                and power["mode"] == manifest["initial_power"]["mode"],
                f"quiet, AC or thermal criteria failed at {name}")
    checked(context["batch_unattributed_cpu_s"] <= max(0.35, 0.35 * context["batch_wall_s"]),
            "overlapping work exceeded the collection threshold")


def read_trials(directory, mode, rounds, manifest):
    raw, archived = phase_log_paths(directory, mode)
    checked(raw.exists() != archived.exists(), f"expected exactly one {mode} log")
    path, opener = (archived, gzip.open) if archived.exists() else (raw, open)
    accepted, rejected = {}, Counter()
    with opener(path, "rt", encoding="utf-8") as file:
        for line in file:
            trial = strict_json(line)
            if trial["rejected"]:
                rejected.update(trial["rejected"])
                continue
            key = trial["round"], trial["precision"], trial["case_id"]
            checked(key not in accepted, f"duplicate {mode} trial {key}")
            accepted[key] = trial
    expected = set(itertools.product(range(1, rounds + 1), ("FP64", "FP32"), SELF_ELECTION_CASES))
    checked(accepted.keys() == expected,
            f"{mode}: missing {sorted(expected - accepted.keys())}, extra {sorted(accepted.keys() - expected)}")
    return accepted.values(), dict(rejected), digest(path)


def verify_work(trial, manifest, mode, topology):
    check_quiet(trial["context"], manifest)
    result = trial["benchmark"]
    row, = result["results"]
    key = (trial["precision"], trial["case_id"], trial["round"])
    checked(result["coordinator_rt_policy_status"] == 0 and result["coordinator_rt_policy_applied"] is True,
            f"{key}: real-time timing did not apply")
    if trial["case_id"] != "hybrid-self-elect":
        row, sme = checked_result(trial, manifest, mode)
        return row, sme
    placed = mode == "placement"
    checked(result["cpu_brand"] == manifest["cpu_brand"] and result["ncpu"] == row["n_threads"] == 18
            and result["dtype"] == key[0] and row["case_id"] == key[1]
            and result["svl_bytes"] == 64 and result["neon_accumulators"] == 20
            and result["window_ms"] == 250 and result["warmup_ms"] == 80
            and result["diagnose_placement"] is placed and ("placement" in row) == placed
            and ("--diagnose-placement" in trial["argv"]) == placed, f"{key}: metadata mismatch")
    ns = row["window_ns"]
    checked(isinstance(ns, int) and ns >= 249_999_000 and row["warmup_ns"] >= 79_999_000
            and 0 <= row["start_bracket_ns"] + row["stop_bracket_ns"] <= 2_500_000,
            f"{key}: invalid fixed window")
    threads, per_thread = row["threads"], row["per_thread_gflops"]
    checked(len(threads) == len(per_thread) == 18, f"{key}: incomplete workers")
    sv_lanes = 16 if key[0] == "FP32" else 8
    sme_iterations, neon_iterations = 30_000, 120_000
    sme_per_chunk = (4 if key[0] == "FP32" else 8) * 2 * sv_lanes**2 * sme_iterations
    neon_per_chunk = (8 if key[0] == "FP32" else 4) * 20 * neon_iterations
    sme_flops = neon_flops = 0
    observed_cpus, observed_clusters = set(), set()
    for index, (worker, rate) in enumerate(zip(threads, per_thread)):
        raw = worker["startup_placement"]
        cluster, cpu = (raw >> 12) & 0xff, raw & 0xfff
        checked(0 <= raw < 1 << 20 and topology.get(cpu) == cluster, f"{key}: invalid startup placement")
        observed_cpus.add(cpu)
        observed_clusters.add(cluster)
        sme, neon = worker["sme_chunks"], worker["neon_chunks"]
        flops = sme * sme_per_chunk + neon * neon_per_chunk
        checked(worker["index"] == index and worker["mode"] == "self-elect" and worker["qos"] == "user-interactive"
                and worker["sme_chunk_iterations"] == sme_iterations and worker["neon_chunk_iterations"] == neon_iterations
                and type(sme) is int and sme >= 0 and type(neon) is int and neon >= 0
                and worker["chunks"] == sme + neon and worker["flops"] == flops
                and rate == worker["gflops"] and math.isclose(rate, flops / ns, abs_tol=1e-8),
                f"{key}: worker {index} mode or FLOP total is inconsistent")
        sme_flops += sme * sme_per_chunk
        neon_flops += neon * neon_per_chunk
    checked(len(observed_cpus) >= 2 and len(observed_clusters) == row["startup_detected_clusters"],
            f"{key}: reported startup probe is inconsistent")
    checked(sme_flops > 0 and neon_flops > 0, f"{key}: expected work in both roles")
    for role, count in (("sme", sme_flops), ("neon", neon_flops), ("total", sme_flops + neon_flops)):
        checked(row[f"{role}_flops"] == count and math.isclose(row[f"{role}_gflops"], count / ns, abs_tol=1e-8),
                f"{key}: inconsistent {role} aggregate")
    return row, 18


def bucket_histogram(row, sme, topology):
    p = row["placement"]
    start, stop, ticks, count = (p[k] for k in ("start_counter", "stop_counter", "counter_ticks_per_ms", "bucket_count"))
    frequency = p["counter_frequency_hz"]
    checked(0 < start < stop and frequency >= 1000 and ticks == (frequency + 999) // 1000,
            "invalid placement clock bounds")
    duration = (stop - start) * 1_000_000_000 // frequency
    checked(duration == p["counter_window_ns"]
            and abs(duration - row["window_ns"]) <= 5_000_000
            and count == (stop - start + ticks - 1) // ticks, "inconsistent placement timebase")
    workers = p["workers"]
    checked([w["index"] for w in workers] == list(range(sme)), "missing or duplicate placement workers")
    buckets = defaultdict(set)
    for w in workers:
        checked(len(w["samples"]) < p["sample_capacity"], "placement sample buffer saturated")
        last = -1
        for sample in w["samples"]:
            bucket, counter, raw, cpu, cluster = (sample[name] for name in
                                                  ("bucket", "counter", "tpidr_el0", "cpu", "cluster"))
            checked(start <= counter < stop and last < bucket < count and (counter - start) // ticks == bucket
                    and 0 <= raw < 1 << 20 and raw & 0xfff == cpu and (raw >> 12) & 0xff == cluster
                    and topology.get(cpu) == cluster, "invalid placement sample or IORegistry mapping")
            buckets[bucket].add(cluster)
            last = bucket
    return Counter({0: count - len(buckets)}) + Counter(map(len, buckets.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    manifest_path = args.directory / "manifest.json"
    manifest = strict_json(manifest_path.read_text())
    topology = {item["cpu"]: item["cluster"] for item in manifest["cpu_map"]}
    checked(manifest["cpu_brand"] == "Apple M5 Pro" and len(topology) == 18
            and sorted(Counter(topology.values()).values()) == [6, 6, 6]
            and tuple(manifest["hybrid_cases"]) == SELF_ELECTION_CASES and manifest["self_election"] is True,
            "wrong machine or roster")
    for key, digits in (("source_sha", 40), ("source_archive_sha256", 64), ("binary_sha256", 64)):
        checked(re.fullmatch(f"[0-9a-f]{{{digits}}}", manifest[key]), f"invalid {key}")

    output = {"source_sha": manifest["source_sha"], "binary_sha256": manifest["binary_sha256"],
              "input_sha256": {"manifest.json": digest(manifest_path)},
              "placement_scope": "Distinct clusters among SME chunk samples within each common 1 ms bucket. "
                                 "Denominator includes all buckets including missing, partial and final buckets.",
              "throughput": {}, "placement": {}, "rejected_reasons": {}}

    for mode, rounds in (("throughput", 10), ("placement", 6)):
        trials, rejected, file_hash = read_trials(args.directory, mode, rounds, manifest)
        output["input_sha256"][mode] = file_hash
        output["rejected_reasons"][mode] = rejected
        groups = defaultdict(list)
        for trial in trials:
            row, workers = verify_work(trial, manifest, mode, topology)
            value = row if mode == "throughput" else bucket_histogram(row, workers, topology)
            groups[trial["precision"], trial["case_id"]].append(value)
        for (precision, case), rows in sorted(groups.items()):
            if mode == "placement":
                histogram = sum(rows, Counter())
                total = sum(histogram.values())
                summary = {"runs": len(rows), "buckets": total,
                           "buckets_with_sme_samples_in_n_clusters": dict(sorted(histogram.items())),
                           "three_clusters_pct": 100 * histogram[3] / total}
            else:
                summary = {role: distribution([row[f"{role}_gflops"] for row in rows])
                           for role in ("total", "sme", "neon")}
            output[mode].setdefault(precision, {})[case] = summary
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
