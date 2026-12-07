#!/usr/bin/env python3
"""Sample aggregate power during repeated fixed-window hybrid microbenchmarks."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import random
import statistics
import subprocess
import time

from bench_real_dgemm_runtime import Mactop, summarize_power
from collect_m5 import HostLoad, SELF_ELECTION_CASES, power_state, wait_for_quiet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("build/bench_m5_sme_clusters"))
    parser.add_argument("--mactop", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=18)
    parser.add_argument("--rounds", type=int, default=2)
    args = parser.parse_args()
    if args.episodes < 12 or args.rounds < 1:
        parser.error("expected at least 12 episodes and one round")
    binary = args.binary.resolve(strict=True)
    binary_hash = hashlib.sha256(binary.read_bytes()).hexdigest()
    version = subprocess.check_output((args.mactop, "--version"), text=True).strip()
    load = HostLoad()
    mode = power_state()["mode"]
    for round_number in range(1, args.rounds + 1):
        order = list(itertools.product(("FP64", "FP32"), SELF_ELECTION_CASES))
        random.Random(20261201 + round_number).shuffle(order)
        for precision, case in order:
            before = wait_for_quiet(load, mode, 120)
            argv = [binary, "--json", *["--case", case] * args.episodes]
            if precision == "FP32":
                argv.append("--fp32")
            with Mactop(args.mactop) as sampler:
                start = time.time()
                document = json.loads(subprocess.check_output(argv, text=True, timeout=30))
                stop = time.time()
            after = wait_for_quiet(load, mode, 120)
            samples = sampler.interior(start, stop)
            results = document["results"]
            if (not samples or len(results) != args.episodes
                    or document["coordinator_rt_policy_status"] != 0
                    or document["coordinator_rt_policy_applied"] is not True):
                raise RuntimeError(f"{case}: fixed episodes or mactop samples incomplete")
            rates = [row["total_gflops"] for row in results]
            print(json.dumps({
                "case_id": case, "precision": precision, "round": round_number,
                "binary_sha256": binary_hash, "power_window_s": stop - start,
                "power_scope": "Burst includes warmups and small between-episode gaps, "
                               "while rates count only completed chunks within each fixed measurement window.",
                "quiet_before": before, "quiet_after": after,
                "rt_policy_status": document["coordinator_rt_policy_status"],
                "windows_ns": [row["window_ns"] for row in results], "gflops": rates,
                "power": summarize_power(samples, statistics.median(rates), version),
            }, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
