# Cluster-Shared SME on Apple M5 Pro

Microbenchmarks, thread-placement traces, a hybrid SME + NEON DGEMM library, and the raw data behind the paper

> **Cluster-Shared SME on Apple M5 Pro: Concurrency, Thread Placement, and Placement-Aware Claiming**
> Huanyu Zhang, The University of Tokyo. *Manuscript under review.*


The 18-core Apple M5 Pro has three CPU clusters, and each cluster shares one Arm SME (Scalable Matrix Extension) unit among its six cores. macOS places threads without knowing about these shared units. This repository measures what that costs, and shows how much a user-space pool that is aware of thread placement can win back.

| | |
| --- | --- |
| **Chip** | Apple M5 Pro: 6 P cores + 12 M cores in three 6-core clusters (P = cluster 2, M = clusters 0 and 1) |
| **OS** | macOS 27.3 |
| **SME** | Streaming vector length 64 B; FP64 and FP32 `FMOPA` outer products |
| **NEON** | 4-wide (P) and 3-wide (M) 128-bit FMA pipelines per core |

---

## Key findings

1. **Three SME units, one per cluster, in a 4 : 1 : 1 ratio.** The P-cluster unit issues one `FMOPA` per cycle; each M-cluster unit issues one every four cycles. Background QoS slows M-cluster SME by a further 3.3× because it lowers the M-cluster clocks.
2. **SME and NEON add up.** While one core runs SME, the other five cores in its cluster keep about 98–99% of their NEON speed. Splitting work between SME and NEON beats either unit alone.
3. **macOS ignores the shared units when placing threads.** Up to 12 SME threads often end up on only one or two clusters, so units sit idle. At exactly 12 threads, every trial uses two clusters. All three units are used reliably only from 13 threads on.
4. **This costs hybrid workloads 10–12%.** The best static SME + NEON splits stay 10–12% below the ceiling you would get by pinning one SME thread to each cluster.
5. **Placement-aware claiming recovers most of the loss.** Each worker reads its current cluster from `TPIDR_EL0` and claims that cluster's SME unit if it is free. This comes within 3.4% of the ceiling, holds for 60 s, and makes a 4096³ FP64 DGEMM 2.39× faster than Apple Accelerate.

> `TPIDR_EL0`'s layout is an internal detail of macOS's XNU kernel, not a public interface. Claiming is therefore a limit study of what placement-aware scheduling could achieve, not a production technique.

### Results at a glance

All rates are medians in GFLOP/s.

**Compute units** (paper Table I; 10 runs each)

| Unit | Issue rate | Clock | FP64 | FP32 |
| --- | --- | ---: | ---: | ---: |
| P-cluster SME (UI QoS) | 1 `FMOPA`/cycle | 4.22 GHz | 546.5 | 2,185.3 |
| M-cluster SME (Default QoS) | 0.25 `FMOPA`/cycle | 4.30 GHz | 139.8 | 559.3 |
| M-cluster SME (Background QoS) | 0.25 `FMOPA`/cycle | 1.34 GHz | 42.8 | 171.0 |
| All 18 cores, NEON | 6 × 4-wide + 12 × 3-wide | 4.26 GHz | 1,020.5 | 2,038.7 |

**SME thread placement** (paper Fig. 2; 100 trials per thread count)

| SME threads | Clusters used | FP64 | FP32 |
| --- | --- | ---: | ---: |
| 3 (best runs) | 3 | ~826 | ~3,304 |
| 12 | 2 in all 100 trials | 686.8 | 2,760.5 |
| 13 | 3 in all 100 trials | 811.3 | 3,246.3 |

**Hybrid SME + NEON, static vs. claiming** (paper Table II; same-batch 250 ms windows)

| Configuration | FP64 | FP32 |
| --- | ---: | ---: |
| Best static split | 1,480.0 | 4,467.7 |
| Placement-aware claiming | 1,619.5 | 4,839.2 |
| Pinned one-SME-per-cluster ceiling (analytical) | 1,676.2 | 5,002.9 |

Best static split: 4 SME + 14 NEON threads for FP64, 6 + 12 for FP32.

**End-to-end 4096³ FP64 DGEMM** (paper Table III; 5 randomized rounds)

| Implementation | GFLOP/s | SoC power (W) | GFLOP/s per W |
| --- | ---: | ---: | ---: |
| Static 6 + 12 | 1,274.5 | 99.2 | 12.8 |
| QoS-tiered 3 + 15 | 1,351.1 | 107.0 | 12.7 |
| Placement-aware claiming | 1,443.9 | 108.5 | 13.3 |
| Apple Accelerate | 604.2 | 28.3 | 21.8 |
| OpenBLAS 0.3.34 (18-thread NEON) | 783.2 | 99.0 | 7.8 |

### Notation

- **Splits:** `a + b` (e.g. `4 + 14`) means `a` SME workers and `b` NEON workers.
- **Core names:** macOS's `sysctl` calls the P cores `Super` (`hw.perflevel0`) and the M cores `Performance` (`hw.perflevel1`), so code and logs say *Super* for P.
- **Self-election:** the development name for placement-aware claiming. It survives in case IDs (`self-elect`), file names, and the DGEMM mode `d2` (`HYBRID_SME_DYNAMIC_CLUSTER=1`).

---

## Reproduce

Building the benchmarks needs Apple Clang on an arm64 Mac. All `+sme` code lives in `.S` assembly files, so Macs without SME can still build and run the NEON benchmarks, the non-SME controls, and the unit tests. The analysis scripts in steps 3 and 4 also run on Linux.

**1. Build and test**

```sh
make && make controls && make dgemm && make test
```

**2. Run benchmarks**

```sh
make run                                   # FP64 microbenchmark suite
make run-fp32                              # FP32 microbenchmark suite
make json ARGS='--case hybrid-sme-4'       # one case, JSON output
make json ARGS='--case sme-ui-12 --diagnose-placement'

# End-to-end 4096^3 FP64 DGEMM (build/libhybrid_dgemm.dylib vs. Accelerate; add openblas if installed)
python3 -B scripts/bench_real_dgemm_runtime.py --modes static,static_qos,d2,accelerate
```

`build/libhybrid_dgemm.dylib` exports a CBLAS-compatible `hybrid_dgemm()` (see `src/hybrid_dgemm.h`). By default it runs the static `6 + 12` split; set `HYBRID_SME_STATIC_QOS=1` for the public-API QoS-tiered `3 + 15` split, or `HYBRID_SME_DYNAMIC_CLUSTER=1` for placement-aware claiming (`d2`).

**3. Check the archived data and recompute the statistics**

Each `cmp` must print nothing, which means the recomputed summary matches the archived one byte for byte.

```sh
python3 -B scripts/summarize_m5.py results/m5-pro-20261129 | cmp - results/m5-pro-20261129/summary.json
python3 -B scripts/summarize_m5.py results/m5-pro-sme-scaling-20261202 | cmp - results/m5-pro-sme-scaling-20261202/summary.json
python3 -B scripts/summarize_self_election.py results/m5-pro-self-elect-20261201 | cmp - results/m5-pro-self-elect-20261201/summary.json
python3 -B scripts/analyze_stats.py results/m5-pro-20261129 --controls results/m5-pro-controls-20261129
(cd results/m5-pro-default-qos-20261205-r2 && shasum -a 256 -c SHA256SUMS)   # sha256sum -c on Linux
```

**4. Generate the paper's figures**

This writes `doc/figures/cal_fig{1,2,3}_*.pdf`. It uses CoreGraphics on macOS and falls back to matplotlib elsewhere.

```sh
python3 -B scripts/generate_cal_figures.py
```


### How the measurements are controlled

- **Shared time windows:** all workers run inside one 250 ms window, after an 80 ms warm-up, so faster cores cannot finish early and skew the totals. A real-time coordinator thread (`THREAD_TIME_CONSTRAINT_POLICY`) keeps macOS from coalescing timers, which holds the window to 250.007 ms (median).
- **Placement traces:** every 1 ms, each worker records `TPIDR_EL0` (CPU and cluster ID) and the 1 GHz system counter. Cluster IDs are checked against IORegistry.
- **Quiet host:** the collectors require AC power, nominal thermals and an idle machine (at least 95% idle CPU). Each configuration runs 10 times (50 for the SME scaling sweep), and the reports use medians.

---

## Datasets

Each directory holds raw JSON/JSONL logs plus a `manifest.json` (collection settings) and/or a `SHA256SUMS` file.

| Directory | Contents | Used in the paper |
| --- | --- | --- |
| [`m5-pro-20261129`](results/m5-pro-20261129/) | Primary dataset: 940 throughput runs, 228 placement-traced runs | Secs. III–V |
| [`m5-pro-controls-20261129`](results/m5-pro-controls-20261129/) | Controls: same-cluster co-runs, `ADD`-chain clocks, `ZA` tile sweep, random operands, 60 s time series | Table I, Sec. III |
| [`m5-pro-microarch-20261128`](results/m5-pro-microarch-20261128/) | Per-cluster clocks, NEON accumulator sweep, dispatch logs | NEON tuning details (referenced in Sec. II) |
| [`m5-pro-default-qos-20261205-r2`](results/m5-pro-default-qos-20261205-r2/) | Default-QoS M-cluster SME controls | Table I (M-SME row) |
| [`m5-pro-sme-scaling-20261202`](results/m5-pro-sme-scaling-20261202/) | Pure SME vs. NEON scaling, 1–18 threads, with cluster coverage | Fig. 2 |
| [`m5-pro-self-elect-20261201`](results/m5-pro-self-elect-20261201/) | Static splits vs. placement-aware claiming, with placement traces | Table II, Fig. 3 |
| [`m5-pro-p0-20261201`](results/m5-pro-p0-20261201/) | 60 s throughput and power, chunk-size controls, OpenBLAS DGEMM batch | Tables II–III, Sec. V |
| [`m5-pro-v2-20261203`](results/m5-pro-v2-20261203/) | 4096³ DGEMM rounds, QoS-tier microbenchmarks, size sweeps | Table III |

In `m5-pro-v2-20261203/dgemm_5rounds_4096_timing.json`, the `timing` rows come from an exploratory scheduler that is not reported in the paper.


## Repository layout

```text
.
├── Makefile                 # C files build without +sme; SME code is assembled separately
├── src/
│   ├── bench_m5_sme_clusters.c   # Real-time coordinator, worker harness, JSON output
│   ├── bench_m5_controls.c       # Same-cluster, clock, tile, operand and 60 s probes
│   ├── bench_kernels.h           # Shared ABI constants and struct layout checks
│   ├── neon_kernels.c            # 20-accumulator FP64/FP32 NEON microkernels
│   ├── sme_kernels.S             # SME FMOPA kernels and the TPIDR_EL0 placement tracer
│   ├── controls_kernels.{h,S}    # ADD-chain clock, ZA tile sweep, random-operand kernels
│   └── hybrid_dgemm*.{c,h,S}     # Packed SME + NEON DGEMM (static, QoS-tiered, claiming)
├── tests/                   # Kernel ABI, fault-injection and collector tests
├── scripts/
│   ├── collect_*.py              # Data collectors (enforce the quiet-host conditions)
│   ├── bench_real_dgemm_runtime.py   # DGEMM rounds vs. Accelerate / OpenBLAS
│   ├── summarize_m5.py           # Validation and statistical summaries
│   ├── summarize_self_election.py    # Summary for the claiming dataset
│   ├── analyze_stats.py          # Regressions, bootstrap CIs, control statistics
│   └── generate_cal_figures.py   # Paper figures (+ render_cal_figures.m / _mpl.py)
├── results/                 # Datasets (see above)
├── CITATION.cff             # Citation metadata
├── AGENTS.md                # Build rules for Apple Silicon SME / NEON
└── LICENSE                  # MIT
```

## Companion project

If you need FP64 linear algebra beyond the CPU's 1.68 TFLOPS ceiling, see [**Metal-Ozaki-FP64**](https://github.com/Heavy-YYMonster/Metal-Ozaki-FP64), which pairs the public-API SME + NEON CPU kernels from this study with Metal 4 GPU Neural Accelerators via the Ozaki-II scheme—reaching 3.57–6.20 TFLOPS in FP64 DGEMM/ZGEMM and 9.1–16.2 TFLOPS in adaptive LU/Cholesky solvers on the same M5 Pro.

## License

Released under the [MIT License](LICENSE).
