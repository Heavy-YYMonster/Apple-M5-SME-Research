# AGENTS.md — Build & Microbenchmark Guidelines

## Critical Apple Silicon SME & NEON Rules
1. **Never compile C files with `-march=armv9.2-a+sme`**: Apple Clang enables non-streaming SVE codegen under `+sme`, which causes `SIGILL` outside `smstart..smstop` on Apple M4/M5 (Streaming SVE only). Keep SME instructions isolated in `.S` assembly (or `__arm_streaming` translation units).
2. **In-place NEON FMA operand order**: Always write `c = vfmaq_f64(c, a, b)` (accumulator as operand 0) with 20 independent accumulators (within the Apple M5 Pro Super-core `k_acc = 18-20` saturation plateau; `k_acc = 16` incurs a 2.4% Super-core shortfall and `k_acc >= 24` degrades throughput by 17.7% on M-cores at `k = 24` and 9.3% on Super cores at `k = 28`) to saturate 4-wide Super and 3-wide M-core NEON pipelines with zero spills and zero compiler-inserted `MOV` copies.
3. **Simultaneous fixed-window timing**: Always use a shared atomic time window (`phase = 0 -> 1 -> 2`) coordinated under `THREAD_TIME_CONSTRAINT_POLICY` rather than fixed-iteration barriers when measuring heterogeneous clusters (Super vs M-core) so faster Super threads cannot finish early and distort aggregate GFLOPS.
4. **Repo hygiene**: Do not commit local home-directory absolute paths, build artifacts (`build/`), or draft PDFs (`doc/`).
