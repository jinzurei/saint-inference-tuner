# Speed-bar pass result (2026-12-17, 02:43 to 04:00 MST)

Raw data, launch log, scope log and server logs: ../speedbar-20261217-0250/ (nothing deleted). Plan: SPEED-BAR-PLAN-20261217.md.
Every run is graph-v1 (run_bench.py unchanged: 1 warm-up, 3 reps of 6 prompts, greedy, 256 tokens), one job at a time under systemd-run --user --scope -p MemoryMax=10G, Inkling paused with SIGTERM during the window and restarted after. Numbers below are the harness medians; nothing is estimated.

## Environment finding first
- The crossover build (PR 33698 expert cache) no longer sees the GPU with the system CUDA 13.5 runtime in /opt/cuda on driver 620.85.02 ("no usable GPU found", llama-server --list-devices shows none). It runs with the CUDA 13.0 runtime bundled with Strata 0.2.33 (LD_LIBRARY_PATH to its x-engine folder). This is a runtime library swap only, not a code change.
- Stock b12977 (its own CUDA 12.8 runtime) reproduces its recorded Dec 10 tokens on 6 of 6 prompts. Stock output is reproducible.
- The crossover control with the bar flags is deterministic in this window (5 runs, same tokens every rep) but its tokens differ from the Dec 11 recorded bar tokens on 6 of 6 prompts. The likely cause is the different CUDA runtime (cuBLAS 13.0). Note also that the crossover build never matched stock b12977 tokens (it did not on Dec 10 either; only json matched).

## Lossless (same tokens as the in-window bar-flag control on every prompt and rep)
| Config | Runs | Decode median | Long prompt median |
|---|---|---|---|
| bar flags (crossover, --n-cpu-moe 22 --moe-cache-mib 3072, DIO off) c0a..c0e | 5 | 45.42 (runs: 45.42, 49.06, 51.15, 45.15, 30.50) | 607.9 (567.2, 611.4, 636.7, 607.9, 606.1) |
| + -t 16 -tb 16 | 1 | 52.28 | 630.1 |
| + --poll 100 | 1 | 51.08 | 630.0 |
| + -t 6 -tb 6 | 1 | 45.74 | 608.3 |
| + LLAMA_MOE_CACHE_DIRECT_IO=1 | 1 | 24.60 | 205.4 |
| stack -t 16 -tb 16 --poll 100 | 3 | 30.23 (30.23, 29.48, 30.87) | 594.9 (584.3, 594.9, 601.2) |
| stock b12977, --n-cpu-moe 22 (stock-identical reference) | 1 | 37.03 | 498.5 |

Machine noise is large: from about 03:40 every config, the plain control included (c0e 30.50), dropped to about 30 decode with no game or other heavy process visible afterwards. The stack's three runs all fell in that slow period, and the adjacent control dropped the same way, so the stack shows **no gain beyond noise**. Threads and poll single runs sit inside the control's spread. Not fitted (CUDA out of memory with Inkling paused, 16 GB card): --moe-cache-mib 4096, 5120, 6144; MTP draft with cache 3072. -C 0-7 --cpu-strict 1 was rejected by the build's argument parser.

**Verdict:** no new stacked lossless config beats the bar-flag control beyond noise, so nothing is wired into the recommender. The bar-flag config itself measures 45.42 decode and 607.9 prompt (median of 5) in this window, above the 39.74 / 469.6 bar, but only with the swapped CUDA runtime and with tokens that differ from the recorded bar tokens, so it is not claimed as a new lossless bar. The only stock-identical config measured, b12977, is 37.03 / 498.5.

## Opt-in, changes output (labeled; never defaults)
| Config | Runs | Decode | Long prompt | Tokens differ from control on |
|---|---|---|---|---|
| -b 2048 -ub 2048 | 1 | 44.31 | 905.4 | long |
| -ub 1024 | 1 | 46.05 | 793.6 | long |
| -b 1024 -ub 256 -t 8 -tb 8 (saint-tuner batch-tuning top candidate) | 1 | 49.40 | 414.1 | long |
| --n-cpu-moe 20 --moe-cache-mib 2048 | 1 | 55.96 | 742.5 | json, prose, agentic, long |
| --n-cpu-moe 20 --moe-cache-mib 2048 -b 2048 -ub 2048 | 1 | 54.00 | 1353.9 | json, prose, agentic, long |
| MTP draft n-max 1 (cache 2048) | 1 | 45.19 | 498.8 | all 6 |
Single runs only; repeat before quoting them anywhere.

## saint-tuner as the driver
- batch-tuning --offload cpu_experts gave the -b/-ub/-t grid; its top candidate changes the long prompt's tokens here, which its "identity-checked" label already allows for.
- autofit --cap-gib 10 says qwen4 Q4_K_M "does not fit" (needs about 16.7 GiB VRAM), yet the bar layout runs under the 10G cap through mmap streaming. Product gap for later: autofit does not model mmap-streamed CPU experts.
- tune covers basalt only, so the llama.cpp sweep used the queue runner.

## Resume
../speedbar-20261217-0250/PROGRESS.md, queue3.sh with q*.txt (existing labels are skipped), restart-inkling.sh. A live rerun to settle threads and poll would need about 6 paired runs (control and stack alternating) in a quiet window.
