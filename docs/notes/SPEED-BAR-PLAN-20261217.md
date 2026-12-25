# Speed-bar pass plan (2026-12-17)

Bar to beat, lossless, qwen4 (Qwen4-35B-A3B Q4_K_M, stock weights): **39.74 decode tok/s** (median over all graph-v1 prompts and reps) and **469.6 prompt tok/s** (long-prefill prompt). Source: bench/graph-update2-20261211-p14/update2-control-nodraft/summary.json.

## Protocol
- Harness unchanged: bench/graph_protocol/run_bench.py (graph-v1: greedy, seed 1, n_predict 256, cache_prompt false, 1 warm-up, 3 reps of 6 prompts, md5 of token ids).
- One job at a time, each under `systemd-run --user --scope -p MemoryMax=10G`, only when no game is running.
- Inkling (Strata 0.2.33, port 18081) is paused with SIGTERM on its parent and engine during GPU measurement and restarted with the same command line and environment afterwards.
- qwen4.service, the 8080 proxy, the llm-swap config, Hermes and opencode are not touched. Clocks and power limits are not touched.
- Every run writes a new directory under ../speedbar-20261217-*/ ; nothing is deleted.
- Identity: a config counts as lossless only if every prompt's token md5 matches the recorded stock control md5s (p14 control, which matched the p3 Update 1 control) on every rep.
- The control is re-measured in the same window under the same 10G cap so the cap's effect is not credited to or charged against a feature.

## What gets stacked
| Item | Values | Expected | Tuning path |
|---|---|---|---|
| Engine: crossover llama.cpp build (PR 33698 MoE expert cache) | as the bar | lossless (control) | fixed build |
| Engine: llama.cpp b12977 release | stock | lossless reference | fixed build |
| Engine: ik_llama.cpp p20 build | stock flags | changes output likely, identity-checked | engine-recommend |
| Engine: Strata 0.2.33 engine | not applicable: it serves .strata packs and Inkling GGUFs; there is no qwen4 pack on this machine | n/a | n/a |
| Batch and ubatch (-b, -ub) | 2048/512 (default), 2048/1024, 2048/2048, 1024/256 | identity-checked (prompt numerics can change) | saint-tuner batch-tuning grid |
| Threads (-t, -tb) | default, 8/8, 8/16 | lossless (CPU expert math is order-stable per thread split; identity-checked) | saint-tuner batch-tuning grid |
| Expert placement (--n-cpu-moe) and expert cache (--moe-cache-mib) | 22/3072 (bar), larger caches, fewer CPU layers while Inkling is paused | identity-checked | saint-tuner autofit (see notes) |
| KV types (-ctk, -ctv) | f16 (default), q8_0 | q8_0 **changes output**, opt-in | labeled only |
| cache-ram | 0 (bar) | no effect on graph-v1 (cache_prompt false); not swept | cache-miss-warning advice |
| mmap or direct I/O (LLAMA_MOE_CACHE_DIRECT_IO) | 0 (bar), 1 | lossless (I/O path only), identity-checked | saint-tuner dio advice |
| Speculative decoding, MTP draft (--spec-type / -md mtp GGUF, n-max 1) | off, on | identity-checked; greedy verification should keep tokens, batch numerics may not | spec-run / spec-policy |
| ngram-mod drafting | measured in p14: not deterministic | **changes output**, opt-in | not re-run |
| Early stop | not applicable to graph-v1 (ignore_eos, fixed 256 tokens) | n/a | n/a |
| Flash attention | on (bar) | not changed | batch-tuning |

Defaults stay lossless on stock weights. Output-changing options are opt-in and labeled "changes output".

## Steps (bounded, about 2.5 hours, stop and report when over)
1. Control under the cap (crossover, bar flags).
2. Single-factor runs on the control: ubatch, threads, expert cache size, n-cpu-moe, direct I/O, MTP draft.
3. Stack the lossless winners; repeat the stacked config at least twice; report medians.
4. If a stacked lossless config beats both numbers or one without losing the other, record it and wire it into the recommender; full suite; merge into update-2-dev. Never push.
