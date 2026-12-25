# Saint update 2: work split (Eros + Kimi)

Branch `update-2-dev`, local only. Nothing is pushed, no PR is opened, nothing is shared with fawn until after release.
Spec: Eros box `/workspace/saint-dynamic-spec-20261210-184053/spec.md` (39 steps). Target: about one week.

How it runs: Eros (Grok Bot) plans, reviews and tests everything; Kimi Code CLI on Laplace takes whole, clearly bounded steps
(`kimi --yolo -p "<step brief + hard rules>"` in this repo, log kept in the work dir). Kimi creates new files only; Eros reviews,
runs the full suite and commits locally.

Hard rules are pasted into every Kimi prompt (no model editing, no early loop exit, delete-nothing rule verbatim, no sudo, no
installs, no boot or swap changes, no Project-Crosswalk, no push/PR/post, no touching Jin's server).

## Day plan (parallel tracks)

| Day | Eros track (engine, measurement, review) | Kimi track (bounded Python modules + tests) |
|---|---|---|
| 1 | 1 guardrails, 5 speed check, 6 identity check, graph protocol + baseline (base, update 1) | 2 profile store, 3 metrics fallback, 4 spec_decode counters |
| 2 | 8 direct I/O keep-or-revert A/B, 13 restart manager, 11 cost model | 7 GGUF unique bytes + looped detection, 10 knob catalog, 12 memory headroom, 9 release-notes draft (draft only) |
| 3 | 14 draft-length sweep, 15 DFlash2 + n-gram stacking, looped runtime build (Shokou1 patch, #33130, #33256) | 16 prompt cache, 17 batch/threads/FA, 18 NUMA/P-core, 19 tensor split (simulated), 20 NVFP4 hints, 21 opt-in labels |
| 4 | 22 `saint-spec` C++ skeleton (Kimi drafts scaffolding, Eros owns the loop), 23 per-step K | 26 upstream per-request patch kept local + tests (PR text drafted, not opened), 25 drafter mixing |
| 5 | 24 live early stop (R5), 27 warm pair router, 28 `saint-spec` with dedup | 29 whole-layer residency planner, 30 pass-p agreement probe, 32 looped defaults |
| 6 | 31 self-drafting from fewer loop passes (full-depth verify), 33 mmap vs direct I/O on looped | 34 shared results export, 36 CPU test pass over 1-35 |
| 7 | 37 Laplace campaign P1-P6 + update 2 graph bar, 38 `saint-race` package | review fixes, docs drafts for Jin |
| after release | 39 DM draft to fawn (Jin approves and sends) | |

35 (adapter for fawn's engine) waits until fawn's engine is known.

## Step status
- 1 guardrails: Eros. 2 profile store: Kimi. 3 metrics fallback: Kimi. 4 spec_decode counters: Kimi. 5 speed check: Eros. 6 identity: Eros.


## Scope additions (Jin, Dec 10 7:06 PM)
- 40. Multi-engine adapters: Saint measures and tunes Basalt, vLLM, SGLang and similar engines, not only llama-server. Engines install only via pip in a fresh venv in a fresh dir; no pacman, no sudo. Track: Kimi drafts adapters (day 5-6), Eros reviews.
- 41. Engine recommender (advice only): reads GPU, memory, model file and installed engines, checks support, optionally times the top candidates briefly with the step-5 A/B speed check, and reports whether another engine would be faster and by how much. Never installs or switches engines itself. Track: Eros (day 6), reusing steps 5, 6, 11.
- 42. Stretch: profile llama.cpp slow spots (NVFP4 MoE decode, speculative path) for possible upstream fixes, local only, nothing opened. Track: Eros (day 7 or after release).
- Prior work (done before building 40-42): Eros box /workspace/saint-engine-recommender-prior-work-20261210-1910/report.md. rigtune and PolyServe already pick engine+config by measuring (multi-user throughput, output-changing allowed); Saint's angle is single-stream local, approval-gated, token-identity checked, memory-regime aware.
## Per-model engines (Jin, Dec 10, 8:02 PM MST)
Jin is fine with per-model engines and wants Saint to be the absolute fastest. So steps 40 (adapters) and 41 (engine recommender) include model-specific engines such as qwengine for Qwen4-35B-A3B on cards with 24 GB or more. Saint picks the fastest engine for each computer AND each model, measured with the same A/B speed check. Rules: stock weights only (never edited or abliterated files), every output-changing setting (for example FP8 KV cache or FP8 dense layers) is labeled "changes output", and the advice is advice only. Saint never installs or switches an engine on its own.

## Engine recommender output: estimate and show (Jin, Dec 10, 8:03 PM MST)
For each candidate engine on the user's setup, step 41 prints a table with these columns: engine, estimated prompt tok/s, estimated decode tok/s, the range (low to high), the basis, whether it fits in memory (VRAM and RAM), and whether it changes output (for example FP8 KV cache or FP8 dense layers, labeled "changes output"). The basis is one of: "measured here" (Saint's own A/B speed check on this machine), "scaled from bandwidth" (the cost-model roofline from a known result on another card), or "community data" (with the source link and the hardware it came from). Estimates are labeled "estimate" and never shown as measured; a row only says "measured" after Saint timed it on this machine. Stock weights only.

## Core feature: the speed ladder (Jin, Dec 10, 8:04 PM MST; this replaces the engine-only table above)
For each computer + model pair, Saint shows estimates at every level, because users may want upgrades without swapping engines:
1. Current setup, measured.
2. Each Saint upgrade on the current engine, one at a time and stacked. Examples: direct I/O, draft-length tuning, DFlash2 + n-gram, shared-expert dedup, whole-layer residency, prompt cache, thread and batch tuning.
3. Other engines, including per-model engines (for example qwengine on cards with 24 GB or more).
Every row shows: estimated prompt tok/s and decode tok/s, the range (low to high), the basis ("measured here", "scaled from bandwidth" or "community data" with source), memory fit (VRAM and RAM), the "changes output" flag, and whether it needs a restart. "Estimate" and "measured" are always labeled clearly. Each item is approved separately and applied only on its own approval. Stock weights only. Builds on steps 11 (cost model), 5 (speed check), 6 (identity) and 41 (engine recommender); the ladder becomes the main view of the next update.
