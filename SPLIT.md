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
