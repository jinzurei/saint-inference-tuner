Status: release candidate, local only, not published until Jin approves.

# Saint tuner, Update 2

## What this is

Saint is an automatic, approval-gated tuning layer for local inference. Update 2 is a set of measured engine choices plus a batch of new read-only advice commands. Nothing here is published until Jin approves.

## Headline numbers

Same Qwen4-35B-A3B Q4_K_M file, RTX 5060 Ti 16 GB, greedy, ctx 8192.

- Base (stock llama.cpp b12977, --n-cpu-moe 22): 33.7 decode tok/s, 331.0 long-prefill tok/s (graph-v1, 3 reps).
- Update 1 (crossover build plus a 3 GiB VRAM expert cache, same-session control): 38.09 / 471.1.
- Update 2 (ik_llama.cpp -ncmoe 14 with KV q8_0): 63.47 / 1014.2.

That is +66.6% decode and 2.15x long prefill over Update 1, and +88.1% decode and 3.06x long prefill over Base.

It is a different engine with KV q8_0, so tokens can differ from stock llama.cpp. It is opt-in and labeled "changes output".

All Update 2 rows are 2 reps, each server in a MemoryMax=10G systemd scope.

## Full engine swap on stock NVFP4 weights

Stock NVFP4 weights (Avifenesh GGUF, sha256 verified), same card.

- llama.cpp b12977 NVFP4 --n-cpu-moe 12: 55.99 decode, 1233.5 long prefill (2.62x Update 1), 57.39 on the 1024-token SVG+JS prompt.
- ik_llama.cpp NVFP4 --defer-ple -ncmoe 14: 59.03 decode, 1008.7 long prefill, 59.10 SVG+JS.
- NVFP4 --n-cpu-moe 18 plus DFlash2 drafting (n-max 4, p-min 0.5): 69.43 tok/s on SVG+JS (+9.4% over ik_llama.cpp Q4_K_M at 63.46), but 49.36 decode and 472.6 long prefill on the graph-v1 mix, and its output was not identical across reps.

All engine-swap rows change output and are opt-in.

## Figure

bench/figures-u2-20261211/update2-two-panel.png. Every bar is read from a summary.json under bench/.

## New user-facing features

Each of these is advice only unless you approve.

- saint-tuner find-models: a read-only finder for local model files (Ollama, LM Studio, Hugging Face cache, ~/models, ~/Downloads) with a fit estimate.
- saint-tuner start: a guided three-step walkthrough (hardware, models, plan), where --apply writes a profile only after an explicit yes, with an undo command.
- saint-tuner ui: an Angel/Saint themed local web page, loopback only, manual start, zero external resources.
- saint-tuner roofline: memory-bandwidth speed ceiling, fraction reached, and a drafting break-even guard.
- saint-tuner bandwidth-pool: plans the expert-layer split across PCIe, VRAM, DDR5 and NVMe, and detects extra silicon read-only (Optane or NVMe cold tiers, an idle iGPU with a memory contention warning, a second GPU).
- --defer-ple rule (saint-tuner findings): for ik_llama.cpp with NVFP4 files that carry a separate PLE / n-gram table, Saint recommends --defer-ple so the 20.27 GiB table stays file-backed and the run fits a 10 GiB cgroup cap (measured peak 8.93 GiB, 0.07 GiB resident afterward, zero OOM events, no sudo, output unchanged).
- saint-tuner gpu-unlock: opt-in, behind a red warning, prints GPU power and clock commands with exact rollback, and never runs them.
- saint-tuner findings: prints the verified Update 2 numbers, the --defer-ple rule and TensorFold-inspired advice (expert-hit telemetry, next-layer prefetch, layer-major prefill), each with plain-English what, pros, cons and who it suits.
- Also: a speed ladder and engine recommender with plain-English pros and cons on every row, opt-in results export, warm-pair router advice, a GGUF integrity audit, a prefix snapshot (repeated 3,496-token prompt restored in 144.8 ms vs 15,701 ms cold, tokens identical), and saint-race, a one-command reproduction package (bench/saint-race/).

## Public promises kept

1. Looped-model memory pressure is measured against the unique bytes of the model file, not against how much the loader maps (27.53 GiB mapped vs a 16.42 GiB file in the report that prompted it).
2. A short local A/B speed check runs before Saint suggests keeping direct I/O, with prompt speed and decode speed shown separately.
3. When the engine's metrics are not at /metrics, Saint falls back to the configured path, common proxy prefixes and then server log timing lines, and says which source it used.

## Looped models

- The whole-layer residency planner (looped core layers first in VRAM) now emits a valid -ot argument; a live check on looped Qwen4 (2 passes) found the old form was rejected by llama.cpp. With the fix it loads, uses about 750 MiB less VRAM than --n-cpu-moe 22 at the same expert byte budget, and runs at about the same warm decode speed (44.6 to 53.3 tok/s vs 49.9 to 51.6 for the control, short smoke runs). Its tokens differ from the control layout, so it is labeled "changes output".

## Honest caveats

- Every speedup above changes output relative to stock llama.cpp on Q4_K_M and stays opt-in and labeled. Saint's lossless bar (same tokens as Update 1) is still the no-draft crossover cache at 39.74 decode.
- saint-spec (Saint's own drafting loop): fixed K=0 is token-identical to stock llama-server over 256 tokens on code, prose and long prompts. K=3 is token-identical to stock llama.cpp drafting with the same MTP drafter, so remaining drift against no-draft comes from llama.cpp's multi-token verify numerics, not from Saint.
- Measured on one machine (Laplace: RTX 5060 Ti 16 GB, 14 GiB RAM). Numbers from different GPU windows are close but not strictly comparable.
- Stock weights only, zero weight edits. Nothing is deleted.

## Safety

Changes no engine setting without your explicit approval each time; every change is logged and reversible.

## Waiting for Update 3

- A live per-expert compute cache inside the engine.
- Next-layer prefetch inside the compute loop.
- An adapter for fawn's engine once it is published.
- The looped-model mmap vs direct I/O A/B, which needs a reboot to free RAM-backed /tmp first.

## Credits

- qwengine (satellitedown/qwengine, Apache-2.0) for the per-step draft-length cost model idea.
- TensorFold (ThinkOffApp, Apache 2.0) for the expert cache study behind the advice hints.
- ik_llama.cpp and llama.cpp.
- Basalt and Splash.
- Cascade.
- PrismML #208.
- llama.cpp PR #33130 (shared-expert dedup).
- rigtune and PolyServe.
- Thanks to Jackie (@FerretOutAi) for the looped-model report (27.53 GiB mapped vs a 16.42 GiB file) and the direct I/O A/B finding that shaped items 1 and 2.
