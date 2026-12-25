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
- saint-tuner memory: the memory size setting, with a bar of your RAM and the same slider in the web UI (see the P31 section below).
- Also: a speed ladder and engine recommender with plain-English pros and cons on every row, opt-in results export, warm-pair router advice, a GGUF integrity audit, a prefix snapshot (repeated 3,496-token prompt restored in 144.8 ms vs 15,701 ms cold, tokens identical), and saint-race, a one-command reproduction package (bench/saint-race/).

## P31: Basalt support and better hardware detection

Basalt (MIT, github.com/jesdga95/basalt) is now a known engine for NVIDIA Blackwell cards (compute capability 12.x) on Linux. Saint knows the verified serve command, the health endpoint, and a registry of three Qwen4-35B-A3B packs with checksums, all labeled "changes output". Re-measured on Dec 14 after the reboot: freeing RAM and a larger 13 GiB memory cap took the NVFP4 pack from about 140 tok/s before the reboot to 276.05 tok/s median (best 287.3) on the SVG+JS prompt, with 5.7 GiB of experts kept in RAM and only 0.1 GiB left on SSD, a cgroup peak of 11.6 GiB and zero OOM kills (run p31b-cap13g-20261214-025106); at the old 10 GiB cap the same flags reached 211.25 (run p31-postreboot-20261214-021821). The smaller STQ packs fit fully in VRAM and are fastest, with a small accuracy cost: the 2.75-bit pack reached 322.5 tok/s median (best 323.1) with identical output across reps, and the 3.0-bit pack measured 273.7 on Dec 12 before the reboot; top-1 agreement is 93.7, 91.2 and 90.0 percent for the NVFP4, 3.0-bit and 2.75-bit packs. The launch line Saint prints wraps the serve command in a systemd user scope whose memory cap now scales with the detected RAM (13 GiB on Laplace's 14.7 GiB of RAM: the total minus a desktop reserve of the larger of 1.5 GiB or 10 percent, rounded down; change it with --memory-cap-gib or the SAINT_MEMORY_CAP_GIB environment variable), sends logs to a disk directory, checks the pack checksum first, and starts only after your explicit approval; nothing is enabled on boot.

Hardware detection got wider and stays read-only: the hardware header now shows the GPU compute capability and architecture name (12.x is Blackwell), the power limit and its default, the PCIe generation and width, VRAM, the CPU model with cores and threads, AVX-512 and VNNI, RAM total and available, and RAM held by files in /tmp and other RAM disks when that is large (it frees on reboot or when those files go away; Saint never deletes anything). roofline and bandwidth-pool accept measured bandwidths (flags or a measured-hardware JSON) and label every number measured or spec sheet; the Laplace measurements (DDR5 55.3 GB/s, PCIe host-to-device 14.2 GB/s) are verified rows in saint-tuner findings.

The memory size setting (P31-3) makes the cap easy to see and to move: saint-tuner memory draws a 50-character bar of your whole RAM (system and apps, /tmp, what Saint can use, and what stays free for your desktop) and marks three sizes: the recommended size (13 GiB on Laplace), the safe max (13.0 GiB: total RAM minus the desktop reserve), and the hard ceiling (14.0 GiB: total minus 0.5 GiB, the most Saint allows, and the size measured safe on Laplace on Dec 14 with zero OOM kills and zero swap). The web UI has the same bar as a slider with the same three marks, a warning color past the safe max, and a what-fits split (experts in VRAM, RAM and on disk, with a speed labeled verified or estimated) for each model found. Saving a size, from the CLI or the page, always asks for your explicit approval first and logs the old and new values; every launch plan Saint prints then uses it, and --memory-cap-gib or SAINT_MEMORY_CAP_GIB still override it. The new numbers behind it: at the 14 GiB ceiling with --ram-reserve-mib 512 the NVFP4 pack reached 288.7 tok/s median (best single run 301.8), the best NVFP4 so far, and the STQ 2.75-bit pack with --spec 12 reached 325.7 (best 326.2), the new best on Laplace. Basalt never used more than about 12.4 GiB even with the 14 GiB cap, because it keeps its own RAM floor, so above about 12.5 GiB the extra cap is not used by this model.

Three new verdicts, all verified on Laplace: a dense model with a same-family small draft on disk gets a llama.cpp drafting recommendation (Qwen3-8B plus Qwen3-0.6B measured 134.3 tok/s versus 64.6 stock, 2.08x, output byte-identical with greedy settings); Qwen3-30B-A3B gets the honest "already near optimal" verdict because stock auto-fit (76.9 tok/s) matched Saint's offload tuning (75.9); and cards with 16 GB or less VRAM on a PCIe x8 or narrower link get a warning against --moe-cache-mib, which was slower in every P29 configuration (llama.cpp 71.8 to 49.9 tok/s, ik_llama.cpp 63.7 to 42.5, zero cache hits) and is never recommended as a speed option there. find-models now lists .basalt packs and, for a MoE GGUF bigger than RAM, says its experts can stream from disk (slow) instead of a flat "too big".

Auto-fit (P31-4) makes models bigger than the card work instead of giving up: the planner splits the expert layers between the GPU and the CPU, picks the KV cache type, context, load mode and batch, drops what does not fit, and can confirm its top candidates with a short measured check after your approval. Verified on Laplace (run p31d-inkling-fit-20261214-033040): the looped Inkling-2-Mini IQ4_NL went from about 6 tok/s with the old layout (disk-bound, stopped by the watchdog) to about 50 tok/s with 20 expert layers on the GPU and 4 on the CPU on a 16 GB card, and the direct-I/O variant ran at the same speed with about half the RAM. The placement itself never changes output (the weights are identical either way); the q8_0 and q4_0 KV options do and are labeled "changes output".

Time to a finished answer (P31-4) now sits next to tok/s: the wall-clock seconds from sending a prompt to the last answer token, split into prefill, thinking and answer tokens, median over seeds and reps. The CLI, the web UI benchmarks table and the findings rows show it where the run folders have the data (otherwise they say "not measured"), and the recommender ranks by time to answer when it was measured and by tok/s otherwise, with the label saying which one ranked the row. It is the number people actually feel: a model can be fast in tok/s and still feel slow because it spends most of the clock thinking.

saint-tuner diagnose (P31-5) reads the measured data Saint already has and names the current bottleneck in plain words, with the evidence lines, a concrete fix and an estimated gain labeled with its basis: experts read from SSD, the memory cap set too low (10 GiB to 14 GiB was measured 211.25 to 288.7 tok/s), a slower KV type (kv int8 beat kv nvfp4 288.7 to 268.1), low draft acceptance, thinking bloat, offload limits, swap or memory pressure, or the wrong pack. The default is advice only. diagnose --fix shows the exact change, asks for your y every time, applies through the same logged and reversible setting path as everything else, re-measures, and reverts by itself with a plain note when the change is not faster; both directions are in the change log. A fix that has no logged setting is printed as a plan instead of applied.

The Swift pack (P31-5, ukisai/Swift-Qwen4-35B-A3B-Basalt, verified Dec 14 in one window against the stock pack, report swift-test-20261214-034029) is an opt-in extra and never a default: it is a fine-tune of the stock attention weights, so it is labeled "different model, changes output" and shows only when you opt in (start --swift). Measured: 317.95 tok/s median versus 311.85 stock on the SVG+JS prompt (within run-to-run noise), the time to a finished answer about 1.08x faster (median 1.545 s versus 1.81 s over 30 runs), correctness 22/24 versus 21/24, and the safety spot check refused 4 of 4 harmful requests on both. Only the ukisai organization is allow-listed for Swift, and names containing abliterated, heretic or uncensored are always refused.

One end-to-end check (tests/test_p31_end_to_end.py) proves the whole flow holds together with fakes at the machine edges: hardware detection feeds the memory slider, the saved memory setting is the MemoryMax of every launch plan, the auto-fit split appears in the guided plan, the measured bench numbers feed diagnose, and the rollback path restores the prior setting with every step in the change log.

Basalt's built-in live expert cache and its other untuned flags are now Saint-tunable (t867u). One table (basalt_tune.py) lists sixteen knobs with a plain what / pros / cons / who explanation, the engine default, the safe range and the sweep candidates: the adaptive cache knobs (adapt-every, adapt-swaps, adapt-decay), the drafting knobs (suffix-draft, spec, drafter), ple-row-cache, checkpoint-pool-mib, pool-workers, prefill-cpu-share, kv, vram-reserve-mib, ram-reserve-mib and max-running, plus the two routing flags route-prior and route-tail-skip. A knob is labeled "lossless" only when a measured paired run shows identical output tokens versus the same-window baseline; everything not measured that way stays labeled "changes output" until measured, and on NVFP4 the adaptive placement can make even the baseline differ between reps, in which case Saint says so instead of claiming identity. The routing flags always change output and are never auto-picked unless you opt in to output-changing options.

saint-tuner tune basalt auto-tunes them on your machine: a bounded sweep (coordinate descent, one knob at a time from the current best, a paired same-window baseline before and after, the median over reps, gains under the noise band ignored), the winner picked by time to a finished answer when measured and by tok/s otherwise, written as a proposal JSON. The default is advice only. tune basalt --apply shows the exact change, asks for your explicit y every time, writes through the same append-only setting file and change log as the memory setting, re-measures, and reverts by itself with a plain note when there is no gain; both directions are logged.

The same knobs are manual controls too: saint-tuner basalt show lists each knob with its current value, auto value, engine default, safe range and label; saint-tuner basalt set adapt-swaps 256 and saint-tuner basalt reset adapt-swaps validate against the safe range, ask for your y, and log the old and new values. Every Basalt launch plan Saint prints honors the saved knobs, and the web UI has a controls panel with the same explanations, ranges, labels, a confirm step and a "reset to auto" button per knob. diagnose now points at them: low draft acceptance suggests tuning the drafter, spec and suffix-draft knobs, and experts streaming from RAM or SSD suggests the adaptive cache knobs and the VRAM reserve.

A sweep-ingest reader (basalt_sweep.py) turns a finished Basalt knob sweep folder (launch log, the saved per-config argv, svgjs.log, runs.jsonl, conc.jsonl, server.log) into the rows of a "Basalt knob sweep on Laplace (verified)" findings table: per config the knob changes versus the same-window baseline argv, the decode tok/s median and best, the wall time for a 1024-token answer, the draft acceptance, and the output label (lossless only when the output md5 equals the same-window baseline's, with the honest note when the NVFP4 baseline itself varies between reps), with failed-to-load and clamped flags marked. A config is recommended only when it beats the same-pack baseline by more than the baseline-to-baseline noise, and the winning knob values feed the knob table's candidate defaults. The findings module has the table wired in and renders it as soon as measured rows are seeded; until a sweep window has actually run it holds no rows, because a verified table only holds measured numbers.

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


### Basalt knob sweep on Laplace (Dec 15, window s3)

On the STQ 2.75 pack every Basalt knob we tried landed within half a percent of the same-window baseline (328.25 tok/s, 3.14 s for a 1024 token answer, 84 percent draft acceptance): the adaptive expert cache settings (adapt every 2, swaps 256, decay 0.70), spec 16, suffix draft 15, the dflash2 drafter and VRAM reserve 0. With this pack fully in VRAM those knobs have nothing left to win, so Saint keeps the defaults. KV q4_0 was 4.8 percent slower and changes output. Route prior gave the same text on this one prompt but changes expert choice by design, so it stays opt-in and labeled "changes output". Running 4 requests at once raised total throughput to 608.7 tok/s (446.4 with 2), but each single chat got slower (about 155 tok/s at 4), so this helps servers, not one person chatting. The NVFP4 half of the sweep could not be measured: with only about 6.5 GiB of RAM free, most runs were stopped by the swap guard and the three that finished read 1.9 to 4.2 GiB of experts from SSD with no baseline beside them, so they are shown as not findings. Free RAM, not total RAM, decides whether NVFP4 keeps its experts in memory.
