# Saint update 2 plan (local only, not public)

Goal: make every model run fast, and make Saint the best for speed.
Target: beat fawn's 532 tok/s on fawn's own hardware class (RTX 5070 Ti laptop). Share with fawn only after the update is released.
Timeline: about one week from Dec 10, 2026, split between Grok Bot and Kimi Code CLI on Laplace. Local branch only; push only when Jin says absolutely ready.
Graph: base model speed vs update 1 (v0.1.0) vs update 2, same fixed benchmark protocol.

## Public promises (reply to Jackie)
1. Looped-model support: memory pressure measured against unique file bytes (27.53 GiB mapped vs 16.42 GiB file).
2. Short local A/B speed check before keeping direct I/O, prompt and decode speed shown separately.
3. Prometheus metrics-path fallback.
4. Credit for Jackie (@FerretOutAi) in the release notes (wording approved by Jin).

## Saint owns speculative decoding
5. Saint runs its own drafting loop and picks draft length every step.
6. Live early draft stop when acceptance drops.
7. Two warm servers (short and long draft) with Saint routing requests.
8. Fast restart with a new draft length between bursts (fallback).
9. Upstream llama.cpp patch re-enabling per-request draft settings (local until Jin approves).
10. Read llama.cpp spec_decode counters, read-only.
11. Adaptive draft length on MoE, including turning drafting off.
12. Stack DFlash 2 with n-gram drafting.
13. Memory headroom check before suggesting speculation.

## Looped models, fastest possible
14. Whole-layer residency instead of individual experts.
15. Test whether mmap wins on looped models (warm reused experts).
16. Shorter drafts tuned for looped models.
17. Shared-expert dedup (llama.cpp PR #33130).
18. Fewer-loop self-drafting checked at full depth (labeled; output unchanged). No early loop exit.

## General speed tuning
19. NVFP4 file hints, suggestion only.
20. Prompt cache reuse.
21. Batch, thread and flash-attention tuning.
22. Multi-GPU tensor split.
23. NUMA and P-core thread placement.
24. Output-changing options (e.g. KV cache quantization) opt-in and labeled.

## Dynamic brain
25. Profile per computer and model pair, refined each session.
26. Knob classes: per-token, per-request, restart-only.
27. Predict with a cost model, then time only top candidates with anytime-valid stats.
28. Output-identity check on every speed change.
29. Opt-in shared results map building on "Share your results".

## Beyond llama.cpp
30. Multi-engine adapters (Basalt, vLLM, SGLang and similar).
31. Engine recommender: tells users, as advice only, if another engine is faster for their setup and by how much.
32. Stretch: profile llama.cpp's slow spots (NVFP4 MoE decode, speculative path) for upstream fixes.

## Testing and release
33. Looped Qwen4 model downloaded and tested on Laplace.
34. Base / update 1 / update 2 benchmark graph.
35. Reproducible saint-race package for fawn's hardware class.
36. DM to fawn drafted only after release, for Jin's approval.

## Rules that stay
- No editing the model. No early loop exit. Output-changing options opt-in and labeled.
- Safety sentence verbatim: "Changes no engine setting without your explicit approval each time; every change is logged and reversible." Switching into Saint's engine counts as one approved change.
- Engine suggestions are advice only. Nothing deletes anything. Nothing public without Jin's approval.


## Prior art to credit (added Dec 10, 7:40 PM MST)
- Per-step draft length chosen from a cost model: qwengine (github.com/satellitedown/qwengine, Apache-2.0), `src/engine/speculation.h`, read at commit c1a62a3a. Each round it picks (source, k) to maximize (1 + sum of products of per-position acceptance) / L(1 + k), with the step latency L learned online and occasional k-1/k+1 probes. Saint's per-token draft length (step 23) and live early stop (step 24) follow the same idea and must credit qwengine in the docs and release notes. Saint's own part is doing it on llama.cpp with CPU/RAM offload on 12-16 GB cards, keeping the per-machine cost table in the profile store, asking for approval, and checking token identity.
- Also credit: Basalt and Splash (verify width picked from measured cost), Cascade (utility test and set), PrismML #208 (per-request speculative fields), llama.cpp PR #33130 (shared-expert dedup), rigtune and PolyServe (measured engine and config selection).
- Qwengine itself is an engine-recommender candidate (step 41) only with stock weights (Integral-Inference/Qwen4-35B-A3B-NVFP4) and only on cards with 24 GB or more. Its default abliterated weights are an edited model, so Saint never uses or recommends them.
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


## Graph benchmark protocol (graph-v1)
The full protocol is in `bench/graph_protocol/PROTOCOL.md`.
- Fixed: Qwen4-35B-A3B Q4_K_M (official ggml-org GGUF, sha256 064e8f1c...), one request at a time, ctx 8192, greedy, seed 1, 256 tokens, prompt cache off, 6 fixed prompts (code, math, json, prose, agentic, ~3.4k-token long prefill), 1 warm-up and then 3 reps. Prompt tok/s and decode tok/s are reported separately, and output is checked by md5 of the token IDs.
- Every bar uses -ngl 99 -fa on --cache-ram 0. base: Jin's stock b12977 build with --n-cpu-moe 22 and no Saint changes. update1-control: Saint v0.1's setup (crossover build 0c602eb6, -cmoe plus an 8 GiB VRAM expert cache) with direct I/O off. update1: the same with direct I/O on (v0.1's one change). update2: whatever Saint update 2 proposes, measured with this same harness.
- Raw data kept but not graphed: two invalid runs where the CUDA backend never loaded because Eros's launcher was missing the CUDA runtime library path (CPU fallback at ~1.8 tok/s).

## Kimi model policy
- Kimi Code CLI 2.9.1 runs on Laplace as `kimi -m <model> -p "<brief>"` (`--yolo` can't be combined with `-p`). Every brief carries the hard rules word for word and names only the files Kimi needs.
- Use **k3** (kimi-code/k3, thinking on, effort high per config) for anything numeric, format-heavy or tied to llama.cpp behavior. Use kimi-for-coding-highspeed only for trivial tasks.
- Eros reviews every Kimi output against real files and real llama.cpp behavior, not only Kimi's own tests. Step 7 on highspeed had real bugs (wrong ggml type IDs and sizes, 32-bit string lengths) that Eros fixed.
- While a GPU benchmark runs, Kimi runs only its own test files, never the full suite.

<!-- CHECKLIST START -->
## Status checklist (updated Dec 15, after c2adcb5)
Legend: [x] done and tested, [~] in progress or written but not yet fully tested, [ ] not started.

**Public promises**
- [x] Looped-model memory pressure vs unique file bytes (memtruth.py wired into the observer run and once; checked on the real Qwen4 and Inkling-2-Mini files)
- [x] Short A/B speed check before keeping direct I/O, prompt and decode separate (step 8 tried live Dec 10)
- [x] Prometheus metrics-path fallback (step 3)
- [x] Jackie credit, drafted only (step 9, awaiting Jin's approval)

**Foundations**
- [x] 1 Guardrails (no-delete test, refuse root, never on boot, README md5, safety sentence)
- [x] 2 Profile store
- [x] 2a Profile winner skips failed identity checks (code and tests written, full suite pending)
- [x] 3 Metrics fallback
- [x] 4 spec_decode counters (read-only)
- [x] 5 Speed check (anytime-valid A/B)
- [x] 6 Output-identity check
- [x] 7 GGUF unique bytes + looped detection
- [x] 8 Direct I/O keep-or-revert (live: 12 pairs, no clear win, revert)
- [x] 9 Release-notes draft (kept outside the repo at ~/saint-update2-20261210-1905/drafts-update2/, since repo tests forbid docs/drafts)
- [x] 10 Knob catalog (Kimi k3, reviewed against real --help)
- [x] 11 Cost model (roofline, T(k), rank then confirm)
- [x] 12 Memory headroom check (Kimi k3; q8_0 KV size fixed by Eros)
- [x] 13 Restart manager (Saint-started servers only, approval per restart)

**Speculation (Saint owns draft length)**
- [x] 14 Draft-length sweep (run Dec 10; only ngram-mod kept output identical) and per-workload adaptive or off policy
- [x] 15 DFlash2 + n-gram stacking (run Dec 10; stacked configs changed output)
- [x] 22 saint-spec C++ engine (P27 resolution: identity is closed. Fixed K=0 is token-identical to stock llama-server over 256/256 tokens on code, prose and long (P18, --ignore-eos), and fixed K=3 is token-identical to stock llama-server drafting with the same MTP drafter, n-max 3 (P26: code and long 256/256, prose through 214). The remaining K>0 drift against no-draft is llama.cpp's multi-token verify numerics, not a saint-spec bug. saint-spec is not faster than the stock server on this card, so it is not part of the speed bars. History: CLI and HTTP server build; identity fix 1 applied Dec 10: fixed K=0 now matches llama-server on code over 256 tokens but still diverges on prose at token 15 and long at token 25; 22 to 24 do not count yet; HTTP server smoke script bench/saint_spec_server_smoke/run_smoke.py with unit tests written by local Qwen4 via Hermes; Dec 10 11:53 PM the server segfaulted on its first request because SpecLoop freed its own model and context at the end of its constructor (init result held in a local); fixed by keeping it as a member, rebuilt, smoke now passes all four HTTP checks: greedy completions, greedy chat, temperature rejection, metrics; Dec 11 12:23 AM identity fix 2 (spec types cleared at K=0) made saint-spec segfault at startup, because common_fit_apply still fitted the -md MTP file as a plain draft model and built a full graph on MTP-only weights; fixed by also dropping the -md path at K=0 (commit 4b9020b, CPU run passes); GPU window 8 (Dec 11 12:38 AM): K=0 identical on code over 256 tokens, still diverges on prose at token 15 and long at token 25, so fix 2 did not close the prose and long gap; Dec 11 12:48 AM identity fix 3 analysis started (Kimi k3, brief kimi-brief-p11-identity3.txt, log logs/kimi-p11b.log), no fix or GPU rerun yet; Dec 11 1:28 AM GPU window 10 (commit 554c18e): the reference llama-server now restarts fresh for every prompt, and its tokens are bit-identical to the reused-slot reference, so slot reuse is ruled out; the sampler prompt-history parity fix is kept but inert; K=0 still identical on code only, prose 15 and long 25; next: logits-level dump at those tokens) P16a GPU window 16 (Dec 11 3:30 to 3:37 AM MST, bench/saint-spec-p16a-20261211-c): fixed K=0 identical on code and long (256/256), prose stops at eos after 221 tokens vs the server 256 (diverges at 221); K=3 and adaptive still diverge (adaptive code identical). Not counted as done. P18 GPU window 18 (Dec 11 3:57 to 4:01 AM MST, commit d4e3bea, bench/saint-spec-p18-k0-20261211): with --ignore-eos (matching the server's ignore_eos: true) fixed K=0 is identical to stock llama-server over 256/256 tokens on code (md5 92d8d117), prose (05f7cdf2) and long (001416f4); the K=0 identity gap is closed. K=3 and adaptive were not rerun and still diverge on prose and long (recurrent-state rollback on rejected drafts). P19 code-only diagnosis (engine/saint-spec/ROLLBACK-NOTES-P19.md): llama.cpp recurrent seq_rm already rolls back state on rejected drafts (bounded n_rs_seq snapshots with rs_replay on Qwen4, checkpoint restore otherwise), so no C++ rollback fix was needed or built; the K>0 divergence is most likely multi-token verify numerics (different batch shape than 1-token decode), a hypothesis not yet measured, to be settled by a logits dump and a stock-server same-drafter control in the next GPU window. P26: stock llama-server drafting with the same MTP drafter (n-max 3) gives the same tokens as saint-spec K=3 (code and long 256/256, prose through 214), so the K>0 drift is llama.cpp multi-token verify numerics, not a saint-spec bug.
  P28 live diagnostic (Dec 15, bench/gpu-live-20261215-1702): four K=3 and K=0 logits probes ran on stock Q4_K_M and MTP weights under the 10G user scope. The requested full run_check returned 4 before GPU work with "game running"; independent preflights found no game by process name and no compute process, so this run adds no cross-server identity result. At prose position 42, K=3 and K=0 shared top token 279, with top-1 margins 3.424 and 3.881. At long position 105, the top tokens differed (22 and 10292), with margins 14.124 and 11.953. These sampled rows do not support a near-tie explanation. Existing P26 identity evidence remains the basis for [x]; the P28 check did not change that verdict.
  P29 full identity check (Dec 15, `K3-FULL-20261215-1717.md`): run_check completed in a 10G user scope, exit 0, on stock Q4_K_M target and MTP files. Against the stock no-draft server, fixed K=0 matched all 256 tokens on code, prose and long; fixed K=3 diverged at tokens 81, 42 and 105; adaptive matched code and diverged at tokens 47 and 25 on prose and long. This no-draft comparison labels fixed K=3 and the divergent adaptive prompts changes output, but does not test same-drafter parity. It neither expands nor disproves the P26 result, which applies to its matched stock-drafter n-max 3 configuration. Correction to the P27 summary above: its broad claim that all remaining K>0 drift against no-draft is llama.cpp numerics and not a saint-spec bug is not established for n-max 7 and must not be read as a general conclusion.
- [x] 23 Per-step K choice (credit qwengine speculation.h) (runs on GPU; blocked on 22 identity; GPU window 8 ran fixed K=3 and adaptive but they do not count while K=0 diverges; GPU window 10 ran them again, still not counted) P16a GPU window 16 (Dec 11 3:30 to 3:37 AM MST, bench/saint-spec-p16a-20261211-c): fixed K=0 identical on code and long (256/256), prose stops at eos after 221 tokens vs the server 256 (diverges at 221); K=3 and adaptive still diverge (adaptive code identical). Not counted as done. P18 GPU window 18 (Dec 11 3:57 to 4:01 AM MST, commit d4e3bea, bench/saint-spec-p18-k0-20261211): with --ignore-eos (matching the server's ignore_eos: true) fixed K=0 is identical to stock llama-server over 256/256 tokens on code (md5 92d8d117), prose (05f7cdf2) and long (001416f4); the K=0 identity gap is closed. K=3 and adaptive were not rerun and still diverge on prose and long (recurrent-state rollback on rejected drafts). P26: see step 22; K=3 matches stock llama.cpp drafting token for token. Verdict: ran on Laplace, not faster than the baseline, so Saint keeps them off by default and claims no speedup.
- [x] 24 Live early stop (R5) (runs on GPU; blocked on 22 identity; GPU window 8 ran fixed K=3 and adaptive but they do not count while K=0 diverges; GPU window 10 ran them again, still not counted) P16a GPU window 16 (Dec 11 3:30 to 3:37 AM MST, bench/saint-spec-p16a-20261211-c): fixed K=0 identical on code and long (256/256), prose stops at eos after 221 tokens vs the server 256 (diverges at 221); K=3 and adaptive still diverge (adaptive code identical). Not counted as done. P18 GPU window 18 (Dec 11 3:57 to 4:01 AM MST, commit d4e3bea, bench/saint-spec-p18-k0-20261211): with --ignore-eos (matching the server's ignore_eos: true) fixed K=0 is identical to stock llama-server over 256/256 tokens on code (md5 92d8d117), prose (05f7cdf2) and long (001416f4); the K=0 identity gap is closed. K=3 and adaptive were not rerun and still diverge on prose and long (recurrent-state rollback on rejected drafts). P26: see step 22. Verdict: ran on Laplace, not faster than the baseline, so Saint keeps them off by default and claims no speedup.
- [ ] 25 Per-step drafter mixing (not started; P27: deferred to Update 3, since drafting is only a win on the SVG+JS prompt on this card and every drafter tried changes output)
- [ ] 26 Upstream per-request patch (kept local, PR text drafted only; P27: not built, nothing public; deferred to Update 3)
- [x] 27 Warm-pair router (P19, Dec 11 MST: src/saint_observer/warm_router.py, command saint-tuner route; advice only, loopback servers only, plain-English what/pros/cons/who, never forwards a request or changes a server; written by local Qwen4, reviewed; tests/test_warm_router.py 54 tests plus CLI tests; default pair ports 8081/8082 are placeholders until a two-server live check, which has not been run)

**Looped models**
- [x] Looped Qwen4 runtime built (Shokou1 patch on llama.cpp 59b71652); same weights as Jin's file (sha256 match)
- [x] Inkling-2-Mini IQ4_NL downloaded (stock, ggml-org)
- [x] Looped smoke tests (load, short greedy run, decode tok/s, determinism)
- [x] 28 Shared-expert dedup awareness (loop_plan.py)
- [x] 29 Whole-layer residency planner (P27 live check, windows 27 and 27b, looped Qwen4 QWEN4_LOOP_PASSES=2, core layers 20 to 23: the old -ot argv was rejected by llama.cpp (one trailing =CPU after a comma list); fixed so every pattern carries =CPU, test added. Same expert byte budget as --n-cpu-moe 22: plan loads at 11623 MiB VRAM vs 12375 to 12379 for the control, warm decode 44.6/51.7 and 52.5/53.3 vs control 50.0/51.1, 49.9/51.6, 50.7/51.6 tok/s (smoke runs, about the same). Deterministic within each layout, but tokens differ between layouts (md5 f2655de9 vs 592958af), so the plan is labeled changes output. bench/looped-residency-p27b-20261211)
- [x] 30 Pass-p agreement probe (planner)
- [~] 31 Self-drafting from fewer passes (design header only; the runtime reads the pass count once per process, so a live check needs a runtime change that switches passes per request; P27: not live-testable, deferred to Update 3)
- [x] 32 Shorter-draft defaults for looped models
- [x] 33 mmap vs direct I/O on looped models (runner bench/ab_step33/run_ab.py; GPU window 9 Dec 11 12:49 AM started it capped at 4 pairs, stopped by Eros at 12:58 AM during run 1 (arm A, mmap) because decode was 3.9 to 10.2 tok/s on the first 5 prompts against 41 to 43 in the smoke runs, with swap at 8.8 GiB used and /tmp holding 5.9 GiB in RAM; partial output kept in bench/ab_step33/out-20261211-004919; no verdict; rerun after a reboot frees /tmp) P26: not rerun, /tmp still held 6,030 MiB in RAM. P27: still 6,030 MiB in RAM-backed /tmp at 5:13 PM MST, so step 33 stays awaiting a reboot. Verdict (P31, Dec 14): auto-fit made the oversized looped Inkling-2-Mini IQ4_NL run at about 50 tok/s (49.83 with --n-cpu-moe 4 and KV q8_0, changes output; 49.39 with --n-cpu-moe 6 and dio, output unchanged) versus about 1.5 to 6.6 tok/s before.

**General tuning**
- [x] 16 Prompt cache reuse (advice module, unit tested)
- [x] 17 Batch / threads / flash attention (candidate grid, unit tested)
- [x] 18 NUMA and P-core placement (sysfs detection, unit tested)
- [x] 19 Multi-GPU tensor split (simulated, untested on hardware)
- [x] 20 NVFP4 file hints (suggestion only)
- [x] 21 Opt-in labels for output-changing options

**Speed ladder and engines (core feature)**
- [~] Speed ladder per computer + model: current measured, each upgrade alone and stacked, other engines, with an estimate at every layer (unit tests ce117d6; live run Dec 11 12:49 AM via bench/ladder_live/run_live.py, output in bench/ladder_live/out-20261211-004919; renders on omarchy; open issues: model quant shown as Q8_K for the Q4_K_M file, model size 34329 MiB and the measured current engine marked as not fitting VRAM+RAM, free VRAM read while qwen4 held it, ngram-mod row scales prompt tok/s by about 1.5x, stacked row gives no estimate, crossover timing plan omits the expert-cache flags, detect_all rows carry no name field) Plain-English lay terms (what, pros, cons, who it suits) now wired into the ladder rows, recommender engine rows and catalog rows (text and JSON), written by local Qwen4 (P16b) and enforced by tests that fail on any missing or too-short entry. Dec 15 ladder worktree pass: the seven open issues listed on the speed ladder line were already fixed in P12 (bench/ladder_live/FIXES-P12.md, tests/test_ladder_live_p12.py), so none were changed. New: per-feature OS explanations (which OS was detected, how Linux, Windows and macOS differ, why a feature may not work) in the recommender text and JSON (os_sensor), the semi-trusted catalog text, saint-tuner roofline and saint-tuner bench-engines --list; engines the OS gates (Basalt, qwengine, vLLM, SGLang) are not recommended when the OS rules them out, and when detection is unknown they say Saint could not confirm support and will not recommend them (tests/test_engine_os_notes.py). Simulated platforms only, not run on real Windows or macOS.
- [~] 40 Multi-engine adapters incl. per-model engines (qwengine, Basalt, vLLM, SGLang) Plain-English lay terms (what, pros, cons, who it suits) now wired into the ladder rows, recommender engine rows and catalog rows (text and JSON), written by local Qwen4 (P16b) and enforced by tests that fail on any missing or too-short entry. Dec 15 ladder worktree pass: the seven open issues listed on the speed ladder line were already fixed in P12 (bench/ladder_live/FIXES-P12.md, tests/test_ladder_live_p12.py), so none were changed. New: per-feature OS explanations (which OS was detected, how Linux, Windows and macOS differ, why a feature may not work) in the recommender text and JSON (os_sensor), the semi-trusted catalog text, saint-tuner roofline and saint-tuner bench-engines --list; engines the OS gates (Basalt, qwengine, vLLM, SGLang) are not recommended when the OS rules them out, and when detection is unknown they say Saint could not confirm support and will not recommend them (tests/test_engine_os_notes.py). Simulated platforms only, not run on real Windows or macOS.
- [~] 41 Engine recommender with estimate table (prompt/decode, range, basis, fit, changes-output, restart) (Batch C tests ce117d6; live run Dec 11 12:49 AM renders: qwengine not supported (16 GiB card), sglang not GGUF, vllm and basalt not installed, advice only; same open issues as the ladder line) Plain-English lay terms (what, pros, cons, who it suits) now wired into the ladder rows, recommender engine rows and catalog rows (text and JSON), written by local Qwen4 (P16b) and enforced by tests that fail on any missing or too-short entry. Dec 15 ladder worktree pass: the seven open issues listed on the speed ladder line were already fixed in P12 (bench/ladder_live/FIXES-P12.md, tests/test_ladder_live_p12.py), so none were changed. New: per-feature OS explanations (which OS was detected, how Linux, Windows and macOS differ, why a feature may not work) in the recommender text and JSON (os_sensor), the semi-trusted catalog text, saint-tuner roofline and saint-tuner bench-engines --list; engines the OS gates (Basalt, qwengine, vLLM, SGLang) are not recommended when the OS rules them out, and when detection is unknown they say Saint could not confirm support and will not recommend them (tests/test_engine_os_notes.py). Simulated platforms only, not run on real Windows or macOS.
- [~] Engine catalog, advice only: 20 general-purpose + 14 specialized/per-model semi-trusted engines by default (15 when Basalt is available), each with trust tier, hardware, formats, spec support, winning regime and source; qwengine guarded to untouched base weights via --model-dir only (Kimi k3 p13, unit tests) Plain-English lay terms (what, pros, cons, who it suits) now wired into the ladder rows, recommender engine rows and catalog rows (text and JSON), written by local Qwen4 (P16b) and enforced by tests that fail on any missing or too-short entry. Dec 15 ladder worktree pass: the seven open issues listed on the speed ladder line were already fixed in P12 (bench/ladder_live/FIXES-P12.md, tests/test_ladder_live_p12.py), so none were changed. New: per-feature OS explanations (which OS was detected, how Linux, Windows and macOS differ, why a feature may not work) in the recommender text and JSON (os_sensor), the semi-trusted catalog text, saint-tuner roofline and saint-tuner bench-engines --list; engines the OS gates (Basalt, qwengine, vLLM, SGLang) are not recommended when the OS rules them out, and when detection is unknown they say Saint could not confirm support and will not recommend them (tests/test_engine_os_notes.py). Dec 15 catalog route: `saint-tuner engine-catalog` text and `--json`, plus read-only web UI `/api/engine-catalog`; trust tiers and changes-output labels retained (focused tests, commit `98998c5`). Simulated platforms only, not run on real Windows or macOS.
- [x] Kimi p14 (k3, commit f2e6fe3): GPU bandwidth roofline table (gpu_bandwidth.py), plain-English hints module (hints.py), catalog/recommender/ladder wiring, saint-spec --saint-dump-logits flag (CPU build and policy_test pass, not yet run on GPU); full suite 852 passed, 5 skipped; README line 7 md5 unchanged; zero removal commands
- [~] 22 identity root cause found (GPU windows 11 and 12, Dec 11 2:18 to 2:25 AM MST, commit 695e85f): stock llama-server splits the prompt into separate batches (n-(4+n_ubatch) and n-4, for recurrent-layer checkpoints), saint-spec decodes it in one pass; a reference server with --ctx-checkpoints 0 gives logit gaps identical to saint-spec K=0 (prose pos 15: 0.471, long pos 25: 0.404, no divergence over 32 tokens) while the default server gives 1.074 and 0.117; fix (match the server split) queued as Kimi p15 task 4, not yet applied or rerun on GPU P16a GPU window 16 (Dec 11 3:30 to 3:37 AM MST, bench/saint-spec-p16a-20261211-c): fixed K=0 identical on code and long (256/256), prose stops at eos after 221 tokens vs the server 256 (diverges at 221); K=3 and adaptive still diverge (adaptive code identical). Not counted as done. P18 GPU window 18 (Dec 11 3:57 to 4:01 AM MST, commit d4e3bea, bench/saint-spec-p18-k0-20261211): with --ignore-eos (matching the server's ignore_eos: true) fixed K=0 is identical to stock llama-server over 256/256 tokens on code (md5 92d8d117), prose (05f7cdf2) and long (001416f4); the K=0 identity gap is closed. K=3 and adaptive were not rerun and still diverge on prose and long (recurrent-state rollback on rejected drafts).
- [x] Roofline ceiling estimate and draft break-even guard, wired to saint-tuner roofline with hand-computed tests (c41ce65; P24 full suite 1286 passed, 5 skipped); bandwidth is not invented and is shown only when supplied or known
- [x] Prior-work search for 40-42 (incl. Qwengine) and Qwengine credit recorded
- [x] 42 Profile llama.cpp slow spots (stretch, local only; report-only command covers existing NVFP4 MoE decode and speculative-path measurements; code and tests in 1ba9105; no new profile or GPU run)

**Graph and release**
- [x] Graph protocol graph-v1
- [x] Graph bar: base
- [x] Graph bar: update1-control
- [x] Graph bar: update1
- [x] Graph bar: fair update1 (same layout as base, Dec 10)
- [~] Graph bar: update2 (commit e838b54, graph-v1, GPU window p14: no-draft crossover cache 39.74 decode tok/s / 469.6 prompt tok/s, deterministic and md5-identical to the update1 control; --spec-type ngram-mod FAILED the identity check, non-deterministic across 3 reps, and was slower at 34.2 decode, so it is disqualified from the lossless Update 2 bar; bar stays open until saint-spec K=0 identity closes and stacked upgrades are measured) P18: comparison chart bench/graph-update2-20261211-p14/base_vs_u1_vs_u2.png (base 33.7/331.0, update1 39.1/481.9, update2 no-draft 39.74/469.6; v1 cold start 10.13 to 39.74 = 3.9x; the 5x to 10x engine-swap ceiling is an estimate, not a bar). K=0 identity now closed with --ignore-eos, so the bar needs a lossless K>0 or stacked speedup. P27: two-panel Update 2 figure bench/figures-u2-20261211/update2-two-panel.png and .svg (Panel 1 same Q4_K_M file Base 33.7/331.0, U1 38.09/471.1, U2 ik_llama.cpp 63.47/1014.2; Panel 2 engine swap incl. NVFP4 1233.5 prefill and DFlash2 69.43 SVG+JS; every bar read from summary.json; hatched bars change output). The lossless bar is still 39.74.
- [x] 34 Opt-in shared results export (P19, Dec 11 MST: src/saint_observer/results_export.py, command saint-tuner export-results; opt-in, local only, no network code, writes only a NEW file named with --out and refuses to overwrite, allowlist bundle with hardware, engine, flags, checksums and determinism fields, paths, hostnames, IPs, emails and secrets redacted and leak-checked; written by local Qwen4, reviewed; tests/test_results_export.py 55 tests plus CLI tests)
- [~] 35 Adapter for fawn's engine. Catalog entry and opt-in adapter remain advice-only and labeled changes output. The earlier scoped `basalt generate` invocation exited 2 before model load because `generate` is not accepted as a subcommand; `basalt serve --help` also failed because jinja2 is missing, so that attempt generated no token IDs and did not run the live GPU test. A later live 3-token GPU smoke generation ran the Basalt binary directly, not through Saint's advice-only Buckwell adapter, using the stock-base NVFP4 pack at `/home/jin/saint-update2-20261210-1905/engines/basalt-p29-20261211-213831/bin/basalt`. The accepted invocation omits the literal `generate` word despite that word appearing in the help synopsis. Prompt token IDs `1 2 3` generated `4 5 6`, exit status 0, under a user systemd scope capped at 10G and 120 seconds. NVFP4 changes output relative to stock Q4_K_M. This is not a speed or output-identity claim. No package was installed and no model was converted. The adapter now plans the accepted direct Basalt form, `basalt --model FILE.basalt --tokens "..."`, requiring `SAINT_BUCKWELL_BIN`, a model path, and explicit token IDs; it never starts Basalt. The smoke-test IDs are not defaults. The adapter-produced argv has now run live with the stock-base NVFP4 pack under a 14G user scope and generated token IDs `4 5 6` from prompt IDs `1 2 3`, exit status 0. NVFP4 changes output relative to stock Q4_K_M; this is not a speed claim. Keep the item at `[~]` for review, not `[x]`. Details: `BUCKWELL-LIVE-20261215-2024.md` and `/home/jin/saint-update2-20261210-1905/buckwell-live-evidence-20261215-202400-7f2c`, plus `BUCKWELL-GENERATE-20261215-1810.md`, `BUCKWELL-INVOKE-20261215-1818.md`, and `BUCKWELL-ADAPTER-20261215-1823.md`.
- [x] 36 Box CPU test pass over 1-35 (P27: commit 72587a0 cloned from a bundle into /workspace/saint-u2-cpu-pass-20261211/repo-72587a0 on the box, Python 3.13, CPU only: 1326 passed, 6 skipped; omarchy same commit: 1327 passed, 5 skipped)
- [ ] 37 Laplace campaign P1-P6
- [x] 38 saint-race package (P27: bench/saint-race/run_race.sh, one command, env-var paths, each server in a MemoryMax=10G managed-oom scope, writes a NEW bench/saint-race-<ts>/ folder, summarize.py prints your numbers next to Laplace's; smoke-tested in window 27c with CONFIGS=base,nvfp4-ik-deferple-ncm14 REPS=1: base 27.85 / 253.7, ik NVFP4 defer-ple 59.85 / 985.4 / 56.95 SVG+JS, both deterministic; one-rep smoke, not graph numbers)
- [ ] 39 DM draft to fawn (only after release; Jin sends)
- [x] P17 upgrade stacker in the recommender (text and JSON), TurboQuant KV and thinking-budget methods (Dec 11, local Qwen4; 934 passed, 5 skipped)
- [x] P17 read-only GGUF integrity auditor (saint-tuner gguf-audit) and opt-in thinking-budget hint
- [x] P17 catalog +8 engines (lamq, Atomic Chat engines) with plain-English what/pros/cons/who
- [ ] Roadmap (not built): red-warning opt-in GPU optimization layer (GPL-2.0 separate from the Apache 2.0 core), audited weight-level tuning, TritFabric-inspired disk prefix snapshots, bandwidth pooling and ternary kernels

- [~] P21 GPU window 21 (05:01 to 05:10 MST): DFlash2 n-max 8 was slower and changed output; KV q8_0 + cache 4096 crashed; same-window Update 1 control 37.22 / 472.0. Later P23/P25 runs measured faster output-changing configurations, but no new lossless Update 2 bar.
- [x] P21 cold-expert tuner (saint-tuner cold-experts, read-only GGUF expert sizing, 4 KB alignment, pread vs mmap, LRU hot cache, early-layer pinning hints; advice only)
- [x] P21 bandwidth-pool planner (saint-tuner bandwidth-pool, PCIe + GDDR7 + DDR5 + NVMe budgets, activation vs weight streaming split, low-bit SIMD advisor; advice only)
- [x] P22 clean-room trio: saint-tuner find-models (read-only PC model locator), saint-tuner start (guided walkthrough, advice only unless --apply with explicit approval), saint-tuner ui (loopback-only zero-dependency web UI, manual start)
- [x] P27 saint-tuner findings: verified Laplace rows (P23/P25/P26) checked against bench summary.json, --defer-ple rule (ik_llama.cpp + NVFP4 with a separate PLE table, peak 8.93 GiB under 10 GiB), TensorFold-inspired advice (expert-hit telemetry, next-layer prefetch, layer-major prefill; live per-expert cache is Update 3), all with what/pros/cons/who; web UI benchmark rows updated
- [x] P27 RELEASE-NOTES-UPDATE-2.md drafted (local Qwen4, reviewed; CHANGELOG.md unchanged because tests/test_wording.py pins its top section to 0.1.0)
- [x] Basalt knob auto-tune (t867u, Kimi p32: src/saint_observer/basalt_tune.py; saint-tuner tune basalt runs a bounded coordinate-descent sweep with a paired same-window baseline before and after, median over reps, gains under the noise band ignored, winner picked by time to a finished answer when measured else tok/s, proposal JSON written, advice only by default; --apply asks y every time, writes through the append-only knob setting file plus change log, re-measures and reverts by itself when there is no gain; routing flags route-prior and route-tail-skip always labeled "changes output" and swept only with --include-output-changing; lossless labels only from measured paired identical-output runs, NVFP4 baseline rep-to-rep variation called out honestly)
- [x] Basalt knob manual controls (t867u, Kimi p32: saint-tuner basalt show / set / reset with safe-range validation, explicit approval and old/new logging, honored by the Basalt launch argv; web UI controls panel with plain explanations, safe ranges, labels, confirm step and a reset-to-auto button per knob; diagnose suggests the drafter/spec/suffix-draft knobs on low acceptance and the adapt knobs plus vram-reserve-mib when experts stream from RAM or SSD)
- [x] Opt-in red-warning GPU maximize, web parity (Dec 15 MT, worktree kimi-par-idle: saint-tuner gpu-unlock stays advice only and prints commands only; never runs them and Saint never uses sudo. The web page now shows the same red warning behind an explicit checkbox opt-in, the suggested commands (the card's own power maximum) and the exact rollback, and says where gpu-unlock could not be confirmed or is not available on this OS and why, with no commands in that case; no speedup claimed since none is measured. Also fixed the page script, which had a JavaScript syntax error from unescaped quotes)
- [x] Idle hardware report, advice only (Dec 15 MT: src/saint_observer/idle_hardware.py, command saint-tuner idle-hardware and web route /api/idle-hardware; reports whether an idle integrated GPU, NPU, Optane drive or second GPU was detected and what each could be used for; starts nothing, changes no setting, claims no speedup; unknown means unavailable and is not recommended; non-Linux explains the OS difference; Saint has no NPU engine adapter, so an NPU is advice only; simulated systems only, not run on real Windows or macOS)
- [x] Dense-model advice and auto-fit facts (bf37d2c, bb9384f, integrated by 06d47d1): dense models get advice without MoE-only controls or unmeasured speed claims; focused tests and final full suite pass.
- [x] Speed-levers advice (521da2f, integrated by 06d47d1): report-only, stock weights, existing measurements only, output-changing options remain opt-in and labeled "changes output"; focused tests and final full suite pass.
- [x] Typed-ahead clearing (f786ca9, integrated by 06d47d1): platform-specific handling before approval; Windows remains best effort, and Windows/macOS tests are simulated only; focused tests and final full suite pass.
- [x] Time-to-answer report command (846204c, integrated by b345cac): reads saved responses only; tests and full suite pass.
- [x] Weight audit (4d7e19f, merged by 4d67d6b): report-only GGUF header/tensor details, no weight edits; focused tests and final full suite pass.
- [x] Profile-slow report command (1ba9105): reads existing bench summaries only; focused tests and final full suite pass, no new profile run.
<!-- CHECKLIST END -->


## Measured so far (graph-v1, Laplace RTX 5060 Ti 16 GB, Dec 10, 7:34 to 8:10 PM MST)
| bar | build | decode tok/s, median of all | prompt tok/s, long prefill | same output every rep |
|---|---|---|---|---|
| base | stock b12977, --n-cpu-moe 22 | 33.7 | 331.0 | yes |
| update1-control | crossover 0c602eb6, -cmoe + 8 GiB VRAM expert cache, direct I/O off | 6.5 | 63.2 | yes |
| update1 | same, direct I/O on | 23.8 | 156.9 | yes |

- Direct I/O makes update1 3.7x faster at decode than its own control, but update1 as configured is about 29% slower at decode than base, and base and update1 give different token output (two different builds). The update1 layout puts all experts on the CPU behind the cache, while base keeps 18 layers of experts on the GPU. A fairer update1 bar (direct I/O with --n-cpu-moe 22) still needs a GPU window, and so does the update2 bar.
- Looped smoke tests (decode tok/s per run, greedy, deterministic in every case): looped Qwen4 with 1 pass: 11.0 (cold), 56.6, 57.3. With 2 passes: 13.0 (cold), 51.5, 53.1. Inkling-2-Mini IQ4_NL: 41.3, 43.3, 43.3. These are short smoke runs, not graph-v1 numbers.
- Jin's qwen4.service and llm-swap-proxy.service were confirmed active again at 8:10 PM MST.


## Phase 3 measured (Dec 10, 8:19 to 8:44 PM MST, graph-v1, Laplace RTX 5060 Ti 16 GB)
Fair update1 used the same layout as base (-ngl 99 --n-cpu-moe 22 -fa on --cache-ram 0) on the crossover build, plus the 3072 MiB VRAM expert cache, which LLAMA_MOE_CACHE_DIRECT_IO needs to act (3072 was the largest of 3072/2048/1024 that loaded).

| bar | decode tok/s, median of all | prompt tok/s, long prefill | same output every rep |
|---|---|---|---|
| base (stock b12977) | 33.7 | 331.0 | yes |
| crossover build, no cache | 32.9 | 287.9 | yes |
| crossover + 3 GiB cache, direct I/O off | 39.1 | 481.9 | yes |
| crossover + 3 GiB cache, direct I/O on (fair update1) | 24.8 | 205.9 | yes |

- On this layout the expert cache with direct I/O off is the fastest bar: +16% decode and +46% long-prefill speed over base. Direct I/O on is slower here.
- Step 8 live A/B (12 interleaved pairs on the long prompt, 128 tokens): decode +5.0% median (95% interval -16.9% to +7.0%), prompt +2.6% (interval -21.8% to +3.1%). Verdict: no clear win, so revert. The output was identical in every run.
- The graph and A/B runs disagree on the size of the direct I/O effect. The cause is not established.
- Token output differs between builds on some prompts (the identity check compares within one build only).
- Test fixture note: test_gguf_bytes wrote a 390 MB zero file into /tmp on every suite run (about 10 copies are now in /tmp, and Jin's tmpfs quota is full). The fixture is now sparse, and suites run with TMPDIR on disk under ~/saint-update2-20261210-1905/. Nothing in /tmp was removed.


## Phase 4 measured (Dec 10, 8:50 to 9:17 PM MST, Laplace RTX 5060 Ti 16 GB, stock b12977, base layout, 1 rep)
| spec config | decode tok/s | long prefill tok/s | same output as none |
|---|---|---|---|
| none | 29.4 | 258.9 | 6/6 |
| ngram-mod | 35.8 | 388.6 | 6/6 |
| draft-mtp n1 | 38.2 | 325.2 | 1/6 |
| draft-mtp n2 | 37.6 | 324.4 | 1/6 |
| draft-mtp n3 | 34.8 | 339.1 | 1/6 |
| draft-mtp + ngram-mod | 36.3 | 337.6 | 1/6 |
| draft-dflash2 n3 | 29.3 | 377.1 | 1/6 |
| draft-dflash2 n7 | 24.9 | 166.1 | 2/6 |
| draft-dflash2 + ngram-mod | 26.1 | 231.3 | 2/6 |

- The "none" bar here (29.4) is below the earlier base (33.7). Kimi was compiling on the CPU at low priority during this sweep, so treat the absolute numbers with care. The rows are comparable with each other.
- On this build, greedy MTP and DFlash2 drafting change the output on most prompts, so the draft policy excludes them. ngram-mod keeps the output identical and is the only kept win: +22% decode on this run.
- saint-spec identity check (MTP loaded, same-tree llama-server as reference): the output differs from the reference even at fixed K=0 (first difference at tokens 152, 111 and 249 on code, prose and long), and saint-spec is slower (15.4/16.2/24.7 vs 18.8/29.3/33.6 tok/s). In adaptive mode Saint mostly chose K=0 or 1. A first run was invalid: llama.cpp -f drops the trailing newline of the prompt file, which shifted the output by one token. The check now passes the exact text.

## Phase 8 (Dec 11, 12:05 to 12:30 AM MST)

- Kimi k3 (p8, commit 01d7ee8): IDENTITY-NOTES-2.md traced the K=0 mismatch to n_rs_seq on the target context (7 in saint-spec because --spec-type draft-mtp stays listed, 0 in the server). Fix: clear the spec types when the drafter is off, add --saint-no-draft, print the context settings at startup. Only engine/saint-spec/ files changed.
- GPU window 7 (12:22 to 12:24 AM MST): the reference server ran fine (code, prose, long, 256 tokens each), but the rebuilt saint-spec (saint-spec-bin-p8-002235) crashed with a segfault (exit -11) on its first run, fixed K=0 on code, with an empty log. No identity result yet; steps 22 to 24 stay open. Measured files kept in bench/saint-spec-check-20261211-p8/.
- Next: find the crash (likely in the new startup print or the cleared spec types), rebuild into a new folder, rerun the identity check, then the fixed-K and adaptive speed runs.
- qwen4 and the proxy were restarted and are active; boot settings unchanged.

## Phase 16a GPU window 16 (Dec 11, 3:30 to 3:37 AM MST, saint-spec build-p16a-20261211-3, bench/saint-spec-p16a-20261211-c)

- Single window, one instance (flock). Reference llama-server (same tree) vs saint-spec, greedy 256 tokens. qwen4 and the proxy were restarted and are active, boot settings unchanged. Decode numbers are low because the CPU was busy (load about 7 to 8), so compare rows with each other, not with the 39.74 no-draft bar.
- Fixed K=0: code identical over 256 (md5 92d8d117), long identical over 256 (md5 001416f4); prose diverges at token 221 (saint-spec hit eos after 221 tokens, 0ded6595; the server went on to 256, 05f7cdf2). So the prompt-split fix cured code and long but not prose.
- Fixed K=3: code diverges at 81, prose at 42, long at 105. Adaptive: code identical over 256 (92d8d117), prose diverges at 42, long at 25.
- Decode tok/s (saint-spec vs reference server): K=0 code 16.3 vs 15.9, prose 15.2 vs 21.7, long 32.3 vs 27.9; K=3 15.4 / 13.1 / 22.0; adaptive 13.6 / 16.4 / 24.4. Drafting is not faster than the server here and changes output, so it stays excluded from the lossless bar.

## Phase 16b (Dec 11, about 3:45 to 3:50 AM MST): plain-English pros and cons in every renderer

- Local Qwen4 (direct HTTP call, briefs hermes-brief-07 and 08 condensed) wrote the helper code and tests; the reviewer applied and checked them. speed_ladder rows, recommender engine rows and catalog rows each carry a lay dict (what, pros, cons, who it suits) from hints.LAY, with an honest fallback saying no plain-English entry exists yet. Text output prints the four lines under each row; JSON carries the lay dict. New catalog_json() added.
- Tests added: TestLayTerms (ladder), TestLayTermsInRecommender, TestLayTermsInCatalog (every catalog name has a hints key, text has pros and cons per row, JSON round-trips, hints.lay_problems() is empty). Full suite: 886 passed, 5 skipped. README line 7 md5 unchanged.
- Not done: the upgrade_stacker result is not yet part of the recommender result (the brief marked it optional).

## Phase 17 (Dec 11, about 3:45 to 4:00 AM MST): stacker in the recommender, Lysios zero-edit pieces, engine catalog growth

- Local Qwen4 (direct HTTP, three short briefs, enable_thinking off) drafted the code and tests; the reviewer fixed three glitches and committed. No GPU window, no qwen4 or proxy restart.
- Recommender: recommend() now returns stackable_upgrades (one entry per engine row, from the new upgrade_stacker.stackable_combinations) and the text prints the output-neutral stack, the full opt-in stack, anything left out because it shares a lane, and the plain-English what/pros/cons/who of every method that appears.
- Two new stacker methods: turboquant_kv (lane kv_layout, so it cannot stack with kv_cache_type or attention_variant) and thinking_budget (lane reasoning_length). Both change output and stay opt-in. Stock llama.cpp: TurboQuant not supported (no turbo3/turbo4 in the reference help), thinking budget supported (--reasoning-budget and --logit-bias are in the reference help). The six other adapters answer unknown, not a guess. The atomic-llama-cpp-turboquant fork is added to the stacker with TurboQuant supported.
- hints.thinking_budget_hint(): advice text only, labeled opt-in and output-changing, measures wall-clock time to a finished answer rather than tokens per second, zero weight edits.
- gguf_audit.py plus the saint-tuner gguf-audit subcommand: strictly read-only (SHA-256 against an optional pin, header and tensor-bounds checks, tokenizer metadata checks, and SHA-256 fingerprints of the weight rows of control and thinking-tag tokens against optional trusted row pins). A shared row only warns when it involves a special or thinking-tag token, because unused control tokens share one untrained row in the real Qwen4 file (checked read-only with --no-hash: verdict ok). Exit code 0 ok, 1 warn, 2 alert.
- Catalog: +3 general (atomic-llama-cpp-turboquant, prismml-llama.cpp, mlx-vlm) and +5 specialized (foundry-local, litert-lm, geniex, fastflowlm, lamq) = 20 + 14 = 34 rows, each with hints.LAY entries; lamq is labeled as needing its own compiled checkpoints, output changing, README speeds from an M5 Max and an H100 and not measured here.
- Local Qwen4 note: the server dropped the literal think tags from one brief, so the first gguf_audit draft contained garbage think-tag handling; the reviewer rewrote that block by hand (THINK_TAGS).
- Tests added: stacker P17 methods and combinations, recommender stackable upgrades, thinking budget hint (22), gguf_audit (18 incl. CLI). Full suite: 934 passed, 5 skipped. README line 7 md5 8a06796ca325bdee3c76ed18866efabb unchanged. No file or folder removed.

### Phase 16a follow-up diagnosis (read-only, no GPU)

- saint-spec K=0 prose tokens 0 to 220 are identical to the server (first diff at index 221). The stop is not a numeric gap: the reference harness sends ignore_eos true (bench/saint_spec_check/run_check.py), so the server sampled past the end-of-sequence token (248044, an end-of-generation token) while saint-spec stops at the first end-of-generation token. Fix is on the saint-spec side (an ignore_eos option, or compare against a reference run without ignore_eos), not in the model path.
- K greater than 0: token flips at prose 42 and long 105 (K=3) and long 25 (adaptive) are near-tie argmax flips. On the hybrid Gated-DeltaNet layers the verify pass decodes K+1 tokens in one batch, a different compute shape than the one-token decode the server and K=0 use, so the recurrent state and the logits differ in the last bits. On partial acceptance saint_loop.h restores the full recurrent checkpoint and replays the accepted tokens as another batch (a third shape), so the rounding drift is carried forward into later tokens. This is inferred from the code and the earlier logit dumps; a logits dump at those positions would prove it.

### Roadmap notes (planned, not built)

- GPU optimization layer: Saint's own opt-in module behind a bold red warning, explicit confirmation, hardware eligibility checks and a rollback path. Any GPL-2.0 kernel-module pieces stay in a separate package so the Apache 2.0 core stays clean. Never auto-applied.
- Future audited weight-level tuning: an accessible, audited way to edit weights, only as an explicit user choice; today Saint makes zero weight edits.
- Clean-room, TritFabric-inspired ideas for Saint's own engine: disk prefix snapshots (KV plus recurrent Gated-DeltaNet state, saved and restored from SSD), heterogeneous bandwidth pooling (ship small activations over PCIe, keep weights pinned across separate memory controllers), and zero-overhead ternary kernels (lines up with Setun Labs). Also LookAtMyQuant cold-expert streaming and Atomic Chat TurboQuant and agent-CLI launch snippets.



## P20 speedup campaign (2026-12-11 04:26 to 04:54 MST), GPU window 20

All on Qwen4-35B-A3B-Q4_K_M.gguf, graph-v1 prompts, 2 reps (exploratory, not the 3-rep graph protocol), no weight edits. Update 1 reference: 39.1 decode / 481.9 long prefill.

| config | decode median | long prefill | VRAM loaded | identical across reps |
|---|---|---|---|---|
| crossover cache 2048 + MTP draft n-max 2 | 32.45 | 373.1 | 15022 MiB | yes |
| crossover cache 2048 + MTP draft n-max 3 | 18.38 | 343.0 | 15022 MiB | yes |
| crossover cache 1536 + n-cpu-moe 20 + KV q8_0 | 24.77 | 529.5 | 14144 MiB | yes |

None of these beat Update 1 on decode; KV q8_0 + n-cpu-moe 20 gave +10% long prefill (529.5 vs 481.9) but lost decode. Not counted as the Update 2 bar.

Disk prefix snapshot (stock b12977, long prompt 3496 tokens, /slots save, erase, restore): cold TTFT 15701 ms, restored TTFT 144.8 ms (restore 79.4 ms + 4 tokens 64.8 ms), 108x; slot file 288 MB, SHA-256 unchanged after restore; next 32 greedy tokens identical (md5 6a3e6f70). Cold was the first request after load. Against Update 1's 481.9 tok/s prefill (about 7.3 s for this prompt) the restore is about 50x faster for a repeated long prompt.

ik_llama.cpp (40d4ad0) has qwen4exp support in source; CUDA build was paused for clean CPU during Qwen4 drafting and the GPU window, resumed after; not benchmarked yet. Host RAM is 14 GiB, so -rtr (repack the 36 GB model into RAM) is not possible.
Draft models on disk: mtp-Qwen4-35B-A3B-Q4_K_M.gguf (used above), saint-addons DFlash2 Q8_0 (not tested yet), /mnt/models/qwen-draft/Qwen3.5-0.8B-Q8_0.gguf (different family, vocab not checked).


## P21 speedup campaign (2026-12-11 05:01 to 05:10 MST), GPU window 21

All on Qwen4-35B-A3B-Q4_K_M.gguf, graph-v1 prompts, 2 reps, no weight edits, ik_llama.cpp build paused (SIGSTOP) during the window for clean CPU. Raw logs: bench/speedup-p21-20261211/.

| config | decode median | long prefill | VRAM loaded | identical across reps | md5 matches same-window Update 1 control |
|---|---|---|---|---|---|
| Update 1 control (crossover cache 3072, direct I/O off), same window | 37.22 | 472.0 | 14900 MiB | yes | reference |
| crossover cache 2560 + DFlash2 Q8_0 draft, n-max 8 | 17.22 | 457.6 | 15408 MiB | yes | no (0/6 prompts) |
| crossover cache 4096 + KV q8_0 + n-cpu-moe 22 | crashed (CUDA resource allocation failed during the run) | | 15840 MiB | n/a | n/a |
| ik_llama.cpp -fmoe | not run: CUDA build still compiling (about 38 percent) | | | | |

DFlash2 draft acceptance was 12 to 36 percent (mean accepted length 1.9 to 3.5), so drafting cost more than it saved on this card, and its output did not match the base model's tokens, so it is disqualified from the lossless bar. The 3584 MiB KV q8_0 fallback did not run because the 4096 attempt loaded and then crashed mid-run (script fallback only triggers on load failure). None of the P21 configs beat Update 1; no new graph was made. The Update 2 bar still needs a real decode win (ik_llama.cpp once built, or a lossless K>0 path).

## Phase 22 (Dec 11, code only, no GPU window): find-models, guided start, local web UI

Three clean-room modules, all written from scratch, all passing the no-delete and no-overwrite AST scans with the allow-lists untouched:

- find_models.py (saint-tuner find-models): read-only PC model locator for non-technical users. Searches Ollama (manifests resolved to their blobs), LM Studio, the Hugging Face cache, ~/models, ~/Downloads and any --dirs; groups multi-part GGUF shards; estimates fit (fits-gpu / fits-with-cpu-offload / fits-ram-only / too-big / unknown) against VRAM (a read-only nvidia-smi query, only when it exists) and RAM (/proc/meminfo), with the hardware dict injectable for tests. Plain-English what/pros/cons/who per format and overall, plus a small shared theme.py (halo banner, plain headings, ANSI gold only on a terminal with NO_COLOR unset).
- guided_start.py (saint-tuner start): three steps (hardware, models, an ordered plan) built from find_models, cpu_topology, gpu_bandwidth and engine_recommender, plus cold-expert and bandwidth-pool advice when the chosen model is a readable GGUF. Every action carries what/pros/cons/who. Without --apply it is advice only; with --apply it needs --yes or an interactive y on a real terminal (else exit 2, nothing written), then writes a timestamped profile JSON, a timestamped backup record and an append-only audit line under the state directory, all through the existing exclusive-create helpers, and prints the mv -n undo command. Model weights are never touched; nothing is started, stopped or enabled.
- web_ui.py (saint-tuner ui): stdlib http.server only, binds 127.0.0.1 unless --allow-non-local (with a warning), single-page Angel/Saint theme (halo gold accents, alabaster/obsidian cards, prefers-color-scheme plus a toggle, zero external resources). Routes: / , /api/hardware-and-models, /api/plan, /api/benchmarks (Base 33.7/331.0, U1 39.1/481.9, U1 same-window control 37.22/472.0, U2 no-draft 39.74/469.6, DFlash2 17.22 disqualified, ik_llama not run: null), /api/gpu-unlock (red warning, checkbox-gated commands, Apache 2.0 Saint code vs external kernel/driver patches marked, prints only), POST /api/export-results (sanitizes via results_export.build_bundle, writes no file). 404/405/413 handled; no file is ever served, written or deleted.

Tests: tests/test_find_models.py, tests/test_guided_start.py, tests/test_web_ui.py (fake trees under tmp_path, injected hardware and fakes, nothing deleted).


## P22 GPU windows 22, 22b, 22c (Dec 11, 8:56 to 9:19 AM MST), DFlash2 tuning and ik_llama.cpp

All on Qwen4-35B-A3B-Q4_K_M.gguf, graph-v1 prompts, greedy, 2 reps (exploratory), no weight edits. Each server ran in its own systemd-run --user scope with MemoryMax=10G and managed-oom kill, so systemd-oomd could not touch Grok Bot. Raw logs: bench/speedup-p22-20261211/ on omarchy. Nothing deleted, nothing written to /tmp, no sudo, no push.

| config | decode median | vs U1 control | long prefill | VRAM loaded / after | identical across reps | output match vs U1 control |
|---|---|---|---|---|---|---|
| u1-control-scoped (MemoryHigh=8G, throttled) | 26.73 | -30% | 340.1 | 14886 / 15036 MiB | yes | 6/6 |
| u1-control-scoped-nohigh (crossover cache 3072, direct I/O off) | 38.09 | reference | 471.1 | 14886 / 15036 MiB | yes | reference |
| df-xb-n3 (crossover cache 2560 + DFlash2, n-max 3) | 32.63 | -14.3% | 433.8 | 15384 / 15632 MiB | yes | 2/6 (math, json) |
| df-xb-n4-pmin05 (crossover cache 2560 + DFlash2, n-max 4, p-min 0.5) | 33.05 | -13.2% | 437.8 | 15378 / 15650 MiB | yes | 0/6 |
| df-stock-n4 (stock b12977, n-cpu-moe 22, DFlash2 n-max 4) | 30.19 | -20.8% | 333.5 | 12828 / 12972 MiB | yes | 1/6 (json) |
| ikc-ncm22-f16 (ik_llama.cpp 40d4ad0, -ncmoe 22, GGML_CUDA_NO_PINNED=1) | 35.16 | -7.7% | 321.4 | 12034 / 12106 MiB | yes | text 1/6 (json) |
| ikc-ncm22-kvq8 (same + KV q8_0) | 35.48 | -6.9% | 260.5 | 11958 / 12030 MiB | yes | text 1/6 (math) |

MemoryHigh=8G throttled the first control (26.73 vs 38.09 without it), so every later run used only MemoryMax=10G plus managed-oom.

DFlash2 acceptance (per prompt, rep 0): n3 code 150/314, math 154/302, json 158/290, prose 104/451, agentic 138/348, long 161/282, total 865/1987 = 43.5%. n4 p-min 0.5 code 156/254, math 146/266, json 157/254, prose 85/198, agentic 117/204, long 163/223, total 824/1399 = 58.9%. stock n4 code 166/353, math 158/387, json 160/378, prose 113/565, agentic 135/478, long 163/364, total 895/2525 = 35.4%. Shorter drafts and p-min 0.5 lifted acceptance well above P21's n-max 8 (17.22 tok/s), but every DFlash2 config is still slower than the no-draft Update 1 control, and none reproduces the control's tokens on all prompts, so DFlash2 stays disqualified from the lossless bar. The df-xb-n4-pmin05 long prompt decode fell from 30.98 (rep 0) to 8.73 tok/s (rep 1) with the same acceptance, an unexplained stall.

ik_llama.cpp: windows 22 (port 18192, "couldn't bind to server socket") and 22b (killed while "Allocating 23.37 GiB of pinned host memory", over the 10G scope cap) never loaded. Window 22c with GGML_CUDA_NO_PINNED=1 loaded and ran both configs. ik_llama.cpp does not return the tokens array, so its tokens_md5 is the empty-list hash d7517139 on every prompt and cannot be compared; text md5 matches the control on only 1/6 prompts per config. Its prose prompt stopped early (208 tokens f16, 232 tokens kvq8, instead of 256). It is slower than Update 1 on decode and much slower on long prefill, so it is not an Update 2 speedup.

Result: no P22 config beat the same-window Update 1 control (38.09 decode / 471.1 long prefill). README line 7 md5 still 8a06796ca325bdee3c76ed18866efabb. Code commit db6979f (1255 passed, 5 skipped). After the window, qwen4.service and llm-swap-proxy.service were both active (restored by the script's trap at 9:19 AM MST).


## Phase 23 (Dec 11 2026, 9:35 to 9:50 AM MST)

Kimi sprint (speed ladder live-run fixes and roofline/break-even CLI wiring): NOT RUN. Kimi Code CLI (kimi-code/k3, 2.9.1) returned 429 APIProviderQuotaExhaustedError, "You've reached your weekly (7-day) usage limit", on the brief and on a trivial test prompt. The one batched brief is ready at briefs-p23-20261211/brief-p23-kimi.txt with launcher launch-p23-kimi.sh (outside the repo, in /home/jin/saint-update2-20261210-1905). No code changed, no commit made, HEAD stays db6979f. The seven open issues on the speed ladder line and the roofline/break-even CLI wiring remain open.

GPU windows 23 and 23b (Dec 11 9:38 to 9:50 AM MST, bench/speedup-p23-20261211), ik_llama.cpp 40d4ad0, Qwen4-35B-A3B-Q4_K_M.gguf, ctx 8192, 2 reps, GGML_CUDA_NO_PINNED=1, own systemd user scope with MemoryMax=10G and no MemoryHigh. Same-window-protocol Update 1 control from P22: 38.09 decode, 471.1 long prefill.

| Config | Decode tok/s | vs U1 | Long prefill tok/s | VRAM loaded / after (MiB of 16311) | Same text on 2 reps | Text match vs U1 control |
|---|---:|---:|---:|---|---|---|
| ikd-ncm16-kvq8 (-ncmoe 16, KV q8_0) | 56.59 | +48.6% | 915.6 | 14670 / 14734 | yes | 0/6 (prose stopped at 251 tokens) |
| ikd-ncm15-kvq8 (-ncmoe 15, KV q8_0) | 58.95 | +54.8% | 826.3 | 15102 / 15164 | yes | 0/6 |
| ikd-ncm14-kvq8 (-ncmoe 14, KV q8_0) | 63.47 | +66.6% | 1014.2 | 15608 / 15668 | yes | 0/6 (prose stopped at 202 tokens) |
| ikd-ncm16-f16 (-ncmoe 16, f16 KV) | 56.74 | +49.0% | 978.7 | 14746 / 14808 | yes | 0/6 (prose stopped at 217 tokens) |
| ikd-ncm13-kvq8 (-ncmoe 13) | none | none | none | cudaMalloc out of memory for a 489 MiB compute buffer | none | none |

Result: ik_llama.cpp at -ncmoe 14 to 16 beats the Update 1 control by 49 to 67 percent on decode and about 1.75 to 2.15x on long prefill (the P22 -ncmoe 22 runs lost to it). Best so far is -ncmoe 14 with KV q8_0 at 63.47 decode and 1014.2 long prefill, using 15608 of 16311 MiB (703 MiB headroom); -ncmoe 13 does not load, so 14 is the ceiling on this card at ctx 8192. Caveat: ik_llama.cpp does not return a tokens array and its text differs from llama.cpp on every prompt (0/6 text md5 matches vs U1, so it is NOT output-identical; it must be labeled "changes output" and stays opt-in, different engine and kernels). Fused MoE is on by default in this build (help shows only -no-fmoe, --no-fused-moe, default enabled); no explicit -fmoe flag exists. ncm12 was skipped because ncm13 failed to load.

Window safety: both windows ran under one flock, stopped llm-swap-proxy and qwen4, restored qwen4 first then the proxy by EXIT trap. GPU WINDOW DONE logged at 9:46:14 AM MST (logs/gpu-window23.log) and 9:50:23 AM MST (logs/gpu-window23b.log); qwen4.service and llm-swap-proxy.service both active afterwards. No game was running. README line 7 md5 unchanged (no README edit). Nothing deleted, nothing written to /tmp.

## Phase 24 (Dec 11, 2026): roofline CLI, ladder lay rows, P23 brief audit
- Audit of brief-p23-kimi.txt: items 1-7 of the live-run issues were already fixed in P12 (bench/ladder_live/FIXES-P12.md, tests/test_ladder_live_p12.py), so the stale open-issues list on the speed ladder line above is closed. Live smoke on omarchy (bench/ladder_live/run_live.py, read-only): model label Q4_K_M, ngram-mod prompt tok/s equals the current row (331.0), stacked row has an estimate (481.9 prompt, 47.6 decode), detect_all rows carry names, no row marked as not fitting.
- Still open and done now by local Qwen4 (direct HTTP, briefs A to C in tmp-p24-165759/qwen; reviewer fixed one wrong test assertion where Qwen4 treated drafting "off" as a bool): new subcommand saint-tuner roofline (src/saint_observer/roofline_cmd.py, tests/test_roofline_cmd.py) with ceiling, fraction reached, draft break-even guard and a lay dict; it never invents bandwidth (--bandwidth-gbs or --gpu spec-sheet table). gpu_bandwidth.known_gpus() added. The ladder current row and stacked row now carry real lay terms (hints keys ladder:current and ladder:stacked, tests/test_p24_ladder_lay.py) instead of the "no plain-English entry" fallback.
- Full suite: 1286 passed, 5 skipped. README line 7 md5 unchanged. Zero removal commands.
- Prior-work note: ideas/project-saint-heterogeneous-silicon-2026-12-11.md.


## Phase 25 (2026-12-11, 10:07 to 10:50 AM MT)

### Heterogeneous silicon in bandwidth-pool (commit 29f29d6)
- New read-only probe src/saint_observer/silicon_probe.py (lsblk, /sys/class/drm, nvidia-smi, /proc/swaps; no sudo; empty lists plus a note on non-Linux or missing tools). Tiers: optane_cold_experts, nvme_cold_experts, igpu_draft (with the DDR contention warning when experts are CPU-offloaded), second_gpu_draft_kv. Every tier carries what/pros/cons/who, enforced by tests.
- Module and tests written by local Qwen4 (127.0.0.1:8080), reviewed line by line. Fixes: Optane pros wording (no wear-free or cheaper-per-GB claim), swap match for sdX partitions, test fixture wrote procfs to the wrong path (the in-swap test caught it).
- saint-tuner bandwidth-pool probes by default; --no-silicon skips it. plan() stays pure (silicon passed in).
- Live on Laplace: 1 discrete (NVIDIA GeForce RTX 5060 Ti, card1), 1 integrated (AMD Radeon 610M Granite Ridge, card0, amdgpu), 3 Optane (nvme1n1, nvme2n1, nvme4n1, INTEL MEMPEK1J016GAD 14.4 GB each), 2 other NVMe (KIOXIA 1 TB, Patriot P400L 1 TB). optane_in_swap 0: active swap is /swap/swapfile plus zram0 only, so the Optanes are not in active swap right now.
- pytest 1311 passed, 5 skipped. README line 7 md5 8a06796ca325bdee3c76ed18866efabb.

### Stock NVFP4 GGUF
- HF: no NVFP4 GGUF in unsloth, ggml-org, bartowski, lmstudio-community or mradermacher Qwen4-35B-A3B repos. Most NVFP4 repos are safetensors, and many are abliterated/uncensored/heretic (skipped). The only stock NVFP4 GGUF found: Avifenesh/Qwen4-35B-A3B-NVFP4-MTP-GGUF (card: base_model Qwen/Qwen4-35B-A3B, base_model_relation quantized; experts NVFP4, rest Q8_0; GGUF general.name "Qwen4 35B A3B", no abliterated/uncensored strings). Third-party quantizer, not an official Qwen or ggml-org file.
- Downloaded Qwen4-35B-A3B-NVFP4-Q8.gguf (21,211,576,256 B) and Qwen4-35B-A3B-ngram-table-Q8_0.gguf (21,760,490,368 B), both sha256 OK against HF LFS oids, to /home/jin/models/qwen4-nvfp4-stock/ (/mnt/models is mounted read-only, and remounting needs sudo).
- Engines: llama.cpp b12977 has NVFP4 kernels and --ple; ik_llama.cpp 40d4ad0 has --nvfp4-precision and --ngram-file.

### GPU windows 25 and 25b (MemoryMax=10G scope, no MemoryHigh; qwen4 then llm-swap-proxy restored, both active; GPU WINDOW DONE 10:37:51 and 10:46:51 AM MT)
| Config | Decode tok/s (graph-v1 median) | Long prefill tok/s | SVG+JS tok/s | VRAM MiB | Acceptance | Same output across reps |
|---|---:|---:|---:|---:|---:|---|
| U1 control (P22) | 38.09 | 471.1 | n/a | 15,036 | n/a | yes |
| P23 ik Q4_K_M -ncmoe 14 kvq8 | 63.47 | 1,014.2 | 63.46 | 15,631 | n/a | yes |
| b12977 NVFP4 --n-cpu-moe 14 kvq8 | 56.13 | 1,144.1 | 56.93 | 14,904 | n/a | yes |
| b12977 NVFP4 --n-cpu-moe 12 kvq8 | 55.99 | 1,233.5 | 57.39 | 15,770 | n/a | yes |
| b12977 NVFP4 ncm18 + DFlash2 n4 p-min 0.5 | 49.36 | 472.6 | 69.43 | 14,189 | 0.595 std / 0.626 SVG | no on std, yes on SVG |
| b12977 NVFP4 ncm18 + DFlash2 n8 p-min 0.5 | 50.13 | 772.6 | 60.75 | 14,191 | 0.526 std / 0.515 SVG | yes |
- DFlash2 at ncm14 ran out of VRAM (CUDA OOM at 15.8 GB); ncm18 fits.
- ik_llama.cpp NVFP4 did not load at -ncmoe 14 or 16: it read the n-gram table into a 27,358 MiB resident CPU buffer (not mmap), over the 10 GiB scope cap; log stops during load. Window 25 ik runs also hit a port bind clash, fixed in 25b with a port per config.
- Takeaway: on a 16 GB card with experts partly on the CPU, NVFP4 does not beat ik Q4_K_M for decode (56 vs 63.5); it wins long prefill (1,233 vs 1,014). Best SVG+JS is NVFP4 + DFlash2 n4 at 69.43 tok/s (+9% over Q4_K_M ik on the same prompt). Nowhere near 732; that figure needs most of the model resident in VRAM.
- Raw data: bench/speedup-p25-20261211/.

## Phase 26 (2026-12-11, 10:52 to 11:10 AM MT)

### Track 1: the 10 GiB cap and ik_llama.cpp NVFP4 (cap kept ON)
- Diagnosis from source (ik_llama.cpp 40d4ad0): import_nvfp4 in src/llama-model-loader.cpp converts the file's 120 NVFP4 tensors to NVFP4_KS at load and turns mmap off for the whole model ("mmap is off" in the P25 log). With mmap off and no extra flag, the n-gram tensor (per_layer_token_embd, 20.27 GiB) is copied into an anonymous heap buffer, which the kernel can only free by swapping it out. Under MemoryMax=10G that load cannot finish. Clean file-backed pages are different: they are charged to the same cgroup, but the kernel drops them at memory.max before it ever calls the OOM killer.
- ik already ships the fix: -dple / --defer-ple (default off). In src/llama.cpp it keeps the file mapping for deferred tables even when mmap is off (keep_ple_mapping), skips bulk prefetch for that file, and apply_ple_mmap_policy sets MADV_RANDOM plus MADV_DONTNEED on the table range, so rows fault in on lookup and stay reclaimable. P25 did not pass the flag. No code patch was needed and none was built; the P20 build was used unchanged.
- Mainline b12977 loaded the same model with --ple under the same cap in P25; its loader was not read in source this phase.
- GPU window 26 (10:55 to 11:00 AM MT, MemoryMax=10G scope, no MemoryHigh; qwen4 then llm-swap-proxy restored, both active, enablement unchanged; GPU WINDOW DONE 11:00:45 AM MT):

| Config | Decode tok/s (graph-v1 median) | Long prefill tok/s | SVG+JS tok/s | VRAM MiB | Same output across reps |
|---|---:|---:|---:|---:|---|
| P23 ik Q4_K_M -ncmoe 14 kvq8 (reference) | 63.47 | 1,014.2 | 63.46 | 15,631 | yes |
| b12977 NVFP4 --n-cpu-moe 14 kvq8 (P25) | 56.13 | 1,144.1 | 56.93 | 14,904 | yes |
| ik NVFP4 --defer-ple -ncmoe 14 kvq8 (new) | 59.03 | 1,008.7 | 59.10 | 15,309 | yes |

- Scope memory for ik NVFP4 --defer-ple ncm14 (cgroup v2 files): after load current 8.07 GiB, peak 8.93 GiB of 10 GiB, anon 6.61 GiB, file 1.42 GiB; after both benches anon 7.47 GiB, file 0.07 GiB; memory.events max 0, oom 0, oom_kill 0. The 20.27 GiB table now lives on the file and only touched rows use RAM.
- ik NVFP4 -ncmoe 12 failed on VRAM, not RAM (cudaMalloc of a 489 MiB compute buffer).
- Takeaway: the cap problem is solved with a flag. ik NVFP4 beats b12977 NVFP4 on decode (+5%) but stays below ik Q4_K_M (63.47), so ik Q4_K_M ncm14 stays the decode leader. Saint advice: whenever an engine loads a PLE or n-gram table with mmap off, pass --defer-ple (ik) so the table stays file-backed.
- Raw data: bench/speedup-p26-20261211/.

### Track 1: system and kernel options (documented only; nothing below was run, all need Jin's approval and sudo)
- Facts read without sudo: kernel 7.3.6-15-omarchy, cgroup v2 with memory.reclaim present, MGLRU on (lru_gen 0x0007), swappiness 1, THP madvise, zswap off (enabled N) with zram0 7.4 GiB at priority 100 plus /swap/swapfile 14.7 GiB, io_uring allowed (io_uring_disabled 0), unprivileged_userfaultfd 0. /tmp is tmpfs and held 6,030 MiB at window start.
- The three Optane M10 drives (nvme1n1, nvme2n1, nvme4n1, 13.4 GiB each, 512 B logical blocks, kyber scheduler, read_ahead 128 KiB) carry swap signatures but are not in active swap. The device nodes are root:disk 0660 and jin is not in the disk group, so userspace O_DIRECT or io_uring on them needs sudo first.
- Option A (cold tables on Optane): build one filesystem across the three Optanes (about 40 GiB, enough for the 20.3 GiB n-gram table or cold experts) and read it with O_DIRECT plus io_uring or plain pread. Optane random 4 KiB reads are several times lower latency than the NAND drives, which is what sparse row lookups need. Needs sudo, and formatting replaces the current swap signatures, so it is Jin's call.
- Option B (more swap headroom for anon pages): swapon the Optanes at a priority between zram (100) and the swapfile. This only helps anon pages; with ManagedOOMSwap=kill, systemd-oomd watches total swap use, so extra fast swap delays kills. Needs sudo.
- Option C (no sudo, already possible): the scope can write memory.reclaim on its own cgroup to drop cold file pages early, and MemorySwapMax=0 on the scope would keep a model's anon pages out of swap entirely. Not needed now that --defer-ple keeps the table file-backed.
- Option D: rebooting frees the 6 GiB held in /tmp, which is RAM every model run competes with. Not done; Jin decides when.

### Track 3: saint-spec K greater than 0 (steps 22 to 24)
- Control run in window 26 (bench/saint-spec-p26-kcontrol-20261211, runner bench/saint_spec_check/k_control_p26.py): the STOCK reference llama-server from the same tree, with the same MTP drafter (draft-mtp, n-max 3), against the P18 no-draft reference: code first diff at 81, prose 42, long 105.
- saint-spec fixed K=3 (P16a) against that stock drafting run: code identical 256/256, long identical 256/256, prose identical through token 214 (that P16a run had no --ignore-eos and stopped at eos at 216).
- Conclusion: saint-spec K=3 produces exactly the tokens stock llama.cpp produces when it drafts with the same drafter. The drift from no-draft greedy is a property of llama.cpp's multi-token verify (a K+1 batch takes a different kernel path than a 1-token decode), not a saint-spec bug, and the P19 rollback reading holds. A bit-exact match to no-draft greedy would need batch-invariant kernels, which is not a straightforward fix. Steps 22 to 24 stay open against the no-draft bar; against stock llama.cpp speculative output saint-spec K=3 is identical. Adaptive diverges from the stock K=3 run (code 81, prose 105, long 25) because it picks different K per step, so it follows a different verify batch schedule.

### Track 3: step 33 looped A/B
- Not run. The P9 stop note set the condition "rerun after a reboot frees /tmp", and /tmp still held 6,030 MiB in RAM at the start of window 26, so a run now would repeat the unclean conditions.

### Track 2: TensorFold
- Engine (Apache 2.0) is ThinkOffApp/TensorFold branch phone-preview (commit dfc9e456c); the tensorfold-iphone app repo itself is AGPL-3.0 and links the engine as a prebuilt library. Study note: ~/Projects/research-skill-graph/ideas/project-saint-tensorfold-cache-study-2026-12-11.md.


## Phase 27 (Dec 11, 5:00 to 5:30 PM MST): findings, live step 29, figure, saint-race, release notes

- Fawn: no public @fawnunwrap repo yet (GitHub user and repo search empty, web search finds only the Dec 10 promise to open source after the next checkpoint). Step 35 waits.
- Local Qwen4 (direct HTTP, single-shot, no hermes loop) drafted update2_findings.py, its tests, the four new LAY entries and the release notes; Eros reviewed: server flags in the rows corrected to the real argv from each meta.json (KV q8_0 and the PLE/ngram flags were missing), check messages fixed, release notes given a promises section and the residency note.
- saint-tuner findings (new subcommand): rows, speedups (U2 vs U1 +66.6% decode, 2.15x prefill; vs Base +88.3% from the rounded rows, +88.1% from the raw 33.75; NVFP4 prefill 2.62x U1; DFlash2 SVG+JS +9.4%), --defer-ple hint and TensorFold hints; --check REPO compares every number with its summary.json (0 problems).
- Caveat found while checking: ik_llama.cpp runs record tokens_md5 of an empty list (the ik server returns no token ids), so their identity_across_reps is trivially true; text identity vs stock llama.cpp was 1/6 in P22. That is why every ik row is labeled changes output.
- GPU windows 27 (5:07 to 5:09 PM), 27b (5:09 to 5:11 PM), 27c (5:13 to 5:17 PM MST): one instance each (flock), restore trap restarted qwen4 then the proxy, both active after each, boot enablement unchanged (qwen4 disabled, proxy enabled). No game running. /tmp held 6,030 MiB.
- Full suite on omarchy 1327 passed, 5 skipped; box 1326 passed, 6 skipped. README line 7 md5 8a06796ca325bdee3c76ed18866efabb unchanged. Nothing deleted, nothing written to /tmp, no sudo, no push.
- Still open: step 33 (needs a reboot to free /tmp), step 35 (fawn's repo), 23/24 speed wins (drafting is not faster here), 25/26/31 (Update 3), DM to fawn after release (Jin sends).
- [~] 32 Cliff early warning (zram approach rate), report-only: code and tests pass (2129762; final suite c2adcb5). Acceptance replay (0800fdc, merged by 14b4bb6) on real crexp logs: raw records cannot warn because required top-level keys are absent; derived per-session replay had 2 early, 0 late, 78 missed, 0 false alarms across 80 episodes. It led amber in 20/44 comparable episodes, tied in 24/44, and never led less; the rule kept 2/20 sessions. Results are mixed and item remains open for Jin's decision.
- [x] 43 OS and capability sensor (oslayer.py, saint-tuner os), unknown means unavailable, per-feature OS explanations; unit-tested on simulated platforms
- [~] 44 Update 1 commands on Windows and macOS via osport.py; apply and rollback refuse with a per-feature explanation on non-Linux (systemd drop-in is Linux-only); unit-tested on simulated platforms only, not run on a real Windows or macOS machine
- [~] 44b apply and rollback on Windows and macOS persist the approved setting in the state dir with approval, logging and rollback; Saint cannot restart the engine there so the user does; simulated platforms only, not yet run on a real Windows or macOS machine
