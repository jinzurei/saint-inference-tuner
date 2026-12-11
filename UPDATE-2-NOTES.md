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
