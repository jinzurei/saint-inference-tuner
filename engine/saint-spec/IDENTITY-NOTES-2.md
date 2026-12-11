# saint-spec identity notes 2 (Dec 11, 2026, analysis only, no GPU run)

Follow-up to IDENTITY-NOTES.md. Measured: bench/saint-spec-check-20261210-p5/result.json,
the rerun after identity fix 1 (commit be3b781: no drafter at fixed K=0, prompt batch
with logits on the last token, -b 4096 on both engines). Result: fixed K=0 matches the
reference server on "code" for all 256 tokens, diverges at token 15 on "prose" and at
token 25 on "long". The reference is stable across -b 2048 / -b 4096.

Model fact that matters below: the target is arch qwen4exp (GGUF general.architecture,
read from the file header). It is a hybrid: delta-net SSM layers plus full attention
every 4 layers (qwen4exp.ssm.* and qwen4exp.full_attention_interval = 4 in the GGUF
metadata), no sliding window. qwen4exp is in llm_arch_supports_rs_rollback()
(src/llama-arch.cpp:1551) and in the rs_replay arch list (src/llama-context.cpp:195),
so cparams.n_rs_seq > 0 is honored on this model, not clamped.

## Table of differences, saint-spec fixed K=0 vs the reference server

Classes: "can change numerics" (different values possible), "speed only", "no effect".

| # | Difference | saint-spec side | server side | Class |
|---|------------|-----------------|-------------|-------|
| 1 | n_rs_seq on the TARGET context: 7 vs 0. saint passes --spec-type draft-mtp, so need_n_rs_seq() returns draft.n_max = 7 even when the drafter is skipped at K=0; the server has no spec types, so 0 | common/common.h:418-429, applied at common/common.cpp:1750; kept and rs_replay set at src/llama-context.cpp:186-199 (spec_off at engine/saint-spec/saint-spec.cpp:67 does not clear the types) | same common.cpp:1750 via common_init_from_params at tools/server/server-context.cpp:1341 with empty params.speculative | can change numerics |
| 1a | Recurrent state buffers get the replay layout: n_pend = n_rs_seq + 1 = 8 pending columns, extra spk/spv/spgb buffers, widened r rows | src/llama-memory-recurrent.cpp:109-137 | same file with n_rs_seq = 0: plain layout, no spk/spv/spgb | can change numerics (layout), speed (more VRAM) |
| 1b | Every ubatch, prompt and decode, builds the replay conv/scan nodes instead of the plain ones (get_rows + concat + transpose conv input, gdn with pending slots); the plain conv store is the n_rs_seq == 0 branch | src/models/delta-net-base.cpp:137-198 and 200-319 (replay paths), inputs at src/llama-graph.cpp:4273-4296 (n_pend at 4280) | src/llama-graph.cpp:4348-4359 (plain conv store) and the non-replay model paths | can change numerics (different node sequence and kernels each step; intended same math, never measured), speed |
| 1c | Ubatch splitting keeps the trailing 1 + n_rs_seq = 8 tokens of each seq in one ubatch; for the 3465-token prompt the 512-token ubatch boundaries shift vs keep-tail 0 | src/llama-memory-hybrid.cpp:88-92 | same call with third argument 0 | can change numerics for the long prompt (different per-ubatch kernel shapes); no effect on the 24/29-token prompts (single ubatch either way) |
| 1d | Partial seq_rm via RS rollback becomes available; at K=0 spec == nullptr so the checkpoint paths that would use it never run | src/llama-memory-recurrent.cpp:1514,1525; engine/saint-spec/saint-spec.cpp:90 | n_rs_seq = 0, no RS rollback | no effect at K=0 |
| 2 | Sampler prompt history: the server accepts every prompt token into the sampler before the first sample; saint accepts only generated tokens | engine/saint-spec/saint-spec.cpp:125-126 (first accept is the first generated token) | tools/server/server-context.cpp:489-511, called at 4537 | no effect under the run params (penalty_repeat 1.0, dry 0, top_k 1, temp 0 end in the greedy sampler, common/sampling.cpp:411-414; history-using stages are inert); latent if penalties are ever enabled |
| 3 | Decode submission mechanics: server renders sub-batch views, yields to a task queue, calls llama_synchronize when the batch has outputs; saint calls llama_process directly | engine/saint-spec/saint-spec.cpp:121,182 | tools/server/server-context.cpp:4637-4676 | speed only (same llama_process entry point) |
| 4 | EOS handling: the reference request sets ignore_eos; saint stops at the first EOG token | engine/saint-spec/saint-spec.cpp:129,229 | bench/saint_spec_check/run_check.py:109 | no effect on token values before EOS (prose: saint stopped at EOG at 194, the divergence at 15 precedes it) |
| 5 | Process lifetime: the server reuses one context across the three prompts (graphs reused in reference-server.log); saint is a fresh process and context per run. Warmup is the same function on both sides | engine/saint-spec/saint-spec.cpp:76 | common/common.cpp:1514-1555 (both), tools/server/server-context.cpp:1341 | speed only (clocks, allocator state); values are rewritten per step |

## Checked and equal at fixed K=0

- n_ctx 8192 both (run_check.py:127-130 and 148-151; reference-server.log line 7: n_ctx_slot = 8192).
- n_batch 4096 both (run_check.py passes -b 4096 to both since the p5 harness fix).
- n_ubatch 512 both (common/common.h:481 default, no -ub on either side).
- n_seq_max 1 both (server -np 1, run_check.py:127; saint default n_parallel = 1, common/common.h:484; cparams at common/common.cpp:1749).
- kv_unified false both (common/common.h:602 default; reference-server.log line 7 prints kv_unified = 'false').
- flash attention on both (-fa on in both commands).
- swa_full false both (common/common.h:601 default; qwen4exp has no sliding-window metadata, and tools/server/server-context.cpp:1467-1471 would disable it anyway).
- offload_kqv / op_offload defaults both (no override flags; common/common.cpp:1772-1774).
- n_threads 8, n_threads_batch 8 both (threadpool line in all four logs; common/common.cpp:1755-1757).
- n_outputs_max 1/1 both at K=0: saint computes the limits with n_draft = 0 (engine/saint-spec/saint-spec.cpp:69), the server with n_max = 0 clamped to 1 (tools/server/server-context.cpp:50-70; formula common/speculative.cpp:3307-3316).
- Sampler chain: default stage list (common/common.h:268-278) ends in temperature; temp 0 or top_k 1 is replaced by the greedy sampler (common/sampling.cpp:411-414) on both sides.
- First generated token: sampled from the last prompt token's logits inside the prompt batch on both sides (engine/saint-spec/saint-spec.cpp:120-125; tools/server/server-context.cpp:4470-4476 output=false, 4521-4527 set_output on the last token, 4850-4855 sample at i_batch - off).
- KV positions: 0-based sequential both; cache_prompt = false resets the slot to n_past = 0 and clears the KV (tools/server/server-context.cpp:4183-4186, 4303, 4331-4335).
- Tokenization: prompt token counts match in the logs (33, 24, 3465 on both sides).
- Model file, -ngl 99, --n-cpu-moe 22, seed 1: identical commands (run_check.py:127-130, 148-153).

## K > 0 modes (not part of the K=0 comparison, for completeness)

Fixed K=3 and adaptive keep the drafter by design: the MTP constructor rewires the
target context (llama_set_embeddings_nextn and llama_set_embeddings_nextn_dev /
llama_set_ctx_state_src, common/speculative.cpp:2023-2024 and 2049-2055) and
n_outputs_max is 8/8. Their divergence from the server is expected to be tracked
against the saint K=0 baseline, not against the server.

## Which difference to isolate first, and why

Item 1 (n_rs_seq = 7 vs 0), first. It is the only remaining TARGET context parameter
that differs from the server, it changes the compute graph on every prompt and decode
step through 1b (this mechanism also covers the 24-token prose prompt, where the
ubatch split in 1c cannot differ), and removing it is a pure setup change: clear the
speculative types when the drafter is skipped, so need_n_rs_seq() returns 0. The p5
pattern fits a small per-step numeric difference that flips a near-tie argmax: prose
flips at token 15 in both fixed-k0 and adaptive, long at token 25 in all three modes,
code never flips in 256 tokens; until the flip the streams are identical. This is a
mechanism, not a measured attribution.

Item 2 (sampler prompt history), second: cheap to test (accept the prompt tokens into
the sampler after the prompt batch) and inert in theory, so it doubles as a sanity
check on the "greedy chain ignores history" assumption.

If both are excluded and the streams still diverge, the next step is a logits-level
comparison (dump the target logits for the first diverging position from both engines)
rather than more setup matching.

The fixed-k0 decode gap on code (15.53 vs 21.40 t/s over an identical stream) is
consistent with the replay graph and buffer overhead of 1a/1b plus item 3, but no
isolation measurement exists.

## Change made from this analysis

engine/saint-spec/saint-spec.cpp (and the shared loop in engine/saint-spec/saint_loop.h):
when the drafter is skipped (fixed K=0, or the new --saint-no-draft flag), the
speculative types are cleared before the target context is created, so
need_n_rs_seq() returns 0 and the target context matches the no-draft server
(n_rs_seq = 0, plain recurrent-state layout, plain conv/scan graph). saint-spec also
prints one startup line with the effective context parameters for comparison against
the server log. See the diff of this commit for the exact lines.
