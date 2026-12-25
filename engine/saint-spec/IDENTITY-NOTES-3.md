# saint-spec identity notes 3 (Dec 11, 2026, analysis only, no GPU run)

Measured: bench/saint-spec-check-20261211-p10/result.json, the rerun after identity
fix 2 (spec types and -md dropped at fixed K=0; the new startup line in
saint-fixed-k0-*.log confirms n_rs_seq = 0). Fixed K=0 still matches all 256 tokens
on code, diverges at token 15 on prose and at token 25 on long, the same spots as
in p5 before fix 2.

## What the p5 to p10 comparison excludes

The saint fixed-k0 token streams are bit-identical between p5 (n_rs_seq = 7, replay
graph) and p10 (n_rs_seq = 0, plain graph). The reference is bit-identical between
p5, p8 and p10 (and across -b 2048 / 4096). So the n_rs_seq change altered neither
stream: notes-2 item 1 is excluded empirically, and the remaining gap is produced
by something that survived every parameter matched so far.

The divergences are near-tie argmax flips, not structural differences: after the
flip both streams re-converge on the same text (long: flips at 25, 64, 77, 115,
213, 249 with 30 to 97-token exact matches in between; prose similar). Code never
flips in 256 tokens. The reference prose stream ends at 256 tokens via ignore_eos;
saint stops at EOG at 194, after the divergence.

## The pattern that points at the reference side

In reference-server.log (p10) the three prompts run sequentially in ONE context on
slot 0: code is task 0 on a fresh slot (log lines 12-13), prose is task 258 and
long is task 516, each selected right after the previous task released the slot
with its state kept (log lines 24 and 34: "selected slot by LRU, n_tokens = 288",
then 279). saint-spec runs each prompt in a fresh process. The divergence is
exactly code matches, prose and long diverge, at fixed points, in every mode
(long flips at token 25 in fixed-k0, fixed-k3 and adaptive alike, although the
three modes use different target batch shapes; the constant is the reference
stream).

A fresh process starts from buffers zeroed by llama_memory_clear(data = true) after
warmup (common/common.cpp:1549). A reused slot starts from metadata-only clearing:
the server keeps the slot state across completion tasks (release() skips
prompt_clear for non-child, non-stateless tasks,
tools/server/server-context.cpp:686-712) and the next task clears it with
slot.mem.seq_rm (tools/server/server-context.cpp:4335). Every clear path on that
route reads clean on inspection: the recurrent fresh sequence reads a zeroed state
cell (rs_z fill in build_rs, src/llama-graph.cpp:4209-4211; cell choice in
llama_memory_recurrent::find_slot, src/llama-memory-recurrent.cpp:744-766), and the
KV cache frees cells and resets the head (src/llama-kv-cache.cpp:457-461). No leak
mechanism was found by reading; the order correlation stands as evidence, not as a
pinned mechanism.

Alternative that fits the same facts: a process-level numeric difference (buffer
layout or kernel selection that parameter matching cannot reach) present for all
three prompts, with code simply having no near-tie in 256 tokens. Also not fixable
inside saint-spec.

## Checked and equal (this round, file:line)

- Tokenization: raw prompt string to /completion, add_special = true,
  parse_special = true (tools/server/server-context.cpp:5347,
  tools/server/server-common.cpp:1483) vs common_tokenize(ctx, prompt, true, true)
  (engine/saint-spec/saint-spec.cpp:118). Prompt counts 33 / 24 / 3465 match in the
  logs, and the streams agree until the flip, so the prompt token ids agree.
- Sampler chain: both end in the greedy sampler (common/sampling.cpp:411-414).
  History-using stages are exact no-ops under the run params: penalties is_disabled
  at repeat 1.0 / freq 0 / present 0, dry returns early at multiplier 0
  (src/llama-sampler.cpp:3359), top_k 1 keeps only the argmax.
- Backend sampling is off on the server (common/common.h:304 default false), so the
  context sampler map stays empty on both sides (src/llama-context.cpp:1706-1758).
- n_outputs_max 1/1 both (tools/server/server-context.cpp:50-70 with n_max = 0 vs
  saint-spec.cpp:73 with n_draft = 0); server decode batch is one token with output
  on it (tools/server/server-context.cpp:639-657), same as saint-spec.cpp:204-213.
- ctx-checkpoints: only written at chat message spans
  (tools/server/server-context.cpp:4369-4381), none for raw completion prompts;
  cache_ram 0 disables the prompt cache on the server (log line 8), saint has no
  prompt cache path at all. Neither touches compute.

## The fix applied here

engine/saint-spec/saint-spec.cpp and engine/saint-spec/saint_loop.h: accept the
prompt tokens into the sampler before the first sample, mirroring the server's
init_sampler (tools/server/server-context.cpp:489-507). This is the last unmatched
sampling-path behavior from notes-2 item 2. It is inert under the greedy chain in
theory, so it cannot regress anything; its real value is as the exclusion test
notes 2 queued. policy_test.cpp expectations are untouched (the policy code is not
modified).

## What the next GPU check must show

1. Run the standard check (bench/saint_spec_check/run_check.py). If fixed K=0 still
   diverges at prose 15 / long 25, the sampler history is excluded and the whole
   sampling path is then matched.
2. Decisive probe on the reference side (harness change, not in this patch):
   restart the reference server per prompt, or run prose first. If a prompt's
   reference stream changes with its position in the server lifetime, the gap is
   server-side context reuse and the identity target should be a fresh-server
   reference per prompt; saint-spec K=0 already is the fresh-context run.
3. If the gap persists against a fresh-server reference too, go to the logits-level
   comparison from notes 2: dump the target logits at the first diverging position
   from both engines and check whether the difference is last-bit (numeric) or
   structural.

## Remaining suspects, ranked

1. Server context reuse across prompts (order-correlated: only the first server
   task matches; mechanism not pinned, all clear paths read clean).
2. Process-level numeric differences (allocation layout, kernel selection) that no
   parameter reaches; consistent with the p5 to p10 invariance of both streams.
3. Sampler prompt history: now aligned, inert in theory; the next run turns it into
   a confirmed exclusion.


## GPU window 10 result (2026-12-11 01:28 to 01:35 MST)

Decisive probe run: run_check.py now starts a FRESH reference llama-server per prompt, so code, prose and long each run as the server's first task on a fresh slot 0. Binary saint-spec-bin-p11-012738 (with the sampler prompt-history fix). Output: bench/saint-spec-check-20261211-p11.

- Fresh-server reference tokens are bit-identical to the reused-slot p10 reference (md5 code 92d8d117, prose 05f7cdf2, long 001416f4). Slot reuse does not change the reference stream.
- saint-spec fixed K=0: code identical over 256 tokens; prose diverges at token 15; long diverges at token 25 (same points as p10). The saint K=0 prose stream is bit-identical to p10, so the sampler prompt-history fix is inert as expected.
- Verdict: the reference context-reuse suspect is ruled out. Next step from this file's plan: the logits-level dump at prose token 15 and long token 25 (saint vs reference), to see whether it is a near-tie argmax flip from a compute-path difference (batch split, ubatch, graph reuse) rather than state.
- Steps 23-24 (fixed K3, adaptive) also ran but do not count, since K=0 is not 3/3 identical. Speeds were taken while a Kimi coding session was running on the CPU and are not comparable to earlier windows.

