# saint-spec identity notes (Dec 10, 2026, read-only analysis, no GPU run)

Measured: bench/saint-spec-check-20261210-p4b/result.json. The reference is the
llama-server built from the same tree (llama-loop-src @ 59b716523), run with no
-md and no --spec-type. saint-spec ran with -md mtp-Qwen4-35B-A3B-Q4_K_M.gguf
--spec-type draft-mtp --spec-draft-n-max 7, greedy, on the same prompts.

Result: even at fixed K=0 (no token is ever drafted; n_drafted = 0 in every
fixed-k0 run) the streams diverge from the reference at tokens 152 (code),
111 (prose) and 249 (long), and decode is slower (15.4 / 16.2 / 24.7 tok/s
against the server's 18.8 / 29.3 / 33.6 tok/s). Prompt speed is lower on the
long prompt (236.2 vs 336.8 tok/s).

Which single difference produced the divergence and the lower tok/s is NOT
established: the runs were not repeated with the differences isolated one at a
time. Below is the list of concrete setup differences, each with the code that
makes it, marked for what it can change (numerics, speed, memory, behavior).
The proposed fix lives in engine/saint-spec/identity-fix.patch (not applied).

## Does the server with no -md have the MTP head active? No.

In tools/server/server-context.cpp the speculative machinery is conditional:
has_draft / spec_mtp gate (lines 1252-1256) is false without -md and without
--spec-type, so the draft init block (lines 1369-1400) never runs, no MTP
context is created, and the MTP implementation constructor in
common/speculative.cpp (lines 1970-2057) never executes. The two calls that
rewire the TARGET context, llama_set_embeddings_nextn(ctx_tgt, ...) and
llama_set_embeddings_nextn_dev / llama_set_ctx_state_src
(common/speculative.cpp lines 2023-2024 and 2050-2054), are never made. The
reference server ran the plain greedy target graph.

saint-spec constructs the drafter unconditionally (engine/saint-spec/
saint-spec.cpp lines 76-107, engine/saint-spec/saint_loop.h lines 77-94), so in
its process the MTP constructor DID run and the target context carries the
extra hidden-state output on every step, including fixed K=0 steps.

## Differences that can change numerics

1. The last prompt token is computed in a different batch shape.
   The server adds all prompt tokens to the prompt batch with output = false
   (tools/server/server-context.cpp lines 4470-4476; need_embd() is false for a
   completion task, tools/server/server-task.h lines 261-272) and then requests
   logits on the last token inside that same batch
   (server-context.cpp lines 4526-4527, batch.set_output(batch.size() - 1,
   true)). saint-spec instead processes only prompt tokens 0..n-2 with no
   outputs (saint-spec.cpp lines 109-112, saint_loop.h lines 156-158) and feeds
   the last prompt token as the first entry of the first verify batch
   (saint-spec.cpp lines 114 and 160-163, saint_loop.h lines 164 and 210-212).
   That token's attention, expert layers and output projection therefore run in
   a 1-token batch in saint-spec and inside the full prompt batch in the
   server; different matrix shapes pick different kernel paths, so last-bit
   floating point differences in that token's KV rows and logits are possible,
   and those KV rows persist for the rest of the stream. The observed
   divergence points (152 / 111 / 249, never token 0) are consistent with a
   small per-step difference flipping a near-tie argmax late, but this is a
   mechanism, not a measured attribution.

2. The target graph carries an extra output in saint-spec.
   The MTP constructor calls llama_set_embeddings_nextn(ctx_tgt, true,
   masked=false) and llama_set_embeddings_nextn(ctx_dft, true, masked=true)
   (common/speculative.cpp lines 2023-2024) and, for this draft style (not
   memory-shared, single head), also llama_set_embeddings_nextn_dev(ctx_tgt,
   true) with llama_set_ctx_state_src (lines 2049-2055). The context flags are
   src/llama-cparams.h lines 37-38 and 64; the extraction copy runs per decode
   step at src/llama-context.cpp lines 2523-2533. Extracting a row-wise copy of
   the pre-norm hidden state does not change logit values by itself, but the
   target graph and its buffers differ from the reference run's.

3. n_outputs_max differs: 8 / 8 vs 1 / 1.
   saint-spec sets params.n_outputs_max from
   common_speculative_get_output_limits(n_batch=4096, n_parallel=1, n_draft=7)
   = total 8, per_seq 8 (saint-spec.cpp lines 58 and 64-66, saint_loop.h lines
   52 and 65-67; the formula is common/speculative.cpp lines 3307-3316). The
   server run had no draft: server_output_limits
   (tools/server/server-context.cpp lines 50-70, applied at lines 1247-1249)
   computes total 1, per_seq 1. This resizes the reserved output buffers
   (src/llama-context.cpp lines 2650-2673 and 2750-2780) and the worst-case
   graph reserve (src/llama-context.cpp lines 831 and 1061). Expected to be
   value-neutral; listed because the graphs are not the same.

4. -b 4096 vs the server default 2048.
   bench/saint_spec_check/run_check.py run_saint() passes "-b 4096" to
   saint-spec; the reference server ran with the defaults n_batch = 2048,
   n_ubatch = 512 (common/common.h lines 480-481). The long prompt (3465
   tokens) is submitted as one logical batch in saint-spec and as two in the
   server; physical ubatches stay 512 in both. This changes scheduling and
   buffer sizing, not the per-ubatch kernel shapes.

## Differences that add work per step (speed, not numerics)

5. common_speculative_process() runs on EVERY target batch in saint-spec,
   prompt and every 1-token decode step (saint-spec.cpp lines 112 and 164,
   saint_loop.h lines 159 and 213-214). For MTP, process() decodes the same
   tokens through the draft context to keep the draft KV in sync
   (common/speculative.cpp lines 2098-2204; the draft decode call is the
   llama_process(ctx_dft, ...) at lines 2184-2193), including the hidden-row
   copies at lines 2153-2158 and 2230-2245. In fixed K=0 mode no draft is ever
   requested (n_drafted = 0), so this is a full extra model pass per decode
   step that produces nothing.

6. The extra target output from item 2 is computed and copied on every step,
   prompt and decode (src/llama-context.cpp lines 2523-2533; unmasked, so all
   rows during prompt processing).

7. The draft model is loaded in the same process (saint-spec.cpp lines 76-83):
   its weights, KV and compute buffers take VRAM the reference run does not
   use. Memory, and possibly clocks; not isolated.

Items 5-7 are candidate overheads. The measurement does not isolate them, so
the slowdown is not attributed to any one of them.

## Behavioral difference (not numerics)

8. ignore_eos. The reference request body sets "ignore_eos": true
   (bench/saint_spec_check/run_check.py greedy_one). saint-spec is run without
   it and stops at the first EOG token (saint-spec.cpp lines 208-209,
   saint_loop.h lines 260-262). This only affects stream length after EOS,
   never the token values before it.

## Checked and equal

- Sampler chain: CLI --temp 0 --top-k 1 --seed 1 and the server request
  temperature 0, top_k 1 both end in the greedy sampler (a chain whose last
  stage is temperature 0 is replaced by greedy, common/sampling.cpp lines
  411-414). top_p / min_p defaults differ between the two invocations but are
  inert under top_k = 1 greedy.
- Threads: both logs show the same threadpool init (n_threads = 8).
- -c 8192, -ngl 99, --n-cpu-moe 22, -fa on, seed 1: identical in both
  invocations (run_check.py reference_tokens() and run_saint()).
- The first 151 / 110 / 248 tokens match, so prompt tokenization (BOS
  handling) and the bulk of prompt processing agree.

## Proposed fix

engine/saint-spec/identity-fix.patch (proposal only, not applied):

a. In fixed K=0 mode, skip the drafter entirely: no draft context, no
   common_speculative_init, no per-batch common_speculative_process, and
   n_outputs_max computed with n_draft = 0 (total 1, per_seq 1, matching the
   server's no-draft value). The K=0 target graph then matches the reference
   server's. Adaptive and fixed K>0 modes are unchanged: they keep the drafter
   because drafting can resume at any step.
b. Process the whole prompt in the prompt batch with logits on the last token
   and sample the first generated token from it, matching the server's prompt
   path (server-context.cpp lines 4526-4527). This removes difference 1 for
   every mode.
c. Harness note, for Eros (bench/saint_spec_check/run_check.py is not part of
   this patch): pass the same -b to both engines (the server defaulted to
   2048, saint-spec got 4096), or add -b 2048 to the saint-spec argv, so
   difference 4 disappears from the comparison.

Expected after a + b: fixed K=0 reproduces the reference token stream
bit-for-bit on the same prompts (same target graph, same batch shapes, same
greedy sampler), and the K=0 decode gap should close to measurement noise;
drafting modes keep their own numerics and stay covered by the identity check
against the K=0 baseline. This expectation needs one GPU run to confirm; it is
a prediction, not a result.
