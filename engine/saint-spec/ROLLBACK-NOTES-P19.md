# saint-spec K>0 divergence on Qwen4 (hybrid Gated-DeltaNet): code-only diagnosis, P19 (Dec 11, 2026)

Scope: read of saint_loop.h, saint-spec.cpp and the llama.cpp tree the engine builds against
(llama-loop-src, base commit 59b716523 plus the Shokou1 looped patch). No GPU run, nothing rebuilt.

## a) Does llama_memory_seq_rm restore recurrent state on rejected drafts?

Yes, on this tree, and in two different ways depending on what the context reports. The GPU logs show both:
K=0 runs print n_rs_seq = 0 and K=3 / adaptive runs print n_rs_seq = 7.

1. n_rs_seq > 0 (K>0 runs, MTP drafter listed, common_context_can_seq_rm returns COMMON_CONTEXT_SEQ_RM_TYPE_RS):
   llama_memory_recurrent::seq_rm (src/llama-memory-recurrent.cpp:202-262) does a bounded partial rollback.
   For rollback = cell.pos - (p0 - 1) in 1..cell.rs_max it sets the per-token snapshot index (set_rs_idx) or,
   with rs_replay (cparams.rs_replay is true for QWEN4EXP, src/llama-context.cpp:194), trims cell.rs_pend so the
   NEXT ubatch first replays only the kept pending tokens, commits that state, then runs its own tokens
   (delta-net-base.cpp:128-140 and 297-300, [TAG_RECURRENT_REPLAY]). Rollback is bounded: 2 <= n_seq_tokens <= n_rs_seq + 1.
   saint_loop.h sets use_ckpt_tgt only for TYPE_FULL, so in RS mode it relies on this bounded rollback. Its draft length
   is clamped to n_max_param (= draft.n_max = n_rs_seq, 7 in the runs), so the bound always holds. The stock server adds a
   checkpoint fallback only for n_draft > n_rs_seq (server-context.cpp:4940-4943); that branch is unreachable in saint-spec.
2. Contexts that report TYPE_FULL (no n_rs_seq): saint_loop.h snapshots the state with common_prompt_checkpoint
   (llama_state_seq_get_data with LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) before verifying, restores it on partial
   acceptance, and replays the accepted tokens as the next draft. This is the same procedure as stock
   server-context.cpp:4950 onward.

So no state-snapshot step is missing, and the recurrent state is not left mutated. Positions: after the verify batch
n_past = pos(id_last) + 1 + n_accepted, cell.pos = pos(id_last) + n_draft, so rollback = n_draft - n_accepted, which is
exactly what the bounded rollback expects (checked by hand against seq_rm above).

## b) How stock common/speculative.cpp and the server handle hybrid models

Stock code makes the same two choices: need_n_rs_seq() (common.h:418) sizes n_rs_seq = draft.n_max for MTP, EAGLE3,
DFLASH, DSPARK, DFLASH2 and LILICORR drafters, and the server picks RS rollback or a checkpoint per step
(server-context.cpp:3941-3944, 4940-4943). saint-spec mirrors this.

## c) Is there a clean exact C++ rollback fix with the public API?

No fix is needed and none was implemented or built. llama_memory_seq_cp to a scratch seq_id or a second
llama_state_seq_get_data/set_data pass would duplicate what the checkpoint and RS rollback already do, and the
policy_test target is untouched (no C++ change). Adding a use_ckpt_tgt branch for RS contexts with n_draft > n_rs_seq
would be dead code today because K is clamped to n_rs_seq.

## d) What the K>0 divergence most likely is (hypothesis from code, NOT yet measured)

The divergence is a compute-path difference, not lost state. A K>0 step verifies id_last plus K drafts as one ubatch of
K+1 tokens. Stock llama-server (the reference, no drafter) decodes one token per step. In the Gated-DeltaNet layers
the K+1-token ubatch takes the multi-token replay graph (rs_replay_keep needs n_seq_tokens >= 2) while a 1-token ubatch
takes the plain recurrent step, and the MoE and attention matmuls also run with a different batch shape. Different
reduction order gives last-bit float differences; with greedy decoding a near-tie argmax can flip. This happens even
when all drafts are accepted, so no rollback fix can make K>0 bit-identical to 1-token decoding on this model. It also
fits the data: K=0 is identical over 256/256 on code, prose and long; K>0 diverges only where drafting is active
(adaptive on code stayed identical; how often it drafted there was not checked).

## Next GPU window: the test that settles it (not run)

1. Dump target logits (the p14 dump-logits build exists) at the first divergent token of K=3 prose and long, once from the
   K=3 verify batch and once from a 1-token decode of the same prefix. A top-1 vs top-2 gap below about 1e-3 with the same
   top-2 set confirms a near-tie flip from batch shape.
2. Control: run stock llama-server with the same MTP drafter and the same K as saint-spec K=3. If its stream equals
   saint-spec's, the saint loop is faithful to stock and the gap is inherent to multi-token verify on this model. If it
   differs, the gap is in saint-spec's loop and the logits dump locates it.
3. If confirmed, Saint labels K>0 on hybrid models as "faster, output may differ in rare near-ties", opt-in, never a silent
   default, and keeps K=0 as the identical lossless setting.

