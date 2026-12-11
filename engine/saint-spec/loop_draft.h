// loop_draft.h (build step 31): DESIGN for self-drafting from fewer loop passes,
// verified at full depth. Design header only; there is no working implementation in
// this tree, for the reason stated plainly below.
//
// HARD LIMIT, stated plainly, not faked:
// The looped runtime reads QWEN4_LOOP_PASSES exactly once, via std::getenv in
// llama_model::configure_qwen4_loop (src/llama-model.cpp of the llama-loop-src tree),
// at model load time. The pass count is baked into the model's hparams and graph
// topology when the context is built. The runtime therefore CANNOT switch passes per
// call within one process: a drafting pass count p and a full-depth verify count
// cannot coexist in a single llama_context. What follows is the design for how
// saint-spec would do it if the engine gains a per-call override; none of it is
// claimed to run today.
//
// Design (fastest path for looped models, Jin decision D1):
// - Draft: run prelude + first p passes (p < loop.count) + coda + head for up to K
//   positions. With LoopSkim's trick on top, n-gram drafts enter after the first
//   pass, so drafts cost almost nothing.
// - Verify: one full-depth batched decode over K+1 positions.
// - Commit only full-depth tokens. Output = full-depth greedy output by construction,
//   and the identity harness checks it anyway. This is NOT early loop exit: no
//   committed token ever comes from fewer passes.
// - KV: each loop slot keeps its own KV for exactness (no sharing by default). Draft
//   positions written at shallow slots are rolled back with the rest on rejection.
// - MoE bonus (untested hypothesis): draft passes touch the same physical experts the
//   verify will touch, so with dedup and whole-layer residency the verify sees a warm
//   cache.
//
// Engine change needed before this can work: a small llama.cpp patch exposing
// "run the first p passes for the next decode" (as #32171 did for Ouro, about 30
// lines plus a graph-reuse check). saint-spec would be built against a branch
// carrying this patch, PR #33130 dedup, and #33256; using an unmerged PR is labeled
// in the build info.
//
// Inkling2 caveat: later passes restart from the prelude output and mix in a bank
// from the previous pass, so pass-1 readout quality as a drafter is unknown. The
// first experiment measures top-1 agreement of the pass-p readout vs full depth on
// fixed prompts (Ouro: 94% after 1 of 4 loops). If agreement is low, fall back to
// DFlash2/DSpark or n-gram drafting. The probe planner lives in
// src/saint_observer/loop_plan.py (agreement(), recommend_draft_passes()).
#pragma once

namespace saint {

// Draft plan for one step. p_passes < full_passes always; width K is chosen by
// KPolicy with the looped k_set (0, 1, 2, 3), because verify cost per extra token
// multiplies with the pass count.
struct LoopDraftPlan {
    int p_passes = 1;      // draft depth in loop passes
    int full_passes = 1;   // verify depth, always the model's own loop.count
    int width = 0;         // drafted tokens K for this step
};

// Gate for the gate experiment above: the draft pass count is accepted only when the
// measured top-1 agreement clears the threshold. Until the engine supports per-call
// pass overrides, plan_is_supported() returns false everywhere and nothing drafts.
struct LoopDraftSupport {
    bool per_call_pass_override = false;  // needs the engine patch described above
    bool probe_passed = false;            // agreement >= threshold on fixed prompts

    bool plan_is_supported() const {
        return per_call_pass_override && probe_passed;
    }
};

}  // namespace saint
