// saint_loop.h: the saint-spec generation loop, factored so both the saint-spec CLI
// (engine/saint-spec/saint-spec.cpp) and the HTTP server (engine/saint-spec/saint-spec-server.cpp)
// run the exact same loop. Greedy only; every kept token is the target model's own greedy token.
// Defaults to lossless fixed K=0 (no drafter); K>0 drafting is opt-in and labeled "changes output"
// relative to no-draft greedy decoding. The model file is never modified.
#pragma once
#include "arg.h"
#include "common.h"
#include "sampling.h"
#include "speculative.h"
#include "log.h"
#include "llama.h"
#include "saint_policy.h"
#include "prompt_split.h"

#include <algorithm>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

namespace saint {

static double loop_now_s() { return ggml_time_us() / 1e6; }

// Print the top-5 token ids and logits for the logits row that produces generated
// position gen_pos to stderr; touches no state and leaves output tokens unchanged.
static void dump_top_logits(llama_context * ctx, const llama_vocab * vocab, int32_t ilog, int gen_pos) {
    const float * logits = llama_get_logits_ith(ctx, ilog);
    if (logits == nullptr) {
        std::fprintf(stderr, "saint-dump-logits: no logits row for generated position %d\n", gen_pos);
        return;
    }
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const int k = std::min(5, n_vocab);
    std::vector<int> idx(n_vocab);
    for (int i = 0; i < n_vocab; ++i) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) { return logits[a] > logits[b]; });
    std::fprintf(stderr, "saint-dump-logits pos %d top-%d:", gen_pos, k);
    for (int i = 0; i < k; ++i) std::fprintf(stderr, " %d %.6f", idx[i], (double) logits[idx[i]]);
    std::fprintf(stderr, "\n");
}

struct LoopParams {
    std::string mode = "fixed";      // "fixed" (lossless K=0 by default) or "adaptive" (opt-in K>0, changes output)
    int fixed_k = 0;
    std::vector<int> k_set = {0, 1, 2, 3, 4, 5, 7};
    bool no_draft = false;
    int dump_pos = -1;
};

struct LoopResult {
    std::vector<llama_token> tokens;
    bool eos = false;
    bool context_full = false;
    int n_prompt = 0;
    int n_drafted = 0;
    int n_accept = 0;
    int last_k = 0;
    double prompt_tps = 0.0;
    double decode_tps = 0.0;
    std::map<int, int> k_hist;
    std::string error;
};

// One engine session: target model plus optional speculative drafter, one sequence.
// The policy and session switch are kept across generate() calls so adaptive
// mode keeps learning, and the cumulative counters feed /metrics.
class SpecLoop {
public:
    SpecLoop(common_params & params, const LoopParams & lp, std::string & err)
        : params(params), lp(lp) {
        if (lp.mode != "adaptive" && lp.mode != "fixed") {
            err = "mode must be adaptive or fixed";
            return;
        }
        if (lp.dump_pos < -1) {
            err = "dump_pos must be >= 0 or -1";
            return;
        }
        n_max_param = common_speculative_n_max(&params.speculative);
        k_set.clear();
        for (int k : lp.k_set) {
            if (k >= 0 && k <= n_max_param) {
                k_set.push_back(k);
            }
        }
        std::sort(k_set.begin(), k_set.end());
        k_set.erase(std::unique(k_set.begin(), k_set.end()), k_set.end());
        if (std::find(k_set.begin(), k_set.end(), 0) == k_set.end()) {
            k_set.push_back(0);
        }
        fixed_k_ = std::max(0, std::min(lp.fixed_k, n_max_param));
        const std::string eff_mode = lp.no_draft ? "fixed" : lp.mode;
        if (lp.no_draft) fixed_k_ = 0;
        // K=0 can never draft: skip the drafter entirely, so the target graph,
        // output buffers and prompt path match a plain llama-server run with no -md
        spec_off = (eff_mode == "fixed" && fixed_k_ == 0) || (eff_mode == "adaptive" && k_set.size() == 1);
        if (eff_mode == "fixed" && !spec_off && lp.fixed_k > n_max_param) {
            LOG_WRN("saint-spec: fixed K %d exceeds --spec-draft-n-max %d; clamping to %d\n",
                    lp.fixed_k, n_max_param, fixed_k_);
        }
        pol = KPolicy(k_set);

        const auto output_limits = common_speculative_get_output_limits(params.n_batch, params.n_parallel, spec_off ? 0 : n_max_param);
        params.n_outputs_max = output_limits.total;
        params.n_outputs_max_per_seq = output_limits.per_seq;

        if (spec_off) {
            params.speculative.types.clear();
            params.speculative.draft.mparams = common_params_model{};
        }

        llama_backend_init();
        llama_numa_init(params.numa);

        // Keep the init result alive for the life of the loop: it owns the model and context.
        init_tgt = common_init_from_params(params);
        model_tgt = init_tgt->model();
        ctx_tgt = init_tgt->context();
        vocab = llama_model_get_vocab(model_tgt);

        if (!spec_off) {
            common_params params_dft = common_base_params_to_speculative(params);
            spec_init = common_speculative_init_from_params(params_dft, model_tgt, ctx_tgt);
            params.speculative.draft.ctx_tgt = ctx_tgt;
            params.speculative.draft.ctx_dft = spec_init->context();
            ctx_dft = params.speculative.draft.ctx_dft;
        }

        use_ckpt_tgt = common_context_can_seq_rm(ctx_tgt) == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
        use_ckpt_dft = ctx_dft && common_context_can_seq_rm(ctx_dft) == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
        LOG_INF("saint-spec: context partial seq removal: tgt=%s dft=%s (FULL means no partial removal, partial acceptance replays from a checkpoint)\n",
                use_ckpt_tgt ? "no" : "yes", ctx_dft ? (use_ckpt_dft ? "no" : "yes") : "n/a");

        smpl.reset(common_sampler_init(model_tgt, params.sampling));
        if (!spec_off) {
            try {
                spec = common_speculative_init(params.speculative, 1);
            } catch (const std::exception & e) {
                err = e.what();
            }
            if (spec == nullptr && err.empty()) {
                err = "failed to initialize speculative decoding";
            }
        }
    }

    ~SpecLoop() {
        if (spec != nullptr) {
            common_speculative_free(spec);
        }
        llama_backend_free();
    }

    bool ok() const { return spec != nullptr || spec_off; }
    llama_model * model() const { return model_tgt; }
    llama_context * ctx() const { return ctx_tgt; }
    const llama_vocab * get_vocab() const { return vocab; }
    int n_max() const { return n_max_param; }
    int fixed_k() const { return fixed_k_; }
    const std::string & mode() const { return lp.no_draft ? no_draft_mode() : lp.mode; }
    bool changes_output_vs_no_draft() const { return !spec_off; }

    // Cumulative counters over the whole process lifetime (for /metrics).
    long total_drafted() const { return cum_drafted; }
    long total_accepted() const { return cum_accept; }
    const std::map<int, int> & hist() const { return cum_k_hist; }
    const std::vector<double> & acceptance() const { return pol.acc; }
    const std::map<int, double> & step_times() const { return pol.t; }
    int best_k() const { return pol.best(); }
    int last_k() const { return last_k_; }
    double last_utility() const { return sw.last_u; }
    std::string switch_state() const {
        if (sw.drafting() && sw.probing) { return "probe"; }
        return sw.drafting() ? "on" : "off";
    }
    const std::vector<std::string> & switch_events() const { return sw.events; }

    // Generate from an already-tokenized prompt. Draft up to K, verify the whole
    // batch at full depth, and keep only the target's greedy tokens.
    LoopResult generate(const std::vector<llama_token> & inp, int n_predict_max) {
        LoopResult res;
        if (spec == nullptr && !spec_off) {
            res.error = "engine not initialized";
            return res;
        }
        if (n_predict_max < 1) {
            res.error = "n_predict must be >= 1";
            return res;
        }
        if (inp.size() < 1) {
            res.error = "empty prompt";
            return res;
        }
        if (llama_n_ctx(ctx_tgt) < (uint32_t) inp.size() || llama_n_batch(ctx_tgt) < (uint32_t) inp.size()) {
            res.error = "prompt too long for context or batch";
            return res;
        }
        res.n_prompt = (int) inp.size();

        // Fresh sequence per request: drop all KV state before the prompt is processed.
        llama_memory_seq_rm(llama_get_memory(ctx_tgt), seq_id, -1, -1);
        if (ctx_dft) {
            llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, -1, -1);
        }
        common_sampler_reset(smpl.get());
        // llama-server accepts the prompt tokens into the sampler before the
        // first sample (server-context.cpp init_sampler); mirror that history
        // here for parity (inert under the greedy chain)
        for (const auto & t : inp) {
            common_sampler_accept(smpl.get(), t, false);
        }

        int n_predict = 0, n_drafted = 0, n_accept = 0;
        bool has_eos = false;
        std::vector<llama_token> generated;

        const double t_enc_start = loop_now_s();
        int32_t prompt_last_row = 0;
        // fixed mode always feeds the draft model; adaptive mode feeds it only while the
        // session switch keeps drafting on (early stop off = plain no-draft decode path)
        const bool dft_feed = spec != nullptr && (lp.mode == "fixed" || sw.drafting());
        {
            // decode the prompt in the same chunks as stock llama-server so the recurrent-layer
            // hidden states match (server-context.cpp lines ~4490-4515; see prompt_split.h)
            const auto chunks = saint::prompt_chunks(inp.size(), llama_n_batch(ctx_tgt), llama_n_ubatch(ctx_tgt));
            // the logits row of the last prompt token is its index inside the LAST chunk's batch
            prompt_last_row = (int32_t) (chunks.back().second - chunks.back().first) - 1;
            for (const auto & chunk : chunks) {
                common_batch batch_prompt(ctx_tgt);
                for (size_t i = chunk.first; i < chunk.second; ++i) batch_prompt.add(inp[i], (llama_pos) i, seq_id, i + 1 == inp.size());
                const int rc = llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_prompt.get());
                if (rc != 0) {
                    res.error = "failed to decode prompt chunk (ret " + std::to_string(rc) + ")";
                    return res;
                }
                if (dft_feed && !common_speculative_process(spec, batch_prompt)) {
                    res.error = "failed to process speculative prompt";
                    return res;
                }
            }
        }
        // the first generated token comes from the prompt batch's last logits
        if (lp.dump_pos == 0) dump_top_logits(ctx_tgt, vocab, prompt_last_row, 0);
        llama_token id_last = common_sampler_sample(smpl.get(), ctx_tgt, prompt_last_row);
        common_sampler_accept(smpl.get(), id_last, true);
        generated.push_back(id_last);
        n_predict = 1;
        if (llama_vocab_is_eog(vocab, id_last)) { has_eos = true; }
        llama_tokens prompt_tgt(inp.begin(), inp.end());
        prompt_tgt.reserve(llama_n_ctx(ctx_tgt));
        int n_past = inp.size();
        if (spec != nullptr) {
            common_speculative_begin(spec, seq_id, prompt_tgt);
        }
        common_batch batch_tgt(ctx_tgt);
        llama_tokens draft;
        common_prompt_checkpoint ckpt;
        const double t_enc_end = loop_now_s();
        const double t_dec_start = loop_now_s();

        // while the session switch has drafting off, the draft model is not fed at all (plain
        // no-draft decode speed); its KV goes stale and is replayed from prompt_tgt on the next probe
        bool dft_synced = dft_feed;

        SpecStepAccount acct;
        double t_step0 = 0;

        while (n_predict < n_predict_max && !has_eos) {
            const bool dft_on = spec != nullptr && (lp.mode == "fixed" || sw.drafting());
            if (draft.empty()) {
                t_step0 = loop_now_s();
                if (dft_on) {
                    if (!dft_synced) {
                        llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, -1, -1);
                        const auto rsync = saint::prompt_chunks(prompt_tgt.size(), llama_n_batch(ctx_dft), llama_n_ubatch(ctx_dft));
                        for (const auto & chunk : rsync) {
                            common_batch rb(ctx_dft);
                            for (size_t i = chunk.first; i < chunk.second; ++i) rb.add(prompt_tgt[i], (llama_pos) i, seq_id, i + 1 == prompt_tgt.size());
                            if (!common_speculative_process(spec, rb)) {
                                res.error = "failed to resync draft model after early stop";
                                return res;
                            }
                        }
                        common_speculative_begin(spec, seq_id, prompt_tgt);
                        dft_synced = true;
                    }
                    ckpt.update_pos(prompt_tgt.size(), llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), seq_id),
                                    llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), seq_id));
                    if (use_ckpt_dft) ckpt.update_dft(ctx_dft, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                    int n_draft_max = (int) llama_n_ctx(ctx_tgt) - n_past - 2;
                    n_draft_max = std::min(n_draft_max, n_predict_max - n_predict - 1);
                    // a probe window drafts at the policy's best K>0 even when the policy has parked K at 0,
                    // so the switch re-tests drafting with fresh measurements instead of probing nothing
                    const int k_step = lp.mode == "fixed" || lp.no_draft ? fixed_k_
                                     : sw.probing ? pol.probe_k()
                                     : sw.drafting() ? pol.choose() : 0;
                    n_draft_max = std::max(0, std::min(n_draft_max, k_step));
                    common_speculative_get_draft_params(spec, seq_id) = {
                        /* .drafting = */ n_draft_max > 0,
                        /* .n_max    = */ n_draft_max,
                        /* .pos0     = */ n_past,
                        /* .id_last  = */ id_last,
                        /* .prompt   = */ &prompt_tgt,
                        /* .result   = */ &draft,
                        /* .result_q = */ nullptr,
                        // same as llama-server: probabilistic drafters sample with the target's
                        // temp/seed, so identical requests draft identical tokens (server-context.cpp)
                        /* .temp     = */ params.sampling.temp,
                        /* .seed     = */ params.sampling.seed,
                    };
                    common_speculative_draft(spec);
                    if ((int) draft.size() > n_draft_max) draft.resize(n_draft_max);
                    acct.begin((int) draft.size());
                    if (!draft.empty() && use_ckpt_tgt) ckpt.update_tgt(ctx_tgt, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                    if (ctx_dft) {
                        if (use_ckpt_dft) GGML_ASSERT(ckpt.load_dft(ctx_dft, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                        llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, ckpt.pos_max + 1, -1);
                    }
                } else {
                    acct.begin(0);
                }
            } else if (use_ckpt_tgt) {
                GGML_ASSERT(!ckpt.empty());
            }

            if (n_past >= (int) llama_n_ctx(ctx_tgt)) {
                res.context_full = true;
                break;
            }
            batch_tgt.clear();
            batch_tgt.add(id_last, n_past++, seq_id, true);
            for (size_t i = 0; i < draft.size(); ++i) batch_tgt.add(draft[i], n_past + i, seq_id, true);
            const int rc = llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_tgt.get());
            if (rc != 0) {
                if (rc == 1 || rc == -2) {
                    res.context_full = true;
                    break;
                }
                res.error = "target decode failed (ret " + std::to_string(rc) + ")";
                break;
            }
            if (spec != nullptr && !common_speculative_process(spec, batch_tgt)) {
                res.error = "failed to process speculative batch";
                break;
            }
            if (dft_on) {
                if (!common_speculative_process(spec, batch_tgt)) {
                    res.error = "failed to process speculative batch";
                    break;
                }
            } else if (spec != nullptr) {
                dft_synced = false;
            }

            const size_t n_draft = draft.size();
            common_sampler_ptr smpl_save;
            if (n_draft > 0 && use_ckpt_tgt) smpl_save.reset(common_sampler_clone(smpl.get()));
            // batch output row i holds the logits that produce the token at generated position
            // generated.size() + i (row 0 follows id_last, rows 1..n_draft follow the draft tokens)
            if (lp.dump_pos > 0) {
                const int row = lp.dump_pos - (int) generated.size();
                if (row >= 0 && row <= (int) draft.size()) dump_top_logits(ctx_tgt, vocab, row, lp.dump_pos);
            }
            auto ids = common_sampler_sample_and_accept_n(smpl.get(), ctx_tgt, draft);
            GGML_ASSERT(ids.size() > 0);

            if (use_ckpt_tgt && ids.size() - 1 < n_draft) {
                // partial acceptance on a context without partial removal: keep the original draft/accept
                // counts in acct, restore the checkpoint, and replay the accepted tokens as the next draft
                LOG_INF("saint-spec: partial acceptance %d/%d on a no-partial-removal context: restoring checkpoint and replaying\n",
                        (int) ids.size() - 1, (int) n_draft);
                acct.record_verify((int) n_draft, (int) ids.size() - 1, true);
                draft = std::move(ids);
                GGML_ASSERT(ckpt.load_tgt(ctx_tgt, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                llama_memory_seq_rm(llama_get_memory(ctx_tgt), seq_id, ckpt.pos_max + 1, -1);
                if (ctx_dft) {
                    GGML_ASSERT(ckpt.load_dft(ctx_dft, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, ckpt.pos_max + 1, -1);
                }
                prompt_tgt.resize(ckpt.n_tokens);
                smpl = std::move(smpl_save);
                n_past = (int) prompt_tgt.size();
                continue;
            }
            acct.record_verify((int) n_draft, (int) ids.size() - 1, false);

            if (dft_on) {
                common_speculative_accept(spec, seq_id, ids.size() - 1);
            }
            const double dt = loop_now_s() - t_step0;
            last_k_ = acct.k;
            res.last_k = acct.k;
            res.k_hist[acct.k]++;
            cum_k_hist[acct.k]++;
            n_drafted += acct.drafted;
            n_accept += acct.accepted;
            if (lp.mode == "adaptive" && !lp.no_draft) {
                pol.observe(acct.k, acct.accepted, dt);
            }

            n_past += ids.size() - 1;
            n_predict += ids.size();
            int committed = 0;
            for (size_t i = 0; i < ids.size(); ++i) {
                prompt_tgt.push_back(id_last);
                id_last = ids[i];
                generated.push_back(id_last);
                committed++;
                if (llama_vocab_is_eog(vocab, id_last)) { has_eos = true; break; }
            }
            acct.finish_tokens(committed);
            if (lp.mode == "adaptive" && !lp.no_draft) {
                sw.observe((double) acct.tokens, acct.k, pol.switch_t_k(acct.k), pol.step_time(0));
            }
            draft.clear();
            llama_memory_seq_rm(llama_get_memory(ctx_tgt), seq_id, n_past, -1);
            if (ctx_dft && dft_on) llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, n_past, -1);
            if (n_predict >= n_predict_max || has_eos) break;
        }
        const double t_dec_end = loop_now_s();
        if ((int) generated.size() > n_predict_max) generated.resize(n_predict_max);

        const double dec_s = t_dec_end - t_dec_start, enc_s = t_enc_end - t_enc_start;
        res.tokens = std::move(generated);
        res.eos = has_eos;
        res.n_drafted = n_drafted;
        res.n_accept = n_accept;
        res.prompt_tps = enc_s > 0 ? inp.size() / enc_s : 0.0;
        res.decode_tps = dec_s > 0 ? res.tokens.size() / dec_s : 0.0;
        cum_drafted += n_drafted;
        cum_accept += n_accept;
        return res;
    }

private:
    static const std::string & no_draft_mode() {
        static const std::string mode = "fixed";
        return mode;
    }

    common_params & params;
    LoopParams lp;
    int n_max_param = 0;
    int fixed_k_ = 0;
    int last_k_ = 0;
    std::vector<int> k_set;
    llama_model * model_tgt = nullptr;
    llama_context * ctx_tgt = nullptr;
    llama_context * ctx_dft = nullptr;
    const llama_vocab * vocab = nullptr;
    common_init_result_ptr init_tgt; // owns model_tgt and ctx_tgt; declared first so it is destroyed last
    common_speculative_init_result_ptr spec_init;
    struct common_speculative * spec = nullptr;
    common_sampler_ptr smpl;
    bool spec_off = false;           // fixed K=0 (or no_draft): no drafter was initialized at all
    bool use_ckpt_tgt = false, use_ckpt_dft = false;
    llama_seq_id seq_id = 0;

    KPolicy pol;
    SessionSwitch sw;
    long cum_drafted = 0, cum_accept = 0;
    std::map<int, int> cum_k_hist;
};

}  // namespace saint
