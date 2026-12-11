// saint_loop.h: the saint-spec generation loop, factored so both the saint-spec CLI
// (engine/saint-spec/saint-spec.cpp) and the HTTP server (engine/saint-spec/saint-spec-server.cpp)
// run the exact same loop. Greedy only; every kept token is the target model's own greedy token.
// No early loop exit; the model file is never modified.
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
#include <map>
#include <string>
#include <vector>

namespace saint {

static double loop_now_s() { return ggml_time_us() / 1e6; }

struct LoopParams {
    std::string mode = "adaptive";   // "adaptive" or "fixed"
    int fixed_k = 3;
    std::vector<int> k_set = {0, 1, 2, 3, 4, 5, 7};
};

struct LoopResult {
    std::vector<llama_token> tokens;
    bool eos = false;
    int n_prompt = 0;
    int n_drafted = 0;
    int n_accept = 0;
    double prompt_tps = 0.0;
    double decode_tps = 0.0;
    std::map<int, int> k_hist;
    std::string error;               // empty on success
};

// One engine session: target model plus speculative drafter, one sequence.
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
        n_max_param = common_speculative_n_max(&params.speculative);
        k_set.clear();
        for (int k : lp.k_set) {
            if (k >= 0 && k <= n_max_param) {
                k_set.push_back(k);
            }
        }
        if (std::find(k_set.begin(), k_set.end(), 0) == k_set.end()) {
            k_set.push_back(0);
        }
        fixed_k = std::max(0, std::min(lp.fixed_k, n_max_param));
        // fixed K=0 can never draft: skip the drafter entirely, so the target
        // graph, the output buffers and the prompt path match a plain
        // llama-server run with no -md
        spec_off = (lp.mode == "fixed" && fixed_k == 0);
        pol = KPolicy(k_set);

        const auto output_limits = common_speculative_get_output_limits(params.n_batch, params.n_parallel, spec_off ? 0 : n_max_param);
        params.n_outputs_max = output_limits.total;
        params.n_outputs_max_per_seq = output_limits.per_seq;

        // with the drafter skipped, drop the spec types too: with draft-mtp
        // still listed, need_n_rs_seq() sizes the target's recurrent-state
        // rollback for drafting, which a server run with no -md/--spec-type does not have
        if (spec_off) {
            params.speculative.types.clear();
            // and drop the -md path: common_fit_apply() otherwise still fits the MTP
            // file as a plain draft model (has_dft() true, spec_mtp false), builds a
            // full qwen4exp graph on MTP-only weights and segfaults in build_hc_mix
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

    // Cumulative counters over the whole process lifetime (for /metrics).
    long total_drafted() const { return cum_drafted; }
    long total_accepted() const { return cum_accept; }
    const std::map<int, int> & hist() const { return cum_k_hist; }
    const std::vector<double> & acceptance() const { return pol.acc; }
    std::string switch_state() const {
        if (sw.drafting() && sw.probing) { return "probe"; }
        return sw.drafting() ? "on" : "off";
    }
    const std::vector<std::string> & switch_events() const { return sw.events; }

    // Generate from an already-tokenized prompt. Runs the same loop as the saint-spec CLI:
    // draft up to K, verify the whole batch at full depth, keep only the target's greedy tokens.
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
        {
            // decode the prompt in the same chunks as stock llama-server so the recurrent-layer
            // hidden states match (server-context.cpp lines ~4490-4515; see prompt_split.h)
            const auto chunks = saint::prompt_chunks(inp.size(), llama_n_batch(ctx_tgt), llama_n_ubatch(ctx_tgt));
            // the logits row of the last prompt token is its index inside the LAST chunk's batch
            prompt_last_row = (int32_t) (chunks.back().second - chunks.back().first) - 1;
            for (const auto & chunk : chunks) {
                common_batch batch_prompt(ctx_tgt);
                // logits on the last prompt token inside the prompt batch: the
                // shape llama-server uses (server-context.cpp sets output on the
                // last prompt token), so the first sampled token matches it
                for (size_t i = chunk.first; i < chunk.second; ++i) batch_prompt.add(inp[i], (llama_pos) i, seq_id, i + 1 == inp.size());
                llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_prompt.get());
                if (spec != nullptr && !common_speculative_process(spec, batch_prompt)) {
                    res.error = "failed to process speculative prompt";
                    return res;
                }
            }
        }
        // the first generated token comes from the prompt batch's last logits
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

        int k_step = 0;
        double t_step0 = 0;
        bool replay = false;

        while (n_predict < n_predict_max && !has_eos) {
            if (draft.empty()) {
                t_step0 = loop_now_s();
                replay = false;
                if (spec != nullptr) {
                    ckpt.update_pos(prompt_tgt.size(), llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), seq_id),
                                    llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), seq_id));
                    if (use_ckpt_dft) ckpt.update_dft(ctx_dft, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                    int n_draft_max = (int) llama_n_ctx(ctx_tgt) - n_past - 2;
                    n_draft_max = std::min(n_draft_max, n_predict_max - n_predict - 1);
                    k_step = lp.mode == "fixed" ? fixed_k : (sw.drafting() ? pol.choose() : 0);
                    n_draft_max = std::max(0, std::min(n_draft_max, k_step));
                    common_speculative_get_draft_params(spec, seq_id) = {
                        /* .drafting = */ n_draft_max > 0,
                        /* .n_max    = */ n_draft_max,
                        /* .pos0     = */ n_past,
                        /* .id_last  = */ id_last,
                        /* .prompt   = */ &prompt_tgt,
                        /* .result   = */ &draft,
                    };
                    common_speculative_draft(spec);
                    if ((int) draft.size() > n_draft_max) draft.resize(n_draft_max);
                    k_step = (int) draft.size();
                    if (!draft.empty() && use_ckpt_tgt) ckpt.update_tgt(ctx_tgt, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                    if (ctx_dft) {
                        if (use_ckpt_dft) GGML_ASSERT(ckpt.load_dft(ctx_dft, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                        llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, ckpt.pos_max + 1, -1);
                    }
                }
            } else if (use_ckpt_tgt) {
                GGML_ASSERT(!ckpt.empty());
            }

            batch_tgt.clear();
            batch_tgt.add(id_last, n_past++, seq_id, true);
            for (size_t i = 0; i < draft.size(); ++i) batch_tgt.add(draft[i], n_past + i, seq_id, true);
            llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_tgt.get());
            if (spec != nullptr && !common_speculative_process(spec, batch_tgt)) {
                res.error = "failed to process speculative batch";
                break;
            }

            common_sampler_ptr smpl_save;
            if (spec != nullptr && use_ckpt_tgt) smpl_save.reset(common_sampler_clone(smpl.get()));
            const size_t n_draft = draft.size();
            auto ids = common_sampler_sample_and_accept_n(smpl.get(), ctx_tgt, draft);
            GGML_ASSERT(ids.size() > 0);

            if (use_ckpt_tgt && ids.size() - 1 < n_draft) {
                // partial acceptance on a context without partial removal: record the step for the policy now,
                // then replay the accepted tokens as the next (fully accepted) draft
                if (!replay && lp.mode == "adaptive") pol.observe(k_step, (int) ids.size() - 1, loop_now_s() - t_step0);
                replay = true;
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

            if (spec != nullptr) {
                common_speculative_accept(spec, seq_id, ids.size() - 1);
            }
            const double dt = loop_now_s() - t_step0;
            if (!replay) {
                cum_k_hist[k_step]++;
                if (lp.mode == "adaptive") {
                    pol.observe(k_step, (int) ids.size() - 1, dt);
                    sw.observe((double) ids.size(), k_step, pol.step_time(k_step), pol.step_time(0));
                }
            }

            n_past += ids.size() - 1;
            n_drafted += n_draft;
            n_accept += ids.size() - 1;
            n_predict += ids.size();
            for (size_t i = 0; i < ids.size(); ++i) {
                prompt_tgt.push_back(id_last);
                id_last = ids[i];
                generated.push_back(id_last);
                if (llama_vocab_is_eog(vocab, id_last)) { has_eos = true; break; }
            }
            draft.clear();
            llama_memory_seq_rm(llama_get_memory(ctx_tgt), seq_id, n_past, -1);
            if (ctx_dft) llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, n_past, -1);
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
    common_params & params;
    LoopParams lp;
    int n_max_param = 0;
    int fixed_k = 3;
    std::vector<int> k_set;
    llama_model * model_tgt = nullptr;
    llama_context * ctx_tgt = nullptr;
    llama_context * ctx_dft = nullptr;
    const llama_vocab * vocab = nullptr;
    common_init_result_ptr init_tgt; // owns model_tgt and ctx_tgt; declared first so it is destroyed last
    common_speculative_init_result_ptr spec_init;
    struct common_speculative * spec = nullptr;
    common_sampler_ptr smpl;
    bool spec_off = false;           // fixed K=0: no drafter was initialized at all
    bool use_ckpt_tgt = false, use_ckpt_dft = false;
    llama_seq_id seq_id = 0;

    KPolicy pol;
    SessionSwitch sw;
    long cum_drafted = 0, cum_accept = 0;
    std::map<int, int> cum_k_hist;
};

}  // namespace saint
