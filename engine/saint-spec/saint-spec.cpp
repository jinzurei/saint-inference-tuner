// saint-spec (build step 22, with steps 23 and 24 inside): Saint's own speculative decoding loop on libllama +
// common. Saint picks the verify width K every step (saint_policy.h) and can switch drafting off for the session
// when it stops paying. Greedy only in v1; every kept token is the target model's own greedy token.
// Started by hand, never on boot. Writes one JSON result to a NEW file (--saint-out, refuses to overwrite).
// Based on llama.cpp examples/speculative-simple (MIT). No early loop exit; the model file is never modified.
//
// Extra flags (everything else is a normal llama.cpp flag):
//   --saint-mode adaptive|fixed   adaptive = Saint picks K per step (default); fixed = always --saint-k
//   --saint-k N                   K for fixed mode (default 3)
//   --saint-k-set 0,1,2,3,4,5,7   allowed K values in adaptive mode (clamped to --spec-draft-n-max)
//   --saint-out PATH              JSON result (generated token ids, timings, K histogram, switch events)
//   --saint-no-draft              do not load the -md draft model or create any MTP/draft context; force fixed K=0
//   --saint-dump-logits N         debug: print the top-5 token ids and logits at generated position N to stderr
//                                 (default off; printing only, the output tokens are unchanged)
#include "arg.h"
#include "common.h"
#include "sampling.h"
#include "speculative.h"
#include "log.h"
#include "llama.h"
#include "saint_policy.h"
#include "prompt_split.h"

#include <algorithm>
#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <sstream>
#include <string>
#include <vector>

static double now_s() { return ggml_time_us() / 1e6; }

// debug aid for the identity investigation: the top-5 token ids and logits from the logits row that
// produces the token at generated position gen_pos; prints to stderr and touches nothing else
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

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    std::string mode = "adaptive", out_path, kset_str = "0,1,2,3,4,5,7";
    int fixed_k = 3;
    int dump_pos = -1;   // generated position whose top-5 logits go to stderr; -1 = off
    bool no_draft = false;
    std::vector<char *> rest = {argv[0]};
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--saint-mode" && i + 1 < argc) { mode = argv[++i]; }
        else if (a == "--saint-k" && i + 1 < argc) { fixed_k = std::atoi(argv[++i]); }
        else if (a == "--saint-k-set" && i + 1 < argc) { kset_str = argv[++i]; }
        else if (a == "--saint-out" && i + 1 < argc) { out_path = argv[++i]; }
        else if (a == "--saint-no-draft") { no_draft = true; }
        else if (a == "--saint-dump-logits" && i + 1 < argc) {
            dump_pos = std::atoi(argv[++i]);
            if (dump_pos < 0) { std::fprintf(stderr, "--saint-dump-logits position must be >= 0\n"); return 1; }
        }
        else { rest.push_back(argv[i]); }
    }
    if (mode != "adaptive" && mode != "fixed") { std::fprintf(stderr, "--saint-mode must be adaptive or fixed\n"); return 1; }
    if (no_draft) { mode = "fixed"; fixed_k = 0; }
    FILE * out = nullptr;
    if (!out_path.empty()) {
        out = std::fopen(out_path.c_str(), "wx");   // never overwrite
        if (!out) { std::fprintf(stderr, "refusing: %s exists or cannot be created\n", out_path.c_str()); return 1; }
    }

    common_params params;
    common_init();
    if (!common_params_parse((int) rest.size(), rest.data(), params, LLAMA_EXAMPLE_SPECULATIVE)) { return 1; }
    if (params.n_predict < 1) { LOG_ERR("--n-predict must be >= 1\n"); return 1; }
    // --ignore-eos is llama.cpp's own flag (EOS and end-of-generation logits set to -inf, as the server does for ignore_eos: true); logged so a run shows it took effect
    LOG_INF("saint-spec: ignore_eos = %s\n", params.sampling.ignore_eos ? "true" : "false");

    const int n_max_param = common_speculative_n_max(&params.speculative);
    std::vector<int> kset;
    { std::stringstream ss(kset_str); std::string x; while (std::getline(ss, x, ',')) { int k = std::atoi(x.c_str()); if (k >= 0 && k <= n_max_param) kset.push_back(k); } }
    if (std::find(kset.begin(), kset.end(), 0) == kset.end()) kset.push_back(0);
    if (mode == "fixed") fixed_k = std::max(0, std::min(fixed_k, n_max_param));

    // fixed K=0 can never draft: skip the drafter entirely, so the target
    // graph, the output buffers and the prompt path match a plain
    // llama-server run with no -md
    const bool spec_off = no_draft || (mode == "fixed" && fixed_k == 0);

    const auto output_limits = common_speculative_get_output_limits(params.n_batch, params.n_parallel, spec_off ? 0 : n_max_param);
    params.n_outputs_max = output_limits.total;
    params.n_outputs_max_per_seq = output_limits.per_seq;

    // with the drafter skipped, drop the spec types too: with draft-mtp still
    // listed, need_n_rs_seq() sizes the target's recurrent-state rollback for
    // drafting, which a server run with no -md/--spec-type does not have
    if (spec_off) {
        params.speculative.types.clear();
        // and drop the -md path: common_fit_apply() otherwise still fits the MTP
        // file as a plain draft model (has_dft() true, spec_mtp false), builds a
        // full qwen4exp graph on MTP-only weights and segfaults in build_hc_mix
        params.speculative.draft.mparams = common_params_model{};
    }

    llama_backend_init();
    llama_numa_init(params.numa);

    auto llama_init_tgt = common_init_from_params(params);
    llama_model * model_tgt = llama_init_tgt->model();
    llama_context * ctx_tgt = llama_init_tgt->context();
    const llama_vocab * vocab = llama_model_get_vocab(model_tgt);

    if (no_draft) {
        LOG_INF("saint-spec: --saint-no-draft: no draft model loaded, K forced to 0\n");
    }
    LOG_INF("saint-spec ctx: n_ctx = %u, n_batch = %u, n_ubatch = %u, n_seq_max = %u, n_rs_seq = %u, flash_attn = %s, kv_unified = %s, swa_full = %s, n_threads = %d, n_threads_batch = %d\n",
            llama_n_ctx(ctx_tgt), llama_n_batch(ctx_tgt), llama_n_ubatch(ctx_tgt), llama_n_seq_max(ctx_tgt), llama_n_rs_seq(ctx_tgt),
            llama_flash_attn_type_name(params.flash_attn_type),
            params.kv_unified ? "true" : "false", params.swa_full ? "true" : "false",
            params.cpuparams.n_threads,
            params.cpuparams_batch.n_threads == -1 ? params.cpuparams.n_threads : params.cpuparams_batch.n_threads);

    common_speculative_init_result_ptr spec_init;
    if (!spec_off) {
        common_params params_dft = common_base_params_to_speculative(params);
        spec_init = common_speculative_init_from_params(params_dft, model_tgt, ctx_tgt);
        params.speculative.draft.ctx_tgt = ctx_tgt;
        params.speculative.draft.ctx_dft = spec_init->context();
    }
    llama_context * ctx_dft = params.speculative.draft.ctx_dft;

    const bool use_ckpt_tgt = common_context_can_seq_rm(ctx_tgt) == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
    const bool use_ckpt_dft = ctx_dft && common_context_can_seq_rm(ctx_dft) == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

    std::vector<llama_token> inp = common_tokenize(ctx_tgt, params.prompt, true, true);
    if (llama_n_ctx(ctx_tgt) < (uint32_t) inp.size() || llama_n_batch(ctx_tgt) < (uint32_t) inp.size()) {
        LOG_ERR("prompt too long for context or batch\n");
        return 1;
    }

    int n_predict = 0, n_drafted = 0, n_accept = 0;
    bool has_eos = false;
    llama_seq_id seq_id = 0;
    std::vector<llama_token> generated;

    saint::KPolicy pol(kset);
    saint::SessionSwitch sw;
    std::map<int, int> k_hist;

    const double t_enc_start = now_s();
    common_sampler_ptr smpl(common_sampler_init(model_tgt, params.sampling));
    // llama-server accepts the prompt tokens into the sampler before the first
    // sample (server-context.cpp init_sampler); mirror that history here for
    // parity (inert under the greedy chain: penalties and dry are disabled)
    for (const auto & t : inp) {
        common_sampler_accept(smpl.get(), t, false);
    }
    struct common_speculative * spec = nullptr;
    if (!spec_off) {
        try { spec = common_speculative_init(params.speculative, 1); } catch (const std::exception & e) { LOG_ERR("%s\n", e.what()); }
        if (spec == nullptr) { LOG_ERR("failed to initialize speculative decoding\n"); return 1; }
    }
    int32_t prompt_last_row = 0;
    {
        // decode the prompt in the same chunks as stock llama-server so the recurrent-layer
        // hidden states match (server-context.cpp lines ~4490-4515; see prompt_split.h)
        const auto chunks = saint::prompt_chunks(inp.size(), llama_n_batch(ctx_tgt), llama_n_ubatch(ctx_tgt));
        // the logits row of the last prompt token is its index inside the LAST chunk's batch
        prompt_last_row = (int32_t) (chunks.back().second - chunks.back().first) - 1;
        for (const auto & chunk : chunks) {
            common_batch batch_prompt(ctx_tgt);
            // logits on the last prompt token inside the prompt batch: the shape
            // llama-server uses (server-context.cpp sets output on the last
            // prompt token), so the first sampled token matches it
            for (size_t i = chunk.first; i < chunk.second; ++i) batch_prompt.add(inp[i], (llama_pos) i, seq_id, i + 1 == inp.size());
            llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_prompt.get());
            if (spec != nullptr && !common_speculative_process(spec, batch_prompt)) { LOG_ERR("failed to process speculative prompt\n"); return 1; }
        }
    }
    // the first generated token comes from the prompt batch's last logits
    if (dump_pos == 0) dump_top_logits(ctx_tgt, vocab, prompt_last_row, 0);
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
    const double t_enc_end = now_s();
    const double t_dec_start = now_s();

    int k_step = 0;          // K chosen for the step in flight
    double t_step0 = 0;      // start of the step in flight (kept across a partial-acceptance replay)
    bool replay = false;

    while (n_predict < params.n_predict && !has_eos) {
        if (draft.empty()) {
            t_step0 = now_s();
            replay = false;
            if (spec != nullptr) {
                ckpt.update_pos(prompt_tgt.size(), llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), seq_id),
                                llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), seq_id));
                if (use_ckpt_dft) ckpt.update_dft(ctx_dft, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                int n_draft_max = (int) llama_n_ctx(ctx_tgt) - n_past - 2;
                n_draft_max = std::min(n_draft_max, params.n_predict - n_predict - 1);
                k_step = mode == "fixed" ? fixed_k : (sw.drafting() ? pol.choose() : 0);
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
        if (spec != nullptr && !common_speculative_process(spec, batch_tgt)) { LOG_ERR("failed to process speculative batch\n"); break; }

        common_sampler_ptr smpl_save;
        if (spec != nullptr && use_ckpt_tgt) smpl_save.reset(common_sampler_clone(smpl.get()));
        const size_t n_draft = draft.size();
        // batch output row i holds the logits that produce the token at generated position
        // generated.size() + i (row 0 follows id_last, rows 1..n_draft follow the draft tokens)
        if (dump_pos > 0) {
            const int row = dump_pos - (int) generated.size();
            if (row >= 0 && row <= (int) draft.size()) dump_top_logits(ctx_tgt, vocab, row, dump_pos);
        }
        auto ids = common_sampler_sample_and_accept_n(smpl.get(), ctx_tgt, draft);
        GGML_ASSERT(ids.size() > 0);

        if (use_ckpt_tgt && ids.size() - 1 < n_draft) {
            // partial acceptance on a context without partial removal: record the step for the policy now,
            // then replay the accepted tokens as the next (fully accepted) draft
            if (!replay && mode == "adaptive") pol.observe(k_step, (int) ids.size() - 1, now_s() - t_step0);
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
        const double dt = now_s() - t_step0;
        if (!replay) {
            k_hist[k_step]++;
            if (mode == "adaptive") {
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
        if (n_predict >= params.n_predict || has_eos) break;
    }
    const double t_dec_end = now_s();
    if ((int) generated.size() > params.n_predict) generated.resize(params.n_predict);

    const double dec_s = t_dec_end - t_dec_start, enc_s = t_enc_end - t_enc_start;
    LOG_INF("saint-spec %s: prompt %d tok %.2f t/s, decode %d tok %.2f t/s, drafted %d accepted %d\n", mode.c_str(),
            (int) inp.size(), inp.size() / enc_s, (int) generated.size(), generated.size() / dec_s, n_drafted, n_accept);
    if (out) {
        std::fprintf(out, "{\"engine\":\"saint-spec\",\"mode\":\"%s\",\"fixed_k\":%d,\"n_max_param\":%d,\"prompt_n\":%d,"
                          "\"prompt_tps\":%.4f,\"decode_n\":%d,\"decode_tps\":%.4f,\"n_drafted\":%d,\"n_accept\":%d,"
                          "\"eos\":%s,\"k_hist\":{", mode.c_str(), fixed_k, n_max_param, (int) inp.size(), inp.size() / enc_s,
                     (int) generated.size(), generated.size() / dec_s, n_drafted, n_accept, has_eos ? "true" : "false");
        bool first = true;
        for (auto & kv : k_hist) { std::fprintf(out, "%s\"%d\":%d", first ? "" : ",", kv.first, kv.second); first = false; }
        std::fprintf(out, "},\"t_table\":{");
        first = true;
        for (auto & kv : pol.t) { std::fprintf(out, "%s\"%d\":%.6f", first ? "" : ",", kv.first, kv.second); first = false; }
        std::fprintf(out, "},\"acc\":[");
        for (size_t i = 0; i < pol.acc.size(); ++i) std::fprintf(out, "%s%.4f", i ? "," : "", pol.acc[i]);
        std::fprintf(out, "],\"switch_events\":[");
        for (size_t i = 0; i < sw.events.size(); ++i) std::fprintf(out, "%s\"%s\"", i ? "," : "", sw.events[i].c_str());
        std::fprintf(out, "],\"tokens\":[");
        for (size_t i = 0; i < generated.size(); ++i) std::fprintf(out, "%s%d", i ? "," : "", generated[i]);
        std::fprintf(out, "]}\n");
        std::fclose(out);
    }
    if (spec) common_speculative_free(spec);
    llama_backend_free();
    return 0;
}
