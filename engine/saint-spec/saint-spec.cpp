// saint-spec (build step 22, with steps 23 and 24 inside): Saint's own speculative decoding loop on libllama +
// common, sharing saint::SpecLoop with saint-spec-server. Defaults to lossless fixed K=0 (no drafter); adaptive
// per-step K (saint_policy.h) and fixed K>0 are opt-in and labeled "changes output" relative to no-draft greedy
// decoding. Greedy only in v1; every kept token is the target model's own greedy token.
// Started by hand, never on boot. Writes one JSON result to a NEW file (--saint-out, refuses to overwrite).
// Based on llama.cpp examples/speculative-simple (MIT). The model file is never modified.
//
// Extra flags (everything else is a normal llama.cpp flag):
//   --saint-mode fixed|adaptive   fixed K=0 (default, lossless); adaptive = Saint picks K per step (changes output)
//   --saint-k N                   K for fixed mode (default 0; N > 0 is opt-in and changes output)
//   --saint-k-set 0,1,2,3,4,5,7   allowed K values in adaptive mode (clamped to --spec-draft-n-max)
//   --saint-out PATH              JSON result (generated token ids, timings, K histogram, switch events, identity label)
//   --saint-no-draft              do not load the -md draft model or create any MTP/draft context; force fixed K=0
//   --saint-dump-logits N         debug: print the top-5 token ids and logits at generated position N to stderr
//                                 (default off; printing only, the output tokens are unchanged)
#include "common.h"
#include "sampling.h"
#include "speculative.h"
#include "log.h"
#include "llama.h"
#include "saint_loop.h"
#include "saint_policy.h"

#include <nlohmann/json.hpp>

#include <charconv>
#include <clocale>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

static bool parse_int_strict(const std::string & text, int & out) {
    if (text.empty()) return false;
    const char * first = text.data();
    const char * last = first + text.size();
    auto res = std::from_chars(first, last, out);
    return res.ec == std::errc() && res.ptr == last;
}

static bool parse_k_set(const std::string & text, std::vector<int> & out) {
    out.clear();
    std::stringstream ss(text);
    std::string part;
    while (std::getline(ss, part, ',')) {
        int k = 0;
        if (!parse_int_strict(part, k)) return false;
        out.push_back(k);
    }
    return !out.empty();
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    std::string mode = "fixed", out_path, kset_str = "0,1,2,3,4,5,7";
    int fixed_k = 0;
    int dump_pos = -1;   // generated position whose top-5 logits go to stderr; -1 = off
    bool no_draft = false;
    std::vector<char *> rest = {argv[0]};
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--saint-mode" || a == "--saint-k" || a == "--saint-k-set" ||
                a == "--saint-out" || a == "--saint-dump-logits") {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); return 1; }
            std::string val = argv[++i];
            if (a == "--saint-mode") {
                mode = val;
            } else if (a == "--saint-k") {
                if (!parse_int_strict(val, fixed_k)) { std::fprintf(stderr, "--saint-k needs an integer, got '%s'\n", val.c_str()); return 1; }
            } else if (a == "--saint-k-set") {
                kset_str = val;
            } else if (a == "--saint-out") {
                out_path = val;
            } else {
                if (!parse_int_strict(val, dump_pos) || dump_pos < 0) {
                    std::fprintf(stderr, "--saint-dump-logits position must be an integer >= 0\n");
                    return 1;
                }
            }
        } else if (a == "--saint-no-draft") {
            no_draft = true;
        } else {
            rest.push_back(argv[i]);
        }
    }
    if (mode != "adaptive" && mode != "fixed") { std::fprintf(stderr, "--saint-mode must be adaptive or fixed\n"); return 1; }
    std::vector<int> parsed_kset;
    if (!parse_k_set(kset_str, parsed_kset)) { std::fprintf(stderr, "--saint-k-set needs a comma list of integers\n"); return 1; }
    if (fixed_k < 0) { std::fprintf(stderr, "--saint-k must be >= 0\n"); return 1; }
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

    saint::LoopParams lp;
    lp.mode = mode;
    lp.fixed_k = fixed_k;
    lp.k_set = parsed_kset;
    lp.no_draft = no_draft;
    lp.dump_pos = dump_pos;

    std::string err;
    saint::SpecLoop engine(params, lp, err);
    if (!engine.ok()) {
        LOG_ERR("engine init failed: %s\n", err.c_str());
        return 1;
    }
    LOG_INF("saint-spec ctx: n_ctx = %u, n_batch = %u, n_ubatch = %u, n_seq_max = %u, n_rs_seq = %u, flash_attn = %s, kv_unified = %s, swa_full = %s, n_threads = %d, n_threads_batch = %d\n",
            llama_n_ctx(engine.ctx()), llama_n_batch(engine.ctx()), llama_n_ubatch(engine.ctx()), llama_n_seq_max(engine.ctx()), llama_n_rs_seq(engine.ctx()),
            llama_flash_attn_type_name(params.flash_attn_type),
            params.kv_unified ? "true" : "false", params.swa_full ? "true" : "false",
            params.cpuparams.n_threads,
            params.cpuparams_batch.n_threads == -1 ? params.cpuparams.n_threads : params.cpuparams_batch.n_threads);
    if (no_draft) {
        LOG_INF("saint-spec: --saint-no-draft: no draft model loaded, K forced to 0\n");
    }
    LOG_INF("saint-spec: mode=%s fixed_k=%d changes_output=%s\n",
            engine.mode().c_str(), engine.fixed_k(), engine.changes_output_vs_no_draft() ? "true (opt-in K>0 vs no-draft greedy)" : "false");

    const auto inp = common_tokenize(engine.ctx(), params.prompt, true, true);
    saint::LoopResult r = engine.generate(inp, params.n_predict);
    if (!r.error.empty()) {
        LOG_ERR("saint-spec: %s\n", r.error.c_str());
        return 1;
    }

    const auto & generated = r.tokens;
    const bool has_eos = r.eos;
    LOG_INF("saint-spec %s: prompt %d tok %.2f t/s, decode %d tok %.2f t/s, drafted %d accepted %d%s\n",
            engine.mode().c_str(), (int) inp.size(), r.prompt_tps, (int) generated.size(), r.decode_tps,
            r.n_drafted, r.n_accept, r.context_full ? " (stopped: context full)" : "");
    std::fputs("Generated output:\n", stdout);
    for (const llama_token token : generated) {
        const std::string piece = common_token_to_piece(engine.ctx(), token, false);
        if (!piece.empty()) {
            std::fwrite(piece.data(), 1, piece.size(), stdout);
        }
    }
    std::fputc('\n', stdout);
    std::fflush(stdout);
    if (out) {
        nlohmann::json j;
        j["engine"] = "saint-spec";
        j["mode"] = engine.mode();
        j["fixed_k"] = engine.fixed_k();
        j["n_max_param"] = engine.n_max();
        j["changes_output"] = engine.changes_output_vs_no_draft();
        j["identity"] = {
            {"vs_no_draft_k0", "bounded match: 256/256 tokens on code, prose, long with --ignore-eos"},
            {"vs_no_draft_k_gt_0", "changes output: upstream llama.cpp multi-token verify numerics; not established"},
            {"vs_stock_speculative_equal_width", "bounded match: fixed K=3 and K=7 matched stock min=max=K for 256 tokens"},
        };
        j["prompt_n"] = r.n_prompt;
        j["prompt_tps"] = r.prompt_tps;
        j["decode_n"] = (int) generated.size();
        j["decode_tps"] = r.decode_tps;
        j["n_drafted"] = r.n_drafted;
        j["n_accept"] = r.n_accept;
        j["eos"] = has_eos;
        j["context_full"] = r.context_full;
        j["ignore_eos"] = params.sampling.ignore_eos;
        j["chosen_k"] = r.last_k;
        j["best_k"] = engine.best_k();
        if (engine.last_utility() >= 0.0) j["last_utility"] = engine.last_utility();
        else j["last_utility"] = nullptr;
        j["k_hist"] = nlohmann::json::object();
        for (const auto & kv : r.k_hist) j["k_hist"][std::to_string(kv.first)] = kv.second;
        j["t_table"] = nlohmann::json::object();
        for (const auto & kv : engine.step_times()) j["t_table"][std::to_string(kv.first)] = kv.second;
        j["acc"] = engine.acceptance();
        j["switch_events"] = engine.switch_events();
        j["tokens"] = generated;
        std::fprintf(out, "%s\n", j.dump().c_str());
        std::fclose(out);
    }
    return 0;
}
