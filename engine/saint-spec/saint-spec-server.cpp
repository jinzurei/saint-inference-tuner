// saint-spec-server (build step 22): OpenAI-compatible HTTP front end on the exact
// generation loop of saint-spec (engine/saint-spec/saint_loop.h). Binds 127.0.0.1 only,
// one request at a time, started by hand, never on boot. Non-streaming v1:
// POST /v1/completions, POST /v1/chat/completions, GET /health, GET /metrics.
// Greedy only: any request that asks for non-greedy sampling is rejected with a clear
// error ("v1 is greedy only"). Every kept token is the target model's own greedy token.
// Uses the cpp-httplib and nlohmann/json copies vendored in the llama.cpp tree.
//
// Extra flags (everything else is a normal llama.cpp flag):
//   --saint-port N                port on 127.0.0.1 (default 18281)
//   --saint-mode fixed|adaptive   fixed K=0 (default, lossless); adaptive = Saint picks K per step (changes output)
//   --saint-k N                   K for fixed mode (default 0; N > 0 is opt-in and changes output)
//   --saint-k-set 0,1,2,3,4,5,7   allowed K values in adaptive mode (clamped to --spec-draft-n-max)
//   --saint-no-draft              do not load the -md draft model or create any draft context; force fixed K=0
#include "common.h"
#include "chat.h"
#include "saint_loop.h"

#include <cpp-httplib/httplib.h>
#include <nlohmann/json.hpp>

#include <charconv>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <ctime>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

static std::string json_escape_free_dump(const nlohmann::json & j) {
    return j.dump();
}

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

static bool parse_max_tokens(const nlohmann::json & body, int default_value, int & out) {
    if (!body.contains("max_tokens")) {
        out = default_value;
        return out >= 1;
    }

    const auto & value = body["max_tokens"];
    if (value.is_number_unsigned()) {
        const uint64_t mt = value.get<uint64_t>();
        if (mt < 1 || mt > (uint64_t) std::numeric_limits<int>::max()) return false;
        out = (int) mt;
        return true;
    }
    if (!value.is_number_integer()) return false;

    const int64_t mt = value.get<int64_t>();
    if (mt < 1 || mt > std::numeric_limits<int>::max()) return false;
    out = (int) mt;
    return true;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    std::string mode = "fixed", kset_str = "0,1,2,3,4,5,7";
    int fixed_k = 0;
    int port = 18281;
    bool no_draft = false;
    std::vector<char *> rest = {argv[0]};
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--saint-port" || a == "--saint-mode" || a == "--saint-k" || a == "--saint-k-set") {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); return 1; }
            std::string val = argv[++i];
            if (a == "--saint-port") {
                if (!parse_int_strict(val, port) || port < 1 || port > 65535) {
                    std::fprintf(stderr, "--saint-port needs an integer in 1..65535\n");
                    return 1;
                }
            } else if (a == "--saint-mode") {
                mode = val;
            } else if (a == "--saint-k") {
                if (!parse_int_strict(val, fixed_k)) { std::fprintf(stderr, "--saint-k needs an integer, got '%s'\n", val.c_str()); return 1; }
            } else {
                kset_str = val;
            }
        } else if (a == "--saint-no-draft") {
            no_draft = true;
        } else {
            rest.push_back(argv[i]);
        }
    }
    if (mode != "adaptive" && mode != "fixed") { std::fprintf(stderr, "--saint-mode must be adaptive or fixed\n"); return 1; }
    if (fixed_k < 0) { std::fprintf(stderr, "--saint-k must be >= 0\n"); return 1; }

    common_params params;
    common_init();
    if (!common_params_parse((int) rest.size(), rest.data(), params, LLAMA_EXAMPLE_SPECULATIVE)) { return 1; }

    // Greedy only: plain argmax over the unfiltered vocab, matching llama-server greedy.
    params.sampling.temp = 0.0f;
    params.sampling.top_k = 0;
    params.sampling.top_p = 1.0f;
    params.sampling.min_p = 0.0f;

    saint::LoopParams lp;
    lp.mode = mode;
    lp.fixed_k = fixed_k;
    lp.no_draft = no_draft;
    if (!parse_k_set(kset_str, lp.k_set)) { std::fprintf(stderr, "--saint-k-set needs a comma list of integers\n"); return 1; }

    std::string err;
    saint::SpecLoop engine(params, lp, err);
    if (!engine.ok()) {
        std::fprintf(stderr, "engine init failed: %s\n", err.c_str());
        return 1;
    }
    LOG_INF("saint-spec-server: mode=%s fixed_k=%d changes_output=%s\n",
            engine.mode().c_str(), engine.fixed_k(), engine.changes_output_vs_no_draft() ? "true (opt-in K>0 vs no-draft greedy)" : "false");

    common_chat_templates_ptr chat_tmpls;
    std::string chat_err;
    try {
        chat_tmpls = common_chat_templates_init(engine.model(), params.chat_template);
    } catch (const std::exception & e) {
        chat_err = e.what();
    }

    std::mutex req_mtx;
    long n_requests = 0;

    auto send_error = [](httplib::Response & res, int code, const std::string & msg) {
        nlohmann::json j;
        j["error"]["message"] = msg;
        j["error"]["type"] = "invalid_request_error";
        res.status = code;
        res.set_content(json_escape_free_dump(j), "application/json");
    };

    // Sampling fields: only greedy is accepted. Everything else is rejected, not silently changed.
    auto greedy_check = [&](const nlohmann::json & body, std::string & why) -> bool {
        if (body.contains("temperature") && (!body["temperature"].is_number()
                || body["temperature"].get<double>() != 0.0)) {
            why = "v1 is greedy only: temperature must be 0 or omitted";
            return false;
        }
        if (body.contains("top_p") && (!body["top_p"].is_number()
                || std::abs(body["top_p"].get<double>() - 1.0) > 1e-9)) {
            why = "v1 is greedy only: top_p must be 1 or omitted";
            return false;
        }
        if (body.contains("top_k") && (!body["top_k"].is_number_integer()
                || body["top_k"].get<int>() > 1)) {
            why = "v1 is greedy only: top_k must be 1 or omitted";
            return false;
        }
        for (const char * key : {"repeat_penalty", "presence_penalty", "frequency_penalty"}) {
            if (body.contains(key) && !body[key].is_null()) {
                if (!body[key].is_number()) {
                    why = std::string("v1 is greedy only: ") + key + " must be omitted";
                    return false;
                }
                const double v = body[key].get<double>();
                const double neutral = std::strcmp(key, "repeat_penalty") == 0 ? 1.0 : 0.0;
                if (std::abs(v - neutral) > 1e-9) {
                    why = std::string("v1 is greedy only: ") + key + " must be omitted (non-default penalties change output)";
                    return false;
                }
            }
        }
        if (body.contains("logit_bias") && !body["logit_bias"].is_null()
                && (!body["logit_bias"].is_object() || !body["logit_bias"].empty())) {
            why = "v1 is greedy only: logit_bias must be omitted";
            return false;
        }
        if (body.contains("stream") && body["stream"].is_boolean() && body["stream"].get<bool>()) {
            why = "v1 is non-streaming only: stream must be false or omitted";
            return false;
        }
        why.clear();
        return true;
    };

    auto run_request = [&](const std::vector<llama_token> & prompt_tokens, int max_tokens,
                           nlohmann::json & usage, std::string & text, std::string & finish,
                           std::string & gen_err) -> bool {
        std::unique_lock<std::mutex> lock(req_mtx, std::try_to_lock);
        if (!lock.owns_lock()) {
            gen_err = "busy: one request at a time";
            return false;
        }
        n_requests++;
        saint::LoopResult r = engine.generate(prompt_tokens, max_tokens);
        if (!r.error.empty()) {
            gen_err = r.error;
            return false;
        }
        text = common_detokenize(engine.ctx(), r.tokens, false);
        finish = r.eos ? "stop" : "length";
        usage["prompt_tokens"] = r.n_prompt;
        usage["completion_tokens"] = (int) r.tokens.size();
        usage["total_tokens"] = r.n_prompt + (int) r.tokens.size();
        usage["saint_drafted"] = r.n_drafted;
        usage["saint_accepted"] = r.n_accept;
        usage["saint_changes_output"] = engine.changes_output_vs_no_draft();
        usage["saint_switch_state"] = engine.switch_state();
        usage["saint_chosen_k"] = r.last_k;
        LOG_INF("saint-spec-server: prompt %d tok %.2f t/s, decode %d tok %.2f t/s, drafted %d accepted %d\n",
                r.n_prompt, r.prompt_tps, (int) r.tokens.size(), r.decode_tps, r.n_drafted, r.n_accept);
        return true;
    };

    httplib::Server svr;

    svr.Get("/health", [&](const httplib::Request &, httplib::Response & res) {
        nlohmann::json j;
        j["status"] = "ok";
        j["engine"] = "saint-spec-server";
        res.set_content(json_escape_free_dump(j), "application/json");
    });

    svr.Get("/metrics", [&](const httplib::Request &, httplib::Response & res) {
        nlohmann::json j;
        j["drafted"] = engine.total_drafted();
        j["accepted"] = engine.total_accepted();
        j["requests"] = n_requests;
        j["switch_state"] = engine.switch_state();
        nlohmann::json hist;
        for (const auto & kv : engine.hist()) hist[std::to_string(kv.first)] = kv.second;
        j["k_hist"] = hist;
        j["acceptance"] = engine.acceptance();
        nlohmann::json evs;
        for (const auto & e : engine.switch_events()) evs.push_back(e);
        j["switch_events"] = evs;
        j["mode"] = engine.mode();
        j["fixed_k"] = engine.fixed_k();
        j["n_max"] = engine.n_max();
        j["changes_output"] = engine.changes_output_vs_no_draft();
        j["chosen_k"] = engine.last_k();
        j["best_k"] = engine.best_k();
        if (engine.last_utility() >= 0.0) j["last_utility"] = engine.last_utility();
        else j["last_utility"] = nullptr;
        nlohmann::json t_table;
        for (const auto & kv : engine.step_times()) t_table[std::to_string(kv.first)] = kv.second;
        j["step_time_seconds"] = t_table;
        res.set_content(json_escape_free_dump(j), "application/json");
    });

    svr.Post("/v1/completions", [&](const httplib::Request & req, httplib::Response & res) {
        nlohmann::json body;
        try { body = nlohmann::json::parse(req.body); }
        catch (const std::exception &) { send_error(res, 400, "request body is not valid JSON"); return; }
        std::string why;
        if (!greedy_check(body, why)) { send_error(res, 400, why); return; }
        if (!body.contains("prompt") || !body["prompt"].is_string() || body["prompt"].get<std::string>().empty()) {
            send_error(res, 400, "prompt must be a non-empty string");
            return;
        }
        int max_tokens = 0;
        if (!parse_max_tokens(body, params.n_predict, max_tokens)) {
            send_error(res, 400, "max_tokens must be an integer >= 1");
            return;
        }

        auto prompt_tokens = common_tokenize(engine.ctx(), body["prompt"].get<std::string>(), true, true);
        nlohmann::json usage;
        std::string text, finish, gen_err;
        if (!run_request(prompt_tokens, max_tokens, usage, text, finish, gen_err)) {
            send_error(res, gen_err == "busy: one request at a time" ? 409 : 500, gen_err);
            return;
        }
        nlohmann::json out;
        out["id"] = "cmpl-saint";
        out["object"] = "text_completion";
        out["created"] = (long) std::time(nullptr);
        out["model"] = "saint-spec";
        out["choices"] = nlohmann::json::array();
        out["choices"][0]["text"] = text;
        out["choices"][0]["index"] = 0;
        out["choices"][0]["finish_reason"] = finish;
        out["usage"] = usage;
        res.set_content(json_escape_free_dump(out), "application/json");
    });

    svr.Post("/v1/chat/completions", [&](const httplib::Request & req, httplib::Response & res) {
        nlohmann::json body;
        try { body = nlohmann::json::parse(req.body); }
        catch (const std::exception &) { send_error(res, 400, "request body is not valid JSON"); return; }
        std::string why;
        if (!greedy_check(body, why)) { send_error(res, 400, why); return; }
        if (chat_tmpls == nullptr) {
            send_error(res, 500, "chat template not available" + (chat_err.empty() ? "" : ": " + chat_err));
            return;
        }
        if (!body.contains("messages") || !body["messages"].is_array() || body["messages"].empty()) {
            send_error(res, 400, "messages must be a non-empty array");
            return;
        }
        int max_tokens = 0;
        if (!parse_max_tokens(body, params.n_predict, max_tokens)) {
            send_error(res, 400, "max_tokens must be an integer >= 1");
            return;
        }

        common_chat_templates_inputs inputs;
        for (const auto & m : body["messages"]) {
            if (!m.is_object() || !m.contains("role") || !m.contains("content")
                    || !m["role"].is_string() || !m["content"].is_string()) {
                send_error(res, 400, "each message needs string role and content");
                return;
            }
            common_chat_msg msg;
            msg.role = m["role"].get<std::string>();
            msg.content = m["content"].get<std::string>();
            inputs.messages.push_back(msg);
        }
        inputs.add_generation_prompt = true;
        common_chat_params chat_params;
        try {
            chat_params = common_chat_templates_apply(chat_tmpls.get(), inputs);
        } catch (const std::exception & e) {
            send_error(res, 500, std::string("chat template failed: ") + e.what());
            return;
        }
        auto prompt_tokens = common_tokenize(engine.ctx(), chat_params.prompt.str(), false, true);

        nlohmann::json usage;
        std::string text, finish, gen_err;
        if (!run_request(prompt_tokens, max_tokens, usage, text, finish, gen_err)) {
            send_error(res, gen_err == "busy: one request at a time" ? 409 : 500, gen_err);
            return;
        }
        nlohmann::json out;
        out["id"] = "chatcmpl-saint";
        out["object"] = "chat.completion";
        out["created"] = (long) std::time(nullptr);
        out["model"] = "saint-spec";
        out["choices"] = nlohmann::json::array();
        out["choices"][0]["index"] = 0;
        out["choices"][0]["message"]["role"] = "assistant";
        out["choices"][0]["message"]["content"] = text;
        out["choices"][0]["finish_reason"] = finish;
        out["usage"] = usage;
        res.set_content(json_escape_free_dump(out), "application/json");
    });

    // 127.0.0.1 only, started by hand, never on boot.
    LOG_INF("saint-spec-server listening on 127.0.0.1:%d (greedy only, one request at a time)\n", port);
    if (!svr.listen("127.0.0.1", port)) {
        std::fprintf(stderr, "failed to bind 127.0.0.1:%d\n", port);
        return 1;
    }
    return 0;
}
