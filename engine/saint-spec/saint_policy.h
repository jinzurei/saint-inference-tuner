// saint_policy.h: Saint's per-step draft length (step 23) and live early stop / session switch (step 24, R5).
// C++ mirror of src/saint_observer/spec_policy.py (unit-tested there and in policy_test.cpp). The policy only
// chooses how many draft tokens the target verifies; K>0 drafting is opt-in, off by default, and labeled
// "changes output" relative to no-draft greedy decoding. Prior work credited: qwengine speculation.h,
// SpecDec++/SVIP, Cascade, Nightjar.
#pragma once
#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace saint {

struct KPolicy {
    std::vector<int> k_set;
    int k_max;
    std::vector<double> acc;
    double ema, prior_cost_per_k;
    std::map<int, double> t;
    int calib_steps, explore_every;
    long steps = 0;

    explicit KPolicy(std::vector<int> ks = {0, 1, 2, 3, 4, 5, 7}, double prior_accept = 0.6, double ema_ = 0.1,
                     double prior_cost = 0.15, int calib = 8, int explore = 32)
        : ema(ema_), prior_cost_per_k(prior_cost), calib_steps(calib), explore_every(explore) {
        std::sort(ks.begin(), ks.end());
        ks.erase(std::unique(ks.begin(), ks.end()), ks.end());
        if (ks.empty() || ks[0] != 0) throw std::invalid_argument("k_set must contain 0");
        if (!std::isfinite(prior_accept) || prior_accept < 0.0 || prior_accept > 1.0) {
            throw std::invalid_argument("prior_accept must be in [0, 1]");
        }
        if (!std::isfinite(ema_) || ema_ <= 0.0 || ema_ > 1.0) {
            throw std::invalid_argument("ema must be in (0, 1]");
        }
        if (!std::isfinite(prior_cost) || prior_cost < 0.0) {
            throw std::invalid_argument("prior_cost_per_k must be finite and >= 0");
        }
        if (calib < 0 || explore < 0) {
            throw std::invalid_argument("calib_steps and explore_every must be >= 0");
        }
        k_set = ks;
        k_max = ks.back();
        acc.assign(k_max, prior_accept);
    }

    double expected_tokens(int k) const {
        double e = 1.0, p = 1.0;
        for (int i = 0; i < k; ++i) { p *= acc[i]; e += p; }
        return e;
    }

    double step_time(int k) const {
        auto it = t.find(k);
        if (it != t.end()) return it->second;
        if (t.find(0) == t.end()) return 1.0 + prior_cost_per_k * k;
        int lo = -1, hi = -1;
        for (const auto & kv : t) {
            if (kv.first < k) lo = kv.first;
            if (kv.first > k && hi < 0) hi = kv.first;
        }
        if (lo >= 0 && hi >= 0) return t.at(lo) + (t.at(hi) - t.at(lo)) * (k - lo) / double(hi - lo);
        if (lo >= 0) return t.at(lo) * (1.0 + prior_cost_per_k * (k - lo));
        return t.at(hi);
    }

    int best() const {
        int bk = 0; double bv = -1.0;
        for (int k : k_set) {
            double v = expected_tokens(k) / step_time(k);
            if (v > bv + 1e-12) { bk = k; bv = v; }
        }
        return bk;
    }

    int choose() const {
        if (steps < calib_steps) return 0;
        int k = best();
        if (explore_every > 0 && steps % explore_every == 0) {
            auto it = std::find(k_set.begin(), k_set.end(), k);
            if (it + 1 != k_set.end()) k = *(it + 1);
        }
        return k;
    }

    // Utility of the best K>0 draft option relative to K=0 (1.0 = break-even), from the policy's own
    // acceptance and step-time tables. Returns -1 when T(0) is not measured yet (no reliable scale).
    double best_draft_utility() const {
        auto it0 = t.find(0);
        if (it0 == t.end()) return -1.0;
        double bu = -1.0;
        for (int k : k_set) {
            if (k == 0) continue;
            const double u = expected_tokens(k) * it0->second / step_time(k);
            if (u > bu) bu = u;
        }
        return bu;
    }

    // The K>0 the session switch drafts at while probing after a backoff: the best draft length by
    // current measurements, so a probe re-tests drafting even when the policy has parked K at 0.
    // Returns 0 when the set has no K>0.
    int probe_k() const {
        int pk = 0; double pv = -1.0;
        for (int k : k_set) {
            if (k == 0) continue;
            const double v = expected_tokens(k) / step_time(k);
            if (v > pv + 1e-12) { pk = k; pv = v; }
        }
        return pk;
    }

    // The t_k the loop feeds the SessionSwitch for a step with draft length k. A K=0 step is scored
    // against the policy's best drafting alternative (t_0 / best_draft_utility) instead of always 1.0,
    // so windows where the policy parks at K=0 because drafting loses count against the switch instead
    // of resetting the bad-window counter.
    double switch_t_k(int k) const {
        if (k == 0) {
            const double bu = best_draft_utility();
            if (bu > 0.0) return step_time(0) / bu;
        }
        return step_time(k);
    }

    void observe(int k, int n_accepted, double seconds) {
        if (k < 0 || n_accepted < 0 || n_accepted > k || k > k_max || !std::isfinite(seconds)) {
            throw std::invalid_argument("bad observation");
        }
        steps++;
        if (seconds > 0) {
            auto it = t.find(k);
            t[k] = it == t.end() ? seconds : (1 - ema) * it->second + ema * seconds;
        }
        for (int i = 0; i < n_accepted; ++i) acc[i] = (1 - ema) * acc[i] + ema;
        if (n_accepted < k) acc[n_accepted] = (1 - ema) * acc[n_accepted];
    }
};

struct SessionSwitch {
    int window, n_bad; double h; int backoff0, backoff_max;
    bool on = true, probing = false; int bad = 0, backoff, off_left = 0;
    double tok = 0, cost = 0, last_u = -1.0; int nsteps = 0;
    std::vector<std::string> events;

    explicit SessionSwitch(int w = 16, int nb = 3, double hy = 0.05, int b0 = 64, int bmax = 4096)
        : window(w), n_bad(nb), h(hy), backoff0(b0), backoff_max(bmax), backoff(b0) {
        if (w < 1 || nb < 1 || b0 < 1 || bmax < b0) {
            throw std::invalid_argument("invalid session switch bounds");
        }
        if (!std::isfinite(hy) || hy < 0.0) {
            throw std::invalid_argument("hysteresis must be finite and >= 0");
        }
    }

    bool drafting() const { return on || probing; }

    bool observe(double tokens, int /*k*/, double t_k, double t_0) {
        if (!std::isfinite(tokens) || tokens < 0.0 || !std::isfinite(t_k) || t_k < 0.0 ||
                !std::isfinite(t_0) || t_0 < 0.0) {
            throw std::invalid_argument("bad switch observation");
        }
        if (!drafting()) {
            if (--off_left <= 0) { probing = true; events.push_back("probe"); }
            return drafting();
        }
        tok += tokens; nsteps++; cost += (t_0 > 0) ? t_k / t_0 : 1.0;
        if (nsteps < window) return true;
        double u = (tok / nsteps) / (cost / nsteps);
        last_u = u;
        tok = 0; cost = 0; nsteps = 0;
        if (probing) {
            probing = false;
            if (u >= 1.0 + h) { on = true; bad = 0; backoff = backoff0; events.push_back("on"); }
            else { on = false; backoff = std::min(backoff * 2, backoff_max); off_left = backoff; events.push_back("off"); }
            return drafting();
        }
        if (u < 1.0) {
            if (++bad >= n_bad) { on = false; bad = 0; off_left = backoff; events.push_back("off"); }
        } else {
            bad = 0;
        }
        return drafting();
    }
};

// One logical speculative step, including a checkpoint-restore replay on contexts
// without partial sequence removal (use_ckpt_tgt). The first verify pass keeps the
// original draft/accept counts; the final pass records the committed token count.
struct SpecStepAccount {
    int k = 0;
    int drafted = 0;
    int accepted = 0;
    int tokens = 0;
    bool pending = false;
    bool replay = false;

    void begin(int k_chosen) {
        if (k_chosen < 0) throw std::invalid_argument("k_chosen must be >= 0");
        k = k_chosen;
        drafted = 0;
        accepted = 0;
        tokens = 0;
        pending = true;
        replay = false;
    }

    bool record_verify(int n_draft, int n_accepted_pass, bool needs_replay) {
        if (!pending || n_draft < 0 || n_accepted_pass < 0 || n_accepted_pass > n_draft) {
            throw std::invalid_argument("bad verify pass");
        }
        if (!replay) {
            drafted = n_draft;
            accepted = n_accepted_pass;
            if (needs_replay) {
                replay = true;
                return true;
            }
        }
        pending = false;
        return false;
    }

    void finish_tokens(int n_committed) {
        if (pending || n_committed < 0) throw std::invalid_argument("step not complete");
        tokens = n_committed;
    }
};

}  // namespace saint
