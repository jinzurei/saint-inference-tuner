// policy_test.cpp: the same cases as tests/test_spec_policy.py, so the C++ mirror and the Python agree.
#include "saint_policy.h"
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
static bool throws_invalid(const std::function<void()> & fn) {
    try { fn(); } catch (const std::invalid_argument &) { return true; }
    return false;
}
int main() {
    using namespace saint;
    { KPolicy p({0, 1, 2}, 0.5); CHECK(p.expected_tokens(0) == 1.0); CHECK(std::fabs(p.expected_tokens(2) - 1.75) < 1e-12); }
    { KPolicy p({0,1,2,3,4,5,7}, 0.95, 0.1, 0.15, 0, 0); for (int k : p.k_set) p.t[k] = 0.030 + 0.001 * k; CHECK(p.best() == 7); }
    { KPolicy p({0,1,2,3,4,5,7}, 0.3, 0.1, 0.15, 0, 0); for (int k : p.k_set) p.t[k] = 0.030 * (1 + 0.6 * k); CHECK(p.best() == 0); }
    { KPolicy p({0,1,2,3}, 0.5, 0.5); p.observe(3, 1, 0.05);
      CHECK(std::fabs(p.acc[0] - 0.75) < 1e-12); CHECK(std::fabs(p.acc[1] - 0.25) < 1e-12); CHECK(std::fabs(p.acc[2] - 0.5) < 1e-12); }
    { KPolicy p({0,1,2,3,4}); p.t = {{0, 0.02}, {4, 0.06}}; CHECK(std::fabs(p.step_time(2) - 0.04) < 1e-12); }
    { KPolicy p({0,1,2,3,4,5,7}, 0.3, 0.1, 0.15, 0, 1); for (int k : p.k_set) p.t[k] = 0.030 * (1 + 0.6 * k); CHECK(p.choose() == 1); }
    { SessionSwitch s(2, 2, 0.05, 4); CHECK(s.last_u == -1.0); for (int i = 0; i < 4; ++i) s.observe(1.2, 2, 1.5, 1.0); CHECK(!s.drafting());
      CHECK(std::fabs(s.last_u - 0.8) < 1e-12);
      for (int i = 0; i < 4; ++i) s.observe(1, 0, 1, 1); CHECK(s.drafting());
      for (int i = 0; i < 2; ++i) s.observe(1.2, 2, 1.5, 1.0); CHECK(!s.drafting()); CHECK(s.backoff == 8); }
    { SessionSwitch s(1, 1, 0.05, 1); s.observe(0.9, 1, 1, 1); s.observe(1, 0, 1, 1); s.observe(1.02, 1, 1, 1); CHECK(!s.drafting()); }
    { const double nan = std::numeric_limits<double>::quiet_NaN();
      CHECK(throws_invalid([] { KPolicy p({1, 2}); }));
      CHECK(throws_invalid([] { KPolicy p({0, 1}, 1.5); }));
      CHECK(throws_invalid([] { KPolicy p({0, 1}, -0.1); }));
      CHECK(throws_invalid([] { KPolicy p({0, 1}, 0.5, 0.0); }));
      CHECK(throws_invalid([] { KPolicy p({0, 1}, 0.5, 1.5); }));
      CHECK(throws_invalid([] { KPolicy p({0, 1}, 0.5, 0.1, -0.01); }));
      CHECK(throws_invalid([] { KPolicy p({0, 1}, 0.5, 0.1, 0.15, -1); }));
      CHECK(throws_invalid([nan] { KPolicy p({0, 1}); p.observe(1, 0, nan); }));
      CHECK(throws_invalid([] { SessionSwitch s(0); }));
      CHECK(throws_invalid([] { SessionSwitch s(16, 0); }));
      CHECK(throws_invalid([] { SessionSwitch s(16, 3, -0.05); }));
      CHECK(throws_invalid([] { SessionSwitch s(16, 3, 0.05, 8, 4); }));
      CHECK(throws_invalid([] { SessionSwitch s; s.observe(-1.0, 1, 1.0, 1.0); })); }
    { // normal single-pass step
      SpecStepAccount a; a.begin(3);
      CHECK(!a.record_verify(3, 2, false));
      a.finish_tokens(3);
      CHECK(a.drafted == 3); CHECK(a.accepted == 2); CHECK(a.tokens == 3); CHECK(!a.pending); CHECK(!a.replay); }
    { // checkpoint-replay step: low acceptance must still reach SessionSwitch once
      SpecStepAccount a; a.begin(3);
      CHECK(a.record_verify(3, 0, true));       // rejected all 3 drafts -> restore + replay
      CHECK(!a.record_verify(1, 1, false));     // replay pass commits 1 token
      a.finish_tokens(1);
      SessionSwitch sw(1, 1, 0.05, 4);
      sw.observe((double) a.tokens, a.k, 1.5, 1.0);
      CHECK(!sw.drafting());
      CHECK(a.drafted == 3); CHECK(a.accepted == 0); CHECK(a.tokens == 1); }
    { // full hysteresis/backoff cycle: off, probe on, off, failed probe (backoff doubles), off, probe on
      SessionSwitch s(2, 2, 0.05, 2, 8);
      for (int i = 0; i < 4; ++i) s.observe(1.2, 3, 1.5, 1.0);
      CHECK(!s.drafting()); CHECK(std::fabs(s.last_u - 0.8) < 1e-12);
      for (int i = 0; i < 2; ++i) s.observe(1, 0, 1.0, 1.0);
      CHECK(s.drafting()); CHECK(s.probing);
      for (int i = 0; i < 2; ++i) s.observe(1.1, 2, 1.0, 1.0);
      CHECK(s.drafting()); CHECK(!s.probing);   // probe passed the hysteresis margin
      for (int i = 0; i < 4; ++i) s.observe(1.2, 3, 1.5, 1.0);
      CHECK(!s.drafting());
      for (int i = 0; i < 2; ++i) s.observe(1, 0, 1.0, 1.0);
      CHECK(s.probing);
      for (int i = 0; i < 2; ++i) s.observe(1.0, 1, 1.0, 1.0);
      CHECK(!s.drafting()); CHECK(s.backoff == 4);   // failed probe doubles the backoff
      for (int i = 0; i < 4; ++i) s.observe(1, 0, 1.0, 1.0);
      CHECK(s.probing);
      for (int i = 0; i < 2; ++i) s.observe(2.0, 3, 1.0, 1.0);
      CHECK(s.drafting()); CHECK(!s.probing); CHECK(s.backoff == 2);
      CHECK(std::fabs(s.last_u - 2.0) < 1e-12);
      const char * want[] = {"off", "probe", "on", "off", "probe", "off", "probe", "on"};
      CHECK(s.events.size() == 8);
      for (size_t i = 0; i < 8; ++i) { CHECK(s.events[i] == want[i]); } }
    { SpecStepAccount a; a.begin(2); CHECK(throws_invalid([&] { a.finish_tokens(1); })); }
    { // K=0 windows where drafting measurably loses now turn the switch off: the policy parks at K=0
      // after one losing K=7 step (the live k-set 0,7 regime), and switch_t_k scores those windows
      // against the best draft option instead of always 1.0
      KPolicy p({0, 7}, 0.6, 0.1, 0.15, 8, 32);
      SessionSwitch sw(16, 3, 0.05, 64, 4096);
      for (int i = 0; i < 8; ++i) p.observe(0, 0, 0.02);        // calibration: T(0) measured
      p.observe(7, 1, 0.5);                                     // one real losing K=7 step (~25x T(0))
      CHECK(p.best() == 0);
      CHECK(p.probe_k() == 7);
      CHECK(p.best_draft_utility() > 0.0 && p.best_draft_utility() < 1.0);
      for (int i = 0; i < 3 * 16; ++i) sw.observe(1.0, 0, p.switch_t_k(0), p.step_time(0));
      CHECK(!sw.drafting());
      CHECK(sw.events.size() == 1 && sw.events[0] == "off"); }
    { // without evidence that drafting loses, K=0 windows stay neutral and never fire the switch
      KPolicy p;
      CHECK(p.best_draft_utility() == -1.0);
      CHECK(p.switch_t_k(0) == p.step_time(0));
      for (int i = 0; i < 8; ++i) p.observe(0, 0, 0.02);        // only K=0 measured: prior says drafting wins
      CHECK(p.best_draft_utility() > 1.0);
      SessionSwitch sw(1, 1, 0.05, 1);
      for (int i = 0; i < 64; ++i) sw.observe(1.0, 0, p.switch_t_k(0), p.step_time(0));
      CHECK(sw.drafting());
      CHECK(sw.events.empty()); }
    { // a probe drafts at the best measured K>0, not at the parked 0, and a winning probe turns drafting on
      KPolicy p({0, 1, 2, 3, 4, 5, 7}, 0.6, 0.1, 0.15, 0, 0);
      p.t[0] = 0.02; p.t[7] = 0.5;
      CHECK(p.probe_k() > 0 && p.probe_k() <= 7);
      SessionSwitch sw(1, 1, 0.05, 2, 8);
      sw.observe(1.0, 0, p.switch_t_k(0), p.step_time(0));      // losing K=0 window -> off
      CHECK(!sw.drafting());
      sw.observe(1.0, 0, p.switch_t_k(0), p.step_time(0));
      sw.observe(1.0, 0, p.switch_t_k(0), p.step_time(0));      // backoff over -> probe
      CHECK(sw.probing);
      p.t[2] = 0.021;                                           // fresh probe measurement: drafting wins now
      CHECK(p.probe_k() == 2);
      sw.observe(2.0, p.probe_k(), p.switch_t_k(2), p.step_time(0));
      CHECK(sw.drafting() && !sw.probing);
      CHECK(sw.events.size() == 3);
      CHECK(sw.events[0] == "off" && sw.events[1] == "probe" && sw.events[2] == "on"); }
    { // a second replay request on the same step is collapsed (the engine never replays twice)
      SpecStepAccount a; a.begin(3);
      CHECK(a.record_verify(3, 1, true));
      CHECK(!a.record_verify(3, 1, true));
      CHECK(a.drafted == 3); CHECK(a.accepted == 1);
      a.finish_tokens(2); }
    std::printf(fails ? "policy_test: %d FAILED\n" : "policy_test: all passed\n", fails);
    return fails ? 1 : 0;
}
