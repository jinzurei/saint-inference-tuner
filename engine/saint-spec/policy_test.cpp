// policy_test.cpp: the same cases as tests/test_spec_policy.py, so the C++ mirror and the Python agree.
#include "saint_policy.h"
#include <cmath>
#include <cstdio>
static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
int main() {
    using namespace saint;
    { KPolicy p({0, 1, 2}, 0.5); CHECK(p.expected_tokens(0) == 1.0); CHECK(std::fabs(p.expected_tokens(2) - 1.75) < 1e-12); }
    { KPolicy p({0,1,2,3,4,5,7}, 0.95, 0.1, 0.15, 0, 0); for (int k : p.k_set) p.t[k] = 0.030 + 0.001 * k; CHECK(p.best() == 7); }
    { KPolicy p({0,1,2,3,4,5,7}, 0.3, 0.1, 0.15, 0, 0); for (int k : p.k_set) p.t[k] = 0.030 * (1 + 0.6 * k); CHECK(p.best() == 0); }
    { KPolicy p({0,1,2,3}, 0.5, 0.5); p.observe(3, 1, 0.05);
      CHECK(std::fabs(p.acc[0] - 0.75) < 1e-12); CHECK(std::fabs(p.acc[1] - 0.25) < 1e-12); CHECK(std::fabs(p.acc[2] - 0.5) < 1e-12); }
    { KPolicy p({0,1,2,3,4}); p.t = {{0, 0.02}, {4, 0.06}}; CHECK(std::fabs(p.step_time(2) - 0.04) < 1e-12); }
    { KPolicy p({0,1,2,3,4,5,7}, 0.3, 0.1, 0.15, 0, 1); for (int k : p.k_set) p.t[k] = 0.030 * (1 + 0.6 * k); CHECK(p.choose() == 1); }
    { SessionSwitch s(2, 2, 0.05, 4); for (int i = 0; i < 4; ++i) s.observe(1.2, 2, 1.5, 1.0); CHECK(!s.drafting());
      for (int i = 0; i < 4; ++i) s.observe(1, 0, 1, 1); CHECK(s.drafting());
      for (int i = 0; i < 2; ++i) s.observe(1.2, 2, 1.5, 1.0); CHECK(!s.drafting()); CHECK(s.backoff == 8); }
    { SessionSwitch s(1, 1, 0.05, 1); s.observe(0.9, 1, 1, 1); s.observe(1, 0, 1, 1); s.observe(1.02, 1, 1, 1); CHECK(!s.drafting()); }
    std::printf(fails ? "policy_test: %d FAILED\n" : "policy_test: all passed\n", fails);
    return fails ? 1 : 0;
}
