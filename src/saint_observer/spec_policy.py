"""Saint's per-step draft length choice (build step 23) and live early stop with session off-switch (step 24, R5).

Python mirror of engine/saint-spec/saint_policy.h, kept line-for-line equivalent so the logic is unit-tested here.
Both are output-neutral: they only choose how many draft tokens the target verifies; every kept token is the
target's own greedy token, so the output does not depend on these choices beyond engine numerics, which the
identity check measures.

K choice: K = argmax over the allowed set of E(K) / T(K), where E(K) = 1 + sum_{k=1..K} prod_{i<=k} a_i is the
expected tokens per step from per-position conditional acceptance a_i (running averages), and T(K) is the
measured step time with K drafts on this machine and model (moving average; unmeasured K interpolated, with a prior
before any measurement). Prior work credited: qwengine speculation.h (per-step K from acceptance and a cost table),
SpecDec++ and SVIP (acceptance-based stopping), Cascade (utility test-and-set), Nightjar (hysteresis).

Session switch: utility U = (tokens per step over a window) / (T(K) / T(0)). U < 1 for N consecutive windows turns
drafting off (K = 0); while off, Saint probes again after a back-off that doubles each failed probe; a probe turns
drafting back on only when U >= 1 + hysteresis.
"""

K_SET_DEFAULT = (0, 1, 2, 3, 4, 5, 7)


class KPolicy:
    def __init__(self, k_set=K_SET_DEFAULT, prior_accept=0.6, ema=0.1, prior_cost_per_k=0.15,
                 calib_steps=8, explore_every=32):
        self.k_set = tuple(sorted(set(int(k) for k in k_set)))
        if not self.k_set or self.k_set[0] != 0:
            raise ValueError("k_set must contain 0")
        self.k_max = self.k_set[-1]
        self.acc = [float(prior_accept)] * self.k_max
        self.ema = float(ema)
        self.prior_cost_per_k = float(prior_cost_per_k)
        self.t = {}                       # k -> measured step seconds (moving average)
        self.calib_steps = int(calib_steps)
        self.explore_every = int(explore_every)
        self.steps = 0

    def expected_tokens(self, k):
        e, p = 1.0, 1.0
        for i in range(k):
            p *= self.acc[i]
            e += p
        return e

    def step_time(self, k):
        if k in self.t:
            return self.t[k]
        if 0 not in self.t:
            return 1.0 + self.prior_cost_per_k * k
        known = sorted(self.t)
        lo = [x for x in known if x < k]
        hi = [x for x in known if x > k]
        if lo and hi:
            a, b = lo[-1], hi[0]
            return self.t[a] + (self.t[b] - self.t[a]) * (k - a) / float(b - a)
        a = lo[-1] if lo else hi[0]
        return self.t[a] * (1.0 + self.prior_cost_per_k * (k - a)) if lo else self.t[a]

    def best(self):
        best_k, best_v = 0, -1.0
        for k in self.k_set:
            v = self.expected_tokens(k) / self.step_time(k)
            if v > best_v + 1e-12:
                best_k, best_v = k, v
        return best_k

    def choose(self):
        """K for the next step. The first calib_steps steps are plain (K = 0) to measure T(0)."""
        if self.steps < self.calib_steps:
            return 0
        k = self.best()
        if self.explore_every and self.steps % self.explore_every == 0:
            i = self.k_set.index(k)
            if i + 1 < len(self.k_set):
                k = self.k_set[i + 1]     # try one step longer now and then; output-neutral
        return k

    def observe(self, k, n_accepted, seconds):
        if k < 0 or n_accepted < 0 or n_accepted > k:
            raise ValueError("bad observation")
        self.steps += 1
        if seconds and seconds > 0:
            self.t[k] = seconds if k not in self.t else (1 - self.ema) * self.t[k] + self.ema * seconds
        for i in range(n_accepted):
            self.acc[i] = (1 - self.ema) * self.acc[i] + self.ema * 1.0
        if n_accepted < k:
            self.acc[n_accepted] = (1 - self.ema) * self.acc[n_accepted]


class SessionSwitch:
    def __init__(self, window=16, n_bad=3, hysteresis=0.05, backoff0=64, backoff_max=4096):
        self.window, self.n_bad, self.h = int(window), int(n_bad), float(hysteresis)
        self.backoff0, self.backoff_max = int(backoff0), int(backoff_max)
        self.on, self.bad, self.backoff, self.off_left, self.probing = True, 0, self.backoff0, 0, False
        self._tok, self._steps, self._cost = 0, 0, 0.0
        self.events = []

    def drafting(self):
        return self.on or self.probing

    def observe(self, tokens, k, t_k, t_0):
        """Feed one step: tokens produced, K used, and the step time ratio inputs. Returns drafting state."""
        if not self.drafting():
            self.off_left -= 1
            if self.off_left <= 0:
                self.probing = True
                self.events.append("probe")
            return self.drafting()
        self._tok += tokens
        self._steps += 1
        self._cost += (t_k / t_0) if (t_0 and t_0 > 0) else 1.0
        if self._steps < self.window:
            return True
        u = (self._tok / float(self._steps)) / (self._cost / self._steps)
        self._tok, self._steps, self._cost = 0, 0, 0.0
        if self.probing:
            self.probing = False
            if u >= 1.0 + self.h:
                self.on, self.bad, self.backoff = True, 0, self.backoff0
                self.events.append("on")
            else:
                self.on = False
                self.backoff = min(self.backoff * 2, self.backoff_max)
                self.off_left = self.backoff
                self.events.append("off")
            return self.drafting()
        if u < 1.0:
            self.bad += 1
            if self.bad >= self.n_bad:
                self.on, self.bad, self.off_left = False, 0, self.backoff
                self.events.append("off")
        else:
            self.bad = 0
        return self.drafting()
