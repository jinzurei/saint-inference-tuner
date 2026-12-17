"""Saint's per-step draft length choice (build step 23) and live early stop with session off-switch (step 24, R5).

Python mirror of engine/saint-spec/saint_policy.h, kept line-for-line equivalent so the logic is unit-tested here.
The policy only chooses how many draft tokens the target verifies; every kept token is the target's own greedy
token. K>0 drafting is opt-in, off by default in the engine, and labeled "changes output" relative to no-draft
greedy decoding because multi-token verification can flip near-tie argmaxes (upstream llama.cpp batch numerics).

K choice: K = argmax over the allowed set of E(K) / T(K), where E(K) = 1 + sum_{k=1..K} prod_{i<=k} a_i is the
expected tokens per step from per-position conditional acceptance a_i (running averages), and T(K) is the
measured step time with K drafts on this machine and model (moving average; unmeasured K interpolated, with a prior
before any measurement). Prior work credited: qwengine speculation.h (per-step K from acceptance and a cost table),
SpecDec++ and SVIP (acceptance-based stopping), Cascade (utility test-and-set), Nightjar (hysteresis).

Session switch: utility U = (tokens per step over a window) / (T(K) / T(0)). U < 1 for N consecutive windows turns
drafting off (K = 0); while off, Saint probes again after a back-off that doubles each failed probe; a probe turns
drafting back on only when U >= 1 + hysteresis.
"""
import math

K_SET_DEFAULT = (0, 1, 2, 3, 4, 5, 7)


def _finite_float(value, name):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("%s must be a finite number" % name) from exc
    if isinstance(value, bool) or not math.isfinite(number):
        raise ValueError("%s must be a finite number" % name)
    return number


class KPolicy:
    def __init__(self, k_set=K_SET_DEFAULT, prior_accept=0.6, ema=0.1, prior_cost_per_k=0.15,
                 calib_steps=8, explore_every=32):
        self.k_set = tuple(sorted(set(int(k) for k in k_set)))
        if not self.k_set or self.k_set[0] != 0:
            raise ValueError("k_set must contain 0")
        self.prior_accept = _finite_float(prior_accept, "prior_accept")
        if not 0.0 <= self.prior_accept <= 1.0:
            raise ValueError("prior_accept must be in [0, 1]")
        self.ema = _finite_float(ema, "ema")
        if not 0.0 < self.ema <= 1.0:
            raise ValueError("ema must be in (0, 1]")
        self.prior_cost_per_k = _finite_float(prior_cost_per_k, "prior_cost_per_k")
        if self.prior_cost_per_k < 0.0:
            raise ValueError("prior_cost_per_k must be >= 0")
        self.calib_steps = int(calib_steps)
        self.explore_every = int(explore_every)
        if self.calib_steps < 0 or self.explore_every < 0:
            raise ValueError("calib_steps and explore_every must be >= 0")
        self.k_max = self.k_set[-1]
        self.acc = [self.prior_accept] * self.k_max
        self.t = {}                       # k -> measured step seconds (moving average)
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

    def best_draft_utility(self):
        """Utility of the best K>0 draft option relative to K=0 (1.0 = break-even), from the
        policy's own acceptance and step-time tables. Returns -1 when T(0) is not measured
        yet (no reliable scale)."""
        if 0 not in self.t:
            return -1.0
        t_0 = self.t[0]
        best_u = -1.0
        for k in self.k_set:
            if k == 0:
                continue
            best_u = max(best_u, self.expected_tokens(k) * t_0 / self.step_time(k))
        return best_u

    def probe_k(self):
        """The K>0 the session switch drafts at while probing after a backoff: the best draft
        length by current measurements, so a probe re-tests drafting even when the policy has
        parked K at 0. Returns 0 when the set has no K>0."""
        probe, probe_v = 0, -1.0
        for k in self.k_set:
            if k == 0:
                continue
            v = self.expected_tokens(k) / self.step_time(k)
            if v > probe_v + 1e-12:
                probe, probe_v = k, v
        return probe

    def switch_t_k(self, k):
        """The t_k the engine loop feeds the SessionSwitch for a step with draft length k.
        A K=0 step is scored against the policy's best drafting alternative
        (t_0 / best_draft_utility) instead of always 1.0, so windows where the policy parks
        at K=0 because drafting loses count against the switch instead of resetting the
        bad-window counter."""
        if k == 0:
            best_u = self.best_draft_utility()
            if best_u > 0.0:
                return self.step_time(0) / best_u
        return self.step_time(k)

    def observe(self, k, n_accepted, seconds):
        if k < 0 or n_accepted < 0 or n_accepted > k or k > self.k_max:
            raise ValueError("bad observation")
        if seconds is not None:
            seconds = _finite_float(seconds, "seconds")
        self.steps += 1
        if seconds and seconds > 0:
            self.t[k] = seconds if k not in self.t else (1 - self.ema) * self.t[k] + self.ema * seconds
        for i in range(n_accepted):
            self.acc[i] = (1 - self.ema) * self.acc[i] + self.ema * 1.0
        if n_accepted < k:
            self.acc[n_accepted] = (1 - self.ema) * self.acc[n_accepted]


class SessionSwitch:
    def __init__(self, window=16, n_bad=3, hysteresis=0.05, backoff0=64, backoff_max=4096):
        self.window, self.n_bad, self.h = int(window), int(n_bad), _finite_float(hysteresis, "hysteresis")
        self.backoff0, self.backoff_max = int(backoff0), int(backoff_max)
        if self.window < 1 or self.n_bad < 1 or self.backoff0 < 1 or self.backoff_max < self.backoff0:
            raise ValueError("invalid session switch bounds")
        if self.h < 0.0:
            raise ValueError("hysteresis must be >= 0")
        self.on, self.bad, self.backoff, self.off_left, self.probing = True, 0, self.backoff0, 0, False
        self._tok, self._steps, self._cost = 0, 0, 0.0
        self.last_u = None
        self.events = []

    def drafting(self):
        return self.on or self.probing

    def observe(self, tokens, k, t_k, t_0):
        """Feed one step: tokens produced, K used, and the step time ratio inputs. Returns drafting state."""
        tokens = _finite_float(tokens, "tokens")
        t_k = _finite_float(t_k, "t_k")
        t_0 = _finite_float(t_0, "t_0")
        if tokens < 0.0 or t_k < 0.0 or t_0 < 0.0:
            raise ValueError("bad switch observation")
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
        self.last_u = u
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


class SpecStepAccount:
    """One logical speculative step, including a checkpoint-restore replay on contexts
    without partial sequence removal (use_ckpt_tgt). The first verify pass keeps the
    original draft/accept counts; the final pass records the committed token count."""

    def __init__(self):
        self.k = 0
        self.drafted = 0
        self.accepted = 0
        self.tokens = 0
        self.pending = False
        self.replay = False

    def begin(self, k_chosen):
        if k_chosen < 0:
            raise ValueError("k_chosen must be >= 0")
        self.k = k_chosen
        self.drafted = 0
        self.accepted = 0
        self.tokens = 0
        self.pending = True
        self.replay = False

    def record_verify(self, n_draft, n_accepted_pass, needs_replay):
        if not self.pending or n_draft < 0 or n_accepted_pass < 0 or n_accepted_pass > n_draft:
            raise ValueError("bad verify pass")
        if not self.replay:
            self.drafted = n_draft
            self.accepted = n_accepted_pass
            if needs_replay:
                self.replay = True
                return True
        self.pending = False
        return False

    def finish_tokens(self, n_committed):
        if self.pending or n_committed < 0:
            raise ValueError("step not complete")
        self.tokens = n_committed
