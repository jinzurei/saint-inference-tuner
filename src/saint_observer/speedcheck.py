"""Speed check (build step 5): paired, interleaved A/B with an anytime-valid confidence sequence.

Every tuning option plugs into this. It never applies anything: callers pass two measure functions
(A = current, B = candidate) that each run one fixed request and return {"prompt_tps": x, "decode_tps": y}.

Method
- Warm-ups for both arms are run first and discarded.
- Pairs are interleaved with alternating order (A,B then B,A ...) so slow drift (thermals, page cache) cancels.
- Per pair, the relative difference d = (B - A) / A is clipped to [-CLIP, CLIP] and mapped to [0, 1].
- A hedged betting confidence sequence (Waudby-Smith and Ramdas 2023) bounds the mean of d at level alpha, valid at every stopping time, so checking after every pair stays honest.
- Prompt speed and decode speed each get their own sequence; the verdict uses the chosen metric (decode by default).

Verdicts: "B faster", "A faster", "no meaningful difference" (interval inside +-MIN_EFFECT), or
"no clear win, keep current" when the budget ends first.
"""
import math

CLIP = 0.25
MIN_EFFECT = 0.02


class ConfidenceSequence:
    """Hedged betting confidence sequence (Waudby-Smith and Ramdas 2023) for the mean of observations in [lo, hi].

    Each candidate mean m on a fine grid keeps a hedged wealth process; m leaves the set once its wealth reaches
    1/alpha (Ville's inequality makes this valid at every stopping time). Betting fractions are predictable
    plug-ins from past data only, so the sequence adapts to low timing noise.
    """

    GRID = 801

    def __init__(self, alpha=0.05, lo=-CLIP, hi=CLIP, c=0.75):
        self.alpha, self.lo, self.hi, self.c = alpha, lo, hi, c
        self.t = 0
        self.ms = [(i + 0.5) / self.GRID for i in range(self.GRID)]
        self.logk_pos = [0.0] * self.GRID
        self.logk_neg = [0.0] * self.GRID
        self.alive = [True] * self.GRID
        self.sum_x = 0.0
        self.sum_sq = 0.0
        self.mu_prev = 0.5
        self.var_prev = 0.25
        self.lower, self.upper = lo, hi
        self.thresh = math.log(1.0 / alpha)

    def update(self, d):
        d = min(max(d, self.lo), self.hi)
        x = (d - self.lo) / (self.hi - self.lo)
        self.t += 1
        t = self.t
        lam = math.sqrt(2.0 * math.log(2.0 / self.alpha) / (self.var_prev * t * math.log(1.0 + t)))
        half = math.log(0.5)
        for i, m in enumerate(self.ms):
            if not self.alive[i]:
                continue
            lp = min(lam, self.c / m)
            ln = min(lam, self.c / (1.0 - m))
            self.logk_pos[i] += math.log1p(lp * (x - m))
            self.logk_neg[i] += math.log1p(-ln * (x - m))
            a, b = half + self.logk_pos[i], half + self.logk_neg[i]
            hedged = max(a, b) + math.log1p(math.exp(-abs(a - b)))
            if hedged >= self.thresh:
                self.alive[i] = False
        live = [m for m, ok in zip(self.ms, self.alive) if ok]
        scale = self.hi - self.lo
        step = 0.5 / self.GRID
        if live:
            self.lower = max(self.lower, self.lo + max(0.0, live[0] - step) * scale)
            self.upper = min(self.upper, self.lo + min(1.0, live[-1] + step) * scale)
        self.sum_x += x
        mu = (0.5 + self.sum_x) / (t + 1)
        self.sum_sq += (x - mu) ** 2
        self.var_prev = max((0.25 + self.sum_sq) / (t + 1), 1e-6)
        self.mu_prev = mu
        return self.lower, self.upper


def verdict(lower, upper, min_effect=MIN_EFFECT):
    if lower > 0:
        return "B faster"
    if upper < 0:
        return "A faster"
    if -min_effect < lower and upper < min_effect:
        return "no meaningful difference"
    return None


def run_ab(measure_a, measure_b, max_pairs=40, warmup=1, alpha=0.05, metric="decode_tps", min_pairs=3,
           thermal=None, clock=None):
    """Run the paired interleaved A/B. Returns a dict with per-pair records and both metrics' intervals."""
    for _ in range(warmup):
        measure_a()
        measure_b()
    seqs = {"prompt_tps": ConfidenceSequence(alpha), "decode_tps": ConfidenceSequence(alpha)}
    pairs = []
    result = None
    for i in range(max_pairs):
        order = ("A", "B") if i % 2 == 0 else ("B", "A")
        got = {}
        for arm in order:
            got[arm] = (measure_a if arm == "A" else measure_b)()
        rec = {"pair": i, "order": "".join(order), "A": got["A"], "B": got["B"]}
        if thermal is not None:
            rec["thermal"] = thermal()
        for m, cs in seqs.items():
            a, b = got["A"].get(m), got["B"].get(m)
            if a and b and a > 0:
                d = (b - a) / a
                rec["d_" + m] = d
                cs.update(d)
        pairs.append(rec)
        cs = seqs[metric]
        if i + 1 >= min_pairs and cs.t > 0:
            result = verdict(cs.lower, cs.upper)
            if result:
                break
    out = {"pairs": pairs, "metric": metric, "alpha": alpha,
           "verdict": result or "no clear win, keep current",
           "intervals": {m: {"lower": cs.lower, "upper": cs.upper, "n": cs.t} for m, cs in seqs.items()}}
    for m in seqs:
        ds = [p["d_" + m] for p in pairs if ("d_" + m) in p]
        out.setdefault("median_rel_diff", {})[m] = sorted(ds)[len(ds) // 2] if ds else None
    return out
