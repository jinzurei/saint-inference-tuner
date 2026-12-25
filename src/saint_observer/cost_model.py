"""Cost model (build step 11): predict, rank, then confirm only the top few with the speed check.

Two parts:
1. A two-tier roofline for decode: per token, bytes read from VRAM at GPU bandwidth, plus routed-expert bytes
   served from host RAM (CPU compute at RAM bandwidth) or, on a miss, from disk. seconds/token = sum of the tiers
   (they do not overlap much on llama.cpp's CPU-offload path; overlap is a fitted factor).
2. Speculation value: expected committed tokens per step E(k) = 1 + sum_{i<=k} prod_{j<=i} a_j, divided by the
   measured verify cost T(k) for this machine and model, refined online by moving average.

Prior art credited: qwengine's speculation controller (github.com/satellitedown/qwengine, src/engine/speculation.h)
already picks (source, k) per round from (1 + sum prod a_j) / L(1 + k) with an online-learned latency model;
Basalt and Splash pick verify width from measured cost. Saint's version runs outside the engine on llama.cpp with
offload, keeps the per-machine table in the profile store, and confirms every change with an identity check.
"""

GIB = float(1 << 30)


def decode_seconds_per_token(dense_bytes, expert_bytes_active, gpu_expert_share, ram_hit_rate,
                             gpu_bw, ram_bw, disk_bw, overlap=0.0):
    """Roofline estimate of decode seconds per token.

    dense_bytes: bytes of non-expert weights read per token (all on GPU).
    expert_bytes_active: routed-expert bytes read per token (top-k experts times layers).
    gpu_expert_share: fraction of those active expert bytes resident in VRAM (0..1).
    ram_hit_rate: of the host share, the fraction already in RAM (rest read from disk).
    *_bw in bytes per second. overlap in [0, 1): fraction of host time hidden behind GPU time.
    """
    gpu_t = (dense_bytes + expert_bytes_active * gpu_expert_share) / gpu_bw
    host = expert_bytes_active * (1.0 - gpu_expert_share)
    host_t = host * ram_hit_rate / ram_bw + host * (1.0 - ram_hit_rate) / disk_bw
    return gpu_t + host_t * (1.0 - overlap)


def expected_tokens(acceptance, k):
    """1 + sum over i<=k of prod_{j<=i} a_j, with acceptance[j] the conditional acceptance at position j+1."""
    total, run = 1.0, 1.0
    for j in range(min(k, len(acceptance))):
        run *= acceptance[j]
        total += run
    return total


def best_draft_length(acceptance, step_cost, k_max=None):
    """Pick k maximizing expected tokens per second. step_cost[k] = seconds for a verify step of width k+1
    (step_cost[0] = plain decode). Ties go to the smaller k. Returns (k, tokens_per_second)."""
    ks = range(len(step_cost)) if k_max is None else range(min(len(step_cost), k_max + 1))
    best = None
    for k in ks:
        v = expected_tokens(acceptance, k) / step_cost[k]
        if best is None or v > best[1] * (1 + 1e-9):
            best = (k, v)
    return best


class StepCostTable(object):
    """Measured verify-step cost T(k) for one machine and model, refined online by EMA."""

    def __init__(self, initial, alpha=0.1):
        self.cost = list(initial)
        self.alpha = alpha
        self.samples = [0] * len(self.cost)

    def observe(self, k, seconds):
        if self.samples[k] == 0 and self.cost[k] is None:
            self.cost[k] = seconds
        else:
            self.cost[k] = (1 - self.alpha) * self.cost[k] + self.alpha * seconds
        self.samples[k] += 1


def rank_candidates(candidates, predict, keep=3, band=0.10):
    """Rank candidate configs by predicted decode tok/s and keep the top few within band of the best.

    candidates: list of dicts; predict(c) -> predicted tok/s (or None when it does not fit). Returns a list of
    (prediction, candidate), best first, at most keep long. Only these get timed with the speed check."""
    scored = []
    for c in candidates:
        p = predict(c)
        if p is not None and p > 0:
            scored.append((p, c))
    scored.sort(key=lambda x: -x[0])
    if not scored:
        return []
    top = scored[0][0]
    return [x for x in scored if x[0] >= top * (1 - band)][:keep]
