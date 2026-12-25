# Item 24 live early stop: bounded GPU check (2026-12-16)

**Status:** measured live on the GPU. Honest headline: **early stop did not
trigger in any bounded live run**, and the run data plus the policy math
explain why. Token and speed results below.

## What was run

Engine source copied read-only from branch `kimi-spec-review-20261216-0801`
(commit 096a999) with `git show` into
`/home/jin/saint-update2-20261210-1905/tmpdir-kimi-gpu-live-20261216-1515/spec-review/`
(no checkout, no merge). Built with the branch's own `build.sh` into
`spec-review/build-20261216-1554/`; the bundled C++ `policy_test` passed.
The newer copilot spec branches (25bbcc8) differ only by a 9-line generated-
text printout in saint-spec.cpp; the loop and policy code are identical.

Target: stock `/home/jin/models/qwen4/Qwen4-35B-A3B-Q4_K_M.gguf` with the
stock MTP drafter, `-ngl 99 --n-cpu-moe 22 -fa on`, greedy (temp 0, top-k 1,
seed 1), `--ignore-eos`. Drafting (K>0) is opt-in and labeled "changes
output"; the no-draft fixed K=0 arm is the lossless default. Gates before
each round: no game process, no GPU compute apps (547 MiB desktop only),
ports 18191/8080 untouched. Containment:
`systemd-run --user --scope -p MemoryMax=10G` + `flock -n` on the session
lock + `timeout`. Round 1 driver: `bench/early-stop-live-20261216-1515/run_early_stop.py`;
round 2 script: `bench/early-stop-live-20261216-1515/run_kset_probe.sh`.

Round 1 (256 tokens, prompts code and prose): fixed K=0 (no-draft
reference), fixed K=3 (drafting always on = the no-early-stop control),
adaptive (per-step K policy plus the session switch that carries the early
stop). Round 2 (512 tokens): adaptive with `--saint-k-set 0,7` to force the
policy into the deep-drafting regime where the early stop could engage.

## Did early stop trigger?

**No.** `switch_events` is empty in all four adaptive runs:

| Run | k_hist | best_k | last utility | switch events |
|---|---|---|---|---|
| adaptive code, 256 tok | 0:178, 1:5, 2:24, 3:1 | 2 | 2.13 | none |
| adaptive prose, 256 tok | 0:179, 1:40, 2:1 | 0 | 0.70 | none |
| adaptive k-set 0,7 code, 512 tok | 0:468, 4:1, 7:15 | 0 | 1.00 | none |
| adaptive k-set 0,7 prose, 512 tok | 0:473, 7:16 | 0 | 1.00 | none |

The k-set 0,7 runs are the telling ones: the policy tried K=7 once after
calibration, measured one real K=7 step (~0.47-0.62 s vs ~0.02 s for a K=0
step), concluded drafting loses, and never chose it again. The remaining 15-16
K=7 steps are exactly the forced exploration cadence (512/32 = 16). See the
technical section for why the switch then cannot fire.

## Does output match token for token?

Round 1, 256 tokens per run:

| Prompt | adaptive vs fixed K=0 (no draft) | adaptive vs fixed K=3 (no early stop) | fixed K=3 vs fixed K=0 |
|---|---|---|---|
| code | **identical, 256/256** | diverges at token 81 | diverges at token 81 |
| prose | diverges at token 98 | diverges at token 42 | diverges at token 42 |

- On code, adaptive output matched the no-draft reference exactly for all 256
  tokens despite 30 drafting steps.
- The fixed K=3 divergence points (code 81, prose 42) are exactly the indices
  SPEC7 recorded for Saint fixed K=3 vs no-draft on Dec 15, so this is
  reproducible engine behavior, not new drift: drafting past K=0 can change
  the token stream (upstream multi-token verify numerics), which is why K>0
  is labeled "changes output".
- Round 2 (k-set 0,7) diverged from the no-draft stream at token 0 on both
  prompts; different generation length (512) and drafting schedule, reported
  for completeness.

## Measured time difference

Decode tok/s (single runs, not a controlled benchmark):

| Prompt | fixed K=0 (no draft) | fixed K=3 (no early stop) | adaptive |
|---|---:|---:|---:|
| code (256 tok) | 16.89 | 16.44 | 9.52 |
| prose (256 tok) | 18.48 | 14.03 | 9.78 |
| code (512 tok, k-set 0,7) | - | - | 17.77 |
| prose (512 tok, k-set 0,7) | - | - | 19.40 |

In this environment adaptive mode was *slower* than no-draft at 256 tokens
even though it mostly chose K=0: with the drafter loaded, every step pays
speculative bookkeeping (measured K=0 step time within adaptive on code was
~0.18 s vs ~0.06 s/token for the no-draft engine; on prose ~0.02-0.05 s).
The 512-token k-set runs averaged faster (17.8/19.4 t/s) because drafting
was almost never active; lengths and conditions differ, so these numbers are
not comparable across rows. No speedup is claimed anywhere in this report.

## Why early stop helps (when it fires)

Drafting is only worth its cost when accepted draft tokens outpace the wider
verify batch. When a session drifts into text the drafter predicts poorly
(chatty prose after structured code, a language switch), every speculative
step becomes pure overhead. The early stop (session switch) notices three
consecutive losing 16-step windows and turns drafting off with exponential
backoff, then probes occasionally to turn it back on - so a bad stretch
costs bounded overhead instead of taxing every remaining token.

## Pros and cons

Pros:
- Bounded loss: caps the damage of a persistently losing drafting regime at
  three 16-step windows, with backoff up to 4096 steps before re-probing.
- Self-normalizing: utility is measured against the engine's own K=0 step
  time, so no cross-config calibration is needed.
- Fully observed: switch_events and k_hist are exported in every result and
  in /metrics, and the off/probe/on cycle is covered by unit tests
  (policy_test.cpp, tests/test_spec_policy.py).
- Correct where it stayed on: on code, utility was 2.13 and the switch
  rightly kept drafting available.

Cons:
- **It did not fire live in any bounded run.** The per-step K policy exits a
  losing K within one measured step (one K=7 observation was enough), while
  the switch needs 48 steps of sustained losing drafting. The policy is
  simply faster than the switch, so the switch is a backstop whose live path
  is nearly unreachable with stock thresholds (window 16, 3 bad windows,
  hysteresis 0.05).
- Structural blind spot: a window of pure K=0 steps scores utility exactly
  1.0 (cost is normalized to the K=0 step time), which resets the bad-window
  counter - so the switch cannot engage precisely when the policy has already
  parked drafting at K=0.
- K=0 inside adaptive mode is not free: the loaded drafter adds per-step
  bookkeeping, so "switch off" recovers less than a true no-draft engine
  would (adaptive was slower than fixed K=0 even while drafting nothing).
- K>0 drafting can change the token stream (divergences at tokens 81/42
  reproduce SPEC7), so the speed it protects is not output-identical anyway.

## Technical detail

- Early stop lives in `saint::SessionSwitch` (engine/saint-spec/saint_policy.h
  on 096a999): per 16-step window it computes utility
  u = (tokens/step) / (cost/step), cost = sum(t_k/t_0) from the policy's
  EMA step-time table. u < 1.0 counts a bad window; 3 consecutive bad windows
  set `on=false`, record an "off" event, and start a backoff (64 steps,
  doubling to 4096). After backoff, one probe window runs; u >= 1.05 turns
  drafting back on ("on" event), otherwise off with doubled backoff.
- The switch is only fed in adaptive mode
  (`sw.observe(...)` in saint_loop.h's generate loop, gated on
  `lp.mode == "adaptive"`); fixed mode never evaluates it.
- Why it cannot fire here: `saint::KPolicy.choose()` re-evaluates the best K
  from the same measurements (acceptance EMA, step-time EMA) every step. One
  measured losing step collapses that K's utility estimate (K=7: measured
  ~0.47-0.62 s vs the ~0.02 s K=0 step, a ~20-30x cost ratio against an
  expected-token gain of at most ~2.4), so best() returns 0 from then on.
  With K=0 chosen, each window's utility is exactly (1 token)/(1 cost) = 1.0,
  which is not < 1.0, so `bad` resets to 0 every window. The only losing
  steps left are the one-per-32-steps exploration picks, which can make at
  most every *second* window bad, never 3 in a row.
- Net effect: early stop can only engage when the K policy itself keeps
  choosing a losing K for >= 48 consecutive steps - e.g. a sharp mid-session
  regime change that the policy's EMA (alpha 0.1, ~10-20 step reaction)
  still tracks faster than the switch's 48-step trigger. If Jin wants the
  switch to be reachable live, the thresholds (window, n_bad) or the K=0
  utility convention would need a rethink; that is a design decision, not
  something changed here.
- Round 1 used the graph-protocol prompts code and prose via
  `bench/graph_protocol/prompts.json`; identity comparisons are raw
  token-id arrays from the `--saint-out` JSONs.

## Evidence

- Round 1 out dir (6 saint-out JSONs + logs + result.json):
  `bench/early-stop-live-20261216-1515/out-20261216-1556/`
- Round 2 out dir (2 JSONs + logs):
  `bench/early-stop-live-20261216-1515/out-kset07-20261216-1605/`
- Preflight + runner logs:
  `/home/jin/saint-update2-20261210-1905/evidence-early-stop-20261216-1556/`
- Build tree (from kimi-spec-review-20261216-0801, git show copies):
  `/home/jin/saint-update2-20261210-1905/tmpdir-kimi-gpu-live-20261216-1515/spec-review/`
- Drivers: `bench/early-stop-live-20261216-1515/run_early_stop.py`,
  `bench/early-stop-live-20261216-1515/run_kset_probe.sh`

Nothing was deleted; /tmp was not used (this host has not rebooted, so /tmp
was not freed by a reboot). No service was stopped or started; no engine or
model setting changed; stock weights only. Item 24 remains Jin's call: the
mechanism is unit-tested and benign live, but its live trigger path is
nearly unreachable behind the K policy at stock thresholds.
