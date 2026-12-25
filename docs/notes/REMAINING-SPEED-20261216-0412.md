# Remaining Update 2 speed evidence, 2026-12-16 04:12 MT

Branch: `kimi-speed-remain-20261216-0412` (from `update-2-dev` 5baa022).
Scope: speed evidence items only. No GPU was run, no service was touched, no
model weight was edited, no checklist marker was changed, and nothing was
deleted. This is a disk-only review of retained results under `bench/` and the
worktree notes. Windows and macOS behavior remains simulated only; no real
Windows or macOS machine was tested or claimed.

## Verdict summary

| Item | Verdict |
|---|---|
| Speed ladder | Implementation, text/JSON output, estimates, support gates and regression tests are in place. No qualifying lossless K>0 or stacked speedup exists in any retained measurement. The ladder's stale ngram-mod identity wording was corrected to match the evidence. |
| Update 2 graph bar | Recorded lossless bar stays 39.74 decode / 469.6 long-prefill tok/s (P14). No retained result qualifies as a new lossless bar. Faster bars all change output. |
| 37 Laplace campaign P1-P6 | The P-labels were a proposal, never a definition. The proposed P5 measurement was run (GPU-P5, Dec 15) and every candidate failed identity or repeatability. P6 was not run because no candidate qualified. Item stays open. |
| P21 | Historical, complete GPU window with bounded negative evidence. It produced no new lossless bar and needs no rerun. |

## 1. Speed ladder

Evidence that exists:

- Implementation, renderers, estimates, support gates, OS notes and plain-English
  lay terms, covered by the test suite (including the P12 regression fixes in
  `bench/ladder_live/FIXES-P12.md`).
- Lossless-relevant measurements retained on disk: the Dec 10 spec sweep
  (`bench/spec-sweep-20261210-p4/`, one repetition), the P14 Update 2 window
  (`bench/graph-update2-20261211-p14/`), and the P5 3-repetition run
  (`bench/gpu-p5-20261215-2249/`).

Qualification check: no retained result is repeatable, matches the required
reference token IDs, and beats the lossless bar. The one candidate that ever
matched token IDs (ngram-mod, Dec 10 sweep, 6/6 prompts, one repetition) did
not repeat: on the crossover build in P14 it produced 2 to 3 distinct token
hashes across 3 repetitions, and on stock b12977 in P5 it matched the no-draft
reference only in repetition 0, diverging on 5 of 6 prompts in repetitions 1
and 2 (see `GPU-P5-20261215-2249.md`). Its P5 decode median (45.26 tok/s) was
also below the same-window Update 2 no-draft control (59.31 tok/s).

Product-surface fixes made so the ladder matches the evidence (wording only,
no behavior or checklist changes):

- `src/saint_observer/ladder_defaults.py`: the ngram-mod row note and module
  docstring no longer claim established identity; they state that identity
  held only in the Dec 10 one-repetition sweep, that the 3-repetition P14 and
  P5 runs were not repeatable, and that the level is unproven and excluded
  from the lossless Update 2 bar. The row stays a cost-model estimate and the
  `DEFAULT_SPEC` value is unchanged.
- `src/saint_observer/hints.py`: the `upgrade:ngram-mod` and
  `method:speculative_drafting` lay entries carry the same caveat in their
  cons text.
- `src/saint_observer/upgrade_stacker.py`: the llama.cpp
  speculative_drafting support reason now says the 6/6 identity result was a
  one-repetition sweep observation that did not repeat, so identity is
  unproven for stacking.
- `src/saint_observer/engine_recommender.py`: the Laplace-defaults advice line
  still names ngram-mod as the default spec candidate but now flags it as
  unproven and off the lossless Update 2 bar.
- Tests: `tests/test_speed_evidence_wording.py` (new) pins the corrected
  wording and guards the findings stack rows so no faster decode row can be
  labeled lossless without the changes-output flag;
  `tests/test_speed_ladder.py` was updated to pin the new note wording instead
  of the old identity claim.

Other surfaces audited and found already consistent with the evidence: the web
UI benchmark table (`web_ui.py` marks only identical-output bars as lossless
candidates and notes cross-window non-comparability), the findings stack rows
(`update2_findings.py`, faster rows are all labeled changes output; the
no-draft rows are "about flat" vs Update 1), the graph figure scripts (hatched
bars are labeled changes output), `RELEASE-NOTES-UPDATE-2.md` ("Saint's
lossless bar ... is still the no-draft crossover cache at 39.74 decode"), and
`UPDATE-2-NOTES.md`.

Still missing: a qualifying lossless K>0 or stacked measurement, which needs an
approved daytime GPU window.

## 2. Update 2 graph bar

Evidence that exists:

- Recorded lossless bar: `bench/graph-update2-20261211-p14/RESULT.md`, the
  no-draft crossover cache (3072 MiB expert cache, direct I/O off) at 39.74
  decode / 469.6 long-prefill tok/s, deterministic, md5-identical to the
  recorded Update 1 control on all 6 prompts.
- P5 (`bench/gpu-p5-20261215-2249/`) re-measured the same no-draft control
  configuration in a new window at 59.31 decode / 660.0 long-prefill tok/s,
  repeatable across its 3 repetitions, and its token MD5s reproduce all six
  recorded control hashes (code 92d8d117, math 4d954ff1, json ffca9c35,
  prose e425b546, agentic f66b23f5, long c23585d1).
- Faster retained bars: ik_llama.cpp Q4_K_M 63.47 / 1014.2 (P23), llama.cpp
  stock NVFP4 55.99 / 1233.5 (P25), ik NVFP4 --defer-ple 59.03 / 1008.7 (P26).
  Every one changes output relative to the Q4_K_M reference and is labeled
  accordingly.

Does any retained result qualify as a new lossless bar? No.

- The 59.31 / 660.0 figure is a re-measurement of the same no-draft control
  configuration as the recorded bar, not a K>0 or stacked upgrade. The bar
  requires a qualifying lossless K>0 or stacked speedup; a same-config
  re-measurement in a different window shows window-to-window variance, not a
  new configuration, and graph-v1 numbers from different windows are not
  comparable. The retained analysis (`GPU-P5-20261215-2249.md`) already
  concluded on this data that the Update 2 lossless bar remains open.
- All faster candidates change output and cannot be substituted for the
  lossless bar.

The recorded bar stays 39.74 decode / 469.6 prompt tok/s, and the checklist
line stays `[~]`.

Still missing: a candidate configuration that is repeatable, matches the
required reference token IDs, and beats the recorded bar in the same window;
that needs an approved GPU window.

## 3. Item 37, Laplace campaign P1-P6

What the phrase is: `CAMPAIGN-REVIEW-20261215-2239.md` found no definition of
P1-P6 as six named measurements anywhere in the worktree, the bench prompts,
`SPLIT.md`, or `UPDATE-2-NOTES.md`; it proposed a six-run completion plan
(P1 base reference, P2/P3 Update 1 control and treatment, P4 Update 2 no-draft
control, P5 the 3-repetition ngram-mod repeat on stock b12977, P6 the clean
same-window qualification of a passing P5 candidate). The proposal is a
proposal, not a recovered definition.

What has since run: the proposed P5 was executed on 2026-12-15 22:49 to 23:17
MT (`GPU-P5-20261215-2249.md`, raw data `bench/gpu-p5-20261215-2249/`). All
ten configurations ran the graph-v1 prompts, 3 repetitions, with full token ID
arrays retained. Result: no candidate qualifies.

- `b12977-ngram-mod`: identity and repeatability failed (repetitions 1 and 2
  diverged from the reference on 5 of 6 prompts; 5 of 6 prompts produced 3
  distinct token hashes across repetitions), and it was slower than the
  same-window Update 2 no-draft control on both metrics (45.26 vs 59.31
  decode; 544.9 vs 660.0 long prefill).
- `draft-mtp` n-max 1/2/3, `draft-dflash2` n-max 3/7, `draft-mtp,ngram-mod`
  and `draft-dflash2,ngram-mod`: output changed relative to the no-draft
  reference on 4 or 5 of 6 prompts in all 3 repetitions.

P6 was not run because P5 produced no qualifying candidate; the GPU-P5 report
states this explicitly. The honest result of the campaign so far is that it
produced no qualifying Update 2 bar.

Item 37 stays `[ ]`. Still missing: Jin's go-ahead plus a daytime GPU window
for any further campaign run, and a definition or acceptance of the P1-P6
proposal if the labels are to mean anything beyond the proposal.

## 4. P21 (GPU window 21)

`UPDATE-2-NOTES.md` and `CAMPAIGN-REVIEW-20261215-2239.md` record the window
(2026-12-11 05:01 to 05:10 MT) as complete: same-window Update 1 control at
37.22 decode / 472.0 prompt tok/s; DFlash2 n-max 8 slower (17.22) and
output-changing (0/6 prompts); the KV q8_0 + 4096 cache configuration crashed
mid-run; raw logs retained in `bench/speedup-p21-20261211/`.

Verdict: historical, bounded negative evidence. It is not unfinished work and
needs no rerun. It contributes no lossless bar.

## What is still missing overall

1. A qualifying lossless Update 2 measurement (repeatable, reference token IDs
   matched, faster than 39.74 / 469.6 in the same window). Every candidate so
   far is either slower, non-repeatable, or output-changing.
2. Jin's approval and a daytime GPU window for any new campaign run (P5/P6 or
   a successor), per the standing campaign gate.
3. Jin's decision on whether the P1-P6 proposal is accepted as the campaign
   definition.
4. Real Windows and macOS validation (out of scope here, and not a blocker
   until after Update 2 is released).

No checklist markers were changed, no item was marked accepted, and no Update
3 or Update 4 work was started.
