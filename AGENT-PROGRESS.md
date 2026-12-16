Step 1: Confirmed clean branch copilot-reuse-hints-20261216-0720 at 9b78f2b; AGENT-PROGRESS.md was absent. Inspected hint functions, CLI parser/usage-error routing, CLI UI expert dispatch, describe-derived command registration, and the OS coverage maps. No source files changed and no tests run. Next: add a read-only reuse-hints module and register it with per-feature OS explanations and focused tests.
Step 2: Added the reuse-hints CLI adapter, command registration, per-feature OS notes, unknown-OS gating, CLI UI expert entry, describe/help coverage, and focused tests. Token-count flags now reject negative/non-integer values through argparse so usage errors retain OS notes and exit 2. Initial focused run: 122 passed, 4 failed from an incorrect test expectation about OS-label counts; fixed the expectation. Files changed: src/saint_observer/reuse_hints_cli.py, src/saint_observer/cli.py, src/saint_observer/cli_ui.py, tests/test_reuse_hints_cli.py, tests/test_cli.py, tests/test_cli_ui.py, tests/test_cli_ui_menu_coverage.py. Next: rerun focused coverage, including every expert feature OS output.
Step 3: Focused CLI and UI coverage passes: 139 tests passed, including 208 unittest subtests. This covers command help/examples, describe flags, hint-function arguments, known and unconfirmed OS behavior, usage errors with exit 2, expert-menu access and per-feature OS output. Files changed: AGENT-PROGRESS.md, src/saint_observer/cli.py, src/saint_observer/cli_ui.py, src/saint_observer/reuse_hints_cli.py, tests/test_cli.py, tests/test_cli_ui.py, tests/test_cli_ui_menu_coverage.py, tests/test_reuse_hints_cli.py. Next: review whitespace/status and create the local checkpoint commit.
Step 4: Local implementation checkpoint committed as 6a768c27b700618d8f82060c6dd854562c4979c3 (Add read-only reuse hints command). The focused CLI/UI suite passed 139 tests and 208 subtests; git diff --check passed and the worktree was clean after the checkpoint. Files are listed in the commit. Next: commit this completion note and verify the final worktree.

# AGENT-PROGRESS: Update 2 CLI coverage audit (2026-12-16)

Branch: kimi-cli-coverage-20261216-0720 (base 9b78f2b)
TMPDIR: /home/jin/saint-update2-20261210-1905/tmpdir-kimi-cli-coverage-20261216-0720

## Step 1: Audit built Update 2 features in src/saint_observer

Done:
- Verified worktree is on branch kimi-cli-coverage-20261216-0720 at 9b78f2b with a clean tree and no prior AGENT-PROGRESS.md.
- Listed all 106 Python modules in src/saint_observer, all 70 saint-tuner subcommands from cli.build_parser, and all 68 expert menu entries in cli_ui.EXPERT_FEATURES.
- Checked module import reachability from cli.py and cli_ui.py, checked public helper callers across modules, and compared every item in the UPDATE-2-NOTES.md checklist against src/saint_observer.
- Existing coverage tests tests/test_cli_ui_menu_coverage.py and tests/test_cli_os_notes.py already enforce CLI-to-menu mapping, usage-error OS notes, and per-feature OS explanations on every existing expert entry.

Gap found:
- src/saint_observer/loop_plan.py implements four Update 2 looped-model steps:
  - Step 28 (loop_report + duplicate_cache_report): reachable via `saint-tuner loop-plan` and expert menu `loop-plan`.
  - Step 29 (residency_plan): reachable via `saint-tuner autofit` and expert menu `autofit` (called in autofit.py:332), plus the guided plan.
  - Step 30 (agreement + recommend_draft_passes, pass-p agreement probe): marked [x] in UPDATE-2-NOTES.md, but has NO saint-tuner command and NO expert menu entry; only tests/test_loop_plan.py and engine/saint-spec/loop_draft.h reference it.
  - Step 32 (looped_k_set, shorter-draft defaults for looped models): marked [x] in UPDATE-2-NOTES.md, but has NO saint-tuner command and NO expert menu entry; only tests/test_loop_plan.py references it.
- Update 3 / Update 4 items stay excluded: item 25 (per-step drafter mixing), item 26 (upstream per-request patch), item 31 (live self-drafting from fewer passes), web UI follow-up, desktop app.
- Open items 22, 23, 24, 32 (cliff warning), 33, 35, 37 stay open for Jin; no checklist markers changed and no decisions marked accepted.

Files changed:
- AGENT-PROGRESS.md (created)
- /home/jin/saint-update2-20261210-1905/progress-multi-20261216-0711/kimi-cli-coverage-20261216-0720.md (progress note)

Test results: none run yet.

Next step:
- Add a read-only `saint-tuner loop-drafting` command in src/saint_observer/loop_drafting_cli.py (following cost_model_cli.py and identity_cli.py) reusing loop_plan.agreement, loop_plan.recommend_draft_passes, and loop_plan.looped_k_set on caller-supplied inputs, with per-feature OS notes and the exact unknown-OS phrase.
- Wire it into cli.py (parser, dispatch, usage_error_os_notes, cli-ui description), cli_ui.py (EXPERT_FEATURES + show_loop_drafting), describe.py (exit codes), and focused tests.
- Write CLI-COVERAGE-20261216-0720.md with the full feature-by-feature coverage table, run focused tests, and commit locally only if code changed.

## Step 2: Implement read-only `loop-drafting` CLI and expert entry

Done:
- Added `src/saint_observer/loop_drafting_cli.py` following the `cost_model_cli.py` / `identity_cli.py` pattern. It reuses `loop_plan.agreement`, `loop_plan.recommend_draft_passes` (Update 2 item 30) and `loop_plan.looped_k_set` (Update 2 item 32) on caller-supplied inputs only:
  - `--inputs PATH` (JSON with `pass_agreement` and/or `shorter_drafts`)
  - `--gguf PATH` (read-only GGUF header loop check)
  - `--looped` / `--not-looped`
  - `--json`
- Per-feature OS explanation names the detected OS, explains Linux/Windows/macOS differences for both features, withholds recommendations on unknown OS, and prints the exact sentence `Saint could not confirm support on this machine, so it will not recommend this.`
- Keeps Update 3 item 31 (live self-drafting from fewer passes) deferred; states stock weights only, full-depth verification, no engine start/patch, and items 22, 23, 24 stay open for Jin.
- Wired `loop-drafting` into `cli.py` (docstring, examples, parser after `loop-plan`, dispatch, `usage_error_os_notes`, `cli-ui --help` description), `cli_ui.py` (`EXPERT_FEATURES` after `loop-plan` and `CliUi.show_loop_drafting`), and `describe.py` (exit codes 0 and 2).
- Updated coverage registries in `tests/test_cli.py`, `tests/test_cli_ui.py`, and `tests/test_cli_ui_menu_coverage.py`; added `tests/test_loop_drafting_cli.py`.

Files changed:
- src/saint_observer/loop_drafting_cli.py (new)
- src/saint_observer/cli.py
- src/saint_observer/cli_ui.py
- src/saint_observer/describe.py
- tests/test_loop_drafting_cli.py (new)
- tests/test_cli.py
- tests/test_cli_ui.py
- tests/test_cli_ui_menu_coverage.py
- AGENT-PROGRESS.md

Test results:
- First focused run: 121 passed, 3 failed (test fixture bugs: GGUF string metadata encoding, agreement ratio 0.875 vs 0.90 threshold, substring assertion).
- Second focused run: caught a real bug where `--gguf` passed `source` into `_shorter_drafts` unknown-field validation; fixed by passing `source` as a separate parameter.
- `tests/test_loop_drafting_cli.py tests/test_loop_plan.py tests/test_cli.py tests/test_cli_ui_menu_coverage.py tests/test_cli_os_notes.py tests/test_guardrails_update2.py tests/test_wording.py tests/test_readme_top.py`: 124 passed, 226 subtests passed.
- `tests/test_cli_ui.py tests/test_loop_drafting_cli.py` via no-delete wrapper `run_pytest.py` in TMPDIR (renames any pytest temp cleanup aside instead of deleting): 101 passed, 10 subtests passed.
- CLI smoke: `python -m saint_observer.cli loop-drafting --looped` exited 0; `describe` lists `loop-drafting` in subcommands and exit codes 0 and 2.
- Kept temp paths (nothing deleted):
  - /home/jin/saint-update2-20261210-1905/tmpdir-kimi-cli-coverage-20261216-0720/saint-tests-wbcfe09s
  - /home/jin/saint-update2-20261210-1905/tmpdir-kimi-cli-coverage-20261216-0720/saint-tests-itsizvun
  - /home/jin/saint-update2-20261210-1905/tmpdir-kimi-cli-coverage-20261216-0720/saint-tests-20rbw1ev
  - /home/jin/saint-update2-20261210-1905/tmpdir-kimi-cli-coverage-20261216-0720/saint-tests-0op86cry
  - /home/jin/saint-update2-20261210-1905/tmpdir-kimi-cli-coverage-20261216-0720/runner-20261216-0735
  - /home/jin/saint-update2-20261210-1905/tmpdir-kimi-cli-coverage-20261216-0720/kept-aside-20261216-0735

Next step:
- Write `CLI-COVERAGE-20261216-0720.md` listing every built Update 2 feature and whether its CLI command and CLI UI expert entry exist.
- Run a final focused test pass and make the local checkpoint commit (no push, no merge into update-2-dev).

## Step 3: Coverage report and final verification

Done:
- Wrote `CLI-COVERAGE-20261216-0720.md` in the worktree listing every built Update 2 feature in `src/saint_observer`, whether its `saint-tuner` command exists, whether its CLI UI expert entry exists, and the `loop-drafting` addition for items 30 and 32.
- Verified `git diff --check` passes and that new files contain no em or en dashes.
- Confirmed README.md, CHANGELOG.md, UPDATE-2-NOTES.md checklist markers, and web_ui.py are untouched.

Test results:
- Final focused run (`test_loop_drafting_cli.py`, `test_loop_plan.py`, `test_cli.py`, `test_cli_ui.py`, `test_cli_ui_menu_coverage.py`, `test_cli_os_notes.py`, `test_cost_model_cli.py`, `test_identity_cli.py`, `test_spec_policy_cli.py`, `test_upgrade_stacker_cli.py`, `test_guardrails_update2.py`, `test_wording.py`, `test_readme_top.py`): 279 passed, 248 subtests passed (exit 0).
- Additional kept test temp paths: `saint-tests-6se687tk` and `saint-tests-zkjpnf5a` under `/home/jin/saint-update2-20261210-1905/tmpdir-kimi-cli-coverage-20261216-0720/`, plus `runner-20261216-0735/pytest-final.out` and `pytest-final.err`.

Next step:
- Commit locally with the required Jin identity on branch `kimi-cli-coverage-20261216-0720` only (no push, no merge into update-2-dev).

## Checkpoint commit verified

- Commit `aed7045` (`Add read-only loop-drafting CLI and audit Update 2 CLI coverage`) on branch `kimi-cli-coverage-20261216-0720`, parent `9b78f2b`. Not pushed, not merged into `update-2-dev`.
- Task complete: coverage report written in `CLI-COVERAGE-20261216-0720.md`, looped-model drafting items 30 and 32 exposed read-only via `saint-tuner loop-drafting` and the `loop-drafting` expert entry, 279 focused tests and 248 subtests passing, and all scratch and test folders kept in place.

## 2026-12-16 cliff-default-20261216-0742: promote a working default cliff warning

Done:
- Replayed the same crexp logs read-only (flat_prefix 12 sessions/32 episodes train,
  flat_heavy 8 sessions/48 episodes held out) after flattening verbatim into
  cliff-default-20261216-0742/flat_prefix and flat_heavy.
- Grid-searched latched combined-rate candidates on train only. Rejected on measured
  evidence: z5/d5 floors (fires on zram jitter in the signal-less cr0 sessions) and
  the extreme-alone OR arm (fires 19-27x per cr0 session on drain noise; its 48/48
  held-out "early" is an always-on alarm artifact). Longer latches add no fresh
  signal, only 160-267 s stale tail coverage.
- New default: CliffWarn, latched combined rule z>=10 MiB/s AND drain>=5 MiB/s over
  the last 5 samples, 120 s latch. warn()/replay() now use it; the previous
  instantaneous 100/50 rule is kept as warn_classic()/replay_classic(); the
  experimental --experimental-latched path is unchanged and still works.
- Results (module's own replay, amber 3 GiB / red 6 GiB): old default 2/32 + 0/48
  early; experimental 13/32 + 23/48 (26 red); NEW default 14/32 + 24/48 (27 red),
  3 late vs amber, 0 false alarms on both splits. Honesty breakdown: 36/80 fresh
  trigger <=30 s, 10 latch-tail covers (61-267 s, reported), 34 no-signal (25 flat
  cr0 + 9 early probes), per-episode evidence in CLIFF-DEFAULT-20261216-0742.md.
- Tests: 40 passed across test_cliff_warning.py + test_cliff_warning_latched.py;
  254 passed + 219 subtests in the adjacent observer/cli/web_ui/wording batch. Only
  failure is the pre-existing test_wording em-dash scan on the untracked kimi.log
  session file (predates this work; no em/en dashes in any file touched here).
- CLI smoke: cliff-replay prints default + previous default (+ experimental with the
  flag); --json carries previous_default.
- Report: CLIFF-DEFAULT-20261216-0742.md. Scratch and flattened data kept in place
  under cliff-default-20261216-0742/ (nothing deleted; flat_*.jsonl left untracked
  on disk per the cliff32 convention).

Next step:
- Checkpoint commits with the required Jin identity on branch kimi-cliff-default-20261216-0742
  (no push, no merge into update-2-dev).

## Checkpoint commits verified
- c3b3aa6 "Promote latched combined-rate rule to the default cliff warning" (src + tests)
  and 65c1784 "Record cliff default-warning evidence and report" (report + scratch + progress),
  both on branch kimi-cliff-default-20261216-0742 with the required Jin identity.
  Not pushed, not merged into update-2-dev. Untracked leftovers kept in place:
  BRIEF.md and kimi.log (pre-existing), cliff-default-20261216-0742/flat_prefix and
  flat_heavy (flattened replay data, kept on disk per the cliff32 convention).
- Task complete: default cliff warning now warns early on 38/80 episodes (41/80 red)
  with 0 false alarms vs 2/80 before; every episode with a recorded preceding signal
  is either warned early or accounted for by name; the experimental flag still works.

## 2026-12-16 cliff misses follow-up (copilot-cliff-misses-20261216-0801)

- Classified all residual episodes from the saved per-episode replay output:
  34 have no preceding recorded trigger, five had a trigger 136.2-267.4 s before
  the episode and had expired at the old 120 s latch, and three heavy_5 episodes
  were late because the first trigger coincided with amber crossing.
- Raised the default latch to 300 s. This does not add trigger points; it covers
  the five expired pre-episode signals. The archived replay evidence re-scores
  from 38 to 43 early, 3 late, 34 missed, 0 first-fire false alarms. Red-level
  early count moves from 41 to 46. The five added warnings are stale-tail
  coverage, not fresh signals.
- The flattened JSONL inputs referenced in the preceding report are absent from
  this worktree, so the raw replay could not be rerun. The 300 s counts are a
  rescore from the archived 80-episode indices and trigger ages; this limitation
  and every residual episode are documented in CLIFF-MISSES-20261216-0801.md.
- Added focused tests for the 300 s expiry boundary and for not inferring a
  memory warning from a TTFT jump alone.
- Validation: both cliff-warning test modules passed (42 tests); `git diff
  --check` passed. Episode inventory rechecked from final_numbers.txt: 80 total,
  34 without a prior trigger, five over the 120 s latch, and ten ages over 30 s.
- Kept test scratch paths (none removed):
  `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-cliff-misses-20261216-0801/tmpbgnoy9c9.jsonl`,
  `.../tmp0yny6n3k.json`, `.../tmpvy87m2xt.jsonl`,
  `.../cliff-review-0p23e4vs/log.jsonl`,
  `.../tmpca7zip9f.jsonl`, `.../tmpv_qim6wq.json`,
  `.../tmp5dhs2qo4.jsonl`, `.../cliff-review-7zd57gxn/log.jsonl`,
  `.../tmp5f0mprwu.jsonl`. Parent directory:
  `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-cliff-misses-20261216-0801`.
- No cleanup actions.

## 2026-12-16 cliff residual-signal investigation (copilot-cliff-signals-20261216-0810)

- The 300-second figure available here is an archived rescore (43 early, 3 late,
  34 missed, 0 first-fire false alarms), not a newly replayed result. The raw
  source JSONL and per-request flattened JSONL inputs are absent from this
  worktree; no replay counts were invented.
- Checked the saved field inventory. It records `MemAvailable_kB`, `pgmajfault`,
  `pswpout`, `pswpin`, `srv_majflt`, server RSS/swap fields, and other memory
  counters under `host_before`. This checkout has no corresponding sample
  trajectories, so there is no evidence here that these fields precede the 34
  misses or can warn without false alarms. No new detector trigger was added;
  all 34 misses remain unresolved and the feature is not complete.
- Updated `p32-cliff-acceptance-20261215-153252/flatten_crexp.py` to preserve the
  raw `host_before` snapshot verbatim in derived records. Added
  `tests/test_cliff_replay_fields.py` to check value preservation and rejection
  of incomplete host snapshots.
- Wrote `CLIFF-SIGNALS-20261216-0810.md`, including plain-language and technical
  explanation, tradeoffs, and the stale-warning cost of the 300-second latch.
- Validation: 44 focused cliff tests passed; `git diff --check` passed. Test log
  retained at
  `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-cliff-signals-20261216-0810/test-run-20261216-0810/cliff-tests.log`.
- No cleanup actions. The task remains incomplete pending raw per-request
  evidence and a full replay.

## 2026-12-16 cliff fresh raw replay (kimi-cliff-raw-20261216-0826)

- Flattened the original crexp logs read-only with the current `flatten_crexp.py`
  into `cliff-raw-20261216-0826/flat_prefix` and `flat_heavy` so every recorded
  `host_before` counter is preserved; verified all normalized fields match the
  supplied `kimi-cliff-default-20261216-0742/.../flat_prefix` and `flat_heavy`
  files, which were read in place.
- Ran a fresh raw replay of the current default `CliffWarn` (z>=10 MiB/s AND
  d>=5 MiB/s over 5 samples, 300 s latch) via `cliff-raw-20261216-0826/replay_raw.py`:
  - Amber 3 GiB: 42/80 early, 4 late, 34 missed, 0 false alarms (prefix 14/0/18/0;
    heavy 28/4/16/0). This corrects the archived 43/3/34 rescore: `heavy_5_cr8192`
    @28 (age 136.2 s) is latched-active but its session first fired at sample 5,
    the same sample as the amber crossing, so it is late against amber (early
    against red 6 GiB).
  - Red 6 GiB: 46/80 early, 0 late, 34 missed, 0 false alarms (prefix 14/0/18/0;
    heavy 32/0/16/0).
- Searched every recorded `host_before` counter (1-, 2-, and 4-step rates,
  absolute levels, derived zram/swap ratios) and the `host_after[i-1]` ->
  `host_before[i]` gap rates. No recorded signal precedes the 34 missed episodes:
  pre-miss rates and levels overlap the normal non-missed range, and 16 of the 18
  prefix misses occur at index 2 or 5 before a 5-sample window exists.
- Per the brief, no trigger was invented and no late warning was counted as early;
  detector code is unchanged and the task remains incomplete.
- Wrote `CLIFF-RAW-20261216-0826.md`. Focused tests: 44 passed
  (`python3 -m unittest discover -s tests -p 'test_cliff_*.py'`).
- Kept scratch/test paths (nothing deleted):
  `cliff-raw-20261216-0826/flat_prefix/`, `cliff-raw-20261216-0826/flat_heavy/`,
  and under `/home/jin/saint-update2-20261210-1905/tmpdir-kimi-cliff-raw-20261216-0826/`:
  `test-run-20261216-0826/cliff-tests.log`, `tmpvjcf0397.jsonl`, `tmpb1biv6wl.json`,
  `tmp2vg3zi3a.jsonl`, `cliff-review-1hzlb6bx/log.jsonl`, `tmpq7p9wpku.jsonl`.
- Next step: commit the replay script, output, report, and progress notes locally
  on `kimi-cliff-raw-20261216-0826` (no push, no merge into update-2-dev).

# AGENT-PROGRESS: Update 2 item 32 cliff early warning — original-record precursor search (2026-12-16)

Branch: kimi-cliff-source-20261216-0834 (base 41a22fd)
TMPDIR: /home/jin/saint-update2-20261210-1905/tmpdir-kimi-cliff-source-20261216-0834

## Step 1: Read original records and server logs in place for a dropped/unused precursor

Done:
- Reconfirmed the fresh replay counts from the ORIGINAL runs_*.jsonl read-only: amber 3 GiB 42 early / 4 late / 34 missed / 0 false alarms; red 6 GiB 46 / 0 / 34 / 0 (same as cliff-raw-20261216-0826).
- Tested every field the flattening dropped or the replay never used: host_after (all 16 counters, 2/3/5-sample windows ending strictly before the episode, plus host_after->host_before gap rates), request-level tg_tps/pp_tps/wall_s/prompt_ms at lag 1-2, err, and kind/prompt_n/cache_n protocol shape.
- Tested the server logs: the only recorded event lines are cache evictions; attributed each to a request ordinal via launch_slot_ ordering. The 5 cr0 sessions have zero evictions; non-cr0 sessions evict only from ordinal 3+ (after the @2 miss), with the 689 MiB evictions on the probe ordinals themselves.
- Result: NO recorded field precedes each of the 34 missed episodes. Previous-sample perf fields overlap the normal range (best threshold covering all misses flags 191-736 normal samples); err is empty everywhere; host_after rates are far below non-miss maxima; misses are protocol-inherent uncached probes (13k tokens, cn=0), not host-driven.
- Conclusion per the task rule: no trigger invented; detector unchanged. Report: CLIFF-SOURCE-20261216-0834.md. Evidence: cliff-source-20261216-0834/probe_search.py + probe_search.txt + probe_search_run2.txt.

Files changed: cliff-source-20261216-0834/probe_search.py (new), cliff-source-20261216-0834/probe_search.txt (new), cliff-source-20261216-0834/probe_search_run2.txt (new), CLIFF-SOURCE-20261216-0834.md (new), AGENT-PROGRESS.md.

Test results: focused cliff suite 44 tests passed (TMPDIR test-run-20261216-0855/cliff-tests.log).

Next step: commit the evidence and report locally (no push, no merge into update-2-dev).

# AGENT-PROGRESS: Update 2 item 32 cliff early warning — request-field causality check (2026-12-16)

Branch: kimi-cliff-kind-20261216-0843 (base c33c7af)
TMPDIR: /home/jin/saint-update2-20261210-1905/tmpdir-kimi-cliff-kind-20261216-0843

## Step 1: are kind / cache_n / prompt_n / label known before the episode?

Done:
- Confirmed `t` is the request START in the original records: all 804
  inter-request gaps equal the previous request's wall_s within 0.007 s
  (requests are back-to-back). A request's own fields exist only at t_i,
  exactly when its slowdown begins — zero lead.
- Confirmed the fresh replay baseline on this branch from the original
  records: amber 3 GiB early=42 late=4 missed=34 false_alarms=0 over 80
  episodes (cliff-kind-20261216-0843/replay_check/replay_fresh.txt).
- Replayed the request-field rule `cache_n==0 and prompt_n>=4000` two ways:
  coincident (warning at the episode's own start) claims 55/80 'early' with
  zero lead; strict (fire before the episode) shows all 55 prior fires are the
  session's own first request (P_first x40 + P0_cold x15), a session-start
  artifact, not a prediction. 25 episodes have no coverage at all.
- 31 of the 34 misses share their exact (kind, cache_n, prompt_n) shape with
  other records, episode or not — the fields do not identify the episode.
- Only strictly-early variant is probe-cadence memorization (heavy probes every
  9 requests), which cannot predict each session's first probe and is protocol,
  not a machine signal; `label` is the benchmark's own session name.
- Conclusion per the task rule: the fields only label the episode as it
  happens; detector NOT changed; misses stay 34; the cliff warning is not done.

Files changed: cliff-kind-20261216-0843/{kind_timing.py, kind_timing.txt,
kind_timing_2.txt, replay_check/replay_fresh.py, replay_check/replay_fresh.txt},
CLIFF-KIND-20261216-0843.md, AGENT-PROGRESS.md.

Next step: commit the evidence and report locally (no push, no merge into
update-2-dev). No code changes to src/ — detector untouched by decision.
