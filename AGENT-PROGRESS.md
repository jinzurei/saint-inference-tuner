Step 1: Confirmed clean branch copilot-reuse-hints-20261216-0720 at 9b78f2b; AGENT-PROGRESS.md was absent. Inspected hint functions, CLI parser/usage-error routing, CLI UI expert dispatch, describe-derived command registration, and the OS coverage maps. No source files changed and no tests run. Next: add a read-only reuse-hints module and register it with per-feature OS explanations and focused tests.
Step 2: Added the reuse-hints CLI adapter, command registration, per-feature OS notes, unknown-OS gating, CLI UI expert entry, describe/help coverage, and focused tests. Token-count flags now reject negative/non-integer values through argparse so usage errors retain OS notes and exit 2. Initial focused run: 122 passed, 4 failed from an incorrect test expectation about OS-label counts; fixed the expectation. Files changed: src/saint_observer/reuse_hints_cli.py, src/saint_observer/cli.py, src/saint_observer/cli_ui.py, tests/test_reuse_hints_cli.py, tests/test_cli.py, tests/test_cli_ui.py, tests/test_cli_ui_menu_coverage.py. Next: rerun focused coverage, including every expert feature OS output.
Step 3: Focused CLI and UI coverage passes: 139 tests passed, including 208 unittest subtests. This covers command help/examples, describe flags, hint-function arguments, known and unconfirmed OS behavior, usage errors with exit 2, expert-menu access and per-feature OS output. Files changed: AGENT-PROGRESS.md, src/saint_observer/cli.py, src/saint_observer/cli_ui.py, src/saint_observer/reuse_hints_cli.py, tests/test_cli.py, tests/test_cli_ui.py, tests/test_cli_ui_menu_coverage.py, tests/test_reuse_hints_cli.py. Next: review whitespace/status and create the local checkpoint commit.
Step 4: Local implementation checkpoint committed as 6a768c27b700618d8f82060c6dd854562c4979c3 (Add read-only reuse hints command). The focused CLI/UI suite passed 139 tests and 208 subtests; git diff --check passed and the worktree was clean after the checkpoint. Files are listed in the commit. Next: commit this completion note and verify the final worktree.

# AGENT-PROGRESS: Update 2 item 33 CLI replay (2026-12-16)

Branch: copilot-ab33-cli-20261216-0843 (base da6337e)
TMPDIR: /home/jin/saint-update2-20261210-1905/tmpdir-copilot-ab33-cli-20261216-0843

## Step 1: Investigation

Done:
- Confirmed the branch starts at da6337e, which contains `bench/ab_step33/run_ab.py` recorded-result replay and the focused analysis tests.
- Confirmed no `saint-tuner` subcommand or expert menu entry exposes that replay yet; the existing `speedcheck` is a different A/B format and verdict implementation.
- Existing replay already reports output identity, speed intervals, abort reasons, separates storage from speed verdicts, and handles crossing-zero intervals without a winner.
- No benchmark or service was started. No settings or weights were changed.
- Preserved pre-existing untracked `BRIEF.md` and `copilot.log`.

Next: expose the existing replay through a read-only `saint-tuner` command and expert menu, add focused tests, write the requested task report, validate, and commit locally.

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

# AGENT-PROGRESS: item 33 recorded comparison replay (2026-12-16)

Branch: copilot-ab33-feature-20261216-0826 (base 9b54f10)
TMPDIR: /home/jin/saint-update2-20261210-1905/tmpdir-copilot-ab33-feature-20261216-0826

## Implementation

Done:
- Added `--analyze-recorded AB_RESULT_JSON` to `bench/ab_step33/run_ab.py`.
  This replays saved `ab_result.json` run records without GPU/game gates,
  server startup, benchmarking, or input mutation.
- Recompute complete paired speed intervals and identity from saved arm
  records; report output identity per prompt, any arm abort reasons, and
  storage decision separately from the speed measurement verdict.
- Keep partial completed-pair analysis on abort, but do not claim a final
  storage decision. Normalize the runner's string token hashes as one digest;
  incomplete or malformed prompt coverage remains unassessed.
- Documented the offline replay command in `bench/ab_step33/PLAN.md` and
  recorded the feature in `AB33-FEATURE-20261216-0826.md`.
- No GPU benchmark was started. No service, boot setting, or model setting
  changed.

Validation:
- Focused analysis and memory tests: 30 passed.
- `git diff --check` and Python compilation passed.
- Test logs and scratch directories are retained under the task TMPDIR and
  listed in `AB33-FEATURE-20261216-0826.md`.
- A first pytest invocation used its basetemp directory for the output log;
  pytest initialization cleared that log. The directory's later test artifacts
  remain, and subsequent runs used a separate log path.

Next: final diff/status review and local commit only; no push or merge.

# AGENT-PROGRESS: item 33 looped-model storage A/B (2026-12-16)

Branch: kimi-ab33-20261216-0742 (base update-2-dev 88ed17b)
TMPDIR: /home/jin/saint-update2-20261210-1905/tmpdir-kimi-ab33-20261216-0742

## Step 1: Investigation

Done:
- Recomputed the retained four-pair result (bench evidence outside this
  worktree at /home/jin/saint-update2-20261210-1905/ab33-20261215-2033/) with
  the current code: the reported intervals (-16.9% to +16.8% decode) reproduce
  exactly. Analysis math is faithful; the report is not stale.
- Measured per-pair paired noise: sd ~1.2% decode. At n=4 the hedged betting
  confidence sequence can resolve only about +-17%; a 2% effect needs ~60+
  pairs, the observed ~0.3% median needs several hundred. The feature is
  underpowered by design (MAX_PAIRS=4), not broken.
- Evaluated per-prompt pairing on retained data: pair-level mean of the 6
  per-prompt differences gives the same interval (noise is at pair level);
  treating 24 per-prompt differences as independent would be dishonest
  (within-pair clustering). No estimator change adopted.
- Found two reporting defects: decide() disagrees with the documented pass
  rule when output identity differs (returns inconclusive; PLAN.md says stay
  on mmap), and the report gives no power context (what the data rules out,
  how many pairs a verdict needs).

No code changed yet. No GPU run started. No files deleted.

## Step 2: Reporting and verdict-logic fixes

Done:
- bench/ab_step33/run_ab.py: decide() now returns "no change" (stay on mmap)
  when output identity differs, matching the PLAN.md pass rule; added
  sample_sd() and pairs_needed() (simulation against the real confidence
  sequence + verdict rule, fixed seed, planning estimate); analyze_runs()
  reports pair_sd and pairs_needed; report.md lists per-pair differences and
  a "Power context" section (sd + pairs-to-decision table).
- bench/ab_step33/PLAN.md: pass-rule and output wording aligned with code.
- tests/test_ab_step33_analysis.py: 14 focused tests; all 19 focused tests
  pass (new + existing test_ab_step33_memory.py).
- Replayed retained four-pair data: same intervals, sd ~1.2%, +2% effect
  needs ~64 pairs, +1% ends as "no meaningful difference". Replay outputs in
  TMPDIR retained-replay-0742*/. No GPU run started, nothing deleted.

Next: full suite, then AB33-FEATURE-20261216-0742.md and checkpoint commits.

## Step 3: Suite results and wording fix

Done:
- Full suite: 2,828 passed, 5 skipped, 977 subtests. Two wording-scan
  failures: one was my em dash in run_ab.py docstring (fixed and committed);
  the other is tests/test_wording.py scanning kimi.log, the harness session
  transcript in the worktree root (untracked; delete-nothing rule forbids
  removing it). Verified kimi.log is the only file in the tree with em/en
  dashes; all project text files pass. Shared wording test left untouched.
- Commit hygiene: redid the feature commit via mixed reset so it contains
  only AGENT-PROGRESS.md, bench/ab_step33/PLAN.md, bench/ab_step33/run_ab.py,
  tests/test_ab_step33_analysis.py. Nothing was deleted.

Next: AB33-FEATURE-20261216-0742.md, final checkpoint commit.

## Step 4: Feature review document and final checkpoint

Done:
- Wrote AB33-FEATURE-20261216-0742.md: the feature is not broken, it was
  underpowered (MAX_PAIRS=4 can resolve only ~+-17% against the observed
  ~1.2% per-pair noise) and its inconclusive verdict was not actionable.
  Reporting/verdict fixes in run_ab.py (identity mismatch now means
  decision "no change" per PLAN.md; report carries per-pair noise and a
  simulation-based pairs-to-decision table), PLAN.md aligned, 14 focused
  tests added. The measurement verdict stays inconclusive; no speed
  difference invented. No GPU run started; none required. Optional plan
  recorded for a 64-pair run (~2.5 h) if Jin wants a >=2% scale answer.
- Final commit with this note and the review doc.

## Step 5: Review and harden AB33 reporting (2026-12-16)

Done:
- Reviewed the retained feature note, runner, plan, and focused tests. Kept the
  four-pair result inconclusive; no GPU or multi-hour run was started.
- Fixed identity validation to require one digest for all six graph-v1 prompts
  in every completed run. Partial or empty hashes are now unassessed.
- Reports now separate the storage decision from the statistical speed
  verdict, include partial completed-pair analysis on abort, and explicitly
  explain when no noise/power estimate is possible. They do not label an
  unavailable estimate as "no decision within 1500 pairs."
- Aborted runs now return a nonzero status (7 for server load failure, 8 for
  other arm aborts). Documented the transient user systemd memory/runtime
  scope that must wrap the runner.
- Added `AB33-REVIEW-20261216-0802.md` with lay and technical descriptions,
  benefits, limitations, and the retained result's inconclusive interpretation.

Validation:
- `tests/test_ab_step33_analysis.py tests/test_ab_step33_memory.py`: 26 passed.
- `git diff --check`: passed.
- No benchmark was run and nothing was deleted.
- Test scratch/log paths retained:
  - `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-ab33-review-20261216-0802/ab33-review-tests-1797433475897439192`
  - `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-ab33-review-20261216-0802/ab33-review-tests-1797433508095381267`
  - `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-ab33-review-20261216-0802/ab33-review-tests-1797433544903146304`
  - `/home/jin/saint-update2-20261210-1905/tmpdir-eros-buckwell-router-20261216-0746/ab33-review-tests-1797433418033206161` (initial invocation inherited an unexpected TMPDIR; left untouched)

Next: final diff review and local commit with the requested identity. No push or
merge.

## Step 2: Read-only CLI integration (copilot-ab33-cli-20261216-0843)

Done:
- Added `saint-tuner ab33-replay AB_RESULT_JSON`, which loads
  `bench/ab_step33/run_ab.py` and calls its existing
  `analyze_recorded_result` and `render_report`; no decision logic is copied.
- Added the CLI UI expert entry and handler, command help and describe exit
  code metadata, plus focused CLI replay and menu coverage tests.
- Included the saved replay in the UI's cross-platform read-only explanation.
- No benchmark or service was started. No settings or weights were changed.

Initial focused run: 152 passed and 214 subtests passed; one new malformed-input
test incorrectly treated an empty `runs` list (a valid inconclusive replay) as
invalid. Tightened that fixture to a malformed completed record; no production
code change was needed.

Retained test paths:
- pytest basetemp:
  `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-ab33-cli-20261216-0843/pytest-basetemp-ab33-20261216-0848`
- test logs, outside basetemp:
  `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-ab33-cli-20261216-0843/pytest-logs-ab33-20261216-0848/`

Corrected focused suite passed: 153 tests and 214 subtests. It covered the
item 33 replay, CLI help and describe manifest, replay behavior and errors,
CLI UI entry, and menu coverage. `AB33-CLI-20261216-0843.md` records behavior
and validation.

Retained final pytest basetemp:
`/home/jin/saint-update2-20261210-1905/tmpdir-copilot-ab33-cli-20261216-0843/pytest-basetemp-ab33-20261216-0852`
and logs outside basetemp:
`/home/jin/saint-update2-20261210-1905/tmpdir-copilot-ab33-cli-20261216-0843/pytest-logs-ab33-20261216-0852/`.
No test or measurement artifacts were deleted.

Next: final diff review and local-only commit with the requested identity. No
push or merge.

Packaging note: this repository's wheel includes only `src/saint_observer`,
while the replay implementation resides under `bench/`. Added a hatch wheel
`force-include` mapping to ship that same script as a package resource, with a
loader fallback for installed wheels. The venv did not have Hatchling installed,
so wheel tooling was installed after the missing-tool validation failure.

The venv also lacked pip. Bootstrapping pip via `ensurepip` used this inherited
temporary path outside the task TMPDIR:
`/home/jin/saint-update2-20261210-1905/tmpdir-eros-buckwell-router-20261216-0746/tmpjsfjcpmp`.
It is left untouched; subsequent package/tool commands will explicitly set the
requested TMPDIR.

Packaging validation: installed the wheel tooling after discovering the missing
tool, built a wheel, confirmed it contains
`saint_observer/_bench/ab_step33/run_ab.py`, installed it into a fresh retained
target directory, and confirmed the installed package loads the shared replay.
The wheel and install check remain under the task TMPDIR.

After adding the installed-wheel fallback, reran the focused suite: 153 passed
and 214 subtests passed. Latest retained basetemp:
`/home/jin/saint-update2-20261210-1905/tmpdir-copilot-ab33-cli-20261216-0843/pytest-basetemp-ab33-20261216-0920`
and logs outside basetemp:
`/home/jin/saint-update2-20261210-1905/tmpdir-copilot-ab33-cli-20261216-0843/pytest-logs-ab33-20261216-0920/`.

## Completion

Feature and report committed locally as `b0f054d` (`Add read-only item 33
replay CLI`) on `copilot-ab33-cli-20261216-0843`. Wheel build/installed-loader
checks passed; focused tests passed. The pre-existing untracked `BRIEF.md` and
`copilot.log` remain untouched. No push or merge was performed.

# AGENT-PROGRESS: item 33 recorded-pairs comparison (2026-12-16)

Branch: copilot-ab33-pairs-20261216-0920 (base 78b8f46)
TMPDIR: /home/jin/saint-update2-20261210-1905/tmpdir-copilot-ab33-pairs-20261216-0920

## Step 1: Locate and assess saved measurements

Done:
- Confirmed the branch is at the requested base and preserved pre-existing
  untracked `BRIEF.md` and `copilot.log`.
- Found three saved result JSON files: a one-arm/one-abort attempt from
  2026-12-15 20:36, a clean four-pair result from 2026-12-15 21:01, and an
  older 12-pair result from 2026-12-14.
- The 20:36 attempt's A arm completed; B aborted because available RAM was
  2,382,332 KiB, below the 3 GiB guard.
- All eight arms in the 21:01 result completed; all six prompt token hashes
  match across A and B. Its four-pair speed intervals cross zero.
- The older result has twelve complete A/B pairs and a stored identical-output
  summary, but its launch config differs (CPU MoE and KV cache settings) and
  it lacks per-prompt output hashes. It cannot be pooled with the 21:01 run.
- A prior saved run was initially inspected as a metrics report; I will also
  verify its source logs/configuration and explicitly keep it as a separate
  historical group rather than combine incompatible measurements.
- No benchmark, model load, or service operation was performed.

Next: inspect remaining item 33 launch logs, implement multi-record replay that
keeps incompatible or identity-unverifiable records separate, test it without
benchmarking, and write `AB33-PAIRS-20261216-0920.md`.

## Step 2: Multi-record replay and evidence review

Done:
- Extended offline replay to accept multiple result JSON files, reanalyze old
  pair-based results, and pool only complete pairs with matching launch
  settings and complete per-prompt output identity. Launch settings come from
  each adjacent `launch.log`; only the mmap/dio flag is removed for matching.
- Duplicate source paths are rejected; legacy identity summaries remain
  visible but are not treated as per-prompt fingerprints for pooling.
- Read-only replay of the three JSON records reports 4 current compatible
  candidate pairs, 12 historical pairs in a separate legacy group, and an
  earlier one-A/one-abort record separately. No pairs can be safely pooled
  across these configurations/identity records.
- Read the remaining out directories in place. 2026-12-11 00:49 and
  2026-12-14 02:25 contain only A server startup logs and no measured pair.
  2026-12-14 02:54 has an A benchmark result but B stops during server
  startup; no B measurement/result JSON exists. Reason for that stop is not
  recorded.
- Focused validation: 64 passed and 73 subtests passed. The first pytest
  attempt found no global pytest; ran the same suite using uv's temporary
  pytest environment without changing project dependencies.
- Test logs:
  `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-ab33-pairs-20261216-0920/pytest-logs-ab33-pairs-20261216-1003/`
- Pytest basetemp:
  `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-ab33-pairs-20261216-0920/pytest-basetemp-ab33-pairs-20261216-1003`

Next: finalize the task report, run final checks/replay, and commit locally.
No benchmark, service, model, or settings were touched.

## Step 3: Final validation

Done:
- Final focused replay, memory-guard, CLI, and parser suite: 65 passed and
  73 subtests passed.
- Final `git diff --check` passes.
- Replayed the existing three JSON records again after the last changes; the
  four-pair current run, 12-pair legacy run, and aborted attempt remain
  separate. The 4-pair intervals still cross zero.
- Final retained pytest basetemp:
  `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-ab33-pairs-20261216-0920/pytest-basetemp-ab33-pairs-20261216-1114`
- Final test logs outside basetemp:
  `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-ab33-pairs-20261216-0920/pytest-logs-ab33-pairs-20261216-1114/`
- Final combined replay output:
  `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-ab33-pairs-20261216-0920/replay-logs-ab33-pairs-20261216-1058/combined-replay.txt`
- Wrote `AB33-PAIRS-20261216-0920.md`.

Committed locally as `ba235a2` (`Aggregate compatible item 33 replay pairs`).
The worktree retains only the pre-existing untracked `BRIEF.md` and
`copilot.log`; neither was staged. No push or merge was performed.

# AGENT-PROGRESS: Update 2 item 33 expert-menu multi-input (2026-12-16)

Branch: copilot-ab33-menu-20261216-0940
TMPDIR: /home/jin/saint-update2-20261210-1905/tmpdir-copilot-ab33-menu-20261216-0940

## Step 1: Investigate the existing replay and menu

Done:
- Confirmed the requested branch is checked out. The only pre-existing
  untracked project files are `BRIEF.md` and `copilot.log`; they are preserved.
- The `ab33-replay` parser and replay implementation already accept multiple
  paths, pool only compatible records, and preserve inconclusive verdicts.
- `CliUi.show_ab33_replay` currently prompts once and passes `inputs` as a
  string, so the gap is confined to the expert-menu prompt/forwarding path.
- No benchmark, model, engine, service, or measurement file was touched.

## Step 2: Collect multiple paths in the expert menu

Done:
- The menu now asks for an initial saved result and then accepts one path per
  prompt until a blank line. It forwards the full list to the existing replay;
  paths containing spaces remain intact.
- Added an end-to-end menu regression using two complete synthetic records with
  incompatible launch configurations and intervals that cross zero. The test
  verifies the records stay separate and both storage/speed verdicts remain
  inconclusive.
- Updated the menu coverage fixture to terminate the added prompt explicitly.
- Focused validation passed: 99 tests and 141 subtests across `test_cli_ui.py`,
  `test_ab33_cli.py`, and `test_cli_ui_menu_coverage.py`.
- Retained test artifacts:
  - pytest temp: `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-ab33-menu-20261216-0940/pytest-ab33-menu-20261216-0940`
  - log: `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-ab33-menu-20261216-0940/test-ab33-menu-20261216-0940.log`

## Step 3: Complete locally

Done:
- Wrote `AB33-MENU-20261216-0940.md`.
- Committed the implementation and tests locally as `533307c`
  (`Accept multiple item 33 menu results`).
- Verified the requested branch and confirmed only the pre-existing untracked
  `BRIEF.md` and `copilot.log` remain outside the commit.
- Retained the pytest temp directory and test log listed above. No cleanup,
  push, merge, benchmark, or service action was performed.
