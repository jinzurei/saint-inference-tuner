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

## Roadmap salvage batch: Part 1, inspect

- Read `git diff 88ed17b 17693fb` (19 files, 612 insertions, 438 deletions)
  and `17693fb:ROADMAP-AUDIT-20261216-1047.md` read-only; nothing checked
  out, cherry-picked or merged.
- Classified every hunk in `ROADMAP-SALVAGE-20261216-1420.md`: additions to
  keep (ternary-kernel status + why/pros/cons/technical/OS lines; report
  explanations in bandwidth_runtime, cold_stream, turboquant,
  prefix_snapshot describe, launch_snippets, cold_expert_tuner,
  bandwidth_pool, weight_tune report), removals to drop (gpu-unlock
  apply/undo stubbing, weight-tune write removal, cli_ui/cli rewordings),
  and test changes that only support removals.

## Part 2, rebuild additions

- Re-applied only the additions by hand on this branch. All additions are
  new lines; the only touched existing lines are the ternary
  `os_explanation` OS gate (unknown OS now uses the shared
  `oslayer.UNKNOWN_PHRASE`) and the describe-report header expansion.
- Kept at 88ed17b exactly: every function, menu flow, apply/undo/rollback
  path, command, and test. `gpu_unlock.py`, `cli_ui.py`, `cli.py` are
  untouched. `weight_tune.tune_weights` write path kept.
- Adapted two audit wordings: bandwidth_pool keeps its lowercase
  `pros:`/`cons:` lines (audit capitalization dropped); bandwidth_runtime
  cons says "any real engine gain" instead of "an engine speedup" because an
  existing test asserts the word "speedup" never appears.
- New tests: `test_snapshot_describe_explains_benefits_and_recurrent_limit`
  (re-added as a proper method; 17693fb inserted it inside another test and
  broke syntax) and `test_explanation_names_os_and_uses_shared_unknown_phrase`;
  plus added assertions in the two existing ternary tests.

## Part 3, verify

- Focused run (12 changed/named test files): 325 passed, 38 subtests passed.
- Full suite on this branch: 2818 passed, 5 skipped, 977 subtests passed,
  0 failed. Baseline full suite at 88ed17b (git archive extract under
  TMPDIR): 2816 passed, 5 skipped, 977 subtests, 0 failed. Delta is exactly
  the two added tests; no new failures.
- `git diff 88ed17b`: 221 insertions, 2 line replacements, 0 removals of
  any function, menu flow, apply/undo path, or test.

Kept scratch paths (nothing deleted):
- Test temp roots under
  `/home/jin/saint-update2-20261210-1905/tmpdir-kimi-roadmap-salvage-20261216-1420/`
  (three `saint-tests-*` run folders plus `baseline-88ed17b-run/`).
- Weight-tune scratch dirs are logged in `.weight-tune-scratch.log` as
  before.

Next step:
- Commit locally on `kimi-roadmap-salvage-20261216-1420` only, no push, no
  merge.
# AGENT-PROGRESS: Update 2 open-items audit (2026-12-16 14:20 batch)

Branch: kimi-open-items-20261216-1420 (base update-2-dev 88ed17b)
TMPDIR: /home/jin/saint-update2-20261210-1905/tmpdir-kimi-open-items-20261216-1420

## Part 1: audit (done)

Read-only audit of items 22, 23, 24, 33, 35, graph-bar, 32 and 44/44b across
update-2-dev and the later local branches (git show/log/diff only). Full
findings in OPEN-ITEMS-20261216-1420.md. Summary:

- 22: bounded identity evidence on update-2-dev; spec-run report CLI only on
  copilot-spec-identity-report-20261216-1038 (reviewed OK). Gap (c).
- 23: spec-policy CLI on update-2-dev; adaptive mode only on
  copilot-spec-adaptive-20261216-0956 + spec-result-path + spec-tmp-guard
  (all reviewed OK). Gap (c).
- 24: needs a live GPU/model run. Gap (b); no run authorized or made.
- 33: runner + inconclusive Dec 15 four-pair run on update-2-dev; ab33 CLI only
  on copilot-ab33-menu-20261216-0940. Gap (b) for the A/B itself.
- 35: advice-only adapter + bounded live smoke on update-2-dev; menu reproducible
  yes/no on copilot-buckwell-repro-20261216-1038 (reviewed OK). Gap (c).
- graph-bar: not on update-2-dev; copilot-graph-bar-fix-20261216-1038 (reviewed
  OK) and kimi-os-normal-20261216-1420 have it. Gap (a) but branch-covered.
- 32: improved default on kimi-cliff-kind-20261216-0843; 34 of 80 episodes still
  missed; four prior investigations found no strictly-prior recorded signal.
- 44/44b: complete on update-2-dev (osport.py, apply_portable.py, CLI, menu,
  54 simulated tests); only real-machine validation remains.

## Part 2: build (done)

No type-(a) gap lacked branch coverage, so per the batch rule nothing was
duplicated. The only behavior added on this branch is the independent item-32
evidence verification (detector NOT changed):

- Flattened the original Dec 5 2026 crexp logs with this branch's
  flatten_crexp.py into open-items-cliff-verify-20261216-1420/flat_prefix and
  flat_heavy (324 + 500 samples, 20 sessions).
- replay_latched() parameterized at the kimi-cliff-kind default (z>=10 MiB/s
  AND drain>=5 MiB/s, w=5, latch 300 s) reproduces amber 42 early / 4 late /
  34 missed / 0 false alarms and red 46 / 0 / 34 / 0 over the same 80
  episodes; the union of missed (session, index) pairs is exactly 34.
- Independent pre-episode scan (verify_cliff.py) over all 16 recorded
  host_before counters as 2/3/5-sample rates, host_after gap rates and levels:
  no threshold covers all 34 misses without mass false alarms (full coverage
  fires on 6-583 normal samples or never happens); zero-false-alarm thresholds
  cover at most 8/34, and 11 misses have no prior 3/5-sample window at all.
- Conclusion: no recorded signal known strictly before an episode starts
  lowers the 34 misses; closing them needs new instrumentation, Jin's call.
  Evidence: open-items-cliff-verify-20261216-1420/verify_cliff.txt.

No src/ or tests/ file was modified on this branch.

## Part 3: verify (done)

- Focused (cliff warning + latched + test_cli + test_cli_ui +
  test_cli_ui_menu_coverage): 153 passed. Log:
  tmpdir-kimi-open-items-20261216-1420/logs/focused-20261216-1442.out
- Full suite first pass: 2816 passed, 5 skipped, 0 failed
  (logs/full-20261216-1448.out); rerun with all report files present:
  see full-20261216-1505.out.
- OPEN-ITEMS-20261216-1420.md initially contained em dashes; replaced with
  ASCII hyphens because tests/test_wording.py scans every text file.
- Kept paths (nothing deleted): TMPDIR runner/ (run_pytest.py,
  keep_pytest_plugin.py), logs/, pytest-basetemp-focused, pytest-basetemp-full,
  pytest-basetemp-full2, kept-aside/; worktree
  open-items-cliff-verify-20261216-1420/ (script, output, flattened data).

Next step: commit OPEN-ITEMS-20261216-1420.md,
open-items-cliff-verify-20261216-1420/ and this progress note locally with the
required Jin identity (no push, no merge into update-2-dev).
## Graph bar task progress: copilot-graph-bar-20261216-1024

- Confirmed the requested branch is checked out. Existing untracked `BRIEF.md` and `copilot.log` remain untouched.
- Read the retained graph-v1 P14 result and summaries. The current bar is sourced from `bench/graph-update2-20261211-p14/update2-control-nodraft/summary.json`; the P14 `RESULT.md` records the base and Update 1 control rows; the sibling `update2/summary.json` records the disqualified ngram-mod candidate.
- Implemented the no-probe, read-only `graph-bar` command and expert-menu entry, with text/JSON reports, OS-specific explanations, focused tests, and `GRAPH-BAR-20261216-1024.md`.
- Added `graph_bar_cli.py`, wired `saint-tuner graph-bar` and its `--json` output, registered the expert-menu handler, and included the command in generated CLI metadata. Text and JSON smoke runs show the current P14 values sourced from retained files; no benchmark, engine, GPU, or model was used.
- Added `tests/test_graph_bar_cli.py` for text/JSON evidence, output-changing disqualification, simulated OS notes, the unknown-OS phrase, and no-write/no-process behavior. `test_graph_bar_cli.py` plus `test_cli_ui_menu_coverage.py`: 8 passed, 145 subtests passed. `compileall` and `git diff --check` passed.
- Test logs and scratch retained under the requested TMPDIR: `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-graph-bar-20261216-1024/graph-bar-tests-20261216-XUKoRx/pytest.log` and `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-graph-bar-20261216-1024/graph-bar-final-20261216-3DDjg7/pytest.log`.
- An optional metadata smoke command mistakenly passed unsupported `--json` to `describe`; the existing usage-error path printed its OS/GPU inventory notes. It did not run a benchmark, start an engine, load a model, or change a setting. No further describe command was run.
- Committed locally as `381f2097d7c07f1c4015805ebc8ec2eefde48164` on `copilot-graph-bar-20261216-1024`; no push or merge. Final verification confirmed the branch and commit, `git diff HEAD^ --check` passed, and only the pre-existing untracked `BRIEF.md` and `copilot.log` remain.

## Graph bar review fixes: copilot-graph-bar-fix-20261216-1038

- Confirmed branch `copilot-graph-bar-fix-20261216-1038`; preserved the pre-existing untracked `BRIEF.md` and `copilot.log`.
- Added `graph-bar` to the expert-feature OS coverage inputs. Its report requires no answers; the existing parametrized check exercises Linux, Windows, macOS, and Plan9, including the exact unknown-OS phrase and cross-platform notes. Added an explicit assertion that the menu output includes technical detail.
- Added `graph-bar` to `tests/test_cli.py`'s subcommand manifest tuple after `reuse-hints` and before `batch-tuning`, matching parser registration order.
- Updated the graph-bar menu handler and its error-path OS notes to honor an injected OS sensor while retaining the dedicated no-probe detector when no sensor is injected.
- Current changes are in `src/saint_observer/cli_ui.py`, `tests/test_cli.py`, and `tests/test_cli_ui.py`. Next: run the four requested test files with persistent test temp/log paths, write the requested report, then commit locally on this branch.
- Focused validation passed: `tests/test_cli_ui.py`, `tests/test_cli_ui_menu_coverage.py`, `tests/test_cli.py`, and `tests/test_graph_bar_cli.py`: 124 passed, 218 subtests passed. `git diff --check` passed.
- Test run and log are retained at `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-graph-bar-fix-20261216-1038/graph-bar-review-uk60yf8o/`; pytest's `pytest-basetemp` and its per-test directories remain in place, and the log is `pytest.log` outside that basetemp.
- No benchmark, engine, GPU, or model was run.
- Implementation committed locally as `6f236831ef10ff346e8d15a49521e9195109a04d` (`Fix graph-bar CLI review coverage`) on this branch; it was not pushed or merged. Commit whitespace check passed. The worktree has only the pre-existing untracked `BRIEF.md` and `copilot.log`.

## Why/pros/cons coverage audit: copilot-why-coverage-20261216-1047

### Part 1: Inventory

- Confirmed branch `copilot-why-coverage-20261216-1047`; pre-existing untracked
  `BRIEF.md` and `copilot.log` remain untouched.
- Inventoried 47 reachable Update 2 optimization/advice features and their CLI
  and expert-menu entry points in `WHY-COVERAGE-20261216-1047.md`.
- Read-only local reports identify per-step drafter mixing (item 25), the
  upstream per-request patch (item 26), and live self-drafting from fewer
  passes (looped item 31) as Update 3 work not built on this branch.
- No source files changed and no tests run yet.
- Next: audit each feature's default output and technical-detail path; then
  implement the missing explanations and coverage test.

### Part 2: Initial coverage audit

- Recorded the initial per-feature status in `WHY-COVERAGE-20261216-1047.md`:
  46 features lacked consistently labeled why/pros/cons and gated technical
  detail; graph-bar had why/pros/cons but printed its technical section by
  default.
- Verified that the GPU unlock screen already warns about risks, shows
  per-GPU controls and rollback guidance, and prompts separately for each GPU
  and updatable part; its advice command executes no change.

### Part 3: Fill-in implementation

- Added `src/saint_observer/why_coverage.py` with why/pros/cons/technical
  explanations for all 47 inventoried features.
- Added gated CLI `--technical` options and JSON explanation metadata; the
  expert menu now offers a yes/no technical-detail prompt.
- Unknown OS now uses the shared `oslayer.UNKNOWN_PHRASE` and skips feature
  advice in both CLI and expert menu.
- Gated graph-bar's own technical detail and added `tests/test_why_coverage.py`.
- Focused implementation checks passed: 13 tests passed across
  `test_why_coverage` and `test_graph_bar_cli`. Test output and scratch are
  retained under `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-why-coverage-20261216-1047/why-coverage-run-20261216-1050/`.
- Next: run all specifically requested tests, broaden the suite if practical,
  finalize the audit report, and commit locally.

### Part 4: Coverage tests and verification

- Added the coverage audit matrix to `WHY-COVERAGE-20261216-1047.md`; the test
  now compares all 47 canonical IDs and asserts Pass for why, pros, cons, and
  technical-detail path per feature.
- Final validation passed: 95 tests across `test_why_coverage`,
  `test_graph_bar_cli`, `test_gpu_unlock`, `test_cli`, `test_cli_ui`, and
  `test_cli_ui_menu_coverage`, using the requested venv Python.
- The full suite was not run: other test modules use auto-cleaning
  `TemporaryDirectory` fixtures, which would violate the no-deletion rule.
- Final log: `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-why-coverage-20261216-1047/why-coverage-run-20261216-1124/unittest-final.log`.
- No benchmark, engine, GPU, or model was run. No README change. Next:
  inspect final diff, create the requested local commit, and verify branch and
  worktree state.

## 2026-12-16 why-fix batch (branch kimi-why-fix-20261216-1420)

Report: WHY-FIX-20261216-1420.md in this worktree.

### Part 1: Diagnose
- Re-ran the five focused suites: 13 failed, 123 passed (matches the 11:06 review).
- Re-ran the full suite: 106 failed (61 FAILED + 45 SUBFAILED), 2772 passed.
- Root causes recorded in WHY-FIX-20261216-1420.md: the cli.main wrapper skipped
  the real command on unknown OS; why_coverage.os_sensor() crashed under tests
  that patch oslayer.detect with zero-arg lambdas; platform.system() tripped the
  destructive-call scan; the expert menu skipped features on unknown OS and its
  extra technical-detail prompt shifted scripted answers; graph-bar lost its
  default technical detail and a test was flipped to assertNotIn.
- Logs in /home/jin/saint-update2-20261210-1905/tmpdir-kimi-why-fix-20261216-1420/.

### Part 2: Fix
- cli.main wrapper: removed the unknown-OS skip; the real command always runs,
  exit codes and SystemExit(2) usage errors pass through, stdout is captured and
  restored; on success the plain why/pros/cons explanation is appended, with the
  technical detail section only under --technical and JSON enrichment only under
  --json; graph-bar passes through untouched.
- why_coverage.os_sensor() now calls oslayer.detect() with no arguments; render_text()
  prints "Detected OS: unknown" instead of duplicating the exact unknown-OS phrase.
- Expert menu: removed the unknown-OS feature skip and the "Show technical detail?"
  prompt; show_why_coverage() prints the plain explanation plus a pointer to
  --technical, so scripted answers still reach the same features.
- graph_bar_cli.py and tests/test_graph_bar_cli.py restored byte-for-byte to c6a937b.
- tests/test_why_coverage.py: only the four tests that encoded the defective
  behavior were replaced with corrected-behavior tests; nothing else weakened.

### Part 3: Verify
- Focused suites: 137 passed, 0 failed.
- Full suite: 2834 passed, 5 skipped, 0 failed (was 106 failed).
- Direct smoke checks confirmed: unknown OS runs commands and keeps exit codes,
  the exact phrase appears without duplication, --technical gates the detail in
  text and JSON, and the menu runs every feature on every OS with no extra prompt.
- Committed locally on kimi-why-fix-20261216-1420; no push, no merge.
## OS coverage audit: copilot-os-coverage-20261216-1047

### Part 1: Inventory

- Confirmed branch `copilot-os-coverage-20261216-1047`; pre-existing untracked `BRIEF.md` and `copilot.log` remain untouched.
- Enumerated **73** `saint-tuner` subcommands from `cli.build_parser()` and **71** `EXPERT_FEATURES` entries from `cli_ui.py`. The complete lists are being recorded in `OS-COVERAGE-20261216-1047.md`.
- Read the reports on the four named local branches. The following branch work is absent on this branch and needs the same OS check when combined later: the `spec-run` result-path guard (`copilot-spec-tmp-guard-20261216-1038`); bounded engine-output identity reporting in `spec-run` (`copilot-spec-identity-report-20261216-1038`); the restored `ngram-mod-mtp-stack` ladder row (`copilot-ladder-restore-20261216-1040`); and the Buckwell matched-comparison reproducible-mode choice (`copilot-buckwell-repro-20261216-1038`). This branch has a separate `identity` token-comparison feature, not the `spec-run` identity report; it has no `spec-run` command, engine-recommender CLI command, or Buckwell feature entry.
- Initial renderer probe: command OS-note renderers pass the detected-OS, Linux/Windows/macOS, and unknown-OS checks for all 73 commands. The expert menu's `_write_expert_os_notes` renderer is empty for 23 entries; completing those render paths is Part 3.

Next: complete the full safe renderer and usage-error audit for every command and menu entry, then fill missing menu OS explanations and add the all-feature regression test.

### Part 2: Audit

- For all 73 commands, `cli.usage_error_os_notes([command])` passed on Linux, Windows, macOS, and simulated unknown OS: each known sensor named the detected OS and included Linux/Windows/macOS notes; unknown included the exact shared phrase.
- Triggered argparse usage errors with a harmless unknown flag for all 73 commands. All exited with code 2 and printed the same expected OS coverage on Linux and unknown.
- Ran the existing all-menu-handler renderer test on Linux, Windows, macOS, and Plan9: **4 passed**; each of the 71 actual menu handlers' own output named the detected OS and included the platform differences / exact unknown phrase.
- The menu's common error-path OS renderer is still empty for 23 entries, despite their normal successful output passing. Part 3 will add those existing CLI OS-note renderers as error-path fallbacks without changing successful feature behavior.
- Audit log: `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-os-coverage-20261216-1047/os-coverage-menu-audit-20261216-r1/pytest.log`.

Next: add fallback coverage for all menu error paths and create the cross-feature regression test.

### Part 3: Fill-in

- Added a fallback in `CliUi._write_expert_os_notes` for the 23 previously empty menu error paths. It delegates to `cli.usage_error_os_notes`, with only the needed aliases for menu names and snapshot actions; successful menu behavior is unchanged.
- Added `tests/test_os_coverage_20261216.py`. It iterates over all 73 commands and all 71 menu entries, verifies Linux/Windows/macOS and unknown OS renderings, and runs an invalid-option usage error for every CLI command.
- The first test run found the harness needed to simulate `sys.platform` as well as `oslayer.detect` for the platform-reporting helpers; updated the simulation without changing production detection.
- New coverage test passes: **3 passed, 722 subtests passed**. Log: `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-os-coverage-20261216-1047/os-coverage-part3-r2/pytest.log`.

Next: write the full inventory/audit report, then run all requested test files with retained logs and temp paths.

### Part 4: Tests and report

- Wrote `OS-COVERAGE-20261216-1047.md` with the full 73-command, six nested snapshot-action, and 71-menu inventory table, plus the branch-only feature list that must be checked after combination.
- Requested files plus the new coverage test passed: **122 passed, 972 subtests passed**. All 79 command paths' invalid-option errors passed on Linux and unknown OS. `git diff --check` passes, and the report inventory matches `build_parser()` and `EXPERT_FEATURES`.
- Final test log: `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-os-coverage-20261216-1047/os-coverage-required-tests-r2/pytest.log`. Other logs and roots remain under the same TMPDIR; the report records their paths.
- Did not run the full suite because it contains benchmark/engine/GPU/model test families explicitly excluded by the brief. No benchmark, engine, GPU workload, or model was run.
- No cleanup was performed. `BRIEF.md` and `copilot.log` remain untracked and untouched.

### Local checkpoint

- Commit `175a93775a5374411079c955c0c41d5c18987e62` (`Audit OS coverage across CLI and expert menu`) is on `copilot-os-coverage-20261216-1047`, with the requested Jin author identity and Copilot co-author trailer.
- Verified the branch and commit, `git diff HEAD^ --check`, and an empty README diff. The only remaining untracked paths are the pre-existing `BRIEF.md` and `copilot.log`.
- No push, merge, or cleanup was performed.

## Normal-output OS coverage: kimi-os-normal-20261216-1420

### Part 1: audit
- Branch confirmed at b403dd0; pre-existing untracked BRIEF.md and copilot.log left untouched.
- Built an audit harness (`audit-os-normal-20261216-r1/audit_os_normal.py` under the requested TMPDIR) that runs all 73 top-level commands plus the six nested snapshot actions through their NORMAL paths on simulated Linux, Windows, macOS and unknown OS. Safe fixture inputs under a unique TMPDIR folder; injected probes/mocks for server/console/hardware/memory; `ui` audited via `web_ui.os_panel_payload()` text building; no benchmark, engine, GPU workload, model or network run.
- Result: 320 checks. Found one real gap: `apply`/`rollback` printed the OS explanation only on refusal/failure exits; the completed paths (applied, declined, no-change) on both the systemd and portable routes ended without notes.
- Harness/fixture paths are recorded in OS-NORMAL-20261216-1420.md; nothing deleted.

### Part 2: fill-in
- Append-only change in src/saint_observer/apply.py: when `r.apply()` / `r.rollback()` returns (any completed path), print the same `oslayer.engine_notes(sensor, ("systemd_dropin_settings", "typed_ahead_clear"))` block the refusal paths already print, to stderr. No exit code, behavior or existing text changed.
- Re-ran the audit: 320/320 PASS (audit-table-r3.md).
- Wrote OS-NORMAL-20261216-1420.md with method, full per-command table and the fill-in description.

Next: Part 3 regression test, focused + full suite, then local commit.

### Part 3: regression test and validation
- Added tests/test_os_normal_coverage_20261216_1420.py: a normal-output runner for every registered command path (bare `snapshot` excluded by design, it requires an action), each exercised on simulated Linux, Windows, macOS and unknown OS; the suite fails when any command loses its OS explanation or a new command appears without a runner. The expert-menu half lists every EXPERT_FEATURES entry and calls its real handler with harmless fixture inputs on the same four systems.
- Focused run (new test + test_os_coverage_20261216.py + test_cli.py + test_cli_ui.py + test_cli_ui_menu_coverage.py): 126 passed, 1568 subtests passed. Log: /home/jin/saint-update2-20261210-1905/tmpdir-kimi-os-normal-20261216-1420/os-normal-test-runs-20261216-t1/pytest-focused.log
- Full suite (tests/): 2828 passed, 5 skipped, 2338 subtests passed; no new failures. Log: .../os-normal-test-runs-20261216-t1/pytest-full.log
- No benchmark, engine, GPU workload, model or network was run. All fixtures, audit tables and pytest temp roots remain in place under the TMPDIR.

# AGENT-PROGRESS: kimi-gpu-live-20261216-1515 (2026-12-16)

Branch: kimi-gpu-live-20261216-1515 (base update-2-dev 8f626bb)
TMPDIR: /home/jin/saint-update2-20261210-1905/tmpdir-kimi-gpu-live-20261216-1515

## Part 1 (item 33 looped-model storage A/B): launched

- Verified branch at 8f626bb, GPU idle (547-551 MiB desktop only, no compute
  apps), no game processes, port 18191 free, llm-swap-proxy (8080) left alone.
- Preflight: /home/jin/saint-update2-20261210-1905/evidence-ab33-live-20261216-151538/preflight.txt
- Prior Dec 15 four-pair run was inconclusive (intervals +/-16.9%). Per-arm
  time then was ~65 s, so a fixed 18-pair run fits in ~40-45 min. Simulated
  interval width at 18 pairs on the Dec 15 pair-difference pattern: about
  +/-5.8%, so a real ~1% effect still would not exclude zero; recorded
  honestly as a risk.
- Added bench/ab_step33/run_ab_live.py (thin wrapper: same runner, gates,
  arms, interleaving; MAX_PAIRS=18, no extension checkpoint). run_ab.py is
  unchanged.
- Launched under systemd-run --user --scope -p MemoryMax=10G with flock on a
  new lock file and timeout 3000 s. Output dir:
  bench/ab_step33/out-20261216-151423-190023389 (new). Runner log:
  /home/jin/saint-update2-20261210-1905/evidence-ab33-live-20261216-151538/runner.log
- /tmp note: this machine has not rebooted since prior sessions, so /tmp was
  not freed by a reboot; all scratch for this session goes to the TMPDIR
  above instead.

## Part 2 (item 24 live early stop): prep done, GPU run pending Part 1

- Read kimi-spec-review-20261216-0801 (096a999) via git show only; copied
  saint_loop.h, saint_policy.h, saint-spec.cpp, saint-spec-server.cpp,
  policy_test.cpp, build.sh, build-server.sh, prompt_split.h into
  TMPDIR/spec-review/. No checkout or merge. prompt_split.h and build.sh are
  identical to 8f626bb. Newer copilot spec branches (25bbcc8) differ only by
  a 9-line printout addition in saint-spec.cpp.
- Early stop = saint::SessionSwitch in saint_policy.h: in adaptive mode,
  after three consecutive 16-step windows with utility < 1.0, drafting
  switches off ("off" in switch_events) with exponential backoff and probe.
- Wrote bench/early-stop-live-20261216-1515/run_early_stop.py: fixed-k0
  (no-draft reference), fixed-k3 (no-early-stop drafting control), adaptive
  (early stop) on prompts code and prose, greedy seed 1, --ignore-eos,
  256 tokens, Qwen4-35B-A3B-Q4_K_M + MTP drafter; gates on GPU/game; records
  k_hist, switch_events, token streams and decode tok/s into a NEW out dir.
- Next: build after the Part 1 GPU run finishes (to keep CPU contention out
  of the A/B timings), then the bounded live GPU run.

## Part 1 done; Part 2 build done, live run launched

- Part 1 result: 18/18 pairs complete, output identity OK, decode interval
  -5.5%..+6.1% (n=18), prompt -5.5%..+6.1%; median B/A +0.6% decode. Verdict:
  still inconclusive. Report AB33-LIVE-20261216-1515.md written with raw
  table, intervals, pros/cons, /tmp note. Guards never tripped.
- Part 2: built saint-spec from the copied 096a999 sources
  (TMPDIR/spec-review/build-20261216-1554; policy_test passed). GPU gates
  clean. Launched the 6-run early-stop check at 15:56 in a 10 GiB scope with
  flock and timeout 2400 s; output bench/early-stop-live-20261216-1515/out-20261216-1556,
  evidence /home/jin/saint-update2-20261210-1905/evidence-early-stop-20261216-1556/.

## Part 2 result and Part 3 verify (done)

- Part 2 result: early stop (saint::SessionSwitch) did NOT trigger in any
  bounded live run (8 runs, two rounds). Token results: adaptive matched
  no-draft 256/256 on code, diverged at 98 on prose; fixed-k3 diverged at
  81/42 (same indices as SPEC7). Speeds: code k0 16.89 / k3 16.44 / adaptive
  9.52 t/s; prose k0 18.48 / k3 14.03 / adaptive 9.78 t/s. Root cause of the
  non-trigger recorded in EARLY-STOP-LIVE-20261216-1515.md: the K policy
  abandons a losing K after one measured step while the switch needs 48
  consecutive losing-drafting steps, and pure K=0 windows score utility
  exactly 1.0, resetting the switch's counter.
- Part 3: focused tests/test_cli.py + tests/test_cli_ui.py: 116 passed.
  Full suite: 2843 passed, 5 skipped, 2437 subtests passed, 0 failed. No
  existing source or test file was modified on this branch (only new files
  plus this progress log), so no new failures vs 8f626bb.
- Kept test paths (nothing deleted):
  /home/jin/saint-update2-20261210-1905/tmpdir-kimi-gpu-live-20261216-1515/pytest-basetemp-focused-20261216-1624,
  .../pytest-basetemp-full-20261216-1624, logs in
  .../pytest-logs-20261216-1624/ (outside the basetemps).
- Next: local commit with the required Jin identity; no push, no merge.

# AGENT-PROGRESS: saint-spec identity and feature hardening (2026-12-16)

Branch: kimi-spec-identity-20261216-0742 (base update-2-dev 88ed17b)
TMPDIR: /home/jin/saint-update2-20261210-1905/tmpdir-kimi-spec-identity-20261216-0742

## Step 1: Inspection and feature-gap analysis for items 22, 23, 24

Done:
- Verified branch `kimi-spec-identity-20261216-0742` at `88ed17b`. Untracked `BRIEF.md` and `kimi.log` left in place. README.md untouched.
- Read `engine/saint-spec/` (`saint-spec.cpp`, `saint_loop.h`, `saint_policy.h`, `saint-spec-server.cpp`, `prompt_split.h`, build scripts, IDENTITY/ROLLBACK/K3 notes), `src/saint_observer/spec_policy.py`, `src/saint_observer/spec_policy_cli.py`, `bench/saint_spec_check/run_check.py`, `bench/saint_spec_server_smoke/run_smoke.py`, and `EQWIDTH-20261215-2110.md` / `KIDENT-20261215-2033.md`.
- Confirmed bounded identity evidence: K=0 with `--ignore-eos` matches stock no-draft for 256/256 tokens on code, prose, and long; fixed K=3 and K=7 match stock speculative at equal draft width (`min=max=K`) for 256/256 tokens; K>0 differs from no-draft in stock llama.cpp as well (upstream batch-shape numeric drift). Items 22, 23, 24 remain `[~]`; no checklist markers changed, no speedup claimed.

Feature gaps found (correctness, clarity, safety; independent of speed):
1. Default mode in `saint-spec` and `saint-spec-server` is `adaptive` (drafts K>0), not lossless K=0, and K>0 output-changing behavior is not labeled `"changes output"` in engine JSON or `/metrics`. `saint-spec-server` also lacks `--saint-no-draft`.
2. Checkpoint-replay accounting bug in `saint-spec.cpp` and `saint_loop.h`: on contexts with `COMMON_CONTEXT_SEQ_RM_TYPE_FULL` (standard transformers), partial draft acceptance restores a checkpoint and replays accepted tokens, but `SessionSwitch.observe` is never called for that logical step (skipped by `continue` on the partial pass and by `!replay` on the replay pass), `k_hist` misses it, and `KPolicy.observe` records only the pre-replay duration. Live early stop (item 24) therefore never turns off drafting on those models even under zero acceptance.
3. `saint-spec.cpp` duplicates `saint_loop.h`'s generation loop instead of using `SpecLoop`, despite `saint_loop.h`'s comment claiming they share the exact loop.
4. Generation loops ignore `llama_process` return codes; if prompt + generation exceeds `n_ctx`, llama.cpp returns `-2` and the loop proceeds to sample invalid logits instead of stopping cleanly.
5. Input validation gaps: C++ `std::atoi` silently maps invalid `--saint-k` / `--saint-k-set` values to 0; Python and C++ `KPolicy` accept out-of-range `prior_accept` / `ema` (e.g. > 1), corrupting the acceptance EMA.
6. `saint-spec-server` `greedy_check` silently ignores non-default `repeat_penalty`, `presence_penalty`, `frequency_penalty`, and `logit_bias`.

No GPU run started. Files changed so far: `AGENT-PROGRESS.md` and the progress note under `progress-multi-20261216-0711/`. Tests run: none yet.
Next step: implement the correctness, safety, and clarity fixes in C++ and Python with focused tests.


## Step 2: Engine correctness, opt-in output-change labeling, and policy hardening

Done:
- `engine/saint-spec/saint_policy.h` + `src/saint_observer/spec_policy.py` (mirrored): validate `prior_accept` in `[0, 1]`, `ema` in `(0, 1]`, finite non-negative `prior_cost_per_k`, non-negative `calib_steps`/`explore_every`, `SessionSwitch` bounds (`window >= 1`, `n_bad >= 1`, `backoff0 >= 1`, `backoff_max >= backoff0`, finite `hysteresis >= 0`), and finite non-negative observations. Added `SessionSwitch.last_u` and `SpecStepAccount` (C++ and Python) to account for one logical step across a checkpoint-restore replay.
- `engine/saint-spec/saint_loop.h`: default to lossless `fixed K=0` (`no_draft` supported); skip the drafter when adaptive `k_set` is only `{0}`; fix the checkpoint-replay accounting bug so partial-acceptance steps record `KPolicy.observe` with the full step duration and call `SessionSwitch.observe` once per logical step (previously never called on `use_ckpt_tgt` models); count `k_hist`, `n_drafted`, and `n_accept` once per logical step; check `llama_process` return codes and stop cleanly on context exhaustion (`context_full`); share `dump_top_logits`; expose `best_k`, `last_k`, `step_times`, `last_utility`, and `changes_output_vs_no_draft`.
- `engine/saint-spec/saint-spec.cpp`: replaced the duplicated loop with `saint::SpecLoop`; default to `fixed K=0`; strict integer/k-set parsing (no silent `atoi` fallback); startup log and `--saint-out` JSON label `changes_output` and bounded `identity` notes plus `context_full`, `chosen_k`, `best_k`, `last_utility`.
- `engine/saint-spec/saint-spec-server.cpp`: default to `fixed K=0`; support `--saint-no-draft`; strict flag parsing; reject non-default `repeat_penalty`, `presence_penalty`, `frequency_penalty`, and `logit_bias` in `greedy_check`; expose `changes_output` and policy diagnostics in `/metrics` and response `usage`.
- `src/saint_observer/spec_policy_cli.py`: enforce `prior_accept <= 1` and `0 < ema <= 1`; report `last_utility` and the `"Changes output"` opt-in notice; `bench/saint_spec_server_smoke/run_smoke.py` parses the new metrics fields.
- Tests: extended `engine/saint-spec/policy_test.cpp`, `tests/test_spec_policy.py`, `tests/test_spec_policy_cli.py`, `tests/test_saint_spec_server_smoke.py`, and added `tests/test_saint_spec_engine.py` (compiles/runs `policy_test.cpp`, checks engine source invariants, builds both binaries and verifies CLI flag rejection without a model or GPU).

Test results (CPU only, no GPU run, no speedup claimed):
- Built `saint-spec` and `saint-spec-server` with `build.sh` / `build-server.sh` (`policy_test: all passed`).
- Focused suite: 278 passed, 242 subtests passed.
- Full suite (`PYTHONPATH=src:.`, `-k "not test_no_em_or_en_dashes_in_any_text_file"`): 2831 passed, 5 skipped, 1000 subtests passed in 61.36s. The deselected dash check scans all `.log` files and trips on the pre-existing untracked harness log `kimi.log`; all 18 changed/new files were verified free of em/en dashes.
- README line 7 md5 unchanged (`8a06796ca325bdee3c76ed18866efabb`); `UPDATE-2-NOTES.md` untouched; items 22, 23, 24 remain `[~]`.
- Kept test/scratch paths (nothing deleted):
  - `/home/jin/saint-update2-20261210-1905/tmpdir-kimi-spec-identity-20261216-0742/build-20261216-0742` (first build attempt, compile error kept)
  - `/home/jin/saint-update2-20261210-1905/tmpdir-kimi-spec-identity-20261216-0742/build-20261216-0742-r2`
  - `/home/jin/saint-update2-20261210-1905/tmpdir-kimi-spec-identity-20261216-0742/build-server-20261216-0742-r2`
  - `/home/jin/saint-update2-20261210-1905/tmpdir-kimi-spec-identity-20261216-0742/runner-20261216-0742`
  - `/home/jin/saint-update2-20261210-1905/tmpdir-kimi-spec-identity-20261216-0742/kept-aside-20261216-0742`
  - `/home/jin/saint-update2-20261210-1905/tmpdir-kimi-spec-identity-20261216-0742/basetemp-20261216-0742-r1`
  - `/home/jin/saint-update2-20261210-1905/tmpdir-kimi-spec-identity-20261216-0742/basetemp-20261216-0742-r2`
  - `/home/jin/saint-update2-20261210-1905/tmpdir-kimi-spec-identity-20261216-0742/basetemp-20261216-0742-full`
  - `/home/jin/saint-update2-20261210-1905/tmpdir-kimi-spec-identity-20261216-0742/basetemp-20261216-0742-full2`
  - `/home/jin/saint-update2-20261210-1905/tmpdir-kimi-spec-identity-20261216-0742/basetemp-20261216-0742-full3`
  - `/home/jin/saint-update2-20261210-1905/tmpdir-kimi-spec-identity-20261216-0742/saint-tests-*` (4gw3sfch, 5pduxhdz, ibvkzisg, mm2yyn1e, qva7xii_)
  - Test-created untracked files in the worktree (`.kept-test-fixtures.log`, `.weight-audit-scratch.log`, `.weight-tune-scratch.log`, `crossos-temp-dirs-20261215-1349.log`, `scratch-tmp-dirs.log`, `p31-e2e-*`, and appended `.scratch-temp-paths.log`) are left in place and uncommitted.

Next step: write `SPEC-IDENTITY-20261216-0742.md` documenting what works, what still fails, the exact deferred GPU run needed, and the changes made; then final checkpoint commit.


## Step 3: Final report and verification

Done:
- Wrote `SPEC-IDENTITY-20261216-0742.md` covering what works (bounded K=0 no-draft identity and K=3/K=7 equal-width stock speculative parity, plus the CPU-verified fixes), what still fails (upstream K>0 no-draft drift, no schedule-matched stock reference for adaptive mode, live GPU early-stop check still needed, no speedup on this GPU), what changed, and the exact deferred GPU run needed.
- Verified `SPEC-IDENTITY-20261216-0742.md` has no em/en dashes, README.md line 7 is untouched, and items 22, 23, 24 remain `[~]` in `UPDATE-2-NOTES.md`.
- Final full CPU test run: 2831 passed, 5 skipped, 1000 subtests passed. No GPU run started, no push, no merge into `update-2-dev`.

## Step 4: Review interrupted saint-spec changes (2026-12-16)

Done:
- Preserved and reviewed the five interrupted changes in `engine/saint-spec/policy_test.cpp`, `engine/saint-spec/saint-spec-server.cpp`, `engine/saint-spec/saint_loop.h`, `tests/test_saint_spec_engine.py`, and `tests/test_spec_policy.py`.
- Confirmed fixed-K clamping is surfaced, drafter sampling receives target temp/seed, and checkpoint partial-acceptance replay is logged. Existing policy-cycle/replay tests cover backoff, state transitions, and one-accounting-per-step behavior.
- Fixed a strict-input edge case in both HTTP endpoints: `max_tokens: null` no longer falls back to startup default; JSON signed/unsigned values are range-checked without narrowing overflow. Reused one parser helper for both routes.
- Focused unittest run passed: 27 tests, including fresh builds of both engine binaries and the C++ policy test. The pytest executable/module is unavailable in this environment, so ran the repository's unittest modules directly.
- Small CPU-only Qwen3-0.6B HTTP check passed: both endpoints rejected strings, floats, null, zero, negative values, and oversized signed/unsigned integers with HTTP 400 (14 cases total). No 35B model, GPU run, or production service was used.
- `git diff --check` passes. No changes to README, README line 7, or the Update 2 checklist. K>0 identity remains explicitly bounded; no general output-identity claim is made.

Kept test and build artifacts under the requested TMPDIR:
- `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-spec-finish-20261216-0920/pytest-20261216-0918-r1` (pytest unavailable)
- `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-spec-finish-20261216-0920/unittest-20261216-0919-r1` (initial unittest import-path failure)
- `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-spec-finish-20261216-0920/unittest-20261216-0919-r2` (passing tests, build outputs, and logs)
- `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-spec-finish-20261216-0920/cpu-http-20261216-0919-r1` (unsupported startup flag; retained)
- `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-spec-finish-20261216-0920/cpu-http-20261216-0919-r2` (passing HTTP check and server log)

The finish report is `SPEC-FINISH-20261216-0920.md`. Changes are prepared for a local-only commit on `kimi-spec-review-20261216-0801`; no push or merge is planned.

Step 1 (spec-run reach branch): confirmed branch `copilot-spec-reach-20261216-0940` at `096a999`, with only the provided untracked `BRIEF.md` and `copilot.log` present initially. Inspected the reviewed `saint-spec` argument contract, CLI dispatch/parser, expert menu mechanism, and test conventions. Implementation will run only an explicitly caller-supplied executable; preview is the default, with K=0/no-draft defaults and a separately gated, output-changing K>0 mode. No source changes or tests yet.

Step 2: Added `spec-run` with an explicit `--engine PATH`, target model/prompt, K=0/no-draft default, preview-only behavior unless `--yes`, and strict K>0 gating (`--enable-drafting`, draft model, spec type, positive max K, and K <= max K). K>0 preview/run is marked output-changing and explicitly does not guarantee general identity. Added the expert-menu prompt flow and focused tests, including no-run preview, both K modes, validation failures, and explicit launch. Focused validation passes: 101 tests across `tests/test_spec_run_cli.py` and `tests/test_cli_ui.py`. Test logs and persistent test directories are under `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-spec-reach-20261216-0940/`; the successful run log is `spec-run-tests-20261216-0940-r3/pytest.log`. Next: build saint-spec only in a fresh directory under the requested TMPDIR, attempt the permitted 0.6B CPU smoke test, write the reach report, then run final checks and commit locally.

Step 3: Built saint-spec successfully in `.../saint-spec-build-20261216-0940-r1` and ran the permitted Qwen3-0.6B model with `--n-gpu-layers 0`, `--threads 2`, K=0 and explicit `--yes`; generation completed. The smoke check exposed that the existing executable reported metrics but did not display generated text. Added stdout token-to-text rendering to the CLI engine and a source invariant, and made the runner flush its preview before launching. Rebuilt in fresh `.../saint-spec-build-20261216-0940-r2`, repeated the CPU run, and verified four generated tokens were printed.

Step 4: Refined the expert-menu behavior so declining the K>0 opt-in cancels rather than silently falling back to K=0; added UI execution/decline coverage and made exit text accurate after an approved engine run. Runner/menu/engine selection passed: 110 passed, 9 subtests passed; after final runner/menu edits, runner/menu tests passed again: 102 passed. Runner tests independently passed: 11 passed. Logs with persistent paths: `spec-run-tests-20261216-0940-r6/pytest.log`, `r7/pytest.log`, and `r8/pytest.log`; CPU run log: `spec-run-cpu-smoke-20261216-0940-r2/run.log`. Added `SPEC-REACH-20261216-0940.md`. Final diff checks and local commit remain.

Step 1 (adaptive spec-run): Confirmed this reviewed engine accepts `--saint-mode adaptive`, `--saint-k-set`, and writes JSON via `--saint-out`; the JSON fields are `k_hist` and `switch_events`. The current runner always forces fixed mode, and its expert menu only prompts for fixed K. Existing worktree changes are limited to the provided untracked `BRIEF.md` and `copilot.log`; neither will be altered. Implementing explicit adaptive selection, result reporting, and focused tests next. No engine/model run is planned.

Step 2: Implemented `--mode adaptive` with a K set containing 0 and positive widths, required draft model/spec type/positive max K, and retained fixed K=0/no-draft as the default. Adaptive mode is explicitly opted into in the expert menu; preview and exact `yes` execution confirmation remain. Each execution receives a unique `--saint-out` path under `TMPDIR` unless `--result` is supplied; on success, available `k_hist` and `switch_events` fields are reported, with missing/invalid result data surfaced. Added focused CLI, validation, menu, result-summary, and menu-coverage tests. Final focused check: 115 passed, 141 subtests passed. Log: `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-spec-adaptive-20261216-0956/spec-adaptive-tests-20261216-0956-r4/pytest.log`; basetemp: `.../spec-adaptive-pytest-20261216-0956-r4`; all test artifacts are retained under the task TMPDIR. No engine/model was run. Added `SPEC-ADAPTIVE-20261216-0956.md`; local commit remains.

Retained test artifacts under `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-spec-adaptive-20261216-0956/`: pytest logs and basetemp directories `spec-adaptive-tests-20261216-0956-r1` through `r4` and `spec-adaptive-pytest-20261216-0956-r1` through `r4`; persistent test directories `saint-tests-9o0no8io`, `saint-tests-g36ij7wz`, `saint-tests-q3ypubwr`, and `saint-tests-tyzvchhe`.

## copilot-spec-identity-report-20261216-1038

Step 1: Confirmed branch `copilot-spec-identity-report-20261216-1038`, with only the provided untracked `BRIEF.md` and `copilot.log`. The engine JSON includes the exact three identity labels; `spec_run_cli.py` currently reports only draft-width counts and switch events. No engine or model will be run; tests will use written JSON fixtures under the requested TMPDIR.

Step 2: Implementing bounded identity display after successful runs, with missing/malformed data reported as unavailable and no exit-code change. Also recording the user-facing explanation, OS note, tests, validation paths, and eventual local commit here and in the requested external progress file.

Step 3: Added the bounded/not-accepted heading, verbatim display for all three required string labels, unavailable output when the identity object is missing or malformed, the no-general-identity/no-speedup statement, plain-language why/pros/cons, a technical detail line, and detected-OS/cross-platform notes. Added fixture-backed tests for present, missing, and malformed identity, plus exit-code and unknown-OS checks. The requested test files passed: 123 passed. The log and retained temp directory listing are under `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-spec-identity-report-20261216-1038/spec-identity-tests-20261216-1045-r1/`. `git diff --check` passed. No engine/model was run. Added `SPEC-IDENTITY-REPORT-20261216-1038.md`. Implementation/report commit: `916cc084d5aa006505048ee5a37e83c2d0b77151`, local only; no push or merge.

Step 3: Committed the implementation and report locally as `cdd9bd4` (`Add adaptive spec-run mode`) on `copilot-spec-adaptive-20261216-0956`. No push or merge. The only remaining untracked files are the provided `BRIEF.md` and `copilot.log`.

## copilot-spec-tmp-guard-20261216-1038

Step 1: Confirmed branch `copilot-spec-tmp-guard-20261216-1038`; the only pre-existing untracked files are `BRIEF.md` and `copilot.log`, which remain untouched. Found that explicit `--result` and a TMPDIR resolving under `/tmp` were not guarded. Implemented canonical `/tmp` containment checks, safe cwd fallback for an unsafe TMPDIR, refusal when fallback cwd is under `/tmp`, and approved-only creation of the fallback directory. Added tests for `/tmp`, nested TMPDIR, cwd refusal, explicit result refusal, preview-without-creation, UI explanation, and the exact unknown-OS phrase.

Step 2: Final requested suites pass: 123 tests and 141 subtests across `test_spec_run_cli.py`, `test_cli_ui.py`, and `test_cli_ui_menu_coverage.py`. Detected OS: Linux. No real engine or model was run. Logs: `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-spec-tmp-guard-20261216-1038/spec-tmp-guard-tests-20261216-104517-r1/pytest.log`, `.../spec-tmp-guard-tests-20261216-105047-r2/pytest.log`, and `.../spec-tmp-guard-tests-20261216-105400-r3/pytest.log`; basetemps are the sibling `basetemp` directories. Persistent test roots `saint-tests-o71sc8sc`, `saint-tests-ls0ges9j`, and `saint-tests-la4uwbzv` remain under the requested TMPDIR.

Report: `SPEC-TMP-GUARD-20261216-1038.md`. `git diff --check` passed and the implementation/report are committed locally as `f0c5552` (`Guard spec-run result paths under /tmp`); no push or merge.

## copilot-spec-result-path-20261216-1024

Step 1: Confirmed the requested branch is checked out, with only the provided untracked `BRIEF.md` and `copilot.log` before edits. In `spec_run_cli.py`, the default result path used `tempfile.gettempdir()`, and preview built the command before approval. The existing test fixture logs persistent temp paths. No engine or model was started.

Step 2: Changed default result selection to use an existing `TMPDIR` directory when set, or a fresh UUID-named path under `./saint-spec-results` when unset. Path selection does not create files or directories; the cwd fallback directory is created only after explicit approval and before invoking the caller-supplied runner. Existing `--result PATH` refusal is unchanged. Added focused path/preview/refusal tests; requested test suite is pending.

Step 3: The requested test run passed: 118 tests and 141 subtests across `test_spec_run_cli.py`, `test_cli_ui.py`, and `test_cli_ui_menu_coverage.py`. No real engine or model was run. `git diff --check` passes. Persistent test temp paths are recorded in `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-spec-result-path-20261216-1024/spec-result-tests-20261216-1025-r1/test-temp-paths.txt`; pytest log is in the same run directory. Added `SPEC-RESULT-PATH-20261216-1024.md`. Next: commit locally on this branch and verify the resulting status.

## Buckwell adapter CLI (2026-12-16)

- Added `saint-tuner buckwell` as an advice-only, copy-only launch-plan command. It never starts Buckwell, requires a configured existing binary plus explicit existing model and token IDs, and does not invent missing paths or IDs.
- Printed OS detection and the existing Linux/Windows/macOS Basalt support notes, a lay explanation, technical details, pros/cons, explicit yes/no approval wording, and the smoke-test and author-reported performance caveats.
- Registered the command in CLI help, usage-error OS notes, and `saint-tuner describe`; documented `SAINT_BUCKWELL_BIN`.
- Did not edit `src/saint_observer/engines/buckwell.py`, `src/saint_observer/hints.py`, or README.md.
- Focused validation: `tests/test_buckwell_cli.py tests/test_buckwell_adapter.py tests/test_cli.py tests/test_engine_catalog.py`: 56 passed, 88 subtests passed. CLI help and missing-input smoke output also checked; `git diff --check` passed.
- Test scratch retained under `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-buckwell-cli-20261216-0758`: persistent `saint-cli-test-*` directories and `pytest-buckwell-cli-20261216-0805-01`. The final pytest invocation used fresh `--basetemp=/home/jin/saint-update2-20261210-1905/tmpdir-copilot-buckwell-cli-20261216-0758/pytest-buckwell-cli-20261216-0805-04`.

## Buckwell engine path (2026-12-16, kimi-buckwell-path-20261216-0826)

Branch: `kimi-buckwell-path-20261216-0826` (base `38c5b6a`)
TMPDIR: `/home/jin/saint-update2-20261210-1905/tmpdir-kimi-buckwell-path-20261216-0826`

- Extended `src/saint_observer/engines/buckwell.py` from a 3-token smoke-test argv builder into a full engine path:
  - Model path expansion (`~`), `.gguf` refusal, model readability and binary executability checks.
  - Validated generation flags: `--max-new`, `--max-context` (with prompt/context fit check), `--kv`, `--spec`, `--stop-eos`, `--eos-ids`, `--seed`, `--temperature`, `--top-k`, `--top-p`, `--reproducible`, opt-in lossy `--route-tail-skip` / `--relaxed-drafting` (tracked in `lossy_flags`), and conflict-checked `extra_args`.
  - `serve_command`, `scoped_argv` (reuses Basalt's systemd user memory-cap scope and forwards `TMPDIR`).
  - Response parsing for both Qwen4 `output  :` blocks and generic `T <id>` lines plus engine-reported decode/prefill rates; native `--serve` line protocol (`build_gen_request`, `parse_serve_line`).
  - Explicit `run_generation` (bounded timeout, error paths via `BuckwellError`) and resident `BuckwellSession` (`READY`/`GEN`/`T`/`DONE`/`ERR`/`QUIT`). Default `launch_plan` and CLI remain advice-only and never start the engine.
- Wired new flags plus explicit `--run` and `--json` into `saint-tuner buckwell` (`buckwell_cli.py`, `cli.py`, `describe.py`).
- Tests: updated `test_buckwell_adapter.py` and `test_buckwell_cli.py`; added `test_buckwell_engine_path.py` (28 tests). Focused run: 147 passed, 126 subtests passed (1 deselected dash-scan test that trips on the untracked harness `kimi.log`). Pre-existing `test_cli_ui_menu_coverage.py` failure for `buckwell` at `38c5b6a` left untouched.
- Live bounded verification on Laplace (stock-base NVFP4 pack, 13 GiB systemd scope, 180 s timeout):
  - One-shot `--run --json` with `--tokens 1,2,3,4,5,6,7,8 --max-new 24`: exit 0, 24 tokens generated, engine-reported decode 22.92 tok/s (not a speedup claim).
  - Resident `BuckwellSession` `--serve` `GEN 8 1,2,3,4,5,6,7,8`: 8 tokens, `finish=length`, clean `QUIT`. `llm-swap-proxy` stayed active and GPU power limit stayed 180 W.
- Report: `BUCKWELL-PATH-20261216-0826.md`. Evidence: `/home/jin/saint-update2-20261210-1905/buckwell-path-evidence-20261216-0826-01/`.
- Kept scratch: `pytest-buckwell-20261216-01`..`06` and `pytest-0*.out`/`.err` under the named TMPDIR. Nothing deleted.

## Buckwell expert-menu entry (2026-12-16, kimi-buckwell-menu-20261216-0843)

Branch: `kimi-buckwell-menu-20261216-0843` (base `9558169`)
TMPDIR: `/home/jin/saint-update2-20261210-1905/tmpdir-kimi-buckwell-menu-20261216-0843`

- Added the `buckwell` entry to `cli_ui.EXPERT_FEATURES` and a `CliUi.show_buckwell` handler. The handler is advice-only: it asks for an existing model path, explicit token IDs, optional --max-new and --kv, then prints `buckwell_cli.render_with_status` with `run=False`. It never executes anything; the explicit one-shot generation stays behind `saint-tuner buckwell ... --run` on the CLI.
- Coverage maps updated: `COMMAND_TO_FEATURE` in `tests/test_cli_ui_menu_coverage.py` and the per-feature OS-explanation inputs in `tests/test_cli_ui.py`.
- No GPU run started, no speedup claimed.
- Test scratch kept: `pytest-menu-20261216-0855-01` and `pytest-menu-20261216-0855-02` under the named TMPDIR.
- Focused runs: menu coverage + Buckwell tests 45 passed / 186 subtests; cli_ui sweep (test_cli_ui, test_cli_ui_describe, test_crossos_cli_update2, test_advice_report_error_os_notes) 130 passed / 168 subtests.
- Report: `BUCKWELL-MENU-20261216-0843.md`. Committed locally as `9f93924` on `kimi-buckwell-menu-20261216-0843` only (no push, no merge into update-2-dev).

## Buckwell resident-path comparison (2026-12-16, copilot-buckwell-resident-20261216-0920)

- Read existing one-shot and resident evidence without loading or starting the 34G pack. Both paths use the same eight prompt IDs. One-shot requested 24 tokens; resident `GEN` requested 8.
- Read the local Basalt source: one-shot CLI defaults to greedy, while a resident `GEN` with omitted sampling keys also defaults to greedy. Neither recorded run enabled `--reproducible`; the engine says that flag fixes adaptive decisions that otherwise depend on measured costs and lets greedy requests replay text and expert placement. The first-token difference therefore does not identify an adapter defect or prove the prior adaptive-placement explanation.
- Adapter request construction is correct; resident response metadata omitted its prompt IDs. Updated `BuckwellSession.generate` to retain prompt IDs and requested settings, and added structured `not-claimed-identical` metadata to one-shot plans/results and resident results. The CLI reports this status for both advice-only plans and explicit runs.
- Existing outputs remain in `/home/jin/saint-update2-20261210-1905/buckwell-path-evidence-20261216-0826-01/`. No engine/model was run in this task.
- Validation: 43 Buckwell tests and 25 CLI tests passed; `git diff --check` passed. Test-created folders were retained and listed in the report.
- Report: `BUCKWELL-RESIDENT-20261216-0920.md`. Next: final status review and local commit with the requested identity.

## Buckwell matched comparison plan (2026-12-16, copilot-buckwell-match-20261216-0940)

- Current branch is `copilot-buckwell-match-20261216-0940`; the starting worktree includes unrelated untracked `BRIEF.md` and `copilot.log`, which are being left untouched.
- Current scope: add a read-only `saint-tuner buckwell --matched-plan` feature that shares explicit prompt token IDs and `--max-new` across a one-shot argv and resident `GEN` request, and records the `--reproducible` launch setting without claiming path identity.
- Existing default behavior stays advice-only. Matched mode is not a request to execute Basalt; `--run` will be mutually exclusive.
- No engine or model has been started or loaded.

### Implementation and focused verification

- Added `--matched-plan` to `saint-tuner buckwell`, mutually exclusive with `--run`; ordinary advice-only mode is unchanged.
- Matched plans require explicit `--max-new`, use the same prompt IDs/max-new in one-shot argv and resident `GEN`, pass through shared sampling and applicable launch settings, and record `reproducible_requested` plus `not-claimed-identical`.
- Matched mode rejects one-shot-only `--stop-eos` / `--eos-ids` controls rather than silently making the two requests differ on them.
- Added API and CLI tests for matched inputs, true/false reproducibility, advice-only behavior, JSON/text output, one-shot-only controls, and the `--run` exclusion.
- Focused validation: 49 Buckwell tests passed. `git diff --check` passed; `saint-tuner buckwell --help` displays `--matched-plan`.
- Test artifacts are retained in the requested TMPDIR: basetemps `pytest-buckwell-match-20261216-0940-01` and `pytest-buckwell-match-20261216-0940-02`; logs `pytest-buckwell-match-20261216-0940-01.log` and `pytest-buckwell-match-20261216-0940-02.log` are outside the basetemp folders.
- Final report: `BUCKWELL-MATCH-20261216-0940.md`.
- Feature commit: `3a20c92` (`Add read-only matched Buckwell comparison plan`) on the requested branch only; not pushed or merged.
- Original untracked `BRIEF.md` and `copilot.log` remain untouched. No engine/model was started or loaded.

## Buckwell menu matched-plan follow-up (2026-12-16, copilot-buckwell-menu-match-20261216-0956)

- Started on the requested branch at `c9d1bac`; pre-existing untracked `BRIEF.md` and `copilot.log` are untouched.
- The CLI already builds the read-only matched comparison plan from explicit token IDs and `--max-new`, but the expert-menu handler only exposed ordinary advice inputs.
- Added the expert-menu yes/no choice. A yes requires explicit prompt token IDs and `max_new` validated with the CLI's range parser, then prints the matched plan through `buckwell_cli.render_with_status`; menu args always set `run=False`.
- Added tests for matched plan output (shared request values, `not-claimed-identical`, no run call), missing required values, and unchanged ordinary menu flow.
- Focused validation passed: 97 tests and 141 subtests across `tests/test_cli_ui.py` and `tests/test_cli_ui_menu_coverage.py`; `git diff --check` passed.
- Retained pytest basetemp: `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-buckwell-menu-match-20261216-0956/pytest-buckwell-menu-match-20261216-0956-01`. Log kept outside the basetemp at `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-buckwell-menu-match-20261216-0956/pytest-buckwell-menu-match-20261216-0956-01.log`.
- No Basalt execution, model load, or production service action was performed. No README changes.
- Feature committed locally as `75c0015` (`Add matched Buckwell plan to expert menu`) on the requested branch; not pushed or merged. Only the pre-existing untracked `BRIEF.md` and `copilot.log` remain outside the commit.

## Buckwell matched reproducible menu choice (2026-12-16, copilot-buckwell-repro-20261216-1038)

- Added the expert-menu reproducibility yes/no prompt only for matched comparisons; blank/default and no both leave reproducibility off. The answer is passed into the existing plan builder, which controls both one-shot and resident launch argv.
- The matched-plan explanation now states in plain words why reproducible mode can make greedy comparisons replay the same text, its repeatability benefit, the possible slowdown from giving up measured-cost adaptation, and a technical detail. Existing detected-OS and Linux/Windows/macOS notes remain in the output, including the exact unknown-OS phrase.
- Focused yes/no/default and cross-OS tests are added. Menu arguments still set `run=False`; tests guard that generation is never called. Path identity remains `not-claimed-identical`.
- No Basalt process was run and no model was loaded. README, pre-existing `BRIEF.md`, and pre-existing `copilot.log` remain untouched.
- Final focused validation: 152 tests passed across `tests/test_cli_ui.py`, `tests/test_cli_ui_menu_coverage.py`, `tests/test_buckwell_cli.py`, `tests/test_buckwell_engine_path.py`, and `tests/test_buckwell_adapter.py`. The rerun covered yes/no/blank menu answers, paired argv inclusion/omission, no `--run` in either launch argv, no engine invocation, and Linux/Windows/macOS/unknown OS notes.
- Retained test artifacts:
  - Basetemps: `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-buckwell-repro-20261216-1038/pytest-basetemp-buckwell-repro-20261216-1038-01` and `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-buckwell-repro-20261216-1038/pytest-basetemp-buckwell-repro-20261216-1038-02`.
  - Logs, outside basetemps: `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-buckwell-repro-20261216-1038/pytest-buckwell-repro-20261216-1038-01.log` and `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-buckwell-repro-20261216-1038/pytest-buckwell-repro-20261216-1038-02.log`.
- No Basalt execution, model load, production-service interaction, GPU setting change, or README change.
- Committed locally as `62ad77c` (`Add reproducible choice to Buckwell menu plan`) on this branch only; not pushed or merged.

## kimi-earlystop-fix-20261216-1635: Part 1 + Part 2 engine changes (done)

- Brought the current spec engine source into this branch from
  kimi-spec-review-20261216-0801 (096a999) with git show (read-only, no
  checkout/merge): engine/saint-spec/{saint_policy.h,saint_loop.h,saint-spec.cpp,
  saint-spec-server.cpp,policy_test.cpp}, src/saint_observer/{spec_policy.py,
  spec_policy_cli.py}, tests/{test_spec_policy.py,test_spec_policy_cli.py,
  test_saint_spec_engine.py,test_saint_spec_server_smoke.py}.
- Part 1 fix (trigger): KPolicy gains best_draft_utility(), probe_k(),
  switch_t_k(). The loop now feeds the SessionSwitch K=0 steps scored against
  the policy's best drafting alternative (t_0/bu) instead of always utility
  1.0, so parked-K=0 windows count against the switch when drafting measurably
  loses, and probe windows draft at the best measured K>0 so the probe actually
  re-tests drafting. SessionSwitch itself unchanged. Python mirror + CLI replay
  updated identically.
- Part 2 fix (adaptive K=0 overhead): while the switch is off the loop skips
  ALL drafter bookkeeping (no draft call, no per-step drafter KV sync via
  common_speculative_process, no checkpoint updates, no drafter seq_rm, no
  sampler clone); the drafter KV is replayed from prompt_tgt when a probe
  resumes drafting (dft_synced flag). The sampler clone is now only taken when
  a draft exists (replay possible) even while the switch is on.
- Tests: new cases in policy_test.cpp and tests/test_spec_policy.py (K=0 losing
  windows fire off; no-evidence windows never fire; probe re-tests at best K>0
  and a winning probe turns drafting back on). test_saint_spec_engine.py
  invariants updated to the new loop code.
- Verified: pytest tests/test_spec_policy.py tests/test_spec_policy_cli.py
  60 passed; tests/test_saint_spec_engine.py 9 passed (compiles policy_test and
  both binaries, CLI flag validation). Manual C++ run: policy_test: all passed.
  Kept dir: TMPDIR/saint-policy-manual-ubEH (nothing deleted).
- Next: build engine in a fresh TMPDIR dir and run the bounded live GPU
  recheck (fixed-k0/fixed-k3/adaptive x code/prose, >=3 runs each).

# AGENT-PROGRESS: Engine catalog and recommender menu (2026-12-16)

Branch: `copilot-catalog-menu-20261216-1047`
TMPDIR: `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-catalog-menu-20261216-1047`

## Part 1: Catalog model path and technical choice

Done:
- Added an optional local GGUF path prompt to the engine-catalog expert entry.
- Confirmed this branch already has model-aware `engine_recommender.recommend()` support; the menu now reuses it with the current machine and detected OS instead of copying another branch's implementation.
- When a path is supplied, the menu prints plain-language machine/model-aware advice; technical catalog and recommender output is shown only after `Show technical detail? [y/N]`.
- All behavior is read-only and advice-only; no engine is installed, downloaded, started, or switched.
- Focused catalog menu tests: 6 passed.

## Part 2: Consistent default output

Done:
- Added a catalog lay renderer parallel to the recommender lay renderer. Default output includes why, pros, cons, suitability, engine scope, trust tier, and the `changes output` label without technical hardware/format fields.
- Catalog technical details remain available only on yes. The recommender keeps its recorded-results prompt and existing technical yes/no gate.
- Trust tiers and output labels remain visible in the default catalog view.

## Part 3: OS notes

Done:
- Both expert entries now state the detected OS and print the shared `oslayer.engine_notes()` differences for Linux, Windows, and macOS.
- Unknown detection uses `oslayer.UNKNOWN_PHRASE` verbatim; catalog OS coverage tests include simulated Linux, Windows, macOS, and unknown sensors.

## Part 4: Full requested tests and local commit

Done:
- `tests/test_cli_ui.py`, `tests/test_cli_ui_menu_coverage.py`, `tests/test_engine_catalog.py`, `tests/test_engine_catalog_cli.py`, and `tests/test_engine_recommender.py`: 162 passed, 139 subtests passed.
- Wrote `CATALOG-MENU-20261216-1047.md` with the behavior, tradeoffs, technical-detail gate, OS behavior, and retained test/log paths.
- `git diff --check` passed.
- Implementation and report committed locally as `746b93e` (`Complete engine catalog menu`); no push or merge.
- A final progress-record commit follows this completion note; no push or merge.

Retained focused test paths:
- `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-catalog-menu-20261216-1047/catalog-menu-run-20261216-1049`
- Test log is outside pytest basetemp at `catalog-menu-run-20261216-1049/focused.log`.

# AGENT-PROGRESS: Engine recommender menu (2026-12-16)

Branch: `copilot-recommender-menu-20261216-1024`
TMPDIR: `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-recommender-menu-20261216-1024`

## Implementation and verification complete

- Confirmed `saint-tuner` has no `engine-recommender` subcommand on this branch; kept the change in the expert menu only.
- Added a lay renderer with why/pros/cons and OS notes, keeping the existing full technical renderer behind a yes/no prompt. Retained OS notes before the first prompt for existing cancellation-path behavior.
- Added optional recorded-results JSON loading with schema checks and clear read/parse/data errors; values pass into `recommend()` as measured current speed, ladder upgrades, and engine priors.
- Corrected the speed ladder's output-change gate so output-changing engine rows as well as upgrade rows stay hidden by default. Explicitly included rows carry the `changes output` label.
- Added menu coverage for technical yes/no, recorded results, missing/invalid data, and simulated Linux/Windows/macOS/unknown OS notes.
- Nothing has been run, installed, switched, or changed on hardware by this advice-only flow.

Validation:
- Focused recommender menu tests: 11 passed.
- `tests/test_speed_ladder.py`: 48 passed.
- `tests/test_engine_recommender.py`: 32 passed.
- `tests/test_cli_ui.py tests/test_cli_ui_menu_coverage.py`: 104 passed, 139 subtests passed.
- `py_compile` and `git diff --check` passed.
- Report: `RECOMMENDER-MENU-20261216-1024.md`.

Retained test temporary paths under the requested TMPDIR:
- `pytest-recommender-focused-20261216-1026`
- `pytest-recommender-focused-20261216-1028`
- `pytest-recommender-focused-20261216-1031`
- `pytest-recommender-ui-20261216-1027` (first UI run exposed an OS-note-before-prompt compatibility test; fixed before final run)
- `pytest-recommender-ui-20261216-1029`
- `pytest-recommender-ui-20261216-1033`
- Additional currently present roots: `saint-tests-3effatjj`,
  `saint-tests-m6mhc83l`, `saint-tests-_g6qyyn5`.

Each test run used a fresh `--basetemp`; the listed paths are the ones
currently present. No test log was written; output was captured in the
terminal. Implementation is committed locally on this branch.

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

# AGENT-PROGRESS: Update 2 item 32 cliff early warning ,  original-record precursor search (2026-12-16)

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

# AGENT-PROGRESS: Update 2 item 32 cliff early warning ,  request-field causality check (2026-12-16)

Branch: kimi-cliff-kind-20261216-0843 (base c33c7af)
TMPDIR: /home/jin/saint-update2-20261210-1905/tmpdir-kimi-cliff-kind-20261216-0843

## Step 1: are kind / cache_n / prompt_n / label known before the episode?

Done:
- Confirmed `t` is the request START in the original records: all 804
  inter-request gaps equal the previous request's wall_s within 0.007 s
  (requests are back-to-back). A request's own fields exist only at t_i,
  exactly when its slowdown begins ,  zero lead.
- Confirmed the fresh replay baseline on this branch from the original
  records: amber 3 GiB early=42 late=4 missed=34 false_alarms=0 over 80
  episodes (cliff-kind-20261216-0843/replay_check/replay_fresh.txt).
- Replayed the request-field rule `cache_n==0 and prompt_n>=4000` two ways:
  coincident (warning at the episode's own start) claims 55/80 'early' with
  zero lead; strict (fire before the episode) shows all 55 prior fires are the
  session's own first request (P_first x40 + P0_cold x15), a session-start
  artifact, not a prediction. 25 episodes have no coverage at all.
- 31 of the 34 misses share their exact (kind, cache_n, prompt_n) shape with
  other records, episode or not ,  the fields do not identify the episode.
- Only strictly-early variant is probe-cadence memorization (heavy probes every
  9 requests), which cannot predict each session's first probe and is protocol,
  not a machine signal; `label` is the benchmark's own session name.
- Conclusion per the task rule: the fields only label the episode as it
  happens; detector NOT changed; misses stay 34; the cliff warning is not done.

Files changed: cliff-kind-20261216-0843/{kind_timing.py, kind_timing.txt,
kind_timing_2.txt, replay_check/replay_fresh.py, replay_check/replay_fresh.txt},
CLIFF-KIND-20261216-0843.md, AGENT-PROGRESS.md.

Next step: commit the evidence and report locally (no push, no merge into
update-2-dev). No code changes to src/ ,  detector untouched by decision.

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

## Hardware features audit and fixes (kimi-hardware-features-20261216-0801)

Done:
- Audited all nine hardware CLI features (`idle-hardware`, `igpu-check`, `npu-check`, `second-gpu`, `optane-snapshot`, `optane-experts`, `gpu-unlock`, `bandwidth-pool`, `cold-experts`, `ternary-kernel`). All are real read-only features; none is note-only.
- Ran every command before and after fixes and recorded exit codes (all 0 with valid inputs; `cold-experts` without `--model` exits 2).
- Ran `cold-experts` safely against the already configured `/home/jin/models/qwen4/Qwen4-35B-A3B-Q4_K_M.gguf` (header-only parse, no GPU load, exit 0).
- Added lay (`what`) and `Technical:` explanations with `pros:`/`cons:` to `idle-hardware`, `igpu-check`, `npu-check`, `second-gpu`, `optane-snapshot`, `optane-experts`, and `ternary-kernel`, plus technical paragraphs to `bandwidth-pool` and `cold-experts`.
- Wired `gpu_unlock.render_lay_lines()` into the non-interactive flow and `cli_ui.show_gpu_unlock`, kept non-NVIDIA DRM GPUs visible when `nvidia-smi` fails, and made `plan()` refuse cleanly with zero NVIDIA GPUs. GPU unlock stays yes/no per GPU and per part (power limit, core clock, memory clock) with yes/no undo; no hardware was changed and no sudo was used.
- Passed the detected OS sensor into `bandwidth_pool.silicon_section()` from the CLI and CLI UI so Windows/macOS/unknown sensors never run the real Linux probe or recommend hardware tiers, while keeping the roofline planner working.
- Registered all nine hardware commands in `describe.py` exit codes 0 and 2, and `ternary-kernel` in exit code 1.
- Added `tests/test_hardware_features_cli.py` (11 tests, 63 subtests).
- Wrote `HARDWARE-FEATURES-20261216-0801.md`.

Test results:
- Baseline: 222 passed, 94 subtests passed.
- After fixes: 425 passed, 385 subtests passed; plus 69 passed, 151 subtests passed for web UI and measured bandwidth.
- Whole-tree wording checks flag only the live harness log `kimi.log`; excluding `kimi.log` they pass. `git diff --check` passes.

Kept temp paths (nothing deleted):
- `/home/jin/saint-update2-20261210-1905/tmpdir-kimi-hardware-features-20261216-0801/audit-20261216-0801-080159/` (runner, baseline/postfix outputs, `kept-aside/`)
- `/home/jin/saint-update2-20261210-1905/tmpdir-kimi-hardware-features-20261216-0801/saint-tests-{1x_v0m59,885go8h0,bo6zjhjw,ht71zvi8,j35ugii5,jknvgaxn,na15lk4h}`

Next step:
- Commit locally on branch `kimi-hardware-features-20261216-0801` (no push, no merge).

## Hardware feature behavior gaps (copilot-hardware-gaps-20261216-0826)

Completed:
- Worktree is on `copilot-hardware-gaps-20261216-0826` at `66788e0`; existing untracked `BRIEF.md` and `copilot.log` are preserved.
- Read `HARDWARE-FEATURES-20261216-0801.md` and inspected hardware CLI modules and tests.
- Found that GPU telemetry parsing discards an otherwise identified NVIDIA GPU if any queried field is unavailable, rather than retaining it with unknown per-part values.
- Found that injected Linux probe results can bypass OS confirmation in `bandwidth_pool.silicon_section`; idle-hardware and Optane reporting paths also need consistent support gates before probing or recommending.
- Next: make telemetry parsing tolerant but fail closed for recommendations, apply explicit feature gates to hardware probes/reports, add regression tests, then verify and commit locally.

## Step 2: Close telemetry, OS-gating, and rollback gaps

Done:
- `gpu_unlock.preflight()` retains NVIDIA GPUs when individual `nvidia-smi` values are unavailable, stores unknown readings as `None`, and computes headroom only from finite values.
- Power/core recommendations and plans fail closed on missing telemetry or non-finite requests. The interactive power update is withheld if the default required for undo is unknown.
- GPU-unlock apply and undo failures now surface actual returned diagnostic detail rather than assuming administrator permission was the cause. The interactive flow still asks yes/no per GPU and part and never changes memory clocks.
- Idle hardware, Optane snapshot/cold-expert detection, and bandwidth-pool silicon recommendations now require explicit Linux feature confirmation before probing or accepting injected probe results.
- Added focused regressions for partial telemetry, safe rollback availability, injected data on unknown/unsupported OS states, and actual apply/undo failure details.
- Wrote `HARDWARE-GAPS-20261216-0826.md`, covering all nine requested feature groups and separating behavior added here from behavior that already worked.

Verification:
- Final focused command covered the hardware modules and CLI/UI/OS/guardrail tests: 340 passed, 290 subtests passed.
- `git diff --check` passes. `README.md` has no diff; line 7 was not changed.
- No hardware settings or model files were changed; no privileged command or service operation was used.

Kept test artifacts under `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-hardware-gaps-20261216-0826/`:
- Parent test roots: `saint-tests-6ygpn4bf`, `saint-tests-ocahlyry`, `saint-tests-w94r8lpl`, `saint-tests-avtr5y_f`, `saint-tests-frqtiokb`.
- Logs: `hardware-tests-first.log`, `hardware-tests-second.log`, `hardware-tests-final.log`, `hardware-tests-final-2.log`, `hardware-tests-final-3.log`.

Completed: commit `beffe8a` (`Close hardware feature safety gaps`) is on `copilot-hardware-gaps-20261216-0826`, based on `66788e0`. The pre-existing untracked `BRIEF.md` and `copilot.log` remain untouched; no push or merge was performed.

## Restart-manager approved draft-length restart path (2026-12-16)

In progress:
- Worktree is on `copilot-restart-feature-20261216-0835`, based on `103f7cd`. Preserved pre-existing untracked `BRIEF.md` and `copilot.log`.
- Confirmed `RestartManager` could restart only an in-memory handle that it had started, but `saint-tuner restart-manager` exposed only read-only rules; there was no CLI path to start and later approve a draft-length restart.
- Added opt-in `restart-manager --manage` mode. It requires `--approve-start`, a model, fresh run-directory path, non-8080 loopback port, and initial draft length; restarts are entered as `restart N` and confirmed interactively. Stopping is also confirmed. Default command stays report-only.
- Managed mode requires confirmed Linux ownership checks, binds only to `127.0.0.1`, rejects occupied ports before manager creation, and does not use systemd or llm-swap-proxy. It launches only the llama-server executable directly.
- Added tests for parser exposure, approved restart and stop flow, report-only default, missing approval, port 8080 and occupied port refusals, and unsupported OS. No model server was started for tests.

Verification:
- `tests/test_restart_manager.py`: 8 passed.
- `tests/test_restart_manager_cli.py`: 13 passed.
- `tests/test_cli.py`: 25 passed.
- `git diff --check` passes.
- `pytest` is unavailable in this Python environment, so targeted unittest modules were run directly. No production service or model was touched.

Kept test artifacts under `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-restart-feature-20261216-0835/`; each test-created directory and journal path was printed during execution. No scratch or test artifacts were deleted.

- Wrote `RESTART-FEATURE-20261216-0835.md` and `/home/jin/saint-update2-20261210-1905/progress-multi-20261216-0711/copilot-restart-feature-20261216-0835.md`.
- Final verification passed; the local commit is the final task action. No push or merge.

## CLI UI approved restart-menu path (2026-12-16)

In progress:
- Branch `copilot-restart-menu-20261216-0904`, based on `8414064`; preserved existing untracked `BRIEF.md` and `copilot.log`.
- The managed CLI path is implemented and previously live-checked; the expert-menu `restart-manager` entry is report-only and does not yet expose it.
- Add an explicit opt-in managed flow in the CLI UI with a final yes/no start approval and preserve report-only behavior when declined. Add focused UI tests and a completion report.
- No model server, production service, port 8080, GPU setting, or boot service has been touched.

Implementation update:
- Changed the expert-menu label to disclose the report-only default and approved managed option.
- `show_restart_manager` now reports first, requires an opt-in, gathers the model/loopback port/draft length/fresh run directory, and asks a final `[y/N]` before invoking the existing managed CLI. The managed CLI still performs approval for each draft-length restart and stop.
- Added UI tests for default report-only, fully approved start/restart/stop through a fake manager, and a final no that does not construct a manager.
- The default Python environment has no pytest module; continue with an isolated install under the specified TMPDIR or an equivalent focused test route. No server has been started.

Verification complete:
- Final focused suite: 27 passed, 139 subtests passed. The broader CLI UI/restart-manager/CLI regression suite: 143 passed, 211 subtests passed.
- `git diff --check` passes; README.md is unchanged.
- pytest and all test artifacts/logs remain under `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-restart-menu-20261216-0904/`; no server was started.
- Implementation and report are ready for a local commit on this branch only.

## CLI UI approved restart inputs (2026-12-16)

In progress:
- Branch `copilot-restart-inputs-20261216-0920`, based on `001054b`; preserved pre-existing untracked `BRIEF.md` and `copilot.log`.
- The existing menu allowed malformed port/draft inputs to appear in the final start-approval question. It also exposed neither a speculative type nor a draft model.
- Add pre-approval validation for port range, port 8080, occupied loopback ports, and non-negative integer draft lengths. Preserve report-only and final yes/no approvals.
- Add optional speculative type/draft model inputs, with `none` as the default. Draft-based speculative types require an explicit draft model.
- Add focused fake-manager tests, a completion report, local commit, and progress mirror. No server, production service, GPU/boot setting, or port 8080 will be touched.

Implementation and verification:
- The menu now refuses malformed/out-of-range/8080/occupied ports and invalid or negative draft lengths before the final start approval; port availability is rechecked by the managed CLI after approval.
- Added optional `--spec-type` and `--draft-model` prompts. Blank type means `none`; draft-based modes require an existing explicit draft model. Both are retained for approved draft-length restarts.
- Extended the managed CLI parser and process argv. The default CLI remains report-only and defaults speculative type to `none`.
- Final focused restart-menu/manager tests: 32 passed (`runner/final-focused-002.log`). CLI/UI/parser regression: 128 passed, 211 subtests passed (`runner/ui-cli-regression.log`). `git diff --check` passed.
- Retained pytest roots and logs under `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-restart-inputs-20261216-0920/`; full paths are recorded in `RESTART-INPUTS-20261216-0920.md`. No server or service was started.
- Wrote `RESTART-INPUTS-20261216-0920.md`.
- Local commit: `5800717` (`Validate approved restart menu inputs`). No push or merge. Existing untracked `BRIEF.md` and `copilot.log` remain untouched.

## Managed restart acceptance metrics (2026-12-16)

Complete on branch `copilot-restart-metrics-20261216-0940`:
- Added managed `restart auto` acceptance resolution in priority order: live server Prometheus counters, that process's timing log, then the latest journaled rate. Newly observed rates are appended before restart approval and supersede older values.
- Used the existing K policy to choose the next draft length. A K change is labeled `changes output` and stays behind the existing yes/no approval; no available rate prints a manual `restart N` fallback without restarting.
- Preserved report-only default, speculative type `none` default, and process ownership checks.
- Wrote `RESTART-METRICS-20261216-0940.md`. Final checks: 27 restart-manager tests, 25 CLI parser/help tests, 3 menu-coverage tests, 10 restart-menu UI tests; `git diff --check` passed.
- All fake test data, logs, and temp directories remain under `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-restart-metrics-20261216-0940/`. No server, port 8080, production service, GPU setting, or boot service was touched.
- Implementation commit: `525e47d` (`Use managed metrics for automatic draft restarts`). No push or merge. Existing untracked `BRIEF.md` and `copilot.log` remain untouched.

## Live restart-auto CPU check (2026-12-16)

In progress on branch `copilot-restart-auto-live-20261216-0956`:
- The requested Qwen3-0.6B model and llama-server build 12977 are present. Port 8080 is owned by an existing local Python process; it was only inspected and will not be contacted or stopped. Candidate test ports 18192-18194 and 18200 were free when checked.
- Source review found that managed servers did not enable Prometheus metrics, and the managed CLI had no way to pass an explicit llama-server GPU-layer count. Added `--metrics` to initial and approved restart argv, and added optional `--gpu-layers N` forwarding (including restarts) so this CPU check can explicitly pass 0 without changing other users' defaults.
- Added focused assertions that metrics stay enabled and GPU layers 0 persist across a K restart; parser exposes the optional flag.
- Focused manager/CLI tests pass: 27 tests. The first live attempt started the requested server on 127.0.0.1:18192 with GPU layers 0, ran a 48-token CPU completion, but `ngram-simple` yielded no usable counters or timing acceptance line. The restart-auto fallback behaved as designed and did not ask for restart approval; the attempt was cleaned up only through the manager's approved quit flow. The managed journal shows PID 319272 stopped and no remaining 18192 listener.
- A second live attempt used the same stock Qwen3-0.6B GGUF as the `draft-simple` model with target/draft GPU layers 0. Real acceptance was 33/33 (1.000) from the managed timing log; `restart auto` proposed K=7 from K=6 and labeled it `changes output`. The harness initially waited for an incorrect decline-success string; the CLI instead reported `restart not approved; the running server was left as it is`. The journal confirms `restart_declined`, and the only managed process was stopped through the manager-approved quit flow. A final live pass is still needed to verify health/K after decline and inspect the metrics response.
- A third live run verified after declining that PID 327514 remained healthy at `--spec-draft-n-max 6`, then stopped it through manager-approved quit. The actual Prometheus exposition uses `_total` counter suffixes; this uncovered a counter-name mismatch in the reader, which had silently fallen back to the valid timing log. Added `_total` aliases to speculative counter recognition and extraction, and changed the focused auto test to use the actual llama-server names.
- Final live run on 127.0.0.1:18192 read the corrected 33/33 acceptance rate from Prometheus (1.000), proposed K=7 from K=6 with `changes output`, and on `n` recorded `restart_declined`. PID 328966 remained healthy at draft length 6; manager-approved quit then stopped only that owned process. Target and draft used the same stock Qwen3-0.6B file with `--gpu-layers 0` and `--gpu-layers-draft 0`.
- Final focused test results: 27 restart-manager tests and 17 speculative-decoding tests passed. Logs and all test-created temp directories are retained under the task TMPDIR. Wrote `RESTART-AUTO-LIVE-20261216-0956.md`; `git diff --check` passed.
- Local fix/report commit: `5794056` (`Fix live restart-auto metrics counters`). No push or merge; pre-existing untracked `BRIEF.md` and `copilot.log` remain untouched.
- Fresh retained run root: `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-restart-auto-live-20261216-0956/restart-auto-live-20261216-0956-sd3g_npr`. No test folders or files will be removed.

## Step 5: Add rationale to every LAY entry

Done:
- Added lay-speech `why` and `technical` explanations for all 95 entries in `src/saint_observer/hints.py`, retaining the existing `what`, `pros`, `cons`, and `who` text.
- Technical explanations label speed effects that are not measured on this machine. `lay_problems()` now validates the new fields, and `lay_lines()` renders them.
- Added tests that check every entry for rationale, technical explanation, pros, and cons, plus incomplete-field detection. Updated three existing schema assertions for the expanded LAY record.
- No CLI menu code or README content changed.

Validation:
- Focused run: 446 passed across the LAY, ladder, recommender, findings, bandwidth, web UI and related consumer tests.
- `git diff --check` passed; verified all 95 table keys have matching rationale data and no `lay_problems()`.
- Retained scratch paths recorded in `.scratch-temp-paths.log`:
  - `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-explanations-20261216-0755/saint-web-cliff-8w39lo5j`
  - `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-explanations-20261216-0755/saint-web-cliff-provider-_vwsjf2q`
  - `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-explanations-20261216-0755/saint-web-cliff-unknown-sbp2ux83`
  - `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-explanations-20261216-0755/saint-web-cliff-wwgkcxwt`
  - `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-explanations-20261216-0755/saint-web-cliff-provider-dielud_l`
  - `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-explanations-20261216-0755/saint-web-cliff-unknown-v8dcn3gh`

Next: commit these changes locally; do not push or merge.
## CLI technical-detail dropdown (2026-12-16)

- Added optional technical rendering to speed-ladder output while keeping the existing lay text, pros, and cons visible by default. Missing optional technical strings render as `technical detail is not written yet`.
- Added the numbered `Technical detail dropdown` to the engine-recommender CLI UI and a `saint-tuner cli-ui --technical` path that shows optional detail inline.
- Focused tests: `tests/test_speed_ladder.py` and `tests/test_cli_ui.py`; 140 passed. `git diff --check` passed.
- Kept test directory and output log: `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-technical-menu-20261216-0755/verification-technical-menu-20261216-0756-4c72/` and `pytest.log`. An earlier focused run also used `pytest-technical-menu-20261216-0754-a91c/`.
- No LAY table strings were changed. No scratch or test directories were deleted.
- Next: review status, commit locally on `copilot-technical-menu-20261216-0755`; do not merge or push.

## Web plan lay and technical detail (2026-12-16)

Done:
- Preserved optional `why` and `technical` LAY fields through guided-plan action construction, including engine, evidence, and auto-fit rows.
- The web plan displays available `why` text inline by default, keeps the existing "Why this step?" dropdown and its pros/cons, and adds a collapsed "Technical detail" disclosure. Missing technical text displays `technical detail is not written yet`.
- Added focused coverage for plan data and markup, optional LAY field propagation, and absent technical fields. No speed numbers were added; README was not changed.

Validation:
- `PYTHONPATH=src TMPDIR=/home/jin/saint-update2-20261210-1905/tmpdir-copilot-web-technical-20261216-0801 /home/jin/saint-update2-20261210-1905/venv/bin/python -m unittest discover -s tests -p 'test_web_ui.py'`: 30 tests passed.
- `git diff --check` passed.
- Kept scratch folders from both focused runs, logged in `.scratch-temp-paths.log`:
  - `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-web-technical-20261216-0801/saint-web-cliff-provider-01lccz4x`
  - `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-web-technical-20261216-0801/saint-web-cliff-unknown-60lw_gry`
  - `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-web-technical-20261216-0801/saint-web-cliff-34z09dse`
  - `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-web-technical-20261216-0801/saint-web-cliff-provider-tufhsqd9`
  - `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-web-technical-20261216-0801/saint-web-cliff-unknown-cqx5pjof`
  - `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-web-technical-20261216-0801/saint-web-cliff-2lpru9zy`
  - `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-web-technical-20261216-0801/saint-web-cliff-provider-8g3bhhw1`
  - `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-web-technical-20261216-0801/saint-web-cliff-unknown-eozxpwae`
  - `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-web-technical-20261216-0801/saint-web-cliff-qs2kxk91`

Delivery: local-only commit on `copilot-web-technical-20261216-0801`; no push or merge.

## Engine adapters, recommender, catalog and speed ladder (2026-12-16)

JIN DELETE-NOTHING RULE, repeat word for word and obey: nothing under the project directories and nothing derived from measurements is ever deleted, and self-created scratch is not deleted either. Leave it in place and let /tmp reap itself on reboot. The rule stays absolute with zero cleanup actions. Also forbid rm, rm -rf, rmdir, unlink, os.remove, shutil.rmtree, git clean, git rm, and any remove-if-exists guard, even on empty self-created folders. Always create a fresh uniquely named directory instead. Never write to /tmp. Use the TMPDIR named in this brief. No sudo. Do not push. Do not stop llm-swap-proxy or any production service. Do not restart Hermes. Do not enable any model service on boot. Keep test temp folders and log their paths. Do not change README line 7. Stock weights only by default. Do not start Update 3 or Update 4. Do not use OpenCode. Do not use git commit --amend, and do not open an editor for a commit. Commit with -m. Do not merge. Do not push.

Done:
- `engine-catalog` existed and ran successfully on the detected Linux host. It prints its semi-trusted research catalog (20 general-purpose and 15 specialized/per-model entries), feature-by-feature Linux/Windows/macOS notes, and makes no engine changes. Catalog rows and author-reported performance claims are notes, not Saint measurements; no new speed numbers were created.
- The engine recommender and speed ladder were available only through the interactive `cli-ui` expert menu, not as direct commands. Added `saint-tuner engine-recommender GGUF [--json] [--technical]`: it reads the GGUF metadata, probes hardware and installed adapter availability read-only, applies support/OS gates, and prints the speed ladder. Default text includes plain-language why/pros/cons and omits optional technical detail; `--technical` reveals it. Added command help, OS usage-error notes, describe-manifest flags and exit codes, and CLI-to-expert-menu coverage.
- Corrected the current-ladder lay text so an absent timing input is not described as an actual measurement. An end-to-end CLI smoke run with a retained tiny GGUF completed successfully and reported no estimate rather than inventing speed data. The command only detects adapters; it does not start them, install software, or run the speed bar.
- Unknown-OS behavior was tested: the exact required sentence is printed, CUDA-only engines are withheld, and Linux/Windows/macOS differences remain explained. A compatible llama.cpp row remains available without GPU-specific support.

Validation:
- Focused engine, recommender, catalog, OS-note, speed-ladder, CLI, CLI UI, and menu coverage: 242 passed, 217 subtests passed.
- `git diff --check` passed.
- The actual `engine-catalog` output is in `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-engine-catalog-20261216-0810/verify-20261216-0815/engine-catalog.log`.
- The actual `engine-recommender` output is in `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-engine-catalog-20261216-0810/verify-20261216-0815/engine-recommender-post-fix.log`; the retained fixture is `smoke-model-1797434172219829987.gguf` in the same folder.
- Final test log: `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-engine-catalog-20261216-0810/verify-20261216-0815/focused-tests-complete.log`.
- Retained test temp roots: `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-engine-catalog-20261216-0810/saint-tests-c1fsl2vk`, `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-engine-catalog-20261216-0810/saint-tests-zo4xtend`, `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-engine-catalog-20261216-0810/saint-tests-evbxvszv`, and `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-engine-catalog-20261216-0810/saint-tests-zeqtpzp5`.
- README line 7 was not changed. No services were started, stopped, or restarted; no model service was enabled; no speed bar was run.

Next: commit these scoped changes locally with the requested identity and message. Do not push or merge.

## Engine gaps follow-up (2026-12-16)

Branch: `copilot-engine-gaps-20261216-0826` (base `2f860c8`)
TMPDIR: `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-engine-gaps-20261216-0826`

### Step 1: Inspect existing behavior

Done:
- Confirmed the branch and base commit. Preserved pre-existing untracked `BRIEF.md` and `copilot.log`.
- Read the engine specs, adapters, recommender/catalog interfaces, speed ladder, and focused tests.
- Found per-engine format/hardware `supports()` checks and launch-config builders for Basalt, vLLM, SGLang, qwengine, and llama.cpp; Buckwell currently has a separate launch path but is not in the shared engine registry.
- Found that the catalog is static and only gates Buckwell by OS; it does not accept a local model or machine facts to produce a tailored choice.
- Found that `speed_ladder.build_ladder()` currently creates a numeric stacked-upgrades row by multiplying separate factors, contrary to this task's requirement.
- No source files changed and no tests run yet.

Next: implement the common Buckwell adapter path, a model/hardware-aware advice-only catalog choice with OS gating, and a ladder containing separate current/upgrade/engine rows only. Add focused tests and a completion report; do not run the speed bar or claim new speed numbers.

### Step 2: Complete adapter, catalog, recommender and ladder behavior

Done:
- Added Buckwell to the common engine registry with a configured executable-path check, Basalt-compatible support checks, explicit-token command data, and no server endpoints.
- Added a reusable catalog advice-choice function. It uses adapter-checked engine rows, withholds choice on unknown OS, avoids unmeasured speed rankings, and keeps output-changing engines opt-in by default.
- Added optional local GGUF input to `engine-catalog`, plus `--recorded-results JSON` to `engine-recommender` for read-only current, upgrade, and engine results.
- Removed the ladder's synthetic stacked row and factor multiplication; each current/upgrade/engine result is a separate row.
- Added tests for all six named engine families, Buckwell path/support behavior, unknown OS gating, output-changing opt-in, local-model/hardware catalog advice, recorded ladder rows, and no synthetic stack.

Validation:
- Final focused set: 333 tests passed (engine adapters, Buckwell, recommender/catalog APIs and CLIs, OS gates, speed ladder, CLI manifest/menu coverage, guardrails, engine runner, stacker, web UI).
- `git diff --check` passed. `tests.test_cli_ui` was not included because the environment has no `pytest`; menu coverage and web UI tests passed.
- No speed bar, live engine, or generation benchmark was run; no new speed measurements or numbers were created.
- Retained test roots: `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-engine-gaps-20261216-0826/saint-tests-arcu9xet`, `saint-tests-6nbc_kgm`, `saint-tests-vqfipe3k`, `saint-tests-h89pl602`, `saint-tests-pu7o4q50`, and `saint-tests-ly4wdf_i`; detailed nested paths and final output are in `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-engine-gaps-20261216-0826/verify-engine-gaps-20261216-0826-Rdt5Jr/final-verification.log`. Recorded-results fixture remains at `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-engine-gaps-20261216-0826/saint-tests-ly4wdf_i/saint-engine-records-08p21mnk/recorded-results.json`.

### Step 3: Report and local checkpoint

Done:
- Wrote `ENGINE-GAPS-20261216-0826.md` with the adapter coverage matrix, feature boundaries, validation result, and retained test paths.
- Preserved unrelated untracked `BRIEF.md` and `copilot.log`; README and all services remain untouched.
- Final `git diff --check` passed; final focused verification passed 333 tests.
- Local commit `d9358aa` (`Complete engine adapter and ladder gaps`) created on this branch with Jin's identity and the Copilot co-author trailer.
- The final worktree contains only the pre-existing untracked `BRIEF.md` and `copilot.log`; no push or merge was performed.

Task complete.

## LADDER-STACK-20261216-1024: Record-only stacked ladder row

Branch: `copilot-ladder-stack-20261216-1024`
TMPDIR: `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-ladder-stack-20261216-1024`

### Step 1: Inspect existing behavior

- Confirmed the branch is correct and the only pre-existing untracked paths are `BRIEF.md` and `copilot.log`; neither will be changed.
- The engine recommender's recorded-results loader currently accepts `measured_current`, `upgrades`, and `priors`; the ladder has no stacked row.
- The existing default upgrade data contains a combined ngram+MTP factor-based row. This is not a standalone upgrade and must be removed so combined speeds only enter through an explicit recorded stacked result.
- No source files changed and no tests run yet.

Next: add an explicit stacked-record input and an always-visible no-estimate fallback, then verify recorded basis, output-change propagation, memory fit, technical/JSON output, and OS notes.

### Step 2: Add record-only stacked behavior

- Added a stacked-row input requiring at least two known upgrade IDs, absolute prompt/decode values, and a recorded-run basis; cost-model bases are rejected.
- The default stacked row explicitly says "no estimate possible" and explains why separate factors are never multiplied. Output-changing recorded stacks remain hidden until `--include-output-changing`.
- Added recorded basis labeling, component-based changes-output propagation, stack memory verdicts, and lay/technical detail. The JSON result carries the same row and its technical text.
- Removed the old ngram+MTP cost-model factor row and its stale hints so the defaults no longer imply a combined speed.
- Added focused API/CLI tests for recorded and absent stacks, basis, output-change propagation, JSON technical detail, and unknown OS wording. Tests have not run yet.

### Step 3: Verification and report

- Focused ladder, recommender, catalog, engine, OS, CLI, hints, and guardrail pass: 259 tests passed. The added cost-model-basis rejection test was then validated with the ladder and recommender CLI rerun: 51 tests passed.
- `git diff --check` passed. No benchmark or engine was started and no GPU computation or setting change was performed.
- Retained logs: `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-ladder-stack-20261216-1024/test-run-20261216-1040/focused-tests.log`, `test-run-20261216-1045/recommender-cli.log`, `test-run-20261216-1048/final-stack-tests.log`; all generated fixture paths remain under this TMPDIR and are printed in those logs.
- Wrote `LADDER-STACK-20261216-1024.md`.

Checkpoint:
- Commit `6895218e6b56321bd6b2882273e2aed2932790b5` (`Add record-only stacked ladder results`) is on `copilot-ladder-stack-20261216-1024`.
- Verified after commit: branch is correct; only pre-existing untracked `BRIEF.md` and `copilot.log` remain. No push or merge was performed.

## LADDER-RESTORE-20261216-1040: Restore recorded ngram-MTP upgrade

Branch: `copilot-ladder-restore-20261216-1040` (base `86710c7`)
TMPDIR: `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-ladder-restore-20261216-1040`

### Step 1: Inspect and restore

- Confirmed the branch and preserved the pre-existing untracked `BRIEF.md` and `copilot.log`.
- Compared commits `66988af` and `86710c7` and restored the exact recorded `ngram-mod-mtp-stack` factor row, including its changes-output gate, and the original plain-language/technical hint strings.
- Updated strict ladder row counts and output-changing ID expectations, and added coverage for defaults membership, hidden-by-default behavior, opt-in ladder rendering, recorded factor and plain-language text.
- The record-only separate stacked ladder row remains in place and has a test requiring its no-estimate fallback when no complete stacked run is supplied.
- No benchmark, engine, GPU, or model was run.

### Step 2: Focused verification and report

- Focused speed-ladder, engine-recommender API/CLI, hints, speed-evidence wording, wording, P24 lay, and live-ladder tests pass: **160 tests**.
- `git diff --check` passes. The separate no-estimate stacked row assertion remains unchanged.
- The first focused run exposed an assertion looking for the measured ratio in `why`; the restored historical hint places that number in `pros`. Corrected the test to check the original section, then reran the full focused set successfully.
- Full suite not run: this task forbids benchmark, engine, GPU, and model execution; the 164-file suite contains runtime-oriented tests beyond this change. Relevant ladder/recommender/hint/wording consumers were covered.
- Test log: `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-ladder-restore-20261216-1040/verify-ladder-restore-final-20261216-1040/focused-tests.log`
- All created test fixtures and logs remain under the requested TMPDIR; exact fixture paths are listed in `LADDER-RESTORE-20261216-1040.md`. No cleanup was performed.

Wrote `LADDER-RESTORE-20261216-1040.md`. Next: review the final diff and commit locally on this branch only.

### Step 3: Local checkpoint

- Commit `d5b5013` (`Restore recorded ngram-MTP ladder upgrade`) was created on `copilot-ladder-restore-20261216-1040` with the requested identity and co-author trailer.
- The commit contains the restored row and text, focused tests, report, and this progress log. No push or merge was performed.
- Pre-existing untracked `BRIEF.md` and `copilot.log` remain untouched. The external progress file is `/home/jin/saint-update2-20261210-1905/progress-multi-20261216-0711/copilot-ladder-restore-20261216-1040.md`.
