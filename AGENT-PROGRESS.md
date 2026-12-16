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
