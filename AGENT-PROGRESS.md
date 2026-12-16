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
