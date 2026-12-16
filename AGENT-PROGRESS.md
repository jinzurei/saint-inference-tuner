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
