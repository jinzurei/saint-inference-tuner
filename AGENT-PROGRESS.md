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
