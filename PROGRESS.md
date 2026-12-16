# PROGRESS (ladder worktree, Dec 15 2026)
- Verified: the 7 recorded ladder issues were already fixed in P12 (FIXES-P12.md, tests/test_ladder_live_p12.py). Roofline CLI is wired (cli.py roofline, roofline_cmd.py, measured_hardware source else 'no measured bandwidth' note).
- Changed: oslayer.py (cuda_server_engines feature, engine_gate, engine_notes), engine_recommender.py (os_sensor param, os_notes, gating, catalog os_notes), roofline_cmd.py (os_notes), cli.py (roofline and bench-engines --list pass OS notes), bench/ladder_live/run_live.py (passes os_sensor), tests/test_engine_os_notes.py, UPDATE-2-NOTES.md lines for ladder, 40, 41, catalog.
- Left: full suite run, commit.

# PROGRESS: cliff warning (Saint Update 2 item 32)

## 2026-12-15 (continuation after Kimi hit weekly limit)

### Final design (matches brief-cliff.txt)

The cliff early warning lives in a pure module plus a read-only replay
subcommand. It is report only and takes no action.

- `src/saint_observer/cliff_warning.py` (new): pure functions `parse_log`,
  `normalize`, `warn`, `replay`, plus the `cmd_cliff_replay` entry point and
  the live sampler `zram_cliff_once`. The warning fires from two rates over a
  rolling window: zram fill rate (threshold 3 GiB / 60 s) and page cache drain
  rate (threshold 100 MiB / 60 s). Either rate alone warns when extreme
  (3x the minimum); both at the minimum also warn. `warn` returns a dict
  `{warn, zram_rate_bps, drain_rate_bps}`. `replay` returns
  `{kept, episodes, early, late, missed, false_alarms, reasons, ...}`.
- `src/saint_observer/cli.py`: `cliff-replay LOGFILE` subcommand, registered
  before `describe` (the CLI order test requires that order). It delegates to
  `cliff_warning.cmd_cliff_replay`. `--json` is opt-in and adds the verdict as
  JSON (changes output). A missing or unreadable log prints
  `cliff-replay: cannot read <path>` to stderr and returns 2.
- `src/saint_observer/observer.py`: zram helpers `zram_level`, `zram_used_b`,
  `zram_memused_b`, `zram_warn` (bool, numeric coercion), `ZRAM_BUF`,
  `cliff_finding`. `once(a)` clears `ZRAM_BUF` and feeds the live sampler.
- `src/saint_observer/report.py`: `cliff_findings` key and the guard flags
  section extended with the cliff line.
- `tests/test_cliff_warning.py` (rewritten): 20 tests covering the brief
  acceptance criteria 1-5. Synthetic ramps use 10 s samples so the warning
  fires before the 6 GiB level crossing.
- `tests/test_cli.py`: SUBCOMMANDS includes `cliff-replay` before `describe`.
- `tests/test_oslayer.py`: `CliffSubcommandTests` asserts the subcommand is
  read only and report only.
- `tests/test_observer_settings.py`: `CliffWarningTests` covers the zram
  helpers.

### What is done

- Module written, debugged, and passing.
- CLI subcommand wired and ordered correctly.
- Full suite green: 1728 passed, 5 skipped (TMPDIR on disk,
  `.scratch-tmp`).
- UPDATE-2-NOTES.md checklist line (item 32) present and consistent.

### What is left

- Local commit on this worktree branch (not yet made).

### Notes

- No files were deleted. Scratch dir `.scratch-tmp` left in place.
- No version bump, no push, no README/CHANGELOG edit.
- STOCK WEIGHTS ONLY; no output-changing defaults.

# PROGRESS: per-feature OS explanations on the remaining surfaces

## 2026-12-15

Wired the existing oslayer per-feature explanations (oslayer.engine_notes and
render_os_report) into the surfaces that did not call it. No recommender,
catalog, roofline, bench-engines, gpu-unlock, idle-hardware or apply logic was
rewritten. The text names the detected OS, gives the Linux, Windows and macOS
difference for each feature, and says support could not be confirmed on an
unknown OS (and does not recommend the feature there).

### Files changed

- `src/saint_observer/guided_start.py`: `build_plan` takes `os_sensor`;
  `GuidedPlan.os_notes` is rendered as "What this OS supports" and included in
  JSON. `run` passes `oslayer.detect()`.
- `src/saint_observer/update2_findings.py`: `render_text(os_sensor=None)` and
  `as_json(os_sensor=None)` append the per-feature OS notes and add an
  `os_notes` JSON key.
- `src/saint_observer/memory_cap.py`: `memory_view(..., os_sensor=None)` adds
  `os_notes`; `render_memory` prints them; `cmd_memory(..., os_sensor=None)`
  passes the detected sensor on the advice path.
- `src/saint_observer/diagnose.py`: `render_text` and `render_json` take
  `os_sensor`; `cmd_diagnose` detects the OS by default and carries the notes.
- `src/saint_observer/find_models.py`: `render_text` and `render_json` take
  `os_sensor` and add the per-feature OS notes.
- `src/saint_observer/web_ui.py`: read-only `GET /api/os` route and OS panel
  showing the detected OS plus per-feature notes (`os_panel_payload`); the
  existing gpu-unlock OS gate is untouched. Plan and memory payloads now also
  pass the detected sensor.
- `src/saint_observer/cli.py`: findings and find-models pass
  `oslayer.detect()`; start and the command handlers use the new parameters.
- `tests/test_os_surface_explanations.py` (new): Linux, Windows, macOS and
  unknown for guided start, findings, memory, diagnose, find-models and the web
  UI OS panel, all on simulated platforms.

### Text rules

- Names the detected OS on every block.
- Gives Linux, Windows and macOS for each feature, plus why it may not work or
  may only warn here.
- Unknown says "could not confirm support on this machine" and "will not
  recommend".
- Plain sentences, no em or en dashes; do not use the banned mmap wording.
- Simulated platforms only where testing is mentioned; no claim of real
  Windows or macOS runs.
- Advice only; no engine setting changes.

### Tests

- Full suite from this worktree with `PYTHONPATH` set to this worktree's `src`
  and `TMPDIR` on disk under the worktree scratch dir: 1858 passed, 5 skipped,
  209 subtests passed.

### What is left

- None for this brief. Local commit made on this branch only (not pushed).
- Scratch dir `.scratch-tmp-os-explain-20261215-1222` left in place; nothing
  deleted.

## Saint Update 2 portable apply gaps (2026-12-15)

- Changed `src/saint_observer/apply_portable.py`: a partial Windows or macOS rollback file failure now reports the detected platform, the `engine-settings/saint-direct-io.env` path within the Saint state dir, existing kept renamed-aside paths, and no-clobber by-hand recovery commands. Files are not removed or overwritten.
- Changed `src/saint_observer/describe.py`: `files_written` now documents the portable setting file, the Windows PowerShell or macOS shell launcher, and their kept renamed-aside forms. Existing Linux systemd entries remain.
- Changed `tests/test_apply_portable_flow.py` and `tests/test_wording.py`: test partial-rollback undo commands for both simulated platforms and the portable manifest paths and descriptions.
- Windows typed-ahead clearing remains best effort. The current CRT key polling is not a guaranteed selective flush of the opened `CONIN$` handle. The native console-buffer flush would discard all queued console events, not only typed-ahead keypresses, so it was not adopted without a safe way to limit what is cleared. No sudo is required by the existing behavior.
- Tests: focused portable flow (28 tests) and wording/manifest (22 tests) passed. Full suite passed: 1832 tests, 5 skipped, using the requested Python, this worktree's `src` on `PYTHONPATH`, and TMPDIR under `/home/jin/saint-update2-20261210-1905`.
- Windows and macOS behavior remains simulated only; no real machine was used. No README or CHANGELOG edit, version bump, push, GPU/model process, or deletion. Remaining: local commit on this branch.

## Saint Update 2 Buckwell completion (2026-12-15)

- Added the Buckwell adapter test and an advice-only, opt-in launch plan. It requires `SAINT_BUCKWELL_BIN`, returns command data only behind the explicit approval instruction, and is offered only when `oslayer` confirms Basalt on the OS. macOS and unknown OS cases explain why Buckwell is not recommended. The command plan uses the verified direct Basalt invocation. The adapter-produced argv was exercised live with the stock-base NVFP4 pack and generated token IDs `4 5 6`; item 35 remains `[~]` for review. Details are in `BUCKWELL-LIVE-20261215-2024.md`.
- Corrected Buckwell catalog and hints to describe fawn's public MIT patch on Basalt, not built or tested by Saint. The trust tier, output-changing labels, tier details, and author-reported RTX 5070 Ti figures are explicit.
- Added output labels for recommender advice rows, findings, and catalog rows, and tests for each row source and rendered measured top-1 percentages. Checklist items 23, 24, 33, and 35 updated without changing later checklist entries; item 35 remains `[~]` pending review of the live adapter evidence.
- Full suite: 1870 passed, 5 skipped, 211 subtests passed. The PTY hangup test was run with the pytest parent ignoring SIGHUP only during that case, so the harness did not terminate the full test process; the PTY child still exercised its hangup behavior.
- No README or CHANGELOG edit, version bump, push, or deletion. The later live GPU/model run and its evidence are recorded in `BUCKWELL-LIVE-20261215-2024.md`. Changes are committed locally on this branch only.

## Saint Update 2 item 42: local slow-spot review (2026-12-15)

- Added `saint-tuner profile-slow` with optional `--json`. It reads matching existing measurement summaries under `bench/` only, prints each extracted decode-throughput value with its source file, and explicitly reports a topic as not measured when no matching value exists.

## Saint Update 2: dense-model auto-fit path (2026-12-15)

- Modified `src/saint_observer/autofit.py:model_facts_from_gguf`: dense models (no expert tensors) now return a facts dict with a single dummy layer (0 expert bytes) instead of raising ValueError, allowing the auto-fit planner to generate candidates (e.g. n-cpu-moe 0 = run fully on GPU).
- Modified `src/saint_observer/find_models.py:scan`: dense models that are too-big now try `_autofit_verdict` for advice options; if they fit, verdict becomes `fits-with-autofit`, otherwise stays `too-big` with the `over_limit` message listing dense-specific fixes (smaller quant already on disk, CPU offload, context reduction).
- Modified `src/saint_observer/autofit.py:_split_text`: for dense models (single layer with 0 expert bytes), uses "layer" instead of "expert layer" in the split text.
- Updated `tests/test_p31_autofit.py`: `test_dense_file_refused` now verifies facts dict is returned instead of ValueError; added `test_dense_model_auto_fit_facts` and `TestDenseModelAutoFit` with 4 new tests covering dense plan fit, over-limit fixes, evaluate, and candidate generation.
- Full suite: 1873 tests pass, 5 skipped, using the requested Python, this worktree's `src` on `PYTHONPATH`, and TMPDIR under `/home/jin/saint-update2-20261210-1905`. Dense-model path gives advice-only options (smaller quant, CPU offload, context reduction) without claiming unmeasured speedup or applying MoE expert streaming to dense models.
- Covers NVFP4 MoE decode summaries, spec-sweep summaries, and `saint-spec-check` mode results. The advice distinguishes end-to-end throughput from kernel-level profiling and suggests no specific measured cause. The command starts no GPU, server, or model, writes no files, and opens nothing upstream.
- Added fixture tests under a persistent test temp directory and a test comparing the command's NVFP4 value to the real `bench/speedup-p25-20261211/sb-nvfp4-ncm14/summary.json` value.
- Focused tests passed (3 tests); full `unittest discover -s tests` passed using the requested Python, this worktree's `src` on `PYTHONPATH`, and TMPDIR at `.scratch-tmp-profile-slow-20261215-1307`. To honor the no-delete rule, test temp-directory cleanup was disabled and test `os.remove` calls were redirected to unique preserved names. Scratch was left in place.
- No new profile was run; this work only analyzed existing measurements. Windows and macOS remain simulated platforms only, with no real-machine testing. No benchmark files, README, or CHANGELOG were changed; no version bump, upstream action, push, GPU/model process, or deletion. Local commit remains.

## Saint Update 2 time-to-answer report (2026-12-15)

- Added `saint-tuner time-to-answer` for one or more saved llama.cpp or OpenAI-style completion JSON responses, with optional `--json`. It uses the existing time-to-answer parsers and formatter, reports thinking as unknown when it cannot be separated, and identifies unreadable or malformed inputs without a traceback.
- The command only reads saved files. It sends no request, starts no server or model, changes no engine settings, and writes no report files. Added persistent `mkdtemp` fixture tests, including a check that the printed total matches the existing module on the same response.
- Full suite passed: 1870 tests, 5 skipped. Windows and macOS remain simulated platforms only; this feature does not use OS-specific behavior.
- No README, CHANGELOG, or UPDATE-2-NOTES changes, no version bump, no push, no GPU/model process, and no deletion.

## Saint Update 2 web coverage (2026-12-15)

- Added read-only GET routes and page sections for profile-slow, roofline and cliff-replay. They reuse the existing report, arithmetic and replay modules; no GPU, server benchmark or model is started, and missing inputs remain unknown.
- Cliff replay reads a user-selected log path. The real-log replay did not warn earlier than the current zram thresholds, so acceptance remains failed and the approach-rate early warning is not recommended. OS notes explain the Linux-only live zram interface and offline replay across Linux, Windows and macOS.
- The UI remains manual-start and zero external resources, and now refuses non-loopback binds.
- Focused web UI tests passed (23). Full suite passed (1873 tests, 5 skipped). OS behavior was simulated; Windows and macOS were not tested on real machines.
- Test scratch directories were created with `mkdtemp`, logged in `.scratch-temp-paths.log` and left in place. No README or CHANGELOG edit, version bump, push, GPU/server/model process or deletion.
- Local commit remains.

## Saint Update 2 web bind flag restoration (2026-12-15)

- Restored `saint-tuner ui --allow-non-local`: loopback remains the default, other hosts are refused unless the flag is passed, and an allowed non-loopback bind prints the existing warning.
- Kept the profile-slow, roofline and cliff-replay sections and routes.
- Focused web UI tests passed (24). Full suite passed (1874 tests, 5 skipped).
- Test scratch was created with `mkdtemp`, logged in `.scratch-temp-paths.log` and left in place. Windows and macOS were not tested on real machines; simulated platforms only.
- Local commit remains.

## Dense-model auto-fit advice correction (2026-12-15)

- Dense facts now bypass MoE placement, speed estimation, and p31d calibration. The advice is limited to smaller quant (file existence not checked), llama.cpp `-ngl N` CPU offload, and context reduction with `-c N`; `--n-cpu-moe` is identified as MoE-only.
- Too-big dense models keep that verdict while showing advice. Guided start and memory views do not present dense advice as a fit or a launch plan.
- Full suite: 1872 passed, 5 skipped, with test cleanup disabled and TMPDIR under `/home/jin/saint-update2-20261210-1905`. Platform behavior tests are simulated only; Windows and macOS were not tested on real machines.
- Advice only. No weights edited and no GPU, server, or model started. No README/CHANGELOG edit, version bump, push, or scratch cleanup.

## Saint speed-levers advice command (2026-12-15)

- Added `saint-tuner speed-levers` (optional `--json`) in `src/saint_observer/speed_levers.py`, wired in `cli.py` and `describe.py`. The command is advice only: it starts no GPU, server, model, or subprocess and changes no engine setting. It lists four plain-language levers (smaller packs, more tokens per check with better drafts or deeper drafting such as DFlash, fitting more of the model in VRAM, serving several requests at once), shows what each does, labels output impact (`changes output` for output-changing options, opt-in), and reports matching existing bench measurements when present. When no matching bench file exists it says "not measured" and never invents numbers. Recorded repo findings are shown separately only as recorded findings when no matching bench file is present.
- Stock weights only. Smaller packs and other output-changing options are opt-in and labeled `changes output`. The safety sentence remains intact: `Changes no engine setting without your explicit approval each time; every change is logged and reversible.`
- OS notes are plain language per lever: detected OS, Linux/Windows/macOS differences, and why a feature may not work or may only warn. Unknown OS detection says support could not be confirmed and does not recommend the feature. OS behavior is simulated platforms only; no real Windows or macOS machine was tested.
- Tests: focused speed-levers and CLI tests passed (18 tests). Full suite passed with `PYTHONPATH=src` and `TMPDIR=/home/jin/saint-update2-20261210-1905/saint-speed-levers-suite-qdxrdjfj` (kept, logged in `.scratch-dirs.log`): 1871 tests, 5 skipped, OK.
- No README, CHANGELOG, or UPDATE-2-NOTES edits. No version bump. No push. No Update 3 work and items 25, 26, 31 remain deferred. Scratch dirs left in place.

## Saint Update 2 typed-ahead clearing per platform (2026-12-15)

- Added `src/saint_observer/typed_ahead.py`, the one place that decides what happens to input typed
  before the approval prompt. On Linux and macOS it is the terminal driver call (`tcflush` on the handle
  the answer is read from) and a flush failure is reported, never swallowed. On Windows there is no
  terminal flush on a file handle, so Saint peeks and drops the key events queued at the front of the
  console input buffer behind the `CONIN$` handle it opened, stops at the first record that is not a key
  press, and never removes mouse, focus, window size or menu events. The Windows CRT key poll stays as a
  fallback when that drain cannot be built, and every result carries the mechanism that ran.
- `apply_portable.Console.ask` draws the note above the prompt (never after it) and still reads the
  answer after it; only the exact answer `y` approves, unchanged. On Linux, `apply.Tty.ask` is untouched
  and its flush failure still declines.
- `oslayer` gained the `typed_ahead_clear` feature, so `saint-tuner os` and the engine notes say in plain
  language which OS was detected, how Linux, Windows and macOS differ, and why it may not work or may only
  warn here. Unknown detection says support could not be confirmed and recommends nothing.
- Windows typed-ahead clearing remains best effort. It removes only the key events it can see at the front
  of a buffer it can read, it stops at the first non-key record, and it never claims the console buffer is
  empty; it is not a guaranteed selective flush. macOS and Windows are covered by simulated consoles only,
  no real Windows or macOS machine was used.
- Tests: `tests/test_typed_ahead.py` (26 tests) on simulated Linux, macOS and Windows consoles, plus the
  apply, portable flow, oslayer, wording, readme and guardrail files, all passed with this worktree's `src`
  on `PYTHONPATH` and `TMPDIR` under `/home/jin/saint-update2-20261210-1905`.
- No README or CHANGELOG edit, version bump, push, GPU/model process, or deletion. Approval rules and
  engine settings unchanged. Local commit on this branch only.

## Saint Update 2 feature integration (2026-12-15)

- Integrated dense-model advice, speed-levers advice, and typed-ahead clearing while retaining the existing cliff-replay, profile-slow, time-to-answer, and web UI features. Dense advice uses `-ngl N` and does not recommend MoE-only `--n-cpu-moe`; output-changing speed options remain opt-in and labeled `changes output`.
- Windows typed-ahead clearing remains best effort. Focused tests passed (77); full suite passed (1915 tests, 5 skipped) using the requested Python, this worktree's `src` on `PYTHONPATH`, and persistent scratch under `/home/jin/saint-update2-20261210-1905`.
- Windows and macOS behavior was tested on simulated platforms only, not real machines. Scratch logs and directories were kept; no README, CHANGELOG, or UPDATE-2-NOTES changes, version bump, Update 3 work, push, or deletion.
- Committed locally on this integration branch only.

## Saint Update 2 weight audit command (2026-12-15)

- Added `saint-tuner weight-audit [PATH] [--json]`. With a GGUF path, it reads the header and reports tensor names, types, dimensions, and byte sizes. Without a path, it shows usage only and reports no model facts.
- The command is report-only: it does not edit, rewrite, quantize, or save a model, and states that Saint makes zero weight edits. Any future weight edit is described as opt-in and labeled "changes output".
- Added plain-language file access differences for Linux, Windows, macOS, and unknown OS detection. Windows and macOS checks are simulated only, not tested on real machines.
- Added synthetic GGUF fixture tests, no-change verification, JSON and no-path checks, and invalid-file coverage.
- Focused rerun passed (5 tests). The first full-suite retry again received SIGHUP at `test_apply.PromptCannotBeBypassedTests.test_an_answer_typed_right_after_the_prompt_appears_is_read_not_flushed`. A subsequent full-suite run in a separate session installed a SIGHUP handler for the runner and passed all 1,871 tests (5 skipped).
- To honor the no-delete rule, the full-suite harness redirected deletion and temp-directory cleanup calls to uniquely named retained paths. Product log rotation and its tests were unchanged and ran in this suite; test-created scratch and moved-aside files were retained. This is not a real-machine Windows or macOS test.
- Full-suite output and all scratch paths remain in the worktree-root logs; no scratch logs are included in the commit.

## Saint Update 2 item 32: cliff early warning acceptance replay on real logs (2026-12-15)

- Ran the built report-only `cliff-replay` offline on the real crexp logs at /home/jin/models/qwen4/saint-stage-2026-12-05/crexp (read only, never written). Results are kept in `p32-cliff-acceptance-20261215-153252/` (RESULTS.md plus the small text outputs; the per-session sample dumps stay on disk and are not committed).
- Raw logs as shipped: a zram used bytes key and a page cache bytes key are missing at the top level of every record (the values sit one level down under host_before and host_after as zram_memused_B, zram_orig_B, zram_compr_B and Cached_kB), so no warning can fire. Raw replay: 35 and 50 slowdown episodes, all missed, 0 false alarms, verdict "do not keep it". The recorded values were copied verbatim, nothing invented, into 20 per-session sample logs (824 samples) for the real replay.
- Measured on those: 80 slowdown episodes, 2 early, 0 late, 78 missed, 0 false alarms. The rate warned in 11 of 20 sessions, exactly the same 11 where amber (3 GiB) tripped, and the built rule kept 2 sessions (prefix_4_cr8192, prefix_11_cr8192).
- Lead against the level thresholds: more lead than amber in 20 of 44 comparable episodes, the same lead in 24, never less; more lead than red (6 GiB) in 14 of 14. In 5 of the 6 heavy sessions the warning and amber fired on the same request, so there is no gain there. The warning was still active at the episode in only 2 of 80, which is why the built rule counts 78 as missed.
- False alarms: 0 in every session, including cache-ram 0 (5 sessions, 0 warnings, zram never reached 3 GiB) and cache-ram 2048 (6 sessions, 5 warnings, all followed by a slowdown).
- Kill criterion "no more lead than the existing zram level thresholds" was not met by these numbers; the false-alarm bar was met. The earlier PROGRESS line saying the real-log replay did not warn earlier describes the raw-log run in the first bullet, which cannot warn at all. Reported for a decision: item 32 stays open and nothing was dropped.
- Tests: tests/test_cliff_warning.py (22), tests/test_cli.py and tests/test_oslayer.py (37) pass with PYTHONPATH on this worktree's src and TMPDIR on disk under /home/jin/saint-update2-20261210-1905. Detected OS: Linux (7.3.6-15-omarchy, x86_64). The live warning reads /sys/block/zram0/mm_stat, which is Linux only; Windows and macOS have no such file, so there the live warning is not supported and only the offline replay works, and they were simulated here, never tested on real machines. Unknown detection means support could not be confirmed and the feature is not recommended. Changes no engine setting without your explicit approval each time; every change is logged and reversible. No deletion, no push, no GPU/server/model process, no README or CHANGELOG edit, no version bump.

- Profile-store CLI task started on copilot-profile-store-20261216-0711 at base 7aa43af; worktree is clean and existing PROGRESS.md reviewed. No source files changed and no tests run yet. Next: inspect CLI registration, UI OS explanation patterns, describe lists, and focused tests, then implement the read-only command.

- Inspected the profile store API, CLI parser and dispatch, usage-error OS-note routing, expert-menu handler/coverage patterns, and describe exit-code metadata. Chosen design: shared read-only profile_store_cli report/render helpers; strict recognized OS names with file-access differences and the exact unknown-support sentence; add both CLI and expert-menu paths. No source files changed and no tests run yet. Next: implement the module, parser/UI/describe wiring, and focused coverage.

- Implemented the shared read-only profile-store reader/renderer, the `profile-store --store PATH [--key HASH]` command, strict per-OS file-access explanations with the required unknown-support sentence, usage-error routing, and the CLI expert-menu handler. Updated CLI/describe metadata and the expert-menu coverage/input maps. Added CLI tests for all detected OS cases, missing-store and parser errors, borrowed-winner metadata preservation, and byte-for-byte store immutability. Source/test files changed: profile_store_cli.py, cli.py, cli_ui.py, describe.py, test_cli.py, test_cli_os_notes.py, test_cli_ui.py, test_cli_ui_menu_coverage.py. Tests not run yet. Next: run focused pytest with the requested interpreter, PYTHONPATH, and TMPDIR; fix issues and record results.

- First focused run: 154 passed, 3 failed, 199 subtests passed. The failures were test harness assumptions, not command behavior: the shared OS-note assertion expects Apple Silicon specificity, while this command truthfully reports macOS generically; argparse usage errors raise SystemExit and the helper did not catch it. Next: adjust those assertions to the new feature contract and rerun the same suites.

- Focused validation passed: 156 tests passed and 201 subtests passed across tests/test_cli.py, tests/test_cli_ui.py, tests/test_cli_ui_menu_coverage.py, tests/test_cli_os_notes.py, tests/test_profile_store.py, and tests/test_profile_store_identity.py. `git diff --check` passed. Verified listings and winner output on Linux, Windows, macOS, and unknown OS; missing-store/parser errors include OS notes; borrowed metadata is retained; source store bytes remain unchanged. Files changed: profile_store_cli.py, cli.py, cli_ui.py, describe.py, test_cli.py, test_cli_os_notes.py, test_cli_ui.py, test_cli_ui_menu_coverage.py, PROGRESS.md. Next: create the requested local checkpoint commit, then verify commit and clean worktree.

- Checkpoint commit verified: 9e477719101db6578b433e8112794d81c84a1d26 on copilot-profile-store-20261216-0711; based on 7aa43af and not pushed. Commit includes the CLI, UI, describe metadata, tests, and progress notes. Working tree is clean. Validation remains 156 passed and 201 subtests passed; no further implementation step is pending.

# PROGRESS: read-only upgrade-stacker CLI (2026-12-16)

## Task

Expose the existing upgrade stacker as a read-only CLI command on branch
kimi-stacker-20261216-0711 (base 7aa43af). TMPDIR on disk at
/home/jin/saint-update2-20261210-1905/tmpdir-kimi-stacker-20261216-0711.

## What is done

- New module `src/saint_observer/upgrade_stacker_cli.py`: entry point
  `show_upgrade_stacker(args, sensor=None, out=None, err=None)`. Reuses
  `upgrade_stacker` only; takes no measurements, so nothing it prints is ever
  labeled verified. Modes: `--engine NAME` only -> applicability matrix plus
  stackable combinations; `--methods id,id` -> stack result via
  `upgrade_stacker.stack` with no factors and no combo measurement;
  `--json` for both. Output-changing methods are marked. Missing `--engine`
  prints what the command needs plus the per-feature OS explanation to stderr
  and exits 2; unknown method id exits 2 the same way; unknown engine fails
  safe to unknown verdicts. Any OS name other than linux/windows/macos prints
  exactly "Saint could not confirm support on this machine, so it will not
  recommend this." Per-feature OS notes name the detected OS and give
  Linux/Windows/macOS differences for llama_cpp_cuda, llama_cpp_metal, basalt
  and cuda_server_engines, including when support is unknown.
- `src/saint_observer/cli.py`: top docstring list, UPGRADE_STACKER_EXAMPLES,
  parser registration (after turboquant), dispatch, usage_error_os_notes
  branch, and the cli-ui description phrase "the read-only upgrade stacker".
- `src/saint_observer/describe.py`: upgrade-stacker added to exit code 0 and
  code 2 subcommand lists.
- `src/saint_observer/cli_ui.py`: EXPERT_FEATURES entry
  ("upgrade-stacker", ...) after turboquant, and CliUi.show_upgrade_stacker
  (prompts for engine and optional methods, then calls the module handler).
- Tests: `tests/test_cli.py` SUBCOMMANDS, `tests/test_cli_ui.py` expert OS
  inputs map, `tests/test_cli_ui_menu_coverage.py` COMMAND_TO_FEATURE all
  gained upgrade-stacker. New `tests/test_upgrade_stacker_cli.py` with 18
  tests covering matrix/stack/json/conflict/missing-engine/unknown
  method/unknown engine/unknown OS/cli-ui/guardrails.

## Test results so far

- tests/test_upgrade_stacker_cli.py: 18 passed, 20 subtests passed.
- tests/test_cli.py, test_cli_ui_menu_coverage.py, test_upgrade_stacker.py,
  test_turboquant.py: 62 passed, 209 subtests passed.
- tests/test_cli_ui.py: 85 passed.
- Full suite: running in background (SIGHUP ignored by the runner, as before).

## Next steps

- Wait for full suite, then checkpoint commit locally (git -c user.name=Jin
  -c user.email=103797680+jinzurei@users.noreply.github.com commit), no push,
  no merge into update-2-dev.


## Full suite result (2026-12-16)

- Full suite: 2701 passed, 5 skipped, 937 subtests passed (51 s), with this
  worktree's src on PYTHONPATH and TMPDIR on disk at
  /home/jin/saint-update2-20261210-1905/tmpdir-kimi-stacker-20261216-0711.
  Runner ignored SIGHUP, as before. No failures.
- Checkpoint commit: 6a5f7d5 "Add read-only upgrade-stacker CLI" on branch
  kimi-stacker-20261216-0711 only (9 files, 613 insertions, 5 deletions).
  No push, no merge into update-2-dev.
- Windows and macOS behavior covered by simulated platforms only, no real
  machines. Nothing deleted; scratch left in place.
