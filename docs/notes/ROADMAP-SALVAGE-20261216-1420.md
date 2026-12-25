# Roadmap salvage: additions from the cut-off audit 17693fb

Branch: `kimi-roadmap-salvage-20261216-1420` (starts at `update-2-dev` 88ed17b).
Source reviewed read-only: commit `17693fb` on `copilot-roadmap-audit-20261216-1047`
("WIP: roadmap audit cut off, NOT reviewed-good"). Nothing was checked out,
cherry-picked or merged; additions are re-applied by hand.

Diff reviewed: `git diff 88ed17b 17693fb`: 19 files, 612 insertions,
438 deletions. Each hunk is classified below as KEEP (addition worth
keeping), DROP (removal or behavior change), or SUPPORTS-REMOVAL (test
change that only exists to support a removal).

## Classification by file

### src/saint_observer/ternary_kernel.py: KEEP (with one hardening change)

- `TERNARY_KERNEL_LAY` why/pros/cons/technical dict: **KEEP** (pure
  addition of plain-words + technical explanation).
- `cmd_ternary_kernel` prints Why it helps / Pros / Cons / Technical
  details / "Kernel status: packed Python reference self-check only; no
  native kernel is integrated into an inference engine.": **KEEP** (pure
  addition; satisfies the "explain why it helps + technical detail"
  requirement and distinguishes the packed Python check from a native
  kernel).
- `os_explanation`: gate `detected_os_phrase` to known OS names and
  append an unconfirmed-support line for unknown OS: **KEEP** (hardening;
  for `os` values outside linux/windows/macos it now uses the shared
  `oslayer.UNKNOWN_PHRASE` instead of falling through to "Saint detected
  Linux."; behavior for the three known OSes and for `unknown` is
  unchanged). Uses the shared helper, per the project rule.

### src/saint_observer/bandwidth_runtime.py: KEEP

- `BANDWIDTH_RUNTIME_LAY` dict and the four "Why it helps / Pros / Cons /
  Technical details" lines at the top of `render_text`: **KEEP** (pure
  addition of report-only explanation to the synthetic two-scheme
  self-check). The cons sentence is reworded from the audit's "an engine
  speedup" to "any real engine gain" because the existing
  `test_bandwidth_runtime.py` asserts the word "speedup" never appears;
  the existing test is left untouched.

### src/saint_observer/cold_stream.py: KEEP

- `COLD_STREAM_LAY` dict, four explanation lines in `render_text`, and
  `data["explanation"]` in `render_json`: **KEEP** (pure addition).

### src/saint_observer/turboquant.py: KEEP

- `TURBOQUANT_LAY` dict, `"explanation"` key in `build_report`, and the
  four explanation lines in `render_text`: **KEEP** (pure addition to a
  read-only report; the existing "changes output and stays opt-in"
  labeling stays).

### src/saint_observer/launch_snippets.py: KEEP

- `LAUNCH_SNIPPETS_LAY` dict and the four explanation lines appended in
  `os_explanation` (before the unknown-OS insert): **KEEP** (pure
  addition; copy-only behavior unchanged).

### src/saint_observer/cold_expert_tuner.py: KEEP

- `COLD_EXPERT_TECHNICAL` string, "Why it helps" line and "Technical
  details" line in `render_text`: **KEEP** (pure addition; the existing
  `pros:` / `cons:` / `who:` lines are kept verbatim).

### src/saint_observer/bandwidth_pool.py: KEEP (adapted)

- `BANDWIDTH_POOL_TECHNICAL` and the "Why it helps" + "Technical details"
  lines in `render_text`: **KEEP**.
- The audit also lowercased-turned-capitalized the existing `pros:` /
  `cons:` lines to `Pros:` / `Cons:`. **DROP that part of the hunk**: it
  rewrites existing output. The existing lowercase lines are kept exactly
  as they are at 88ed17b; only the new lines are added.

### src/saint_observer/prefix_snapshot.py: KEEP

- `SNAPSHOT_WHY`, `SNAPSHOT_TECHNICAL`, and the four explanation lines at
  the top of `render_describe_text`: **KEEP** (pure addition to the
  report-only describe path; reuses `PREFIX_SNAPSHOT_LAY` pros/cons).

### src/saint_observer/weight_tune.py: KEEP additions only

- `why` / `pros` / `cons` / `technical` keys in `build_report` and the
  four "Why it helps / ..." lines in `render_text`: **KEEP** (pure
  addition to the report).
- The rewrite of the module into `build_proposal`, the `tune_weights`
  no-write guard, removal of the audited output-writing implementation,
  the `--output` disable, and the `os` import replacing `pathlib`:
  **DROP** (removal/behavior change; Jin keeps the opt-in audited output
  edit and the apply flow at 88ed17b).

### src/saint_observer/gpu_unlock.py: DROP everything

- `try_power_limit` / `try_sm_clock` turned into always-false stubs:
  **DROP** (removal of behavior).
- All WARNING_BANNER / GPU_UNLOCK_LAY / component-render / fallback /
  main_flow rewordings that replace the apply/undo description with
  copy-only wording, and the `sudo` removal in `plan()` apply/rollback
  command strings: **DROP** (behavior/wording change tied to the removal;
  Jin fixed gpu-unlock as advice-only prints-commands at 88ed17b already,
  and this branch must not change gpu-unlock in either direction).

### src/saint_observer/cli_ui.py: DROP (all hunks)

- Removal of `_gpu_can_touch_hardware`, `_gpu_try_power`,
  `_gpu_try_clock`, the `changed` list, the whole undo block, and the
  yes/no rewordings to "Print a ... suggestion": **DROP** (removal of the
  apply/undo flow).
- `GPU_WARNING_PLAIN` and safety-net rewordings: **DROP** (describe the
  removed flow; the 88ed17b wording stays).
- `EXPERT_FEATURES` weight-tune menu label change to "report only":
  **DROP** (the 88ed17b label "opt-in, audited output edit" matches the
  kept behavior).
- `show_gpu_unlock` why/pros/cons/technical writes: **DROP**; they
  describe the removed copy-only-command behavior ("A yes below prints an
  nvidia-smi command") and would be false at 88ed17b, where gpu-unlock's
  advice-only print-only contract is already in place and must not change.
- `show_weight_tune` prompt/output rewrite: **DROP** (supports the
  removal of `tune_weights`).

### src/saint_observer/cli.py: DROP (all hunks)

- weight-tune and gpu-unlock argparse help/description rewordings:
  **DROP** (they document the removed behavior; 88ed17b help text stays).

### tests/test_ternary_kernel.py: KEEP

- Added assertion lines inside two existing tests (Why it helps / Pros /
  Cons / Technical details / kernel-status lines): **KEEP** (they only
  assert the new output; no assertion was removed).

### tests/test_snapshot_restore_proof.py: KEEP, re-indented

- New `test_snapshot_describe_explains_benefits_and_recurrent_limit`:
  **KEEP** the test, but **fix the syntax break**: at 17693fb it was
  inserted inside the body of `test_every_simulated_os`, splitting that
  test in half and leaving dangling indented lines. It is re-added as a
  separate method; `test_every_simulated_os` is untouched.

### tests/test_weight_tune.py: KEEP one, DROP the rest

- New `test_explanation_names_os_and_uses_shared_unknown_phrase`:
  **KEEP** (supports the added report explanation fields).
- `_scratch` log-path change away from `.weight-tune-scratch.log`:
  **DROP** (test-infra churn from the audit branch; 88ed17b helper stays).
- All other hunks (replacing the write tests with proposal/no-write-guard
  tests, deleting `test_approved_edit_preserves_source_and_records_all_hashes`,
  `test_existing_output_path_is_refused_without_modification`,
  `test_exact_y_cli_answer_writes_new_output`,
  `test_existing_audit_path_is_refused_before_output_creation`, etc.):
  **SUPPORTS-REMOVAL, DROP**: the existing tests are kept verbatim; no
  test is removed or renamed.

### tests/test_gpu_unlock.py: DROP (all hunks)

- `test_change_helpers_never_call_injected_mutators` asserts the stub
  behavior: **SUPPORTS-REMOVAL, DROP**.
- Rewritten assertions in existing tests (fallback wording, non-sudo
  plan commands): **SUPPORTS-REMOVAL, DROP**; existing assertions stay.

### tests/test_cli_ui.py: DROP (all hunks)

- Every hunk re-points existing assertions at the removed copy-only flow:
  **SUPPORTS-REMOVAL, DROP**; existing tests stay verbatim.

### AGENT-PROGRESS.md / ROADMAP-AUDIT-20261216-1047.md: DROP

- Progress note and audit doc from the cut-off branch: **DROP** (this
  branch writes its own progress and this salvage report instead).

## Resulting change set (additions only)

Modified, additions only: `ternary_kernel.py`, `bandwidth_runtime.py`,
`cold_stream.py`, `turboquant.py`, `launch_snippets.py`,
`cold_expert_tuner.py`, `bandwidth_pool.py`, `prefix_snapshot.py`,
`weight_tune.py`; tests `test_ternary_kernel.py`,
`test_snapshot_restore_proof.py`, `test_weight_tune.py`.

Nothing at 88ed17b is removed or renamed: no function, no menu flow, no
apply/undo/rollback path, no command, no test. gpu-unlock and cli_ui are
untouched.
