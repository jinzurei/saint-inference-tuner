# Hardware casual pass: persisted view and the does-not-fit path

Scope: Saint Update 2 quality. Local AI for everyone, no matter the
hardware; simple by default, expert settings easy to reach. No GPU work,
no package installs, no Update 3 items. Stock weights only; nothing
output-changing is recommended by default.

## What I checked

- `CASUAL-EXPERT-20261215-2239.md` and `ROADMAP-GAP-20261215-2239.md`.
- The web UI page and its view switch in `src/saint_observer/web_ui.py`:
  the simple/expert choice was only held in the DOM (`data-view`), so a
  reload always returned to simple.
- The guided plan in `src/saint_observer/guided_start.py` and the
  auto-fit planner in `src/saint_observer/autofit.py` for the
  weak-hardware path. A too-big model did produce an auto-fit action,
  but the concrete ways out (smaller quant, lower context, raise the
  memory setting) lived only in the action's `expert` field, which the
  simple view hides. A casual user saw a title and a generic
  description, not a recommendation: a dead end in the simple view.
- The CPU-only wording: the planner's over-the-limit message names
  "this card", which is wrong on a PC without a usable GPU.
- Per-feature OS explanations in `src/saint_observer/oslayer.py`:
  unchanged. An unknown OS still prints "Saint could not confirm
  support on this machine, so it will not recommend this." (covered by
  the existing unknown-OS tests).

## What changed

1. The view choice is persisted in the browser, not on the server. The
   page stores `saint-view` in `localStorage` when the user picks a
   view, reads it back on load, and falls back to the simple default
   when nothing valid is stored or when browser storage is unavailable
   (private mode and similar; the read and write are wrapped so a
   storage failure never breaks the page). No server route was added,
   no file is written and nothing is deleted; settings still require
   their existing explicit confirmation.
2. The guided plan now attaches a `plain` field to the auto-fit action
   whenever the model does not fit, built only from the planner's
   existing advice: the over-the-limit message plus its fixes, or the
   dense-model advice lines. No new claims and no speed figures. On a
   PC without a usable GPU the message says "this PC" instead of
   "this card". The web UI renders `plain` in both views (outside the
   `expert-only` block), and the CLI's default, non-expert output
   prints it under "what to try:". When a fitting layout exists, no
   `plain` field is added and output is unchanged.
3. Focused tests:
   - `tests/test_web_ui.py`: the page persists the view in
     `localStorage` with the simple default; the page renders `plain`
     advice outside the expert-only block; `/api/plan` passes `plain`
     through as JSON.
   - `tests/test_guided_start.py`: a too-big model on a small GPU shows
     the plain ways out in the default CLI output (and the expert
     numbers stay in expert mode); a CPU-only PC gets "this PC" wording;
     a dense too-big model gets the plain dense advice; a fitting model
     has no `plain` field.
   - Existing OS tests (unknown OS, per-feature notes) still pass
     untouched.

## Validation

- Focused and surrounding suites, with `PYTHONPATH` pointing at this
  worktree's `src`, the requested Python and `TMPDIR`:
  `tests/test_guided_start.py`, `tests/test_web_ui.py`,
  `tests/test_p31_end_to_end.py`, `tests/test_p31_guided_start.py`,
  `tests/test_p31_autofit.py`, `tests/test_p20_cli.py`,
  `tests/test_oslayer.py`: 107 passed.
- One intermediate run also included `tests/test_cli.py` before I
  rechecked it against the no-cleanup rule; that file uses
  `tempfile.TemporaryDirectory`, whose cleanup deletes its own scratch.
  No project file and nothing derived from measurements was touched or
  deleted. The clean focused run above excludes it.
- The full suite was NOT run: at least 12 test files under `tests/`
  call `tempfile.TemporaryDirectory` cleanup or `os.remove`/
  `shutil.rmtree`, so running the whole suite would delete files and
  violates the absolute delete-nothing rule.

## What still needs a real browser or a real Windows or Mac machine

- The persistence and the switch were verified by reading the served
  page and its tests, not by clicking in a real browser. A real browser
  should confirm: the choice survives a reload, private-mode storage
  failures leave the page on the simple default, and the responsive
  layout of the two header buttons still looks right.
- No Windows or macOS machine was tested. The per-feature OS notes and
  the unknown-OS wording are unchanged and covered by simulated-sensor
  tests only; a real Windows or Mac run should confirm the detected OS
  line and the notes read correctly there.
- No GPU workload, tuning change, or speed measurement was performed;
  no speedup is claimed.
