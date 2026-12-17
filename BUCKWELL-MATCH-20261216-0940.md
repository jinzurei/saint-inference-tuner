# Buckwell matched comparison plan

Branch: `copilot-buckwell-match-20261216-0940`

## Change

Added `saint-tuner buckwell --matched-plan` as a read-only plan mode, mutually exclusive with `--run`. Without this flag, Buckwell retains its existing advice-only behavior.

The matched plan requires explicit prompt token IDs and `--max-new`. It builds:

- The one-shot command argv, including the same prompt IDs and max-new.
- The resident `--serve` launch argv and a `GEN` request containing those same prompt IDs and max-new.
- A `reproducible_requested` boolean that reflects whether `--reproducible` was requested; when requested, the flag appears in both launch argv values.

Shared sampling options are represented in both the one-shot command and resident GEN request. Matched mode rejects one-shot-only `--stop-eos` and `--eos-ids` settings rather than presenting them as matched. The plan explicitly keeps path identity as `not-claimed-identical`; matching these request inputs and optionally enabling reproducibility does not establish output identity.

## Evidence and safety

The recorded prior one-shot run requested 24 tokens, while the resident request sent `GEN 8`; neither used `--reproducible`. Those outputs therefore were not a controlled identity comparison. This feature builds matched requests for future manual comparison only.

No Basalt command was executed, no model was loaded, and the 34G model path was not accessed. Matched mode cannot be combined with `--run`.

## Validation

- Focused tests: 49 passed (`test_buckwell_engine_path.py`, `test_buckwell_cli.py`, `test_buckwell_adapter.py`).
- `saint-tuner buckwell --help` displays the new option.
- `git diff --check` passed.
- Local commit: `3a20c92` (`Add read-only matched Buckwell comparison plan`), on the requested branch only; not pushed or merged.

Retained pytest basetemps:

- `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-buckwell-match-20261216-0940/pytest-buckwell-match-20261216-0940-01`
- `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-buckwell-match-20261216-0940/pytest-buckwell-match-20261216-0940-02`

Retained logs, outside the basetemp directories:

- `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-buckwell-match-20261216-0940/pytest-buckwell-match-20261216-0940-01.log`
- `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-buckwell-match-20261216-0940/pytest-buckwell-match-20261216-0940-02.log`
