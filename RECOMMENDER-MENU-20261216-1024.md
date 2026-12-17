# Engine recommender and speed ladder menu

The expert-menu recommender now gives the plain-language explanation first,
including what may help and the pros and cons for each shown ladder row. The
technical ladder table and details appear only after a yes answer. OS notes
state which OS Saint detected and compare Linux, Windows, and macOS support;
unknown OS detection includes the exact required no-recommendation sentence.

## Recorded results

The menu optionally accepts a caller-supplied JSON file with any of these
fields:

```json
{
  "measured_current": {"prompt_tps": 12, "decode_tps": 34},
  "upgrades": [{"id": "example", "title": "Example upgrade",
                "factor_decode": [1.0, 1.2, 1.4], "basis": "cost model"}],
  "priors": {"llama.cpp": {"prompt_tps": 12, "decode_tps": 34,
                           "basis": "prior from similar hardware"}}
}
```

Each field is optional. Invalid JSON, unreadable/missing files, and invalid
data produce a clear error and stop the recommendation without changing
anything. Recorded numbers are passed to the existing recommender and ladder.

## Safety and output behavior

This feature is advice only: it starts, installs, switches, or changes nothing.
Stock weights remain the default. Rows that change output stay hidden unless
the existing explicit inclusion option is used, and are labeled `changes
output` when shown. The lay summary distinguishes an unproven output identity
from an unchanged output.

Technical detail includes measured/estimated figures, their basis, memory-fit
checks, restarts, and the existing timing-plan text. The menu does not run that
plan. No hardware controls or settings are changed.

## Verification

- Focused recommender menu tests: 11 passed.
- `tests/test_speed_ladder.py`: 48 passed.
- `tests/test_engine_recommender.py`: 32 passed.
- `tests/test_cli_ui.py tests/test_cli_ui_menu_coverage.py`: 104 passed,
  139 unittest subtests passed.
- Python compilation and `git diff --check` passed.
- Test output went to the terminal; no test log file was created. Temporary
  directories currently present under
  `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-recommender-menu-20261216-1024`:
  `pytest-recommender-focused-20261216-1026`,
  `pytest-recommender-focused-20261216-1028`,
  `pytest-recommender-focused-20261216-1031`,
  `pytest-recommender-ui-20261216-1027`,
  `pytest-recommender-ui-20261216-1029`,
  `pytest-recommender-ui-20261216-1033`,
  `saint-tests-3effatjj`, `saint-tests-m6mhc83l`, and
  `saint-tests-_g6qyyn5`. Each test run used a separate fresh `--basetemp`;
  test output was streamed to the terminal, with no test log file.

There is no `saint-tuner engine-recommender` CLI command on this branch, so no
duplicate command was added. Changes remain local to this branch.
