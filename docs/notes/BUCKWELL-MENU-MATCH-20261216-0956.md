# Buckwell expert-menu matched comparison plan

Branch: `copilot-buckwell-menu-match-20261216-0956`

The Buckwell expert-menu entry now asks whether to show the matched one-shot/resident comparison plan. Answering yes requires explicit prompt token IDs and an explicit `max_new` within the same supported range as the CLI. The menu passes those inputs to the existing read-only renderer, which prints both plans using the matched prompt and generation limit. It retains `not-claimed-identical` path identity.

The menu remains advice-only: its render args always set `run=False`, and it never passes `--run` or starts Basalt. Tests verify the plan output and required inputs; ordinary advice mode remains covered.

## Validation and retained artifacts

- `tests/test_cli_ui.py tests/test_cli_ui_menu_coverage.py`: 97 passed, 141 subtests passed.
- `git diff --check`: passed.
- Pytest basetemp retained at `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-buckwell-menu-match-20261216-0956/pytest-buckwell-menu-match-20261216-0956-01`.
- Test log retained outside basetemp at `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-buckwell-menu-match-20261216-0956/pytest-buckwell-menu-match-20261216-0956-01.log`.

No Basalt command was executed, no model was loaded, and no production service or GPU configuration was changed. README.md was not changed. Pre-existing untracked `BRIEF.md` and `copilot.log` were left untouched.

Locally committed as `75c0015` (`Add matched Buckwell plan to expert menu`) on this branch; not pushed or merged.
