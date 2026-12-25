# Buckwell reproducible matched-comparison menu option

Branch: `copilot-buckwell-repro-20261216-1038`

The expert-menu matched comparison now asks whether to request reproducible mode for both launches. The prompt defaults to no; yes passes `--reproducible` into the plan builder, while no or a blank answer omits it from both the one-shot argv and resident `--serve` argv. The default comparison behavior is unchanged.

The plan explains that reproducible mode can fix adaptive expert-placement decisions so greedy requests replay the same text, with the tradeoff that it may be slower because it gives up measured-cost adaptation. It includes a technical detail and retains the detected OS plus Linux, Windows, and macOS support notes; an unknown OS prints `Saint could not confirm support on this machine, so it will not recommend this.`

The menu remains advice-only (`run=False`), does not pass `--run`, and does not start Basalt. Path identity remains `not-claimed-identical`; no identity claim is made. Stock weights remain the default. No Basalt process was run or model loaded.

## Validation

- Passed: 152 tests across `tests/test_cli_ui.py`, `tests/test_cli_ui_menu_coverage.py`, `tests/test_buckwell_cli.py`, `tests/test_buckwell_engine_path.py`, and `tests/test_buckwell_adapter.py`.
- Test basetemps retained:
  - `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-buckwell-repro-20261216-1038/pytest-basetemp-buckwell-repro-20261216-1038-01`
  - `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-buckwell-repro-20261216-1038/pytest-basetemp-buckwell-repro-20261216-1038-02`
- Logs retained outside the basetemps:
  - `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-buckwell-repro-20261216-1038/pytest-buckwell-repro-20261216-1038-01.log`
  - `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-buckwell-repro-20261216-1038/pytest-buckwell-repro-20261216-1038-02.log`
- Local commit: `62ad77c` (`Add reproducible choice to Buckwell menu plan`); not pushed or merged.
