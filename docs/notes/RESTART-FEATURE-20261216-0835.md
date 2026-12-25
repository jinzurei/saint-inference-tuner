# Approved CLI draft-length restarts

The existing restart manager could restart a server handle that Saint started, but the `restart-manager` CLI only reported its rules. It had no command path to start an owned server and approve a draft-length change.

## CLI path

The default remains report-only:

```text
saint-tuner restart-manager
```

For an explicitly managed server, provide a model, an unused loopback port other than 8080, the initial draft length, and a new run-directory path:

```text
saint-tuner restart-manager --manage --approve-start \
  --model /path/to/model.gguf --port 18190 --draft-length 4 \
  --run-dir /path/to/new-restart-run
```

Managed mode is supported only when Linux `/proc` ownership checks are confirmed. It starts `llama-server` bound to `127.0.0.1`; it does not use systemd or llm-swap-proxy. Enter `restart N` between bursts to request a new `--spec-draft-n-max` value. Saint displays the from/to command and asks for explicit approval before stopping and starting its owned process. Enter `quit` and confirm to stop that process. Logs and the append-only journal remain in the run directory.

The selected port is checked for availability before starting. Occupied ports and port 8080 are refused, so the command does not probe an existing server. A new, nonexistent `--run-dir` is required. If the interactive input stream closes unexpectedly, Saint leaves the started server running and prints the journal path; use the interactive quit flow to stop it cleanly.

This is a full llama-server restart, not a hot reload; model loading time remains part of the restart. The implementation uses only the model path explicitly supplied by the user. No model server was started as part of this change.

## Verification

- `tests/test_restart_manager.py`: 8 tests passed.
- `tests/test_restart_manager_cli.py`: 13 tests passed.
- `tests/test_cli.py`: 25 tests passed.
- `git diff --check` passed.
- `pytest` is not installed in the current Python environment; the unittest modules were run directly.

All test temporary directories and journals were retained under:
`/home/jin/saint-update2-20261210-1905/tmpdir-copilot-restart-feature-20261216-0835/`.
