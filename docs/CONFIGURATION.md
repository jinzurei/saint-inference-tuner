# Configuration reference

Back to the [README](../README.md). Related pages: [How it works](HOW_IT_WORKS.md), [Safety](SAFETY.md), [Privacy](PRIVACY.md).

A note on defaults: a few built-in defaults (the systemd unit name, the log file path and one helper script name) come from the author's own setup and carry that setup's name. They are only defaults. Set `SAINT_UNIT`, `SAINT_LOG_SOURCE` or the adapter config file to your own values, and Saint works with whatever model your llama.cpp-compatible server runs.

## Install

The package uses a `src/` layout and installs with any PEP 517 build front
end:

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install .
saint-tuner --help
```

No dependencies are required beyond Python >= 3.9. If you prefer not to
install, run it in place from the repo checkout:

```sh
PYTHONPATH=src python3 -m saint_observer.cli once
```

Note: the profiles example (`profiles/profiles.example.json`) and the log
archiver (`bin/archive-qwen4-log.sh`) are not installed into the wheel; they
are used from the repo checkout.

## Engines

v0.2.0 ships one generalized adapter for llama.cpp-compatible servers, plus the engine recommender, engine catalog and adapters that cover other engines. Its
built-in defaults are llama.cpp `llama-server`. Whatever can differ between
servers is a setting, not code: the server URL, the systemd unit, the health,
slots and metrics paths (the metrics path may carry a query string), the
metric-name map, where timing lines come from (a log file or the journal, read
only), the timing-line format, and extra paths that are never requested.
Coverage therefore depends on the server: a server that writes timing lines to
the journal instead of a file, or that serves generated text on additional
endpoints, needs the matching settings, and `saint-tuner check` tells you
whether they work.

Settings come from, highest first: a command-line flag, an environment
variable, the local adapter config file, the built-in default.

### Adapter config file

An optional INI file, read from `--adapter-config PATH`, else
`SAINT_ADAPTER_CONF`, else
`~/.config/saint-inference-tuner/adapter.conf` (`$XDG_CONFIG_HOME` is honored).
A missing default file is ignored; a missing explicit file or a malformed file
is an error. Keep a per-server file outside the repo and select it with
`--adapter-config`. The `[adapter]` keys, all optional:

| Key | Default | Meaning |
|---|---|---|
| `backend` | `http://127.0.0.1:18080` | Server base URL (flag `--backend`, env `SAINT_BACKEND`). |
| `unit` | `qwen4.service` | systemd user unit to watch (flag `--unit`, env `SAINT_UNIT`). |
| `health_path` | `/health` | Health GET. |
| `slots_path` | `/slots` | Slots GET; only counters and flags are kept. |
| `metrics_path` | `/metrics` | Metrics GET, query string allowed (flag `--metrics-path`, env `SAINT_METRICS_PATH`). |
| `extra_skip_paths` | none | Comma-separated paths that are never requested, added to the built-in skip list (flag `--extra-skip-path`, repeatable; env `SAINT_EXTRA_SKIP_PATHS`). Lists from every source are joined. |
| `log_source` | the default log file | `journal` or `file:PATH` (flag `--log-source`, env `SAINT_LOG_SOURCE`). |
| `timing_pattern` | none | Extra regular expression for timing lines, with named groups from `prompt_n`, `prompt_ms`, `prompt_tps`, `decode_n`, `decode_ms`, `decode_tps`, `total_ms`, `total_n`. |
| `timing_builtin` | `true` | Also use the built-in llama.cpp timing-line formats. |
| `required_metrics` | `requests_processing, prompt_tokens_total, tokens_predicted_total` | Recorded metric names that `check` expects (empty means none). |
| `apply` | `disabled` | `enabled` lets `saint-tuner apply` run (it still asks y/N every time). Config file only; no flag or environment variable can turn it on. |
| `apply_restart` | `user` | `user`: apply prints the restart command and waits for you. `saint`: apply runs `systemctl --user daemon-reload` and `restart <unit>` after your y, only on an active unit. `process`: no systemd unit; apply writes no drop-in and asks you to restart the engine with the setting. |

An optional `[metric_map]` section adds lines of the form
`raw name or prefix* = recorded name or *` to the default `llamacpp:* = *`.
A local JSON file (`SAINT_METRIC_MAP`, else
`~/.config/saint-inference-tuner/metric-map.json`, shape
`{"<raw name or prefix*>": "<recorded name or *>"}`) overrides both. The
observer and `check` use the same adapter, so `check` tests what the observer
does. Example for a server that logs to the journal and exposes its metrics with a
query string:

```ini
[adapter]
unit = my-server.service
metrics_path = /metrics?format=prometheus
extra_skip_paths = /status
log_source = journal
timing_builtin = false
timing_pattern = request prompt (?P<prompt_n>\d+) .* total (?P<total_ms>[0-9.]+) ms

[metric_map]
myserver:* = myserver_*
```

## Usage

The console entry point is `saint-tuner` (or
`PYTHONPATH=src python3 -m saint_observer.cli`). It has eight subcommands:
`run`, `once`, `check`, `report`, `rotate-logs`, `apply`, `rollback` and `describe`. `saint-tuner --help`
lists them, `saint-tuner --version` prints the program name and version, and
`saint-tuner <command> --help` shows a command's flags, defaults and examples.

```
saint-tuner run [--interval S] [--duration S] [--gpu]
    Poll loop. Appends records to ./data/observer-YYYY-MM-DD.jsonl.
    --interval S   OS sampling interval in seconds (default 5)
    --duration S   stop after S seconds (default 0 = run until stopped)
    --gpu          also query nvidia-smi, but only while the engine unit is active
    --adapter-config PATH, --backend URL, --unit U, --log-source journal|file:PATH,
    --metrics-path PATH, --extra-skip-path PATH   adapter settings (see Engines)
    Stop with Ctrl-C / SIGTERM (writes a note record).

saint-tuner once
    Take one sample of everything and print it to stdout. Changes nothing.

saint-tuner check [adapter settings as for run] [--json]
    Probe a running server against the adapter contract. Prints one PASS or FAIL
    line per requirement (health, slots, metrics, timing, skip_list). Read-only
    GETs only, the same ones the observer makes; never an inference request. Each run
    appends one line to `check-log.jsonl` in the state directory.
    Exit 0 if all pass, 4 if any fails. Example:
      saint-tuner check --backend http://127.0.0.1:18080

saint-tuner report --date YYYY-MM-DD [--data-dir data] [--profiles P] [--out-dir reports]
    Build the daily Markdown + JSON report for one day's JSONL.
    --date        required
    --data-dir    directory with observer-YYYY-MM-DD.jsonl (default data)
    --profiles    profiles file (default profiles/profiles.example.json)
    --out-dir     report output directory (default reports)

saint-tuner apply [adapter settings as for run] [--timeout S]
    Propose the one evidence-backed setting and apply it only after your y on the
    terminal (see SAFETY.md). Off unless the adapter config file says
    apply = enabled. Exit 0 applied and verified, or "no change proposed"; 2 not
    approved (nothing written); 5 failed and rolled back; 6 refused (no setting changed).

saint-tuner rollback [adapter settings as for run] [--id ID] [--timeout S]
    Undo an applied change after your y. Renames the drop-in aside; deletes nothing.
```

The observer is started by hand. It is not a systemd unit, is not enabled at
boot, and installs no timer.

### Environment variables

- `SAINT_DATA_DIR`: override the `./data` output directory.
- `SAINT_TAIL_STATE_FILE`: where the file log tailer saves its read offset between runs (default
  `logtail-state.json` in the data directory). With no saved offset, the first run starts at the end of the log.
- `SAINT_BACKEND`: engine URL (default `http://127.0.0.1:18080`).
- `SAINT_ADAPTER_CONF`: path of the local adapter config file (see Engines).
- `SAINT_UNIT`: the engine's systemd user unit to watch (default
  `qwen4.service`).
- `SAINT_LOG_SOURCE`: where timing lines come from, `journal` or
  `file:PATH` (default: the log file named by `QWEN4_LOG_FILE`).
- `SAINT_METRICS_PATH`, `SAINT_EXTRA_SKIP_PATHS`, `SAINT_METRIC_MAP`: the
  metrics path, extra never-requested paths and the metric-name map override
  (see Engines).
- `QWEN4_LOG_FILE`: the llama-server `--log-file` path (default
  `$HOME/models/qwen4/logs/qwen4.llama.log`).
- `SAINT_SESSIONS_DIR`: directory of per-session marker files used for the
  `session_source` label (default `$HOME/.local/state/llm-swap/sessions`; a
  missing directory gives `none`).
- `SAINT_SESSION_LABELS`: optional local file that maps raw session names to
  the label recorded in `session_source` (default
  `$XDG_CONFIG_HOME/saint-inference-tuner/session-labels.conf`, i.e.
  `~/.config/saint-inference-tuner/session-labels.conf`). See
  [Session labels](HOW_IT_WORKS.md#session-labels).
- `SAINT_LAB_LOCK_FILE`: path of a lock file whose existence sets the `lab`
  flag to 1. Unset by default, so `lab` is 0.
- `SAINT_STATE_DIR`: where apply, rollback and check keep their state, including `apply-log.jsonl` and `check-log.jsonl` (default
  `$XDG_STATE_HOME/saint-inference-tuner/apply`, which is `~/.local/state/saint-inference-tuner/apply` when `XDG_STATE_HOME` is unset).

## Log rotation

`saint-tuner rotate-logs` gzips and archives the `.prev` log files that
`bin/archive-qwen4-log.sh` renames away from the live log before each
llama-server start. It follows the never-delete archive policy: compress,
copy to a configured archive directory, sha256-verify the archive copy, and
only then (and only with `--remove-verified`, off by default) treat the
removal of the local copies as a move. If no archive target is reachable the
files are held locally and retried next run; above 512 MiB of local logs
(configurable) it prints an alert and exits 3, and deletes nothing. The opt-in can also be set in a local config file or with `SAINT_REMOVE_VERIFIED=1` (see `docs/LOG_ROTATION.md`). No archive
directory is a default. Manual start only; no timer or service. Details:
[LOG_ROTATION.md](LOG_ROTATION.md).

## For AI agents

`saint-tuner describe` prints a JSON manifest (`schema_version` 1) that is the
machine-readable contract for this tool: the program name and version, every
subcommand with its flags (name, type, default, required, help text), every
environment variable the tool reads, every file the tool writes, the exit
codes and their meanings, and the installed engine adapters. The manifest
field names are stable and documented in
[`AGENT_INTERFACE.md`](AGENT_INTERFACE.md).
