# Agent interface: `saint-tuner describe`

`saint-tuner describe` prints a JSON manifest that describes the whole
`saint-tuner` command line. It is meant for AI agents and other programs that
need to discover the tool's commands, flags, environment variables, outputs
and exit codes without parsing help text.

```sh
saint-tuner describe
saint-tuner describe | python3 -m json.tool
```

The manifest is a single JSON object. Its top-level field names are stable.
New fields may be added in later versions; existing fields keep their names
and meaning within a `schema_version`. A change that breaks an existing field
raises `schema_version`.

## Top-level fields

| Field | Type | Meaning |
|---|---|---|
| `schema_version` | integer | Manifest format version. `1` for this format. |
| `program` | string | Command name: `saint-tuner` (the alias `saint-observer` runs the same program). |
| `version` | string | Package version, the same value as `saint-tuner --version`. |
| `subcommands` | array | One entry per subcommand, generated from the argparse parsers, so it matches `--help`. |
| `environment` | array | Every environment variable the tool reads, plus `SAINT_ALERT_MESSAGE`, which the tool sets for the alert hook. |
| `files_written` | array | Every file the tool writes, with its path pattern and schema version. |
| `exit_codes` | array | Exit codes and their meanings, with the subcommands they apply to. |
| `engine_adapters` | array | The engine adapter (one generalized llama.cpp-compatible adapter in v0.2.0) with its settings and verification status, plus the engine recommender, engine catalog and adapters that cover engines beyond llama.cpp. |
| `safety` | string | The safety rule in one sentence: Saint changes no engine setting without your explicit approval each time; every change is logged and reversible. The observer, check and report never send inference requests; only apply does, and only after an explicit y. |

## `subcommands[]`

| Field | Type | Meaning |
|---|---|---|
| `name` | string | Subcommand name (`run`, `once`, `check`, `report`, `rotate-logs`, `apply`, `rollback`, `describe`). |
| `help` | string | One-line description, the same text as in `saint-tuner --help`. |
| `flags` | array | The subcommand's options. Empty when it has none. |

### `subcommands[].flags[]`

| Field | Type | Meaning |
|---|---|---|
| `name` | string | Option string, for example `--interval`. |
| `type` | string | `string`, `number`, `integer` or `boolean`. |
| `default` | any | Built-in default. `null` when there is none. Paths under the home directory are written with `$HOME`. |
| `required` | boolean | Whether the option must be given. |
| `help` | string | Help text, with defaults filled in. |

The standard `-h`/`--help` option and the top-level `--version` option are not
listed.

## `environment[]`

| Field | Type | Meaning |
|---|---|---|
| `name` | string | Variable name. |
| `default` | string | Default when unset, written with `$HOME` or `$XDG_CONFIG_HOME` where it depends on them. |
| `meaning` | string | What the variable controls. |

## `files_written[]`

| Field | Type | Meaning |
|---|---|---|
| `path_pattern` | string | Path pattern of the file, with placeholders such as `YYYY-MM-DD`. |
| `written_by` | string | Subcommand (or helper script) that writes it. |
| `schema_version` | integer or null | Schema version of the file's records, or `null` when the file has no schema version field. |
| `description` | string | What the file contains. |

## `exit_codes[]`

| Field | Type | Meaning |
|---|---|---|
| `code` | integer | Process exit code. |
| `subcommands` | array | Subcommands that can return this code. |
| `meaning` | string | What the code means. |

## `engine_adapters[]`

| Field | Type | Meaning |
|---|---|---|
| `id` | string | Adapter id: `llama-server-compatible`. |
| `name` | string | Display name. |
| `read_only` | boolean | `true` when nothing in the tool writes engine configuration through this adapter. `false` in v0.2.0, because `apply` and `rollback` can write one systemd user drop-in, each time after an explicit y. |
| `writes` | string | What is written through this adapter and when: only `apply` and `rollback`, after an explicit y. |
| `verification` | object | `{"status": ..., "date": ...}`. `status` is `pending live verification` until `saint-tuner check` has passed against a running server, then `Verified live` with an ISO `date` (`null` while pending). |
| `request_paths` | array | The only HTTP paths the observer and `check` request with the built-in defaults (all GET). |
| `skip_paths` | array | Built-in content-bearing paths that are never requested. Extra paths come from the adapter config. |
| `timing_source` | string | Default timing-line source: `file` (the default log file). Override with `log_source` (`journal` or `file:PATH`). |
| `description` | string | What the adapter reads. |
| `config` | object | How to configure it: `file` (default path), `file_flag`, `file_env`, `precedence` (flag, environment, adapter config file, built-in default) and `keys`, a list of `{name, default, meaning}` for every setting in the adapter config file. |

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Success. For `check`: every requirement passed. |
| 1 | `report` found no observer data for the date. |
| 2 | Usage error. For `apply` and `rollback` also: not approved (any answer but y, end of input, or no terminal); nothing was written. |
| 3 | `rotate-logs`: local logs are above the alert threshold (nothing deleted). |
| 4 | `check`: at least one requirement failed. |
| 5 | `apply`: the quality gate failed, or anything else failed after the first write, and the change was rolled back automatically. `rollback`: the drop-in was restored but a `systemctl` step failed, so restart the engine yourself. |
| 130 | `apply` or `rollback` interrupted: 130 for Ctrl-C, 128 plus the signal number for SIGHUP (129) and SIGTERM (143). `apply` rolled the change back first. |
| 6 | `apply` or `rollback` refused: apply is off, the engine is down or busy, the unit is not loaded or active, the baseline output is not repeatable, the file system did not prove a no-overwrite rename, or rollback could not rename the drop-in aside; no setting was changed. |

## The `check` subcommand

`saint-tuner check [--adapter-config PATH] [--backend URL] [--unit U] [--log-source journal|file:PATH] [--metrics-path PATH] [--extra-skip-path PATH] [--json]`
prints one line per requirement, in this order: `health`, `slots`, `metrics`,
`timing`, `skip_list`. Each line starts with `PASS` or `FAIL`, followed by OS
notes naming the detected OS, how Linux, Windows and macOS differ for the
check and why timing may warn or fail. With `--json`
it prints one object with `adapter`, `adapter_config` (file name or `null`), `backend`, `passed`, `requests` (the
paths it requested), `results` (a list of `{requirement, passed, detail}`), `os` and `os_notes`.
It makes only the GETs listed in the adapter's `request_paths` and, apart from appending one line to `check-log.jsonl` (see History below), changes
nothing. Exit 0 only if all five pass, otherwise 4.

Adapter settings follow the precedence flag, environment, adapter config file, built-in
default. Environment variables for them: `SAINT_ADAPTER_CONF`, `SAINT_BACKEND`,
`SAINT_UNIT`, `SAINT_LOG_SOURCE`, `SAINT_METRICS_PATH`, `SAINT_EXTRA_SKIP_PATHS`
and `SAINT_METRIC_MAP` (see the `environment` array and `engine_adapters[].config`).

## The `report` subcommand

`saint-tuner report --date YYYY-MM-DD [--data-dir DIR] [--profiles FILE] [--out-dir DIR]`
reads `observer-YYYY-MM-DD.jsonl` and writes a new Markdown and JSON report pair
(never overwriting existing files: a numeric suffix `-1`, `-2`, ... is appended).
The JSON object keeps its existing fields (`date`, `version`, `header`,
`regime_budget`, `request_stats`, `guard_flags`, `cliff_findings`, `mismatch`,
`data_quality`) and adds `os` and `os_notes`. The Markdown report adds a
`7. OS support notes` section with the same lines. Both name the detected OS,
explain per feature how Linux, Windows and macOS differ for reading observer
data and writing the report, and say why it may not work. When OS detection is
unknown, the notes include `Saint could not confirm support on this machine, so
it will not recommend this.` Windows and macOS notes are simulated only, not
tested on a real machine.

## The `apply` and `rollback` subcommands

`saint-tuner apply [adapter settings] [--timeout S]` proposes exactly one setting,
`LLAMA_MOE_CACHE_DIRECT_IO=1`, and applies it only after an explicit y typed on
the terminal (`/dev/tty`). Nothing else is applied or recommended, and the MoE
expert cache size is never changed. Approval comes only from the controlling terminal (`/dev/tty`), never from stdin, a flag, an
environment variable or a config key; without a terminal the command exits 2 with nothing written. A program
that drives a terminal can type y, so run apply only where you hold the terminal.

Order of operations:

1. Refused (exit 6, nothing written, no request sent) unless the adapter config
   file has `apply = enabled`, health answers 200, the unit is loaded (and active
   for `apply_restart = saint`) and no slot is busy.
2. Eligibility from the engine's own log line (`N GiB of mmap'd host experts, M
   GiB of memory available, direct I/O off`): no line (expert cache not
   configured), direct I/O already on, or a ratio under 1.40 prints `no change
   proposed` and exits 0.
3. The exact diff and `Apply? [y/N]`. Anything but y: exit 2, nothing written,
   no inference request sent.
4. Baseline: the fixed greedy gate prompt (`src/saint_observer/gate_prompt.py`,
   `POST /completion`, `n_predict` 64, temperature 0, `top_k` 1, seed 1234,
   `cache_prompt` false) twice; the two token-id hashes must match, else exit 6.
5. Proof, then writes. First the file system of the drop-in directory must prove that it can rename
   without overwriting: Saint creates fresh probe files there (`saint-direct-io.conf.staged-<id>`, `.spare-<id>`, `.ready-<id>`;
   none ends in `.conf`, so systemd ignores them) and checks that a rename onto an existing file is refused and
   a rename to a free name works. If not, apply is refused (exit 6) with no setting changed, and the probe files
   that were left are named in the message. Then, in this order: the rollback file
   `$SAINT_STATE_DIR/rollback-<UTC>-<unit>.json` (default
   `$XDG_STATE_HOME/saint-inference-tuner/apply/`), a line in
   `$SAINT_STATE_DIR/apply-log.jsonl`, then the drop-in goes live by renaming the staged file onto
   `$XDG_CONFIG_HOME/systemd/user/<unit>.d/saint-direct-io.conf` (`[Service]` and
   `Environment=LLAMA_MOE_CACHE_DIRECT_IO=1` only). A prior same-named drop-in is
   renamed to `.replaced-<UTC>` first. Leftover probe files, all inert (none ends in `.conf`, so systemd
   ignores them) and named in the output:
   - a successful apply leaves the empty `.spare-<id>`;
   - an apply whose go-live rename fails (and is rolled back automatically) leaves `.ready-<id>`, which holds the
     staged drop-in text, and the empty `.spare-<id>`;
   - a successful rollback leaves `.ready-<id>-rollback` and `.spare-<id>-rollback` from its own proof.
   `apply_restart = process` writes no drop-in.
6. Restart: `user` prints `systemctl --user daemon-reload && systemctl --user restart <unit>`
   and waits for Enter; `saint` runs exactly those two commands; `process` asks
   you to restart the engine with the setting.
7. Quality gate: health 200 (the `health` requirement of `check`), the log line
   must read `direct I/O on (LLAMA_MOE_CACHE_DIRECT_IO)`, and the gate prompt
   twice must give the baseline hash both times. Success exits 0; any failure
   prints a loud report on stderr, rolls back automatically and exits 5.

The only commands apply and rollback run are `systemctl --user show`,
`daemon-reload` and `restart` on the declared unit. Only hashes of the output are
kept.

`saint-tuner rollback [adapter settings] [--id ID] [--timeout S]` undoes the
latest applied change (or `--id`). It shows the reverse diff and asks y/N on
`/dev/tty`, renames the drop-in to `saint-direct-io.conf.rolled-back-<UTC>`
(kept; systemd ignores it), rewrites any prior same-named drop-in from the
rollback file and, for `apply_restart = saint`, runs daemon-reload and restarts
the unit if it is running. Nothing is deleted.

Apply log events (one JSON object per line, `schema` 1, fields `ts`, `id`,
`event`): `approved`, `written`, `restarted`, `gate`, `verified`, `failed`, `rolled_back`.
`gate` carries `verdict` (`pass` or `fail`) and `phase` (`apply` or `rollback`).

History: `apply-log.jsonl` records every quality-gate verdict, and each `check` run appends one JSON line
(`schema`, `ts`, `adapter`, `results`, `exit_code`) to `check-log.jsonl` in the same state directory; both files are
append-only: nothing in them is ever overwritten, truncated or deleted.

Other behavior of `apply` and `rollback`: Ctrl-C, SIGTERM or SIGHUP after the first write rolls the change back
and exits 130 or 128 plus the signal number; a lock (`apply.lock`) makes a second run refuse; files are renamed
with `renameat2` and `RENAME_NOREPLACE` and never over another file; only the exact answer `y` approves, after
discarding input typed before the prompt starts being drawn; the prompt warns about an EnvironmentFile, a later-sorting drop-in or ExecStart that
could override the setting, including a variable listed in `UnsetEnvironment=`; a rollback whose `systemctl` step fails exits 5.
A rollback first runs the same file system proof before it renames the drop-in aside; if the proof fails it
refuses (exit 6, no file changed) and says how to undo the change by hand. If the proof passed but the rename
aside, or writing the prior drop-in back, fails, rollback also refuses with exit 6 and the same by-hand steps
instead of a raw error. The by-hand steps are `mv -n` commands: move the applied drop-in to a fresh name,
`<path>.rolled-back-by-hand-<UTC>-<apply id>` (with -1, -2 and so on if that name is taken, so a second by-hand undo gets its own name), and, when a prior drop-in existed, move it back from `<path>.replaced-<UTC>`
(`prior.moved_to` in the rollback file), then restart the engine. A refusal because the drop-in
changed while the question was open ends with "No setting was changed (at most the empty lock file apply.lock
was created)." A terminal hangup (SIGHUP) exits 129 after the rollback has run.

Input typed before the prompt is drawn is discarded before the prompt appears. On Linux and macOS that is the
terminal driver call on the terminal the answer is read from. Windows has no terminal flush on a file handle, so
Saint removes the key presses queued at the front of the console input buffer it opened and stops at the first
record that is not a key press; that is best effort and Saint does not claim the buffer is empty. When the Windows
drain cannot be built or cannot read the buffer, Saint falls back to the bounded C runtime key poll and says which
mechanism ran. Windows and macOS are covered by simulated consoles only; Linux is the platform the tests actually
run on. `saint-tuner os` prints this under the `typed_ahead_clear` line for the detected OS.

## Safety

Saint changes no engine setting without your explicit approval each time; every change is logged and reversible. The observer, `check` and `report` never reconfigure
or restart the engine and never send inference requests to it; the observer
and `check` read only the engine's read-only HTTP endpoints (`GET /health`,
`GET /slots`, `GET /metrics`) and local OS and log sources. Content-bearing
endpoints are on each adapter's skip list and the observer never requests
them. Only `apply` sends inference (its fixed gate prompt to `/completion`),
and only after an explicit y.
`describe` itself only prints the manifest; it reads no engine or OS state
and writes no files.
