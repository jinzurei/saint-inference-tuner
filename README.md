<p align="center"><picture><source media="(prefers-reduced-motion: reduce)" srcset="assets/saint-banner-still.png"><img src="assets/saint-banner-960-25fps.gif" alt="Pixel-art banner: a glowing winged angel with a halo stands with wings spread over a dark landscape, holding the raised hand of a small figure beside it." width="100%"></picture></p>

# Saint: automatic regime-aware tuning layer for local inference

> Saint watches how your machine and your engine behave while your models run, recognizes which workload regime they're in, and changes settings only when it can prove the change keeps quality intact.

To our knowledge, Saint is the first automatic, regime-aware, quality-gated tuning layer for local inference (as of December 2026).

![Paired bar chart of decode speed in tokens per second, mmap versus direct I/O, for memory-capped runs, in three panels, one per quant (Q4_K_M, Q6_K, Q3_K_S). Each pair of bars is one cgroup memory limit: Q4_K_M at 6, 7.5, 8, 8.5 and 9 GiB; Q6_K at 6, 8, 9 and 10 GiB; Q3_K_S at 7.5, 8 and 8.5 GiB. The gray mmap bar (direct I/O forced off) is between 1.08 and 4.30 tokens per second and the blue direct I/O bar is between 5.08 and 13.66; in every pair the direct I/O bar is higher.](figures/top-decode-bars.png)

*Decode speed on the author's machine under memory limits, direct I/O vs mmap forced off. Saint checks whether your engine's log shows the measured regime and, with your approval, applies it and checks that output is unchanged.*

**Status:** v0.1 ships the observer and one approval-gated setting (`saint-tuner apply`). Saint changes no engine setting without your explicit approval each time; every change is logged and reversible. The trust ladder: observer, then approval-gated apply of one evidence-backed setting (both in v0.1), then advisor, then controller.

Package / repo slug: `saint-inference-tuner`. Command: `saint-tuner` (the command `saint-observer` is kept as an alias).

## What it is

Saint is a manual-start observer for a local llama.cpp
`llama-server` (or a compatible server) run as a systemd user unit; the default
unit name is `qwen4.service`, set `SAINT_UNIT` to use another. The observer watches the engine and the OS and writes
structured records; it never restarts or reconfigures the engine, never sends inference requests,
and never sits in the request path. Its findings are not recommendations.

One command changes something: `saint-tuner apply` proposes exactly one setting,
`LLAMA_MOE_CACHE_DIRECT_IO=1` (direct I/O reads for the MoE expert cache), and only where the
engine's own log shows the case the measured data covers. It shows the exact diff, applies the
change only after you type y on the terminal, checks that the output stayed identical, and rolls
back on any failure. Saint changes no engine setting without your explicit approval each time; every change is logged and reversible (`saint-tuner rollback`). See "Apply and rollback" below.

The later tiers of the trust ladder (a recommend-only advisor and an opt-in
auto-switch controller) are not part of this release.

The code is Python standard library only, with no third-party runtime
dependencies.

![Architecture diagram with three layers. Engines (llama.cpp llama-server and llama.cpp-family servers) are at the top. Saint's engine-neutral core is in the middle: adapters, regime classification, profiles and reports. OS telemetry (/proc, /sys, cgroup, PSI, nvidia-smi) is at the bottom. Adapters read the engines over the 127.0.0.1 API and logs, the observer reads the OS, and outputs are written to data/ and reports/.](figures/architecture.svg)

## Engines

v0.1 ships one generalized adapter for llama.cpp-compatible servers. Its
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

## Compatibility

The only status this table uses is "Verified live" with a date: it means
`saint-tuner check` passed against a running server of that kind on that
date. Anything else says "pending live verification".

| Server | Status |
|---|---|
| llama.cpp llama-server | Verified live (2026-12-09) |

The adapter contract, in three lines:

1. The observer and `check` make read-only GETs only (a health path, a slots path and a metrics path); `report` reads only the observer's files. None of the three ever sends an inference request. Only `saint-tuner apply` sends one, its fixed test prompt to `/completion`, and only after an explicit y.
2. Content-bearing endpoints are on the adapter's skip list and are never requested; content fields in the slots reply are dropped in code.
3. Timing lines come from a configured log source (a file or the journal) and are filtered to timing lines; metric names go through a metric-name map you can override.

To check another server, run `saint-tuner check --backend <url>`, then open an
issue or discussion with the output. Servers that pass get added to the table
with a date. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Current scope

- Linux.
- Python 3.9+, standard library only. The test suite is run on Python 3.9, 3.12 and 3.14.
- GPU is optional: `nvidia-smi` is queried only with `--gpu`.
- Any model a compatible server runs, dense or MoE.
- v0.1 observes and reports, and can apply one setting (direct I/O) with your approval each time. Saint changes no engine setting without your explicit approval each time; every change is logged and reversible.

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
    terminal (see "Apply and rollback"). Off unless the adapter config file says
    apply = enabled. Exit 0 applied and verified, or "no change proposed"; 2 not
    approved (nothing written); 5 failed and rolled back; 6 refused (no setting changed).

saint-tuner rollback [adapter settings as for run] [--id ID] [--timeout S]
    Undo an applied change after your y. Renames the drop-in aside; deletes nothing.
```

The observer is started by hand. It is not a systemd unit, is not enabled at
boot, and installs no timer. Relevant environment variables:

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
  "Session labels" below.
- `SAINT_LAB_LOCK_FILE`: path of a lock file whose existence sets the `lab`
  flag to 1. Unset by default, so `lab` is 0.

## Apply and rollback

`saint-tuner apply` is the one command that changes anything. Saint changes no engine setting without your explicit approval each time; every change is logged and reversible.

- **One change class.** `LLAMA_MOE_CACHE_DIRECT_IO=1` in the engine's environment, the setting the
  crossover evidence measured. The MoE expert cache size is never changed: the cache must already be
  configured (for llama-server, `--moe-cache-mib N` with experts kept in host memory). Nothing else is
  applied or recommended.
- **When it is proposed.** Only when the engine's own log line `N GiB of mmap'd host experts, M GiB of
  memory available, direct I/O off` shows a ratio N/M of 1.40 or more, the lowest ratio in
  `figures/data/crossover.csv`. No line, direct I/O already on, or a lower ratio prints
  "no change proposed". Builds that pick direct I/O automatically at these ratios rarely need it.
- **Off by default.** It runs only with `apply = enabled` in the adapter config file.
- **Approval every time.** The exact diff and "Apply? [y/N]" are shown on the terminal (`/dev/tty`).
  Anything but y exits 2 with nothing written and no inference request sent. No flag, environment
  variable or config key skips the question, and a pipe cannot answer it.
- **What it writes.** A rollback file first (`$XDG_STATE_HOME/saint-inference-tuner/apply/rollback-<UTC>-<unit>.json`),
  a line in `apply-log.jsonl` next to it, then one systemd user drop-in,
  `~/.config/systemd/user/<unit>.d/saint-direct-io.conf`, containing only
  `[Service]` and `Environment=LLAMA_MOE_CACHE_DIRECT_IO=1`. Your unit file and other drop-ins are never edited.
- **Restart.** `apply_restart = user` (default): Saint prints
  `systemctl --user daemon-reload && systemctl --user restart <unit>` and waits for you.
  `apply_restart = saint`: Saint runs those two commands after your y, only on a unit that is already
  running; it never starts an engine. `apply_restart = process`: no unit; you restart the engine with the setting.
- **Quality gate.** After your y, Saint sends its fixed greedy prompt (64 tokens, temperature 0, top_k 1,
  seed 1234, no prompt cache; the crossover bundle's r1 request) twice; the two token hashes must match.
  After the restart: health must answer 200 (the health requirement of `check`), the log must say
  `direct I/O on (LLAMA_MOE_CACHE_DIRECT_IO)`, and the prompt is sent twice more; both hashes must
  equal the baseline. Direct I/O changes how expert bytes are read, not the math, so identical output is
  the quality proof (in the bundle, every valid pair gave identical tokens). Any failure prints a loud
  report, rolls back automatically and exits 5. Only hashes are kept, never the text.
- **Rollback.** `saint-tuner rollback` shows the reverse diff and asks y/N. It renames the drop-in to
  `saint-direct-io.conf.rolled-back-<UTC>`, which systemd ignores, so the unit returns to the snapshot
  and the applied file is kept. A prior same-named drop-in (renamed to `.replaced-<UTC>` at apply) is
  rewritten from the rollback file. Nothing is deleted. If rollback cannot rename the drop-in aside (the file
  system proof fails, or the rename fails after it), it refuses with exit 6 and prints `mv -n` commands to undo
  the change by hand, including putting a prior drop-in back from `.replaced-<UTC>`.
- **Leftover probe files.** The proof makes inert files that do not end in .conf, so systemd ignores them, and
  they are named in the output. A successful apply leaves the empty `.spare-<id>`. An apply whose go-live rename
  fails leaves `.ready-<id>` (it holds the staged drop-in text) and `.spare-<id>`. A successful rollback leaves
  `.ready-<id>-rollback` and `.spare-<id>-rollback`.
- **Interrupts, overrides and a second run.** Ctrl-C, SIGTERM or SIGHUP after the first write rolls the
  change back before Saint exits (exit 130, or 128 plus the signal number). Only the single character y
  approves, and input typed before the prompt starts being drawn is discarded. Saint renames files with
  `renameat2` and `RENAME_NOREPLACE`, so it never overwrites a file, and it refuses if that is not
  available. Before anything goes live, the drop-in directory's file system must prove with inert probe
  files (names that do not end in .conf) that it renames without overwriting, which NFS and CIFS may not; if
  it cannot, apply refuses and no setting is changed. A lock in the state directory makes a second apply or
  rollback refuse. The prompt warns when an EnvironmentFile, an UnsetEnvironment, a drop-in that sorts later, or
  the unit's own settings could override the variable. Every
  apply, rollback and check warns about a change that was approved but never verified or rolled back.
- **History.** `apply-log.jsonl` records every quality-gate verdict and each `check` run appends one
  JSON line (timestamp, adapter, per-requirement results, exit code) to `check-log.jsonl` in the same
  state directory, and both files are append-only: nothing in them is ever overwritten, truncated or deleted.

## For AI agents

`saint-tuner describe` prints a JSON manifest (`schema_version` 1) that is the
machine-readable contract for this tool: the program name and version, every
subcommand with its flags (name, type, default, required, help text), every
environment variable the tool reads, every file the tool writes, the exit
codes and their meanings, and the installed engine adapters. The manifest
field names are stable and documented in
[`docs/AGENT_INTERFACE.md`](docs/AGENT_INTERFACE.md).

Safety property: Saint changes no engine setting without your explicit approval each time; every change is logged and reversible. The observer, `check` and `report` never
reconfigure or restart the engine and never send inference requests to it; the
observer and `check` read only the engine's read-only HTTP endpoints (`GET /health`, `GET /slots`, `GET /metrics`)
and local OS and log sources. Only `saint-tuner apply` sends inference (its fixed
test prompt), only after an explicit y, and only `apply` and `rollback` change the
engine's configuration (one systemd user drop-in).

## Session labels

The observer records a `session_source` label in each `regime` record. It is
derived from the names of the marker files in the sessions directory
(`SAINT_SESSIONS_DIR`): the raw session name is the part of a file name before
the first dot.

- The generic label vocabulary shipped by default is `chat`, `batch`, `game`
  and `idle`. A raw session name that is one of these is recorded as-is.
- Any other raw session name is recorded as `direct`.
- No marker files, or a missing sessions directory, gives `none`.

To give your own session names a generic label, add an optional local INI file
with a `[session_labels]` section. Each key is a raw session name
(case-sensitive) and each value is the label to record:

```ini
[session_labels]
my-frontend = chat
my-jobs = batch
```

The file is `SAINT_SESSION_LABELS`, or, if that is unset,
`$XDG_CONFIG_HOME/saint-inference-tuner/session-labels.conf` (default
`~/.config/saint-inference-tuner/session-labels.conf`). A missing or unreadable
file is ignored and the default vocabulary applies. If marker files for several
mapped names exist at once, the first matching key in the file wins. Labels
from the mapping are written as given. The mapping changes only the label
values; the record format (field names and structure) stays the same.

## What it reads

Everything the observer reads is local. When (and only when) the engine's
systemd user unit is active, it GETs three endpoints from the engine at
`SAINT_BACKEND` (default `127.0.0.1:18080`, directly, never a proxy in front of it):

- `GET /health`: up/down check.
- `GET /slots`: keeps counts and slot state only (id, ctx size, processing
  flag, token counters); prompt content, generated text and request params
  are dropped in code.
- `GET /metrics`: Prometheus-style series (the path may carry a query
  string), with names run through the adapter's metric map. Note: llama.cpp metrics gauges reset on scrape, so nothing else
  should scrape `/metrics` on that port while the observer runs.

Every content-bearing endpoint (completions, chat, embeddings, tokenize, plus
any paths you add with `extra_skip_paths`) is on the adapter's skip list. The observer's single request function refuses skip-listed paths
before it makes any request. The observer, `check` and `report` never send inference. Only
`saint-tuner apply` does, and only after an explicit y: it POSTs its fixed test prompt to
`/completion` through its own request function and keeps only the hash of the returned token ids.

It also reads:

- Timing lines, keeping only timing, draft-acceptance and request lines
  (everything else is dropped immediately). For llama-server the source is
  the `--log-file`: prompt eval time, eval time, total time, draft
  acceptance, slot release, request lines. The tailer survives log
  rename/truncate. With `log_source = journal` the source is the unit's
  journal, read-only with `journalctl --user -u <unit>`, polled at most every 5
  seconds, with no backfill.
  `bin/archive-qwen4-log.sh` is a separate keep-never-delete rotation helper
  (run as `ExecStartPre` of the unit): it renames a non-empty live log to
  `<log>.<timestamp>.prev` with `mv -n`, never overwriting or deleting anything.
- OS state from `/proc` and `/sys`: meminfo, vmstat, PSI (cpu/memory/io),
  zram `mm_stat`, NVMe diskstats, hwmon temperatures, and the server's own
  `/proc/<pid>/status` and `/proc/<pid>/stat`; cgroup files
  (`memory.current`, `memory.swap.current`) under the unit's cgroup.
- Engine identity: the md5 of the unit file and `/proc/<pid>/cmdline` of the
  server process (folded into a short identity hash). It never reads
  `/proc/<pid>/environ`, `maps` or `mem`.
- `nvidia-smi` only when `--gpu` is passed, and only while the server is
  active.

## Output

- `run` appends JSONL records (schema 1) to `data/observer-YYYY-MM-DD.jsonl`.
  Append-only: existing files are never truncated. Record types: `note`,
  `ident` (unit md5, cmdline flags, identity hash), `os`, `engine`,
  `logline`, `regime` (a coarse 60-second label).
- `report` writes `reports/report-YYYY-MM-DD.md` and `.json`. It never
  overwrites: if the names exist it appends a numeric suffix (`-1`, `-2`,
  ...). Report sections: header/coverage, regime time budget, request stats
  by regime (source=log), guard flags, mismatch table, data quality.
- `once` prints one sample to stdout and changes nothing.
- `check` prints PASS or FAIL lines (or JSON with `--json`) and changes nothing except appending one line to its history file, `check-log.jsonl`, in the state directory.
- `apply` and `rollback` write only after your y: the rollback file and the apply log under
  `$XDG_STATE_HOME/saint-inference-tuner/apply/` (or `SAINT_STATE_DIR`), and the drop-in
  `saint-direct-io.conf`, which rollback renames aside instead of deleting.

## Privacy

The observer is local-only: it makes no network egress (the only HTTP is to
the engine URL, which defaults to `127.0.0.1:18080`). It never stores prompt text or generated text: `/slots`
fields carrying them are dropped and the timing-line reader keeps only non-content
timing/draft/request lines. It never reads `/proc/<pid>/environ`, `maps` or `mem`. Data and
reports stay in `./data` and `./reports` (or the directories you pass). `apply` sends its fixed
test prompt only to the engine URL and keeps only hashes of the output.

## Profiles and the mismatch table

`profiles/profiles.example.json` (schema_version 1) holds one profile per
measured outcome of a config in a regime cell, each with a pre-registered
gate rule and a named evidence file. The report's mismatch table compares the
observed regime and the observed engine flags against these profiles and
prints a verdict per row:

- `match`: observed config equals a measured profile's config (confirms the
  choice), citing the evidence file.
- `MISMATCH`: a measured profile shows a different config winning by more
  than its pre-registered gate threshold, with evidence.
- `differs-within-gate`: config differs but the margin does not exceed the
  gate.
- `unmeasured`: the profile exists but has no measured numbers behind it.
- `no profile`: no profile covers the observed regime cell at all.

These are findings only; the report makes no recommendation. The only change Saint ever proposes is the one setting of `saint-tuner apply`.

## Measured numbers

![Scatter chart of direct I/O decode speedup over mmap, in percent, against the expert-to-memory ratio, from 1.4 to 3.9. Three series, one per quant: Q4_K_M, Q6_K and Q3_K_S. Every point is above 200 percent, and the published 95 percent confidence intervals are drawn as error bars. No line joins the points.](figures/crossover.png)

*Measured on the project's machine; details in the [linked comment](https://github.com/ggml-org/llama.cpp/pull/33698#issuecomment-7518287949).*

The chart plots the published numbers from that comment on llama.cpp pull request 33698, one point per
cgroup limit, one series per quant. The points come from separate sessions, so no curve is drawn or
fitted through them. The data is in `figures/data/crossover.csv` (source notes in
`figures/data/SOURCE.txt`). `make figures` regenerates the image (it needs matplotlib, an optional
extra: `pip install .[figures]`), and `make figures-check` confirms, with the standard library only, that
the image was made from the current data and chart settings.

All numbers in the list below are copied from `profiles/profiles.example.json`
(the source file; profiles cite the project's measurement reports as
evidence). They were measured on the one machine this project runs
on; they are not claims about other hardware.

- Long prompt (13,190 to 13,235 tokens), zram green, inference regime: TTFT
  28.8 s with default op-offload vs 16.9 s with `--no-op-offload`; total time
  -37%. The production config is the measured winner in this cell. (Source:
  `profiles/profiles.example.json`, profile `prod-2026-12-06-long-prompt`,
  evidence: the project's measurement reports.)
- Short prompt (~50 to 500 tokens) decode with the MTP drafter resident, zram
  green, inference regime: `--no-op-offload` costs -4.76% decode tok/s
  (CI -5.33 to -0.84); without the drafter there is no effect (-0.36%).
  Caveats recorded in the same profile: total short-request time was a tie
  (+0.3%, CI -3.8 to +1.9) and first token was 37% faster with
  `--no-op-offload`, so the decode gap is reported as a candidate, not a
  verdict. (Source: `profiles/profiles.example.json`, profile
  `prod-2026-12-06-short-prompt-drafter`, evidence: the project's measurement reports.)
- zram guard cells: amber is 3 to 6 GB used; red is >6 GB used with page cache
  under ~6 GB. Red sits inside a failing region measured at `--cache-ram
  8192`: zram 9.35 to 9.38 GB used, unrelated prompt processing 12.22x slower.
  Production runs `--cache-ram 0`, so these are guard flags, not config
  profiles, and both are marked `unmeasured` for production. (Source:
  `profiles/profiles.example.json`, profiles `zram-amber-guard` and
  `zram-red-guard`, evidence: the project's measurement reports.)

Anything not in the list above (effort figures, data-collection durations)
is an estimate and is labeled as such where it appears.

## Share your results

The measured numbers above come from one machine. Reports from other hardware are how the evidence base grows, and verified reports are how new change classes earn their way in. If you run Saint, you are welcome to share what you saw in the repository's Discussions (the pinned "Share your results" thread) with this template:

```
Hardware (CPU/GPU/RAM):
Engine and build:
Model and quant:
Regime Saint reported:
Apply triggered? y/n
Before / after (tokens/sec):
Anything odd:
```

Share hardware class and numbers only; no paths, no prompts, no generated text, no hostnames or usernames. The same standard the repo holds itself to.

## Limits

- Regime axes load, prompt and drafter are not yet derived from request data
  by the observer (its regime records label only machine_use, zram,
  session_source and lab), so profiles keyed on those axes show `no profile`
  or `unmeasured` for now. Request stats in the report come from log timing
  lines only (source=log).
- One generalized adapter ships in v0.1, with llama-server defaults. `saint-tuner check`
  passed all five requirements against a running llama.cpp llama-server on 2026-12-09
  (see Compatibility). Metric
  names, timing-line formats and skip lists for any other server are whatever
  your adapter config says; they are not verified by this project.
- `check-log.jsonl` grows without bound: it is append-only and Saint never trims it.
- Built for and tested on one machine; nothing here is a hardware claim
  beyond that machine.
- Regime thresholds (zram green/amber/red cuts, the prompt long/short cut of
  4000 tokens) are ASSUMED starting points, not fitted values.
- Not enabled at boot; the observer runs only when started by hand.
- The observer's own overhead has not been measured.
- On its first run with no saved offset, the file log tailer starts at the end of the log file, so older log history is not recorded. Later runs resume from the saved offset (logtail-state.json in the data directory), so lines written while the observer was stopped are still read unless the log was rotated or truncated. A line the engine is still writing is read once it is complete. A saved state that is unreadable or does not match the log is ignored.
- Live validation so far is one 120-second run against a running llama-server session
  (2026-12-08). Longer runs and the 3-7 days of live data (an estimate) are
  still ahead.
- Log-line filtering is a keyword filter. In that live run it also kept
  llama.cpp progress lines ("prompt processing, n_tokens = ...") and the
  "graphs reused" / "graph reallocs" lines. These are counters, not prompt or
  generated text, but the filter is broader than "timing lines only".
- The `lab` flag is 1 only when the file named by `SAINT_LAB_LOCK_FILE` exists;
  it is unset by default, so the flag is normally 0.
- `saint-tuner apply` covers exactly one setting, `LLAMA_MOE_CACHE_DIRECT_IO=1`, on llama.cpp
  builds that read it (the MoE cache direct I/O of llama.cpp pull request 33698) with the expert cache
  already configured, and proposes it only where the engine logs direct I/O off at a ratio of 1.40 or
  more. Builds that already choose direct I/O automatically at these ratios usually get "no change
  proposed". Saint changes no engine setting without your explicit approval each time; every change is logged and reversible.
- apply verified by fixture tests; live apply pending an engine built from the pull request.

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
`docs/LOG_ROTATION.md`.

Contributions are welcome by pull request; see [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Apache License 2.0. See `LICENSE` and `NOTICE`.
