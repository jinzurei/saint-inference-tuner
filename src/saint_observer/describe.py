"""Machine-readable description of the saint-tuner command line (saint-tuner describe).

The manifest is JSON with schema_version 1. Top-level fields (stable names):
  schema_version   integer, 1 for this format
  program          command name (saint-tuner)
  version          package version
  subcommands      list of {name, help, flags: [{name, type, default, required, help}]};
                   generated from the argparse parsers, so it matches --help
  environment      list of {name, default, meaning} for every environment variable read
  files_written    list of {path_pattern, written_by, schema_version, description}
  exit_codes       list of {code, subcommands, meaning}
  engine_adapters  list of {id, name, read_only, writes, verification: {status, date}, request_paths, skip_paths,
                   timing_source, description, config: {file, file_flag, file_env, precedence, keys}}
  os               detected operating system
  os_notes         per-feature operating system explanations for the command-line interface
  safety           one sentence: Saint changes no engine setting without your explicit approval each time; every change is logged and reversible
Defaults that depend on the home directory are written with $HOME, never an expanded path.
"""
import argparse
import json
import os

from . import __version__, adapters, oslayer
from .branding import CLI_COMMAND

MANIFEST_SCHEMA_VERSION = 1
OS_SIMULATION_NOTE = "Runnable macOS and Windows commands are built and unit-tested; live Mac/Windows GPU benchmarks are post-release."
SAFETY = ("Saint changes no engine setting without your explicit approval each time; every change is logged and reversible. "
          "The observer, check and report never send inference requests; only apply does, and only after an "
          "explicit y on the terminal.")

DESCRIBE_EXAMPLES = """examples:
  saint-tuner describe
  saint-tuner describe | python3 -m json.tool
"""

ENVIRONMENT = [
    {"name": "SAINT_DATA_DIR", "default": "./data (under the working directory)",
     "meaning": "Directory for the observer JSONL files written by run."},
    {"name": "SAINT_TAIL_STATE_FILE", "default": "$SAINT_DATA_DIR/logtail-state.json (default ./data/logtail-state.json)",
     "meaning": "File where the log file tailer saves its read offset between runs. With no saved offset the first run starts at the end of the log."},
    {"name": "SAINT_BACKEND", "default": "http://127.0.0.1:18080",
     "meaning": "Engine URL used for the read-only health, slots and metrics reads (also the default for check --backend)."},
    {"name": "SAINT_UNIT", "default": "qwen4.service (Linux systemd only)",
     "meaning": "Linux systemd user unit of the engine to watch (adapter setting: flag --unit, then this variable, then the adapter config file). Windows services and macOS launchd are not inspected, so engine status only warns there."},
    {"name": "SAINT_ADAPTER_CONF", "default": "unset; file $XDG_CONFIG_HOME/saint-inference-tuner/adapter.conf",
     "meaning": "Path of the local adapter config file (INI, section [adapter] plus optional [metric_map]). Same as --adapter-config. Linux uses the XDG path shown; Windows path syntax and ACLs or macOS privacy permissions can block access. A missing default file is ignored; a missing explicit file or a malformed file is an error."},
    {"name": "SAINT_LOG_SOURCE", "default": "unset (the log file named by QWEN4_LOG_FILE)",
     "meaning": "Where timing lines come from: Linux can use the systemd journal or file:PATH; Windows and macOS have no systemd journal, so use file:PATH there or timing may be missing."},
    {"name": "SAINT_METRICS_PATH", "default": "/metrics",
     "meaning": "Metrics path, which may include a query string."},
    {"name": "SAINT_EXTRA_SKIP_PATHS", "default": "unset",
     "meaning": "Comma-separated extra paths that are never requested, added to the built-in skip list."},
    {"name": "SAINT_METRIC_MAP", "default": "unset; file $XDG_CONFIG_HOME/saint-inference-tuner/metric-map.json",
     "meaning": "Optional local JSON file {\"<raw name or prefix*>\": \"<recorded name or *>\"} that overrides or extends the metric-name map (it wins over the adapter config file)."},
    {"name": "QWEN4_LOG_FILE", "default": "$HOME/models/qwen4/logs/qwen4.llama.log",
     "meaning": "llama-server --log-file path that the observer tails (also used by bin/archive-qwen4-log.sh)."},
    {"name": "SAINT_SESSIONS_DIR", "default": "$HOME/.local/state/llm-swap/sessions (Linux marker path)",
     "meaning": "Directory of per-session marker files used for the session_source label. Windows and macOS do not use this Linux llm-swap marker path by default; set this to a compatible marker directory or session_source stays none."},
    {"name": "SAINT_SESSION_LABELS", "default": "unset; file $XDG_CONFIG_HOME/saint-inference-tuner/session-labels.conf",
     "meaning": "Optional local INI file (section [session_labels]) mapping raw session names to labels. Linux uses the XDG path shown; Windows ACLs and macOS privacy permissions can block access."},
    {"name": "SAINT_LAB_LOCK_FILE", "default": "unset (lab flag is 0)",
     "meaning": "Path of a lock file whose existence sets the lab flag to 1."},
    {"name": "XDG_CONFIG_HOME", "default": "$HOME/.config (Linux)",
     "meaning": "Linux base directory for local config files and the systemd user unit directory. Windows uses Windows paths and ACLs, while macOS uses POSIX paths and may require privacy access; these systems do not use systemd."},
    {"name": "SAINT_STATE_DIR", "default": "Linux: $XDG_STATE_HOME/saint-inference-tuner/apply; Windows: %APPDATA%/saint/state; macOS: $HOME/Library/Application Support/saint/state",
     "meaning": "apply and rollback: directory of the rollback files and the apply log. These are platform-specific defaults; Windows ACLs or macOS privacy permissions can block access."},
    {"name": "XDG_STATE_HOME", "default": "$HOME/.local/state (Linux)",
     "meaning": "Linux base directory of the default SAINT_STATE_DIR. Windows and macOS use their platform-specific state directories instead."},
    {"name": "SAINT_LOG_DIR", "default": "$HOME/models/qwen4/logs",
     "meaning": "rotate-logs: directory holding the live log and the .prev files."},
    {"name": "SAINT_ARCHIVE_DIRS", "default": "none",
     "meaning": "rotate-logs: colon-separated archive target directories."},
    {"name": "SAINT_ROTATE_CONFIG", "default": "unset; file $XDG_CONFIG_HOME/saint-inference-tuner/rotate-logs.conf",
     "meaning": "rotate-logs: optional local INI config (section [rotate-logs]). Windows path syntax and ACLs or macOS privacy permissions can block access."},
    {"name": "SAINT_REMOVE_VERIFIED", "default": "off",
     "meaning": "rotate-logs: 1/true/yes/on opts in to removing verified local copies (a verified move)."},
    {"name": "SAINT_LOCAL_LOG_ALERT_MIB", "default": "512",
     "meaning": "rotate-logs: alert threshold for total local log size in MiB."},
    {"name": "SAINT_ALERT_HOOK", "default": "none",
     "meaning": "rotate-logs: command run when the alert threshold is exceeded."},
    {"name": "SAINT_ALERT_MESSAGE", "default": "set by rotate-logs",
     "meaning": "Set in the environment of the alert hook; carries the ALERT message. Not read by the tool."},
    {"name": "SAINT_MEMORY_CAP_GIB", "default": "unset",
     "meaning": "Memory cap override in GiB (0.5 steps) for the launch scopes Saint prints. Wins over the saved memory setting (saint-tuner memory --set), loses to --memory-cap-gib. Values above the hard ceiling (total RAM minus 0.5 GiB) are refused."},
    {"name": "SAINT_BUCKWELL_BIN", "default": "unset",
     "meaning": "Path to an existing, locally built Buckwell server binary used to print the launch plan; started only when you pass `saint-tuner buckwell --run`."},
]

FILES_WRITTEN = [
    {"path_pattern": "$SAINT_ASCEND_DIR/ascend-profile.json, fresh ascend-launch.sh or ascend-launch.ps1 (timestamped variants after first write), ascend-audit.jsonl, and timestamped profile backups (default ~/.config/saint-tuner/ascend)",
     "written_by": "ascend", "schema_version": None,
     "description": "Written only after an interactive Apply? y/N answer of y or explicit --yes for the stock Tier 1 profile (never on --dry-run or --json). Prior profile is copied to a unique timestamped backup; launcher scripts are exclusive fresh files that are never overwritten; audit lines record launcher and backup paths and printed undo commands. Engine launch never happens from apply alone; it needs a separate interactive Launch now? y/N answer of y and an installed binary."},
    {"path_pattern": "$SAINT_DATA_DIR/observer-YYYY-MM-DD.jsonl (default ./data/observer-YYYY-MM-DD.jsonl)",
     "written_by": "run", "schema_version": 1,
     "description": "Append-only JSONL records (note, ident, os, engine, logline, regime); each record has schema 1."},
    {"path_pattern": "$SAINT_TAIL_STATE_FILE (default ./data/logtail-state.json; a temporary .writing file next to it while saving)",
     "written_by": "run", "schema_version": None,
     "description": "Read offset, log file identity and a fingerprint of the log head for the file log tailer; replaced atomically, never appended."},
    {"path_pattern": "<out-dir>/report-YYYY-MM-DD.md (default ./reports/; numeric suffix -1, -2, ... if the name exists)",
     "written_by": "report", "schema_version": None,
     "description": "Daily Markdown report, with per-feature OS support notes in section 7."},
    {"path_pattern": "<out-dir>/report-YYYY-MM-DD.json (default ./reports/; numeric suffix -1, -2, ... if the name exists)",
     "written_by": "report", "schema_version": None,
     "description": "Daily report as JSON, same content as the Markdown report, with os and os_notes fields."},
    {"path_pattern": "<log-dir>/<name>.prev.gz (plus <name>.prev.gz.partial or .partial.N while writing)",
     "written_by": "rotate-logs", "schema_version": None,
     "description": "gzip of a rotated .prev log, next to it; never overwrites."},
    {"path_pattern": "<archive-dir>/<name>.prev.gz (plus <name>.prev.gz.partial or .partial.N while writing)",
     "written_by": "rotate-logs", "schema_version": None,
     "description": "Verified archive copy in each reachable archive target; never overwrites."},
    {"path_pattern": "$XDG_CONFIG_HOME/systemd/user/<unit>.d/saint-direct-io.conf",
     "written_by": "apply", "schema_version": None,
     "description": "On detected Linux, a systemd user drop-in with one line, Environment=LLAMA_MOE_CACHE_DIRECT_IO=1, plus a comment with the apply id. Windows and macOS have no systemd and use Saint's state-folder setting file and launcher instead. Unknown OS: Saint could not confirm support on this machine, so it will not recommend this. Put in place after an explicit y by a no-overwrite rename of a staged file; never written in apply_restart = process mode."},
    {"path_pattern": "$XDG_CONFIG_HOME/systemd/user/<unit>.d/saint-direct-io.conf.(staged|spare|ready)-<apply id>",
     "written_by": "apply, rollback", "schema_version": None,
     "description": "Inert probe files that prove the file system can rename without overwriting. None ends in .conf, so systemd ignores them. They are kept and named in the output; nothing is deleted."},
    {"path_pattern": "$XDG_CONFIG_HOME/systemd/user/<unit>.d/saint-direct-io.conf.replaced-<UTC yyyymmddThhmmssZ>",
     "written_by": "apply", "schema_version": None,
     "description": "A prior same-named drop-in, renamed aside (kept) before apply writes its own. rollback rewrites its text back."},
    {"path_pattern": "$XDG_CONFIG_HOME/systemd/user/<unit>.d/saint-direct-io.conf.rolled-back-<UTC yyyymmddThhmmssZ>",
     "written_by": "rollback (also the automatic rollback of apply)", "schema_version": None,
     "description": "The applied drop-in, renamed aside on rollback. systemd ignores the name, so the unit returns to the snapshot; the file is kept."},
    {"path_pattern": "$SAINT_STATE_DIR/engine-settings/saint-direct-io.env",
     "written_by": "apply", "schema_version": None,
     "description": "On detected Windows or macOS, the environment setting file used instead of Linux's systemd drop-in; it contains LLAMA_MOE_CACHE_DIRECT_IO=1 and an apply-id comment. Windows and macOS cannot use systemd, so Saint asks you to restart the engine from a shell that loads this file. Linux uses the systemd drop-in. For unknown OS detection: Saint could not confirm support on this machine, so it will not recommend this. A prior file is renamed aside and kept. A file step may fail if the filesystem or permissions prevent exclusive creation or a no-overwrite rename."},
    {"path_pattern": "$SAINT_STATE_DIR/engine-settings/saint-direct-io.ps1 (Windows) or $SAINT_STATE_DIR/engine-settings/saint-direct-io.sh (macOS)",
     "written_by": "apply", "schema_version": None,
     "description": "On detected Windows, the PowerShell launcher sets LLAMA_MOE_CACHE_DIRECT_IO=1; on detected macOS, the shell launcher exports it. Linux instead uses its systemd drop-in because Windows and macOS have no systemd. For unknown OS detection: Saint could not confirm support on this machine, so it will not recommend this. Prior launcher files are renamed aside and kept; creation can fail if the filesystem or permissions prevent an exclusive write."},
    {"path_pattern": "$SAINT_STATE_DIR/engine-settings/{saint-direct-io.env,saint-direct-io.ps1,saint-direct-io.sh}.(replaced|rolled-back)-<UTC>",
     "written_by": "apply, rollback (including automatic rollback)", "schema_version": None,
     "description": "Prior files and the applied portable setting or launcher are renamed aside and kept, never overwritten or deleted. Windows and macOS use these state-folder files because they have no systemd; detected Linux uses the systemd drop-in paths above. For unknown OS detection: Saint could not confirm support on this machine, so it will not recommend this."},
    {"path_pattern": "$SAINT_STATE_DIR/rollback-<UTC yyyymmddThhmmssZ>-<unit>.json",
     "written_by": "apply", "schema_version": 1,
     "description": "Snapshot written before any other write (mode 0600, created exclusively, never modified): unit, mode, drop-in path, prior text and sha256, applied text and sha256, baseline output hash, the engine's logged ratio."},
    {"path_pattern": "$SAINT_STATE_DIR/apply-log.jsonl",
     "written_by": "apply, rollback", "schema_version": 1,
     "description": "Append-only log (opened for append, never overwritten, truncated or deleted from), one line per event (approved, written, restarted, gate, verified, failed, rolled_back). Every quality-gate verdict is a 'gate' event, pass or fail, with hashes and numbers only, never prompt or generated text."},
    {"path_pattern": "$SAINT_STATE_DIR/check-log.jsonl",
     "written_by": "check", "schema_version": 1,
     "description": "Append-only history, one JSON line per check run: timestamp, adapter, the per-requirement results and the exit code. Opened for append, never overwritten, truncated or deleted from."},
    {"path_pattern": "$SAINT_STATE_DIR/profiles/guided-profile-<UTC yyyymmddThhmmssZ>.json",
     "written_by": "start --apply", "schema_version": 1,
     "description": "The guided-start plan saved as an inert profile JSON (nothing loads it automatically). Created exclusively, never overwritten; only after --yes or an explicit y on the terminal."},
    {"path_pattern": "$SAINT_STATE_DIR/backups/guided-backup-<UTC yyyymmddThhmmssZ>.json",
     "written_by": "start --apply", "schema_version": 1,
     "description": "Timestamped backup record written before the profile: which profiles existed before and the exact undo step. Created exclusively, never overwritten."},
    {"path_pattern": "$SAINT_STATE_DIR/guided-start-audit.jsonl",
     "written_by": "start --apply", "schema_version": 1,
     "description": "Append-only audit log, one JSON line per approved guided-start apply. Opened for append, never overwritten, truncated or deleted from."},
    {"path_pattern": "$SAINT_STATE_DIR/apply.lock",
     "written_by": "apply, rollback", "schema_version": None,
     "description": "Empty lock file, held with flock while apply or rollback changes files; a second run refuses. It stays in place."},
    {"path_pattern": "<log>.<timestamp>.prev",
     "written_by": "bin/archive-qwen4-log.sh", "schema_version": None,
     "description": "Renamed live log (mv -n), made by the separate helper script, not by the saint-tuner command."},
    {"path_pattern": "$SAINT_STATE_DIR/memory-setting.jsonl",
     "written_by": "memory --set, memory --reset, the web UI memory save, diagnose --fix", "schema_version": 1,
     "description": "Append-only setting file, one JSON line per saved memory size (kind saint-memory-setting, cap_gib, old_cap_gib). Written only after an explicit y on the terminal (CLI) or the in-page confirm (web UI). Opened for append, never overwritten, truncated or deleted from."},
    {"path_pattern": "$SAINT_STATE_DIR/memory-setting-log.jsonl",
     "written_by": "memory --set, memory --reset, the web UI memory save, diagnose --fix", "schema_version": 1,
     "description": "Append-only change log for the memory setting, one JSON line per event (memory-cap-set / memory-cap-reset) with old and new values. Opened for append, never overwritten, truncated or deleted from."},
    {"path_pattern": "$SAINT_STATE_DIR/basalt-knobs.jsonl",
     "written_by": "basalt set, basalt reset, tune basalt --apply, the web UI Basalt knob save", "schema_version": 1,
     "description": "Append-only setting file, one JSON line per saved Basalt knob (kind saint-basalt-knob, knob, value, old_value; value null means back to auto). Written only after an explicit y on the terminal (CLI) or the in-page confirm (web UI). Opened for append, never overwritten, truncated or deleted from."},
    {"path_pattern": "$SAINT_STATE_DIR/basalt-knobs-log.jsonl",
     "written_by": "basalt set, basalt reset, tune basalt --apply, the web UI Basalt knob save", "schema_version": 1,
     "description": "Append-only change log for the Basalt knobs, one JSON line per event (basalt-knob-set / basalt-knob-reset / basalt-knob-tune-apply / basalt-knob-tune-revert) with old and new values. Opened for append, never overwritten, truncated or deleted from."},
    {"path_pattern": "$SAINT_STATE_DIR/basalt-tune-proposal-<UTC>.json",
     "written_by": "tune basalt", "schema_version": 1,
     "description": "One auto-tune proposal per sweep: the paired baseline before and after, every candidate tried, the winner and its overrides. Created exclusively with a unique name, never overwritten."},
    {"path_pattern": "$XDG_CACHE_HOME/saint/engine_updates.json (default ~/.cache/saint/engine_updates.json)",
     "written_by": "check-updates, engines --check-updates (or confirmed menu update check)", "schema_version": 1,
     "description": "Local 6 hour engine release check cache. Overwritten in place only on an explicit update check that fetched new results; never touched by normal tuning, ascend, studio, share, import or benchmark runs, and never deleted."},
]

EXIT_CODES = [
    {"code": 0, "subcommands": ["run", "once", "check", "report", "rotate-logs", "apply", "rollback", "describe", "launch-snippets", "npu-check", "tensor-split", "cpu-topology", "nvfp4-hints", "output-labels", "identity", "headroom", "draft-policy", "spec-candidates", "cost-model", "speedcheck", "spec-policy", "graph-bar", "buckwell",
                                "find-models", "autofit", "ab33-replay", "start", "ui", "memory", "diagnose", "tune", "basalt", "os",
                                "profile-slow", "profile-store", "specdecode", "restart-manager", "metrics-source", "dio-check", "time-to-answer", "speed-levers", "turboquant", "upgrade-stacker", "prompt-cache", "batch-tuning", "thinking-budget", "loop-plan", "loop-drafting", "memtruth", "cold-stream", "idle-hardware", "igpu-check", "second-gpu", "optane-snapshot", "optane-experts", "gpu-unlock", "bandwidth-pool", "cold-experts", "ternary-kernel", "engine-recommender", "engine-catalog", "check-updates", "engines", "cuda-runtime-check", "ascend", "studio"],
     "meaning": "Success. rotate-logs: run completed and the threshold was not exceeded. apply: applied and verified, or 'no change proposed'. rollback: rolled back, or nothing to roll back. cold-stream: streamed and in-memory expert outputs matched. Also used for --help and --version."},
    {"code": 1, "subcommands": ["report", "cold-stream", "buckwell", "ternary-kernel"],
     "meaning": "report: no observer data for the requested date. cold-stream: streamed and in-memory expert outputs differed. buckwell --run: explicit generation failed or timed out. ternary-kernel: packed and reference results differed."},
    {"code": 2, "subcommands": ["run", "once", "check", "report", "rotate-logs", "apply", "rollback", "describe", "launch-snippets", "npu-check", "tensor-split", "cpu-topology", "nvfp4-hints", "output-labels", "identity", "headroom", "draft-policy", "spec-candidates", "cost-model", "speedcheck", "spec-policy", "graph-bar", "buckwell",
                                "find-models", "autofit", "ab33-replay", "start", "ui", "memory", "diagnose", "tune", "basalt", "os",
                                "profile-slow", "profile-store", "specdecode", "restart-manager", "metrics-source", "dio-check", "time-to-answer", "speed-levers", "turboquant", "upgrade-stacker", "prompt-cache", "batch-tuning", "thinking-budget", "loop-plan", "loop-drafting", "memtruth", "cold-stream", "idle-hardware", "igpu-check", "second-gpu", "optane-snapshot", "optane-experts", "gpu-unlock", "bandwidth-pool", "cold-experts", "ternary-kernel", "engine-recommender", "engine-catalog", "check-updates", "engines", "cuda-runtime-check", "ascend", "studio"],
     "meaning": "Usage error (unknown command or option, missing required option, invalid value). apply and rollback: not approved (any answer but y, end of input, or no terminal); nothing was written. start --apply: not approved (no --yes and no terminal); nothing was written. memory --set/--reset: not approved or no terminal; nothing was written. tune basalt --apply and basalt set/reset: not approved or no terminal; nothing was written."},
    {"code": 3, "subcommands": ["rotate-logs"],
     "meaning": "Local logs are above the alert threshold; nothing was deleted."},
    {"code": 4, "subcommands": ["check"],
     "meaning": "At least one adapter requirement failed (exit 0 means all five passed)."},
    {"code": 5, "subcommands": ["apply", "rollback"],
     "meaning": "apply: the quality gate failed, or anything else failed after the first write, and the change was rolled back automatically (see the report and the apply log). rollback: the drop-in was restored but a systemctl step failed, so restart the engine yourself."},
    {"code": 128, "subcommands": ["apply", "rollback"],
     "meaning": "Interrupted: 130 for Ctrl-C, 128 plus the signal number for SIGHUP (129) and SIGTERM (143). apply rolled the change back first and logged it."},
    {"code": 6, "subcommands": ["apply", "rollback"],
     "meaning": "Refused: apply is off, the engine is down or busy, the unit is not loaded or active, the baseline output is not repeatable, the file system did not prove a no-overwrite rename, or rollback could not rename the drop-in aside; no setting was changed."},
]

ADAPTER_CONFIG_KEYS = [
    {"name": "backend", "default": "http://127.0.0.1:18080", "meaning": "Server base URL. Flag --backend, env SAINT_BACKEND."},
    {"name": "unit", "default": "qwen4.service", "meaning": "systemd user unit to watch. Flag --unit, env SAINT_UNIT."},
    {"name": "health_path", "default": "/health", "meaning": "Path of the health GET."},
    {"name": "slots_path", "default": "/slots", "meaning": "Path of the slots GET (only counters and flags are kept)."},
    {"name": "metrics_path", "default": "/metrics", "meaning": "Path of the metrics GET, query string allowed. Flag --metrics-path, env SAINT_METRICS_PATH."},
    {"name": "extra_skip_paths", "default": "none", "meaning": "Comma-separated paths never requested, added to the built-in skip list. Flag --extra-skip-path (repeatable), env SAINT_EXTRA_SKIP_PATHS. Lists from every source are joined."},
    {"name": "log_source", "default": "the default log file", "meaning": "Linux can read the systemd journal or a file; Windows and macOS have no systemd journal and need file:PATH. Flag --log-source, env SAINT_LOG_SOURCE."},
    {"name": "timing_pattern", "default": "none", "meaning": "Extra regular expression for timing lines, with named groups from: " + ", ".join(adapters.TIMING_GROUPS) + "."},
    {"name": "timing_builtin", "default": "true", "meaning": "Also use the built-in llama.cpp timing-line formats."},
    {"name": "required_metrics", "default": ", ".join(adapters.DEFAULT_REQUIRED_METRICS), "meaning": "Recorded metric names that check expects to find (comma-separated; empty means none)."},
    {"name": "apply", "default": "disabled", "meaning": "'enabled' lets saint-tuner apply propose and, after an explicit y each time, apply its one setting. Config file only (no flag or environment variable)."},
    {"name": "apply_restart", "default": "user", "meaning": "Linux user: prints daemon-reload and restart commands and waits; Linux saint: runs them after y, only on an active unit. Windows and macOS use the state-folder setting and ask you to restart the engine from a shell that loads it. Process mode writes no drop-in and asks you to restart with the setting."},
    {"name": "[metric_map]", "default": "llamacpp:* = *", "meaning": "Section of 'raw name or prefix* = recorded name or *' lines, added to the defaults."},
]


def engine_adapters():
    ad = adapters.default_adapter()
    return [{
        "id": ad.name, "name": ad.title, "read_only": False,
        "writes": "Only saint-tuner apply and rollback write, each time after an explicit y: on Linux, one systemd "
                  "user drop-in (Environment=LLAMA_MOE_CACHE_DIRECT_IO=1); on Windows and macOS, the same setting "
                  "in Saint's state folder with a PowerShell or shell launcher because those systems have no systemd. "
                  "Unknown OS: Saint could not confirm support on this machine, so it will not recommend this. "
                  "Every change is logged and reversible; nothing is deleted.",
        "verification": dict(ad.verification),
        "request_paths": list(ad.request_paths()), "skip_paths": list(ad.skip_paths),
        "timing_source": "file",
        "description": "One generalized llama.cpp-compatible adapter; Saint also recommends and checks other engines "
                       "through the engine recommender, the engine catalog and the engine adapters, not llama.cpp alone. "
                       "The adapter reads the health, slots (counters and flags only) and metrics paths, timing lines "
                       "from a log file or the journal, and the systemd user unit and process identity on Linux. "
                       "Windows services and macOS launchd are not inspected, so unit status only warns there; Windows "
                       "and macOS have no systemd journal and need a log file for timing. The observer and check never "
                       "send inference requests and never request a skip-listed path; only apply sends its fixed test "
                       "prompt to /completion, after an explicit y. Every setting has a llama-server default and can be "
                       "changed with a flag, an environment variable or the local adapter config file. Windows and macOS "
                       "are runnable commands built and unit-tested, with live GPU benchmarks post-release; Linux is verified live.",
        "config": {"file": "$XDG_CONFIG_HOME/saint-inference-tuner/adapter.conf", "file_flag": "--adapter-config",
                   "file_env": "SAINT_ADAPTER_CONF",
                   "precedence": ["flag", "environment", "adapter config file", "built-in default"],
                   "keys": ADAPTER_CONFIG_KEYS},
    }]


def _type_name(action):
    if isinstance(action, (argparse._StoreTrueAction, argparse._StoreFalseAction)):
        return "boolean"
    if action.type is float:
        return "number"
    if action.type is int:
        return "integer"
    return "string"


def _public_default(value):
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, (list, tuple)):
        return [_public_default(v) for v in value]
    s = str(value)
    home = os.path.expanduser("~")
    if home and home != "/" and (s == home or s.startswith(home + "/")):
        s = "$HOME" + s[len(home):]
    return s


def _expand_help(parser, action):
    """Help text with argparse %-placeholders (such as %(default)s) expanded."""
    if not action.help:
        return ""
    try:
        return action.help % dict(vars(action), prog=parser.prog)
    except (ValueError, TypeError, KeyError):
        return action.help


def _flags(parser):
    out = []
    for a in parser._actions:
        if isinstance(a, (argparse._HelpAction, argparse._VersionAction, argparse._SubParsersAction)):
            continue
        name = ", ".join(a.option_strings) if a.option_strings else a.dest
        default = False if isinstance(a, argparse._StoreTrueAction) and a.default is False else a.default
        if a.option_strings and a.default is None and isinstance(a, argparse._StoreTrueAction):
            default = False
        required = bool(a.required) if a.option_strings else (a.nargs not in ("?", "*"))
        out.append({"name": name, "type": _type_name(a), "default": _public_default(default),
                    "required": required, "help": _expand_help(parser, a)})
    return out


def subcommands_from_parser(ap):
    subs, helps = {}, {}
    for a in ap._actions:
        if isinstance(a, argparse._SubParsersAction):
            subs = a.choices
            helps = {c.dest: c.help for c in a._choices_actions}
    return [{"name": name, "help": helps.get(name) or "", "flags": _flags(p)} for name, p in subs.items()]


def _os_notes(sensor):
    lines = oslayer.render_os_report(sensor).splitlines()
    lines.extend((
        "",
        "Command-line interface differences:",
        "  Linux: Uses systemd integration and POSIX terminal and path interfaces.",
        "  Windows: Uses Windows paths and console input; Saint does not inspect Windows services.",
        "  macOS: Uses POSIX paths and terminal input; Saint does not inspect launchd jobs.",
        "  " + OS_SIMULATION_NOTE,
    ))
    return lines


def build_manifest(ap=None):
    if ap is None:
        from .cli import build_parser
        ap = build_parser(CLI_COMMAND)
    sensor = oslayer.detect()
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "program": CLI_COMMAND,
        "version": __version__,
        "subcommands": subcommands_from_parser(ap),
        "environment": ENVIRONMENT,
        "files_written": FILES_WRITTEN,
        "exit_codes": EXIT_CODES,
        "engine_adapters": engine_adapters(),
        "safety": SAFETY,
        "os": sensor.get("os", "unknown"),
        "os_notes": _os_notes(sensor),
    }


def manifest_json(ap=None):
    return json.dumps(build_manifest(ap), indent=2)
