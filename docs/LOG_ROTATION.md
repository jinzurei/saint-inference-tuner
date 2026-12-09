# Log rotation: `saint-tuner rotate-logs`

Never-delete archive rotation for llama-server logs.
Implemented in `src/saint_observer/logrotate.py`, dispatched from
`src/saint_observer/cli.py`. Started by hand; see "Manual start only" below.

## Policy

The design policy (2026-12-07), as stated in the module docstring of
`logrotate.py`:

> Rotation: never delete. Compress rotated logs and archive them to a
> configured archive target. Verify the archive copy's checksum before removing
> the local file, and treat that as a move, never a delete. If the archive
> target is not mounted, hold rotated logs locally and retry at the next
> rotation; if local logs grow past 512 MiB, alert instead of deleting anything.

## What it rotates

Only the `.prev` files that `bin/archive-qwen4-log.sh` creates: that script
runs as `ExecStartPre` of the llama-server unit (default name `qwen4.service`) and renames a non-empty live log to
`<log>.<timestamp>.prev` with `mv -n` before each llama-server start.
`rotate-logs` gzips and archives those `.prev` files.

The live log (`qwen4.llama.log` by default) is never opened, renamed or
removed by this tool. llama-server opens it with `fopen("w")`, so it cannot be
rotated safely from outside while the server runs; the `.prev` files are the
only rotated logs.

## What a run does

Per rotated (`.prev`) file, in sorted order:

1. **gzip**: compress to `<name>.prev.gz` next to it. The gzip goes to a
   `.partial` temp name first and is hard-linked into place, so an existing
   `.gz` is never overwritten and the original `.prev` is kept. If the `.gz`
   already exists, this step is a no-op (idempotent re-runs).
2. **Copy to each reachable archive dir, in order**: the copy lands as
   `<name>.partial` in the archive dir, is `fsync`ed, its sha256 is compared
   with the local `.gz`, and only then is it hard-linked to the final name
   (atomic, and never over an existing file with different content). If the
   final name already exists with the same checksum, the file counts as
   already archived. The first reachable target that verifies wins; remaining
   targets are not tried for that file.
3. **No-overwrite guarantee**: if the final archive name exists with a
   *different* checksum, it is left alone and the local files are kept.
4. **Hold locally and retry**: if no archive target is reachable, everything
   stays in the log dir untouched and will be retried on the next run.
5. **Threshold alert**: after processing, the total size of local logs (live
   log + held `.prev` + held `.gz`) is compared against the threshold
   (default 512 MiB). Above it, the tool prints an `ALERT:` line, runs the
   optional `--alert-hook` (with the message in `SAINT_ALERT_MESSAGE`), and
   exits with status 3. **Nothing is deleted**: alerting is the only
   response.

## IMPORTANT: local copies are NOT removed by default

The policy quote says to verify the archive checksum and then remove the
local file as a move. The implementation deviates from that plainly: removing
the local `.gz` and `.prev` after a verified archive copy is **OFF by
default**, because rotated logs are kept unless a user opts in. Without
`--remove-verified`, a run that reaches an archive target verifies the copy's
sha256, reports the file as `verified-kept-locally`, and keeps both local
files. Only with `--remove-verified` (and only after a second sha256
re-check of the archive copy passes) are the local `.gz` and `.prev`
removed, reported as `moved-to-archive`. Those are the only two removals in
the tool.

## Decision (2026-12-08): the opt-in stays

The release default keeps both copies. The verified move is an opt-in. Rationale:
defaults should be safe on a stranger's machine where the archive destination
might be misconfigured. A deployment that wants the policy's move behavior
enables it in local config.

Three ways to opt in, in order of precedence (command line > environment > config file > default off):

1. `--remove-verified` on the command line.
2. Environment variable `SAINT_REMOVE_VERIFIED=1`.
3. A local INI config file, section `[rotate-logs]`, key `remove_verified = true`.
   The file is `--config PATH`, or `SAINT_ROTATE_CONFIG`, or, if neither is given,
   `$XDG_CONFIG_HOME/saint-inference-tuner/rotate-logs.conf` (default `~/.config/saint-inference-tuner/rotate-logs.conf`)
   when it exists. A missing default file is not an error; a missing explicit `--config` is.

```ini
[rotate-logs]
remove_verified = true
# optional: archive_dirs = /path/one:/path/two
# optional: threshold_mib = 512
# optional: alert_hook = ...
# optional: log_dir = ...
# optional: require_mount = true
```

No deployment config, timer or service is shipped or installed by this repo.

## Options and environment variables

```
saint-tuner rotate-logs [--log-dir D] [--live-name N]
    [--archive-dir D ...] [--no-mount-check] [--remove-verified]
    [--threshold-mib N] [--alert-hook CMD] [--dry-run] [--json]
```

| Option | Env var | Default | Meaning |
|---|---|---|---|
| `--log-dir D` | `SAINT_LOG_DIR` | `$HOME/models/qwen4/logs` | directory holding the live log and the `.prev` files |
| `--live-name N` | none | `qwen4.llama.log` | live log filename (counted in the threshold total; never modified) |
| `--archive-dir D` | `SAINT_ARCHIVE_DIRS` (colon-separated) | none; repeatable for fallback targets | where verified copies go |
| `--no-mount-check` | none | off (mount required) | treat any existing writable directory as reachable |
| `--remove-verified` | none | off | remove local `.gz` and `.prev` after the sha256 check passes (a verified move) |
| `--threshold-mib N` | `SAINT_LOCAL_LOG_ALERT_MIB` | `512` | alert threshold for total local log bytes |
| `--alert-hook CMD` | `SAINT_ALERT_HOOK` | none | command run (30 s timeout) when the threshold is exceeded; gets the message in `SAINT_ALERT_MESSAGE` |
| `--dry-run` | none | off | print what would happen; changes nothing |
| `--json` | none | off | print the full result as JSON instead of text lines |

## Archive targets

Archive targets are entirely configurable via `--archive-dir` /
`SAINT_ARCHIVE_DIRS`; there is **no default archive dir**. Pass your own
target(s); otherwise everything is held locally.

A target counts as reachable only if it:

- exists as a directory,
- is writable (`os.access(path, os.W_OK)`),
- and is a mount point or lies inside one (an ancestor other than `/` is a
  mount point), unless `--no-mount-check` is passed.

This is what prevents "archiving" into an empty mount-point directory on the
root filesystem when the external drive is not attached.

## Manual start only

`rotate-logs` runs only when started by hand. No timer or service unit is
installed or enabled by this tool.

## Exit status

- `0`: run completed, threshold not exceeded (regardless of whether files
  were archived, held, or there was nothing to do).
- `3`: local logs are above the alert threshold; nothing was deleted.

## Known limitations

- **Leftover `.partial` files are not cleaned up**: a failed or interrupted
  gzip/copy leaves its `.partial` file in place (the tool never deletes). The
  next run picks a fresh `.partial.N` name, so leftovers accumulate until
  removed by hand.
- **The live log is not rotated by this tool.** The design's 64 MiB / daily
  rotation of the live log is not implemented: llama-server opens the log
  with `fopen("w")`, so rotating the live file would need a reopen on the
  server side. What exists instead is `bin/archive-qwen4-log.sh` renaming the
  log away before each server start; `rotate-logs` only ever archives the
  resulting `.prev` files.
- **Exit codes are coarse**: 0 or 3 only. Archive failures for individual
  files (checksum mismatch, no reachable target) are reported per file in the
  output but do not change the exit status.
- The alert hook is split with `shlex.split` and run without a shell; quote
  carefully and give a full command line.
