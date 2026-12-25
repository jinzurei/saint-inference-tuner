# Safety: approval, rollback and what Saint leaves behind

Saint changes no engine setting without your explicit approval each time; every change is logged and reversible.

This page is the full account of the one command that changes anything, `saint-tuner apply`, and of its undo, `saint-tuner rollback`. Back to the [README](../README.md). Related pages: [How it works](HOW_IT_WORKS.md), [Privacy](PRIVACY.md), [Configuration](CONFIGURATION.md).

## The short version

- The observer, `check` and `report` never reconfigure or restart the engine and never send inference requests to it.
- `saint-tuner apply` is off unless your adapter config file says `apply = enabled`.
- Every apply shows you the exact diff and asks `Apply? [y/N]` on your terminal. Anything but a single y exits with nothing written.
- Every apply is checked: the same fixed greedy prompt must give identical output before and after. Any failure rolls the change back automatically.
- Nothing is deleted. Rollback renames files aside; Saint never overwrites a file.

## What apply does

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

## Rollback

`saint-tuner rollback` shows the reverse diff and asks y/N. It renames the drop-in to
`saint-direct-io.conf.rolled-back-<UTC>`, which systemd ignores, so the unit returns to the snapshot
and the applied file is kept. A prior same-named drop-in (renamed to `.replaced-<UTC>` at apply) is
rewritten from the rollback file. Nothing is deleted.

### When rollback cannot rename: the by-hand undo

If rollback cannot rename the drop-in aside (the file system proof fails, or the rename fails after it), it
refuses with exit 6, changes nothing, and prints `mv -n` commands to undo the change by hand. Every command
is `mv -n`, so it never overwrites. In order:

1. Move the applied drop-in to a fresh name, `<path>.rolled-back-by-hand-<UTC>-<apply id>`. If that name is
   taken, Saint adds `-1`, `-2` and so on, so a second by-hand undo gets its own name instead of silently
   doing nothing.
2. When a prior drop-in existed, move it back from `<path>.replaced-<UTC>` (`prior.moved_to` in the
   rollback file).
3. Restart the engine.

## What Saint leaves behind

The go-live proof makes inert files that do not end in `.conf`, so systemd ignores them, and every one is
named in the output.

- A successful apply leaves the empty `.spare-<id>`.
- An apply whose go-live rename fails leaves `.ready-<id>` (it holds the staged drop-in text) and `.spare-<id>`.
- A successful rollback leaves `.ready-<id>-rollback` and `.spare-<id>-rollback`.

## Interrupts, overrides and a second run

- Ctrl-C, SIGTERM or SIGHUP after the first write rolls the change back before Saint exits (exit 130, or 128
  plus the signal number).
- Only the single character y approves, and input typed before the prompt starts being drawn is discarded.
  On Linux and macOS that discard is the terminal driver call on the terminal the answer is read from. Windows has
  no terminal flush on a file handle, so Saint removes the key presses queued at the front of the console input
  buffer it opened and stops at the first record that is not a key press; that is best effort and Saint does not
  claim the buffer is empty. Windows and macOS are covered by simulated consoles only; Linux is the platform the
  tests actually run on.
- Saint renames files with `renameat2` and `RENAME_NOREPLACE`, so it never overwrites a file, and it refuses
  if that is not available.
- Before anything goes live, the drop-in directory's file system must prove with inert probe files (names
  that do not end in .conf) that it renames without overwriting, which NFS and CIFS may not. If it cannot,
  apply refuses and no setting is changed.
- A lock in the state directory makes a second apply or rollback refuse.
- The prompt warns when an EnvironmentFile, an UnsetEnvironment, a drop-in that sorts later, or the unit's own
  settings could override the variable.
- Every apply, rollback and check warns about a change that was approved but never verified or rolled back.

## The log

`apply-log.jsonl` records every quality-gate verdict, and each `check` run appends one JSON line (timestamp,
adapter, per-requirement results, exit code) to `check-log.jsonl` in the same state directory. Both files are
append-only: nothing in them is ever overwritten, truncated or deleted.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Success. For `check`: every requirement passed. For `apply`: applied and verified, or "no change proposed". |
| 1 | `report` found no observer data for the date. |
| 2 | Usage error. For `apply` and `rollback` also: not approved (any answer but y, end of input, or no terminal); nothing was written. |
| 3 | `rotate-logs`: local logs are above the alert threshold (nothing deleted). |
| 4 | `check`: at least one requirement failed. |
| 5 | `apply`: the quality gate failed, or anything else failed after the first write, and the change was rolled back automatically. `rollback`: the drop-in was restored but a `systemctl` step failed, so restart the engine yourself. |
| 6 | `apply` or `rollback` refused (no setting changed): apply is off, the engine is down or busy, the unit is not loaded or active, the baseline output is not repeatable, the file system did not prove a no-overwrite rename, or rollback could not rename the drop-in aside. |
| 130 | `apply` or `rollback` interrupted: 130 for Ctrl-C, 128 plus the signal number for SIGHUP (129) and SIGTERM (143). `apply` rolled the change back first. |

The machine-readable version of this table is in [AGENT_INTERFACE.md](AGENT_INTERFACE.md) and in the output of `saint-tuner describe`.

## What this page does not promise

- The proof is identical output on one fixed prompt, before and after. It is not a benchmark of your workload.
- Approval comes only from the controlling terminal, never from stdin, a flag, an environment variable or a config key. A program that drives a terminal can type y, so run apply only where you hold the terminal.
- Apply and rollback verified live (2026-12-09) against llama-server built from the pull request, on one machine in one session: output unchanged, decode 10.13 to 33.62 tokens per second warm. See Limits in the [README](../README.md#limits).
