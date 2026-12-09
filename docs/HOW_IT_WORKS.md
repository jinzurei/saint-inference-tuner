# How Saint works

Back to the [README](../README.md). Related pages: [Safety](SAFETY.md), [Privacy](PRIVACY.md), [Configuration](CONFIGURATION.md).

Saint is built as three layers. Engines sit at the top. Saint's engine-neutral core is in the middle: adapters, regime classification, profiles and reports. OS telemetry sits at the bottom. Adapters read the engines over the 127.0.0.1 API and logs, the observer reads the OS, and outputs are written to `data/` and `reports/`.

## The loop

1. **Observe.** `saint-tuner run` is started by hand. Every few seconds (default 5) it samples the OS (`/proc`, `/sys`, cgroup, pressure stall information) and, only while the engine's systemd user unit is active, three read-only endpoints of the engine plus its timing lines. Everything it reads is listed on the [Privacy](PRIVACY.md) page. It never restarts or reconfigures the engine, never sends inference requests, and never sits in the request path.
2. **Label the regime.** Each minute it writes a coarse `regime` record: machine use, zram state, session source and a lab flag.
3. **Check.** `saint-tuner check` probes a running server against the adapter contract and prints one PASS or FAIL line per requirement (health, slots, metrics, timing, skip_list). It makes the same read-only GETs as the observer.
4. **Propose, only where the evidence covers it.** `saint-tuner apply` proposes exactly one setting, `LLAMA_MOE_CACHE_DIRECT_IO=1`, and only where the engine's own log shows the case the measured data covers (a mapped-experts to available-memory ratio of 1.40 or more, with direct I/O off).
5. **Apply, only with your approval.** It shows the exact diff, applies the change only after you type y on the terminal, checks that output stayed identical, and rolls back on any failure. The full account is on the [Safety](SAFETY.md) page.

The later tiers of the trust ladder (a recommend-only advisor and an opt-in auto-switch controller) are not part of this release. The code is Python standard library only, with no third-party runtime dependencies.

## Regime labels

The observer's regime records label only `machine_use`, `zram`, `session_source` and `lab` today. Regime axes load, prompt and drafter are not yet derived from request data by the observer, so profiles keyed on those axes show `no profile` or `unmeasured` for now. The regime thresholds (zram green/amber/red cuts, the prompt long/short cut of 4000 tokens) are ASSUMED starting points, not fitted values. The `lab` flag is 1 only when the file named by `SAINT_LAB_LOCK_FILE` exists; it is unset by default, so the flag is normally 0.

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

## The measured profiles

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
