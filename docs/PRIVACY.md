# Privacy: what Saint reads, what it stores, and what leaves your machine

Short answer: nothing leaves your machine. Saint makes no network connection except to your own engine's URL (by default `127.0.0.1:18080`), and it never stores prompt text or generated text. Back to the [README](../README.md). Related pages: [Safety](SAFETY.md), [How it works](HOW_IT_WORKS.md).

## What is read

Everything the observer reads is local. When (and only when) the engine's systemd user unit is active, it GETs three endpoints from the engine at `SAINT_BACKEND` (default `127.0.0.1:18080`, directly, never a proxy in front of it):

- `GET /health`: up/down check.
- `GET /slots`: keeps counts and slot state only (id, ctx size, processing flag, token counters); prompt content, generated text and request params are dropped in code.
- `GET /metrics`: Prometheus-style series (the path may carry a query string), with names run through the adapter's metric map. Note: llama.cpp metrics gauges reset on scrape, so nothing else should scrape `/metrics` on that port while the observer runs.

Every content-bearing endpoint (completions, chat, embeddings, tokenize, plus any paths you add with `extra_skip_paths`) is on the adapter's skip list. The observer's single request function refuses skip-listed paths before it makes any request. The observer, `check` and `report` never send inference. Only `saint-tuner apply` does, and only after an explicit y: it POSTs its fixed test prompt to `/completion` through its own request function and keeps only the hash of the returned token ids.

It also reads:

- Timing lines, keeping only timing, draft-acceptance and request lines (everything else is dropped immediately). For llama-server the source is the `--log-file`: prompt eval time, eval time, total time, draft acceptance, slot release, request lines. The tailer survives log rename/truncate. With `log_source = journal` the source is the unit's journal, read-only with `journalctl --user -u <unit>`, polled at most every 5 seconds, with no backfill. The optional log archive helper in `bin/` is a separate keep-never-delete rotation helper (see [Configuration](CONFIGURATION.md#log-rotation)); it renames a non-empty live log to `<log>.<timestamp>.prev` with `mv -n`, never overwriting or deleting anything.
- OS state from `/proc` and `/sys`: meminfo, vmstat, PSI (cpu/memory/io), zram `mm_stat`, NVMe diskstats, hwmon temperatures, and the server's own `/proc/<pid>/status` and `/proc/<pid>/stat`; cgroup files (`memory.current`, `memory.swap.current`) under the unit's cgroup.
- Engine identity: the md5 of the unit file and `/proc/<pid>/cmdline` of the server process (folded into a short identity hash). It never reads `/proc/<pid>/environ`, `maps` or `mem`.
- `nvidia-smi` only when `--gpu` is passed, and only while the server is active.

## What is stored

Saint stores only what it needs to describe regimes and to undo its own change. It never stores prompt text or generated text: `/slots` fields carrying them are dropped, and the timing-line reader keeps only non-content timing, draft and request lines. `apply` sends its fixed test prompt only to the engine URL and keeps only hashes of the output.

- `run` appends JSONL records (schema 1) to `data/observer-YYYY-MM-DD.jsonl`. Append-only: existing files are never truncated. Record types: `note`, `ident` (unit md5, cmdline flags, identity hash), `os`, `engine`, `logline`, `regime` (a coarse 60-second label).
- `report` writes `reports/report-YYYY-MM-DD.md` and `.json`. It never overwrites: if the names exist it appends a numeric suffix (`-1`, `-2`, ...). Report sections: header/coverage, regime time budget, request stats by regime (source=log), guard flags, mismatch table, data quality.
- `once` prints one sample to stdout and changes nothing.
- `check` prints PASS or FAIL lines (or JSON with `--json`) and changes nothing except appending one line to its history file, `check-log.jsonl`, in the state directory.
- `apply` and `rollback` write only after your y: the rollback file and the apply log under `$XDG_STATE_HOME/saint-inference-tuner/apply/` (or `SAINT_STATE_DIR`), and the drop-in `saint-direct-io.conf`, which rollback renames aside instead of deleting.

Data and reports stay in `./data` and `./reports` (or the directories you pass).

## What leaves the machine

Nothing. The observer is local-only: it makes no network egress (the only HTTP is to the engine URL, which defaults to `127.0.0.1:18080`).

## What Saint never does

- It never reads `/proc/<pid>/environ`, `maps` or `mem`.
- It never requests a content-bearing endpoint.
- It never stores prompt text or generated text.

## Logs and their growth

The observer's records and the history files are append-only and Saint never trims them. `check-log.jsonl` grows without bound (one line per check run). Log size is measured in the cost section of the [README](../README.md#what-it-costs-to-run).

## One known broad filter

Log-line filtering is a keyword filter. In a live run it also kept llama.cpp progress lines ("prompt processing, n_tokens = ...") and the "graphs reused" / "graph reallocs" lines. These are counters, not prompt or generated text, but the filter is broader than "timing lines only".

## Sharing results

If you share a report, share hardware class and numbers only; no paths, no prompts, no generated text, no hostnames or usernames. The same standard the repo holds itself to.
