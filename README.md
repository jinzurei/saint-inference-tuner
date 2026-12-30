![Pixel-art banner: a glowing winged angel with a halo stands with wings spread over a dark landscape, holding the raised hand of a small figure beside it.](assets/saint-banner-top-960x540.png)

# Saint: automatic regime-aware tuning layer for local inference

> Saint watches your local engine, recognizes when it is in a regime where a measured setting helps, and, only with your approval, applies that setting and checks that the output is unchanged.

To our knowledge, Saint is the first tool to do each of these for local AI:

- **Tune a running engine safely (since v0.1.0, December 9, 2026).** Saint watches the engine you already run and suggests a change when its logs show that a measured setting applies. It asks before every change and undoes it automatically if a fixed test prompt produces different output.
- **Share a language model setup as a picture (since v0.2.0).** Saint turns your engine settings into a card with a scannable QR code. The settings are inside the code itself, so anyone can scan or copy it and import the setup offline.

The card is a 1200x1200 PNG with a name you choose and a checksummed SAINT1 code. It includes hardware specs only if you opt in, and Saint runs safety checks on import; importing only inspects the setup and applies nothing.

Saint is more than that: the multi-engine, multi-OS tool that gives anyone the chance to run local AI, and we will keep building on it. Saint recommends and checks engines through its engine recommender, engine catalog and engine adapters, not llama.cpp alone, and the detected OS, the macOS and Windows command notes, and unknown-OS refusal are shown for every feature. Linux is verified live on real hardware; macOS and Windows ship runnable, unit-tested native commands (with live Mac and Windows GPU benchmarks coming post-release).

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25031686.svg)](https://doi.org/10.5281/zenodo.25031686)

![Paired bar chart of decode speed in tokens per second, mmap versus direct I/O, for memory-capped runs, in three panels, one per quant (Q4_K_M, Q6_K, Q3_K_S). Each pair of bars is one cgroup memory limit: Q4_K_M at 6, 7.5, 8, 8.5 and 9 GiB; Q6_K at 6, 8, 9 and 10 GiB; Q3_K_S at 7.5, 8 and 8.5 GiB. The gray mmap bar (direct I/O forced off) is between 1.08 and 4.30 tokens per second and the blue direct I/O bar is between 5.08 and 13.66; in every pair the direct I/O bar is higher.](figures/top-decode-bars.png)

*Decode speed on the author's machine under memory limits, direct I/O vs mmap forced off. Saint checks whether your engine's log shows the measured regime and, with your approval, applies it and checks that output is unchanged.*

**Status:** v0.2.0 ("The Ascend Update") is the multi-engine, multi-OS, terminal-native local AI tuner (no web UI): one-command `saint ascend`, the interactive terminal Custom Build Studio (`saint studio`), runnable launch commands across 6 engines, and offline build sharing with `saint share`. It builds on the observer, the engine recommender and the engine catalog, plus one approval-gated setting (`saint-tuner apply`). Saint changes no engine setting without your explicit approval each time; every change is logged and reversible. Linux is verified live on real hardware; macOS and Windows ship runnable, unit-tested native commands (with live Mac and Windows GPU benchmarks coming post-release). The trust ladder: observer, then approval-gated apply of one evidence-backed setting (both in v0.2.0), then advisor, then controller.

**Jump to:** [Quickstart](#quickstart) | [How it works](docs/HOW_IT_WORKS.md) | [Safety](docs/SAFETY.md) | [Privacy](docs/PRIVACY.md) | [Cost](#what-it-costs-to-run) | [Compatibility](#compatibility) | [Limits](#limits) | [Contributing](#contributing)

**Help wanted:** Saint has been measured on one machine. If you run it on yours, [share what you saw](https://github.com/jinzurei/saint-inference-tuner/discussions/1). See [Contributing](#contributing) and [CONTRIBUTING.md](CONTRIBUTING.md) for the other ways to help.

Package / repo slug: `saint-inference-tuner`. Commands: `saint` and `Saint`, alongside `saint-tuner` (the command `saint-observer` is kept as an alias).

## Abstract

Local AI is incredible, but for many people it has a major issue: a skill gap can keep someone with capable hardware from running it to its full potential. Saint is built to help bridge that gap. Version 0.2.0 builds on that: it watches your engine, recommends and checks engines through the engine recommender, the engine catalog and the engine adapters (not llama.cpp alone), and for one measured setting on MoE models it proposes the change only where the evidence covers your case, and applies it only with your approval.

Mixture-of-experts (MoE) models make large language models practical on small GPUs by keeping most of their experts in host memory. How those experts are then read decides how fast the model decodes, and the best setting depends on the regime the machine is in: how much memory is free, what else is running, how long the prompt is. Saint is a small tool that watches a local engine (a llama.cpp `llama-server` or a compatible server, or any engine the engine catalog and adapters cover), labels the regime, and can apply one evidence-backed setting, but only after you type y on your terminal, and only after it has checked that the engine's output is identical before and after.

The evidence behind that setting is a controlled comparison on one machine: across three quantizations of one MoE model and 12 memory-capped conditions (75 paired runs), direct I/O reads for the MoE expert cache decoded faster than the default memory-mapped path in every pair, at 5.08 to 13.66 tokens per second against 1.08 to 4.30. Those numbers come from one machine. The tool is model-agnostic: it works with whatever model your llama.cpp-compatible server runs.

The Ascend Update adds the v0.2.0 kit on top of that:

- **One command, and a terminal studio.** `saint ascend` scans this machine and prints a ranked upgrade plan. The interactive terminal Custom Build Studio (`saint studio`) lets you shape a build yourself, in the terminal.
- **Six engines.** Saint prints runnable launch commands for llama.cpp, ik_llama.cpp, mlx_lm, vllm, sglang and strata, with native command forms for Linux, macOS and Windows. For strata on a 16 GB class GPU at long context, it adds the `GLIMMER_PREFILL_CHUNK` long-context prefill guard.
- **Offline build sharing.** `saint share` packs a build into a checksummed `SAINT1` code, with `--qr` for a terminal QR code, `--json` for JSON with the code and a QR SVG, and `--card` for a zero-dependency 1200x1200 LED PNG share card. `--card-title` names your build on the card, and `--card-out` picks the output path and refuses to overwrite an existing file. Hardware specs stay out unless you opt in with `--include-hardware`, and paths, usernames and hostnames are never included. `saint import` inspects a code offline with strict anti-nuke checks and never applies or launches anything on its own.

**Tested on:** Laplace, v0.2.0, a Qwen4-35B-A3B MoE model on llama.cpp b12977, 18 runs: stock 65.09 tok/s decode, 1,004.5 tok/s long-prompt prefill and 10.38 GiB RSS; with the Saint stacked stock-weight build, 69.77 tok/s decode, 1,121.3 tok/s prefill and 7.23 GiB RSS (-30.3% RAM). The opt-in `-ub 1024` setting, which changes output, reached 1,446.6 tok/s prefill (+44%).

**Tested on:** Laplace, v0.2.0, a Qwen3-8B dense model on llama-server b12728, 18 runs: stock 80.78 tok/s with 11.04 GiB peak VRAM at 40,960 context; with the Studio build `-c 4096 -ngl 99 -lm auto -ctk f16 -ctv f16`, 80.75 tok/s with 5.94 GiB peak VRAM (-46.2%, 5.10 GiB freed, 18/18 token-exact).

These v0.2.0 numbers sit alongside the v0.1.0 direct-I/O MoE proof below (12 of 12 conditions, 75 of 75 pairs). Like those, they come from one machine.

## The problem

Running a local model is easy to start and hard to tune. The engines are powerful and configurable, but knowing which settings matter, and when, takes experience that most people never had to build. That skill gap can leave capable hardware running well below what it can do. Saint is meant to close part of it: it watches your engine, gives a coarse label for the regime it is in, and, for one measured setting today, proposes a change only where the engine's own log shows the case the evidence covers.

Local inference engines expose many settings, and the right values are not constant. Two examples from this project's own measurements, both on the author's machine:

- **Memory-capped decoding.** With the MoE expert cache configured and experts kept in host memory, the same model decoded at 1.08 to 4.30 tokens per second on the default path and 5.08 to 13.66 with direct I/O, in 12 memory-capped conditions. Which one you get depends on a setting most people never look at.
- **Prompt length.** In the project's profiles for a different setting, `--no-op-offload`, a long prompt (13,190 to 13,235 tokens) reached its first token in 16.9 s against 28.8 s without it, while short prompts with a drafter resident decoded 4.76% slower, a candidate and not a verdict ([details](docs/HOW_IT_WORKS.md#the-measured-profiles)). The winner changes with the regime.

A **regime** is the combination of conditions that decides which setting is best: machine use, memory state, session source, prompt size, whether a drafter is resident. Tuning once and forgetting does not follow the regime. Tuning by hand needs a person who knows to look. Saint's aim is to notice the regime, say what the evidence covers, and leave the decision to you.

## What Saint does

1. **Observes.** A manual-start observer samples the OS and, while the engine's unit is active, three read-only endpoints and the engine's timing lines. It never restarts or reconfigures the engine and never sits in the request path.
2. **Labels the regime.** It writes a coarse regime record every 60 seconds.
3. **Checks.** `saint-tuner check` probes a running server against a five-requirement adapter contract and prints PASS or FAIL for each.
4. **Applies, only with your approval.** `saint-tuner apply` proposes exactly one setting, `LLAMA_MOE_CACHE_DIRECT_IO=1`, and only where the engine's own log shows the case the measured data covers. It shows the exact diff, applies after you type y on the terminal, checks that output stayed identical, and rolls back on any failure.

**Saint changes no engine setting without your explicit approval each time; every change is logged and reversible.**

The observer, `check` and `report` never send inference. Only `saint-tuner apply` does, only after an explicit y, with one fixed test prompt. Details: [Safety](docs/SAFETY.md) and [Privacy](docs/PRIVACY.md).

### Ascend

`saint-tuner ascend` is the single-command, full read-only upgrade scanner for this machine. One run collects every upgrade check: the OS, model discovery, memory, CPU topology, the engine catalog and engine recommendation, the upgrade stack, speed levers, idle hardware (iGPU, NPU, Optane, second GPU), autofit, bandwidth pools, cold experts, the CUDA runtime, prompt cache, and the roofline. It also lists the opt-in gpu-unlock and the output-changing hints. It never installs, downloads, starts, applies or edits anything.

It prints a ranked plan in three sections: stock-weight (lossless) upgrades, opt-in "changes output" upgrades, and opt-in at-your-own-risk hardware upgrades. Hardware upgrades come with a warning, a fallback and a note that applying needs explicit yes per GPU and per part; wording on every line removes no legal liability. Linux is verified live on real hardware; macOS and Windows ship runnable, unit-tested native commands (with live Mac and Windows GPU benchmarks coming post-release). When the OS is unknown, Saint prints exactly: "Saint could not confirm support on this machine, so it will not recommend this."

```sh
saint-tuner ascend                                  # one read-only run
saint-tuner ascend --model ~/models/model.gguf      # with a model path
saint-tuner ascend --dirs ~/models --json           # machine plus models, JSON
saint-tuner ascend --technical                      # technical detail view
saint-tuner ascend --dry-run                        # print the plan, no prompt, no writes
saint-tuner ascend --no-prompt                      # print the plan, no prompt
saint-tuner ascend --yes                            # non-interactive Tier 1 apply
saint-tuner ascend --yes --apply-dir ~/.config/saint-tuner/ascend
```

By default the command is read-only: it prints the full plan and never prompts or writes anything. On a TTY, after printing the plan, it asks `Apply? y/N` only when the OS is confirmed; the default is No (empty, n, no, EOF or Ctrl-C), which makes no changes. Answering y/yes writes the Tier 1 safe stock-weight profile (with a timestamped backup of the existing profile if one is present, and one audit line) and prints the saved profile path, backup path, audit log path and an exact undo command. Only on that interactive TTY flow does it then ask `Include opt-in "changes output" tweaks? This changes model output. y/N`; Tier 1 does not auto-apply Tier 2 or Tier 3, and Tier 3 hardware tweaks are never auto-applied (each stays manual with explicit rollback commands). `--dry-run`, `--no-prompt`, `--json` and non-TTY stdin never prompt and never write. `--yes` applies Tier 1 only, skipping the prompt; `--yes` never auto-applies Tier 2 or Tier 3. The applied profile, timestamped backups and audit log are written to `--apply-dir PATH`, `SAINT_ASCEND_DIR` or `~/.config/saint-tuner/ascend`.

Every check that is unavailable (for any reason) is recorded as unavailable with the reason, and the rest of the plan still prints.

## How it works

![Architecture diagram with three layers. Engines (llama.cpp llama-server and llama.cpp-family servers) are at the top. Saint's engine-neutral core is in the middle: adapters, regime classification, profiles and reports. OS telemetry (/proc, /sys, cgroup, PSI, nvidia-smi) is at the bottom. Adapters read the engines over the 127.0.0.1 API and logs, the observer reads the OS, and outputs are written to data/ and reports/.](figures/architecture.svg)

The observer samples the OS every 5 seconds by default and labels the regime each minute. `check` confirms an engine behaves the way the adapter expects. `apply` is off unless your adapter config says `apply = enabled`, and then it asks y/N every time. The quality gate sends the same fixed greedy prompt twice before the change and twice after the restart; all four token hashes must be identical, or the change is rolled back automatically. Direct I/O changes how expert bytes are read, not the math, so identical output is the quality proof. Every verdict goes to an append-only log. The full account is in [How it works](docs/HOW_IT_WORKS.md); the knobs are in [Configuration](docs/CONFIGURATION.md).

`apply-log.jsonl` records every quality-gate verdict and each `check` run appends one JSON line to `check-log.jsonl`; both files are append-only: nothing in them is ever overwritten, truncated or deleted.

## Results

![Scatter chart of direct I/O decode speedup over mmap, in percent, against the expert-to-memory ratio, from 1.4 to 3.9. Three series, one per quant: Q4_K_M, Q6_K and Q3_K_S. Every point is above 200 percent, and the published 95 percent confidence intervals are drawn as error bars. No line joins the points.](figures/crossover.png)

*Measured on the project's machine; details in the [linked comment](https://github.com/ggml-org/llama.cpp/pull/33698#issuecomment-7518287949).*

The gray bars in the chart at the top are mmap (forced off), the blue bars direct I/O. Each pair of bars is one cgroup memory limit, three quantizations, 12 limits in all. In 12 of 12 conditions, and in all 75 pairs, direct I/O decoded faster than the default path. The median 64-token decode gain per condition ranged from +216% to +388%, with the lowest 95% interval bound at +201%; the expert-to-memory ratio the engine logged ranged from 1.40 to 3.86.

**Tested on:** one workstation (bare metal, cgroup memory limits of 6 to 10 GiB), llama.cpp `llama-server` with the MoE cache direct I/O of pull request 33698, the official Qwen3-30B-A3B Q4_K_M and Q6_K files and a third-party Q3_K_S imatrix quant. Fixed prompts, greedy decoding, alternating arm order, the model file evicted from the page cache before every run.

What this does and does not show:

- It shows that, on that machine and in those conditions, direct I/O decoded faster in every measured pair, and that outputs were identical in every valid pair.
- It does not show that the same gain appears on other hardware, other models or other memory conditions. The points come from separate sessions, so no curve is drawn or fitted through them.
- It does not name a cause. Reports from other hardware are how this gets tested.

The raw records, the analysis code and the status documents are in [`evidence/crossover/`](evidence/crossover/README.md); the profiles and their measured numbers are in [How it works](docs/HOW_IT_WORKS.md#the-measured-profiles).

## What it costs to run

Everything below was measured on one machine on 2026-12-09: an AMD Ryzen 7 9700X (8 cores, 16 threads), 14 GB of memory, Linux 7.3.6, Python 3.14.10. **No inference engine was running**, so the observer sampled the operating system only. Treat these numbers as the floor, not as a promise for your setup.

| What | Measured |
|---|---|
| Observer, 10 minutes at the default 5 second interval | average 0.19% of one core (1.13 s of CPU in 601 s); busiest single second 5%; resident memory at most 28 MB |
| Observer log growth | 88,523 bytes in 10 minutes, about 0.5 MB per hour |
| Observer bytes passed to write calls | 100,611 in 10 minutes, about 0.6 MB per hour (the log plus a small state file) |
| `saint-tuner once` (one sample) | 0.08 s wall, 0.07 s of CPU, 28 MB resident (median of 10 runs) |
| `saint-tuner check` | 0.06 s wall, 0.06 s of CPU, 30 MB resident (median of 10 runs) |
| For comparison: an empty Python start | 0.006 s wall, 0.005 s of CPU, 14 MB resident |

How to read this:

- **Light enough to leave on.** A single core is mostly idle. Disk use is a few hundred kilobytes an hour, and Saint never trims its logs, so plan for it; see log rotation in [Configuration](docs/CONFIGURATION.md#log-rotation).
- **No GPU use** unless you pass `--gpu`, which queries `nvidia-smi` only while the engine is active.
- **`check` was timed on its failing path.** With no server it stops after the health probe (exit code 4). Against a running server it also makes the slots and metrics requests, which were not timed.
- **Not measured:** the observer with a live engine, where each interval adds three local requests and tailing of the engine log; and `saint-tuner apply`, which restarts your engine and sends four fixed test prompts. Both depend on your engine.
- **One machine, one day.** These are single-machine measurements, not benchmarks.

## Quickstart

Requirements: Linux (verified live on real hardware). macOS and Windows ship runnable, unit-tested native commands (with live Mac and Windows GPU benchmarks coming post-release). Python 3.9+, standard library only. The test suite is run on Python 3.9, 3.12 and 3.14. GPU is optional: `nvidia-smi` is queried only with `--gpu`. Any model a compatible server runs, dense or MoE.

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install .
saint-tuner --help
```

Or run it in place from a checkout: `PYTHONPATH=src python3 -m saint_observer.cli once`.

Then, with your engine running:

```sh
saint-tuner once                                       # one sample, printed, nothing changed
saint-tuner check --backend http://127.0.0.1:18080     # PASS or FAIL per requirement
saint-tuner run --duration 600                         # observe for ten minutes, records to ./data
saint-tuner report --date YYYY-MM-DD                   # daily report to ./reports
```

`saint-tuner apply` is off by default. To try it, read [Safety](docs/SAFETY.md) first, then set `apply = enabled` in your adapter config file. Your unit name, log file and server URL are settings: see [Configuration](docs/CONFIGURATION.md).

The observer reads the engine's endpoints only while a systemd user unit you name (`--unit`) is active, and tails a log file or the journal you name (`--log-source`); `check` needs only the server URL. Both names are settings you change, see [Configuration](docs/CONFIGURATION.md).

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

## Limits

- Regime axes load, prompt and drafter are not yet derived from request data
  by the observer (its regime records label only machine_use, zram,
  session_source and lab), so profiles keyed on those axes show `no profile`
  or `unmeasured` for now. Request stats in the report come from log timing
  lines only (source=log).
- One generalized adapter ships in v0.2.0, with llama-server defaults, and the engine recommender and engine catalog recommend and check engines other than llama.cpp. `saint-tuner check`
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
- The observer's own overhead was measured once, on one machine with no engine running (see What it costs to run). With a live engine it has not been measured.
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
- apply and rollback verified live (2026-12-09) against llama-server built from the pull request, on one machine in one session: output unchanged, decode 10.13 to 33.62 tokens per second warm.

## Reproduce

- Recompute every number in the chart data from the raw run records, with the standard library only: `python3 evidence/crossover/reproduce_csv.py`
- Confirm the chart images were made from the current data and settings: `make figures-check` (standard library only). `make figures` regenerates them and needs matplotlib, an optional extra: `pip install .[figures]`.
- Run the test suite: `python3 -m unittest discover -s tests`
- The chart data is `figures/data/crossover.csv` (source notes in `figures/data/SOURCE.txt`). It is the set of published numbers from the comment on llama.cpp pull request 33698.
- Repository layout: package source is in `src/`, tests in `tests/`, user docs in `docs/`, campaign notes in [`docs/notes/`](docs/notes/README.md), benchmarks in `bench/`, retained campaign measurements in [`bench/campaigns/`](bench/campaigns/README.md), figures in `figures/`, and banner art in `assets/`.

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

## Contributing

Saint is early and it grows by being run on hardware its author does not have. Contributions of every size are welcome, and you do not need to be an expert to help.

- **Run it and tell us what you saw.** Post in the [Share your results](https://github.com/jinzurei/saint-inference-tuner/discussions/1) thread (Discussions #1) with the template above.
- **Add or verify an engine adapter.** Run `saint-tuner check --backend <url>` on another llama.cpp-compatible server and share the output; servers that pass go into the Compatibility table with a date.
- **Report issues.** What you ran, what you expected, what happened.
- **Improve the docs.** If a page lost you, that is a bug worth fixing.

[CONTRIBUTING.md](CONTRIBUTING.md) has the setup, the rules, and a list of good first ideas.

## Cite

If you use Saint or its measurements, please cite the repository. Use the concept DOI 10.5281/zenodo.25031686 to cite all versions, or the version DOI 10.5281/zenodo.25031687 to cite v0.1.0.

```bibtex
@software{saint_inference_tuner_2026,
  author = {jinzurei},
  title  = {Saint: automatic regime-aware tuning layer for local inference},
  year   = {2026},
  url    = {https://github.com/jinzurei/saint-inference-tuner},
  doi    = {10.5281/zenodo.25031686},
  note   = {Version 0.2.0}
}
```

## License

Apache License 2.0. See `LICENSE` and `NOTICE`.

Banner art: [animated version](assets/saint-banner-960-25fps.gif) (4.5 MB).
