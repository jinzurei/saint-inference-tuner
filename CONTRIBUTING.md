# Contributing to Saint

Thank you for being here. Saint is young, it has been measured on one machine, and it gets better every time someone runs it on different hardware, points it at a different engine, or fixes a sentence that confused them. You do not need to be an expert. A good bug report or a clear "this part of the docs lost me" is a real contribution.

Contributions are welcome by pull request. Fork the repo, make your change on a branch, and open a pull request against main. If you would rather talk first, open an issue or a discussion.

## Ways to help

1. **Run it on your hardware and share what you saw.** This is the most useful thing you can do. Post in the pinned "Share your results" thread ([Discussions #1](https://github.com/jinzurei/saint-inference-tuner/discussions/1)) using the template in the README. Hardware class and numbers only: no paths, no prompts, no generated text, no hostnames or usernames. Reports from other hardware are how the evidence base grows.
2. **Add or verify an engine adapter.** Run `saint-tuner check --backend <url>` against a running server and paste the full output into an issue or a pull request. A server that passes all five requirements can be added to the Compatibility table with a date. A server that fails is also useful: the output shows which setting or timing pattern it needs.
3. **Report issues.** Include what you ran, what you expected, what happened, and the output of `saint-tuner --version`. Please leave out anything private: logs can be trimmed to the lines that matter.
4. **Improve the docs.** Typos, unclear steps, a missing example, a section that assumed too much. The pages are short on purpose; if one is hard to follow, that is a bug.
5. **Add tests.** A fix gets a test that fails without it. Tests that cover a case you hit are very welcome.

## Good first ideas

These are suggestions, not promises of a feature or a schedule. Pick one, say so in an issue so nobody duplicates it, and ask questions early.

- Run `saint-tuner check` against a llama.cpp-compatible server other than llama-server and share the output.
- Write the adapter config file for a server that logs timing lines to the journal, and add it to the docs as an example, with its `check` output.
- Make the built-in defaults model-neutral: the default unit name, the log file variable and the log archive helper still carry the author's setup name. Add neutral names and keep the old ones working as aliases, with tests.
- Measure the observer's overhead on your hardware with the method in the README cost section, and share the numbers and your hardware class.
- Read a page of the docs as a newcomer and send a pull request for every place you got stuck.
- Add a fixture test for a timing-line format you have seen that the built-in patterns miss.
- Reduce the known ruff baseline (82 findings) in one file, without changing behavior.
- Derive one more regime axis (load, prompt or drafter) from request data. This one is larger; open an issue first.

## Rules

1. All tests must pass. Run them with: python3 -m unittest discover -s tests
2. Changed code needs new tests. A fix gets a test that fails without it.
3. Any compatibility claim for a server must include the output of saint-tuner check. No exceptions. Run saint-tuner check --backend <url> against the running server and paste the full output into the pull request or issue.
4. Any measured claim must state how it was measured: the machine, the settings, the number of runs and the command or script used.
5. Pull requests must not delete existing data or docs. Add, do not remove. If something is wrong, mark it and say why.
6. Saint changes no engine setting without your explicit approval each time; every change is logged and reversible. The observer, `saint-tuner check` and `saint-tuner report` change no engine setting and must never send an inference request or request a content-bearing endpoint. Only `saint-tuner apply` may send its fixed test prompt, and only after an explicit y on the terminal. Product code must not delete files (no unlink, remove or rmtree, and no os.replace over an existing file); `tests/test_apply.py` scans the source (by syntax tree, aliases followed) for delete, rename, truncate and write-mode calls and allows only the reviewed uses it names; opening a log for append is allowed.

## Your first pull request

```sh
git clone https://github.com/jinzurei/saint-inference-tuner.git
cd saint-inference-tuner
python3 -m unittest discover -s tests      # standard library only, Python 3.9 or newer
```

Then make your change on a branch and open a pull request against main. Small pull requests are easier to review. Say what you changed and why, and how you checked it.

## Linting

The project is checked with ruff 0.17.6 using its default rule set plus the settings in pyproject.toml (evidence/ is excluded). Findings from that run are a known baseline of 82; new code should not add to it. CI runs the tests only, not ruff. CI runs them on Python 3.9 and 3.12 (the required checks) and, as an extra job, on 3.14.

Figure-touching pull requests must run `make figures-check` locally, because CI skips the figure checks.

## Repository layout

The GitHub root keeps the standard project files (`README.md`, `LICENSE`, `NOTICE`, `CHANGELOG.md`, `CONTRIBUTING.md`, `Makefile`, `pyproject.toml`, `.gitignore`). Code and records live in folders:

- `src/`: the `saint_observer` package
- `tests/`: the unittest suite
- `docs/`: user documentation
- `docs/notes/`: retained campaign notes, audits, and progress logs
- `bench/`: benchmark scripts and recorded runs
- `bench/campaigns/`: retained campaign measurement folders
- `bench/checks/`: retained live-check scripts
- `evidence/`: the crossover evidence bundle
- `figures/`: charts and the scripts that regenerate them
- `assets/`: banner and preview images
- `engine/`: the saint-spec C++ sources
- `bin/`: helper scripts
- `profiles/`: example profile data

Nothing in those folders is removed when the layout is cleaned up: files are moved, and history stays with them.

## Licensing

By contributing, you agree that your contribution is licensed under the Apache License 2.0. See LICENSE.

## Questions and new servers

Open an issue or a discussion. To propose support for a server, include the saint-tuner check output.
