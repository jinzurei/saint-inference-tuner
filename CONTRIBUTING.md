# Contributing

Contributions are welcome by pull request. Fork the repo, make your change on a branch, and open a pull request against main.

## Rules

1. All tests must pass. Run them with: python3 -m unittest discover -s tests
2. Changed code needs new tests. A fix gets a test that fails without it.
3. Any compatibility claim for a server must include the output of saint-tuner check. No exceptions. Run saint-tuner check --backend <url> against the running server and paste the full output into the pull request or issue.
4. Any measured claim must state how it was measured: the machine, the settings, the number of runs and the command or script used.
5. Pull requests must not delete existing data or docs. Add, do not remove. If something is wrong, mark it and say why.
6. Saint changes no engine setting without your explicit approval each time; every change is logged and reversible. The observer, `saint-tuner check` and `saint-tuner report` change no engine setting and must never send an inference request or request a content-bearing endpoint. Only `saint-tuner apply` may send its fixed test prompt, and only after an explicit y on the terminal. Product code must not delete files (no unlink, remove or rmtree, and no os.replace over an existing file); `tests/test_apply.py` scans the source (by syntax tree, aliases followed) for delete, rename, truncate and write-mode calls and allows only the reviewed uses it names; opening a log for append is allowed.

## Linting

The project is checked with ruff 0.17.6 using its default rule set plus the settings in pyproject.toml (evidence/ is excluded). Findings from that run are a known baseline of 82; new code should not add to it. CI runs the tests only, not ruff. CI runs them on Python 3.9 and 3.12 (the required checks) and, as an extra job, on 3.14.

Figure-touching pull requests must run `make figures-check` locally, because CI skips the figure checks.

## Licensing

By contributing, you agree that your contribution is licensed under the Apache License 2.0. See LICENSE.

## Questions and new servers

Open an issue or a discussion. To propose support for a server, include the saint-tuner check output.
