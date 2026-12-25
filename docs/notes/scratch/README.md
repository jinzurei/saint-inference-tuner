# Retained scratch path logs

These files record temporary directories and evidence paths from earlier local runs. They are kept so the history of those runs stays in the repository.

- [`.scratch-temp-paths.log`](.scratch-temp-paths.log): temp folders created by tests
- [`.spec7-evidence-path`](.spec7-evidence-path): retained SPEC7 evidence path
- [`BUCKWELL-TMPDIR-20261215-1630.log`](BUCKWELL-TMPDIR-20261215-1630.log): retained Buckwell test temp path

Later test runs may append more path logs in this folder. Those extra logs stay untracked unless they are added on purpose.
