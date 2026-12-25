# Buckwell adapter command correction

The adapter previously returned `SAINT_BUCKWELL_BIN --spec-type buckwell`, which did not match the direct Basalt invocation proven by the separate live smoke test. That accepted command form is:

```text
basalt --model FILE.basalt --tokens "1,2,3"
```

`launch_command` and `launch_plan` now require a caller-supplied model path and return the accepted argument structure with the configured binary. They only return command data; they do not execute Basalt. The plan stays opt-in and labeled `changes output`. A focused test checks the exact planned argv and absence of the rejected `generate` word.

The existing live generation was launched directly, not through this adapter. No GPU run was made for this adapter change, so item 35 remains in progress pending exercise of the adapter path.

Focused validation: all 6 tests in `test_buckwell_adapter.py` passed with the requested venv Python and this worktree's `src` on `PYTHONPATH`.

The command form matches the working Basalt invocation.

Changes no engine setting without your explicit approval each time; every change is logged and reversible.
