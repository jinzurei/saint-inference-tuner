"""Approval-gated runner for a caller-supplied saint-spec executable."""
import os
import shlex
import subprocess
import sys


def build_command(args):
    """Validate inputs and return the saint-spec argv plus output-change label."""
    engine = os.path.abspath(os.path.expanduser(args.engine))
    model = os.path.abspath(os.path.expanduser(args.model))
    if not os.path.isfile(engine) or not os.access(engine, os.X_OK):
        raise ValueError("the caller-supplied --engine must be an executable file")
    if not os.path.isfile(model):
        raise ValueError("--model must name an existing file")
    if not isinstance(args.prompt, str) or not args.prompt.strip():
        raise ValueError("--prompt must not be empty")
    if "\0" in args.prompt:
        raise ValueError("--prompt cannot contain a NUL character")

    n_predict = args.n_predict
    k = args.k
    if isinstance(n_predict, bool) or not isinstance(n_predict, int) or n_predict < 1:
        raise ValueError("--n-predict must be a positive integer")
    if isinstance(k, bool) or not isinstance(k, int) or k < 0:
        raise ValueError("--k must be an integer >= 0")

    command = [
        engine, "-m", model, "-p", args.prompt, "-n", str(n_predict),
        "--saint-mode", "fixed", "--saint-k", str(k),
    ]
    changes_output = k > 0
    if not changes_output:
        if (args.enable_drafting or args.draft_model or args.spec_type
                or args.max_k is not None):
            raise ValueError("K=0 runs with drafting off; omit all draft options")
        command.append("--saint-no-draft")
    else:
        if not args.enable_drafting:
            raise ValueError("K>0 requires explicit --enable-drafting")
        if not args.draft_model:
            raise ValueError("K>0 requires --draft-model PATH")
        if not args.spec_type:
            raise ValueError("K>0 requires --spec-type TYPE")
        if (isinstance(args.max_k, bool) or not isinstance(args.max_k, int)
                or args.max_k < 1):
            raise ValueError("K>0 requires a positive --max-k")
        if k > args.max_k:
            raise ValueError("--k must not exceed --max-k")
        draft_model = os.path.abspath(os.path.expanduser(args.draft_model))
        if not os.path.isfile(draft_model):
            raise ValueError("--draft-model must name an existing file")
        command.extend([
            "-md", draft_model, "--spec-type", args.spec_type,
            "--spec-draft-n-max", str(args.max_k),
        ])

    if args.ctx_size is not None:
        if isinstance(args.ctx_size, bool) or not isinstance(args.ctx_size, int) or args.ctx_size < 1:
            raise ValueError("--ctx-size must be a positive integer")
        command.extend(["--ctx-size", str(args.ctx_size)])
    if args.threads is not None:
        if isinstance(args.threads, bool) or not isinstance(args.threads, int) or args.threads < 1:
            raise ValueError("--threads must be a positive integer")
        command.extend(["--threads", str(args.threads)])
    if args.n_gpu_layers is not None:
        if (isinstance(args.n_gpu_layers, bool)
                or not isinstance(args.n_gpu_layers, int)
                or args.n_gpu_layers < 0):
            raise ValueError("--n-gpu-layers must be an integer >= 0")
        command.extend(["--n-gpu-layers", str(args.n_gpu_layers)])
    return command, changes_output


def cmd_spec_run(args, out=None, err=None, runner=None, confirm=None):
    """Preview by default; run only after --yes or an explicit UI confirmation."""
    out = sys.stdout if out is None else out
    err = sys.stderr if err is None else err
    try:
        command, changes_output = build_command(args)
    except (TypeError, ValueError, OSError) as exc:
        print("spec-run: %s" % exc, file=err)
        return 2

    print("Preview: " + shlex.join(command), file=out)
    if changes_output:
        print("K>0 drafting changes output relative to no-draft greedy; "
              "general output identity is not guaranteed.", file=out)
    else:
        print("K=0; drafting is off.", file=out)

    approved = bool(args.yes)
    if not approved and confirm is not None:
        approved = bool(confirm())
    if not approved:
        print("Preview only: nothing was run; add --yes to execute.", file=out)
        return 0

    print("Running only the caller-supplied saint-spec executable.", file=out)
    out.flush()
    try:
        result = (subprocess.run if runner is None else runner)(command, check=False)
    except (OSError, ValueError) as exc:
        print("spec-run: could not run saint-spec: %s" % exc, file=err)
        return 2
    return result.returncode
