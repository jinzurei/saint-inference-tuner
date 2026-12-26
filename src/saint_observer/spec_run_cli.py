"""Approval-gated runner for a caller-supplied saint-spec executable."""
import json
import os

import shlex
import subprocess
import sys
import uuid


DEFAULT_ADAPTIVE_K_SET = "0,1,2,3,4,5,7"
IDENTITY_LABELS = (
    "vs_no_draft_k0",
    "vs_no_draft_k_gt_0",
    "vs_stock_speculative_equal_width",
)


def _is_under_system_tmp(path):
    """Return whether a path resolves to a system temp directory or a descendant of one."""
    import sys
    import tempfile

    resolved = os.path.realpath(os.path.abspath(path))
    roots = [
        os.path.realpath("/tmp"),
        os.path.realpath(tempfile.gettempdir()),
    ]

    if sys.platform == "darwin":
        roots.append(os.path.realpath("/private/var/folders"))
        roots.append(os.path.realpath("/var/folders"))

    if os.name == "nt":
        for var in ("TEMP", "TMP"):
            value = os.environ.get(var)
            if value:
                roots.append(os.path.realpath(value))

    for root in roots:
        try:
            if os.path.commonpath((resolved, root)) == root:
                return True
        except ValueError:
            continue
    return False


def _result_path(args):
    """Return a caller path or a unique, retained engine-result path."""
    path = getattr(args, "result", None)
    if path:
        path = os.path.abspath(os.path.expanduser(path))
        if _is_under_system_tmp(path):
            raise ValueError("--result must not point into /tmp")
        if os.path.exists(path):
            raise ValueError("--result already exists; saint-spec will not overwrite it")
        return path

    tmpdir = os.environ.get("TMPDIR")
    if tmpdir is not None:
        if not tmpdir:
            raise ValueError("TMPDIR must name an existing directory")
        if _is_under_system_tmp(tmpdir):
            tmpdir = None
        elif not os.path.isdir(tmpdir):
            raise ValueError("TMPDIR must name an existing directory")
    if tmpdir is None:
        workdir = os.getcwd()
        if _is_under_system_tmp(workdir):
            raise ValueError(
                "current working directory is /tmp or under /tmp; "
                "set TMPDIR to an existing directory outside /tmp")
        result_dir = os.path.join(workdir, "saint-spec-results")
    else:
        result_dir = os.path.abspath(tmpdir)

    while True:
        path = os.path.join(
            result_dir, "saint-spec-result-%s.json" % uuid.uuid4().hex)
        if not os.path.exists(path):
            return path


def _parse_k_set(value, max_k):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("--k-set must be a comma-separated list including 0")
    try:
        widths = [int(item.strip()) for item in value.split(",")]
    except ValueError:
        raise ValueError("--k-set must contain only integers")
    if any(width < 0 for width in widths):
        raise ValueError("--k-set widths must be >= 0")
    widths = sorted(set(widths))
    if 0 not in widths:
        raise ValueError("--k-set must include 0")
    widths = [width for width in widths if width <= max_k]
    if not any(width > 0 for width in widths):
        raise ValueError("--adaptive requires a positive --k-set width <= --max-k")
    return ",".join(str(width) for width in widths)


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
    mode = getattr(args, "mode", "fixed")
    if isinstance(n_predict, bool) or not isinstance(n_predict, int) or n_predict < 1:
        raise ValueError("--n-predict must be a positive integer")
    if isinstance(k, bool) or not isinstance(k, int) or k < 0:
        raise ValueError("--k must be an integer >= 0")
    if mode not in ("fixed", "adaptive"):
        raise ValueError("--mode must be fixed or adaptive")

    command = [
        engine, "-m", model, "-p", args.prompt, "-n", str(n_predict),
        "--saint-mode", mode,
    ]
    result_path = _result_path(args)
    command.extend(["--saint-out", result_path])

    if mode == "adaptive":
        if k != 0:
            raise ValueError("adaptive mode uses --k-set; --k must remain 0")
        if not args.draft_model:
            raise ValueError("adaptive mode requires --draft-model PATH")
        if not args.spec_type:
            raise ValueError("adaptive mode requires --spec-type TYPE")
        if (isinstance(args.max_k, bool) or not isinstance(args.max_k, int)
                or args.max_k < 1):
            raise ValueError("adaptive mode requires a positive --max-k")
        k_set = _parse_k_set(
            getattr(args, "k_set", DEFAULT_ADAPTIVE_K_SET), args.max_k)
        draft_model = os.path.abspath(os.path.expanduser(args.draft_model))
        if not os.path.isfile(draft_model):
            raise ValueError("--draft-model must name an existing file")
        command.extend([
            "--saint-k-set", k_set, "-md", draft_model,
            "--spec-type", args.spec_type,
            "--spec-draft-n-max", str(args.max_k),
        ])
        changes_output = True
    elif k == 0:
        if (args.enable_drafting or args.draft_model or args.spec_type
                or args.max_k is not None):
            raise ValueError("K=0 runs with drafting off; omit all draft options")
        command.extend(["--saint-k", "0", "--saint-no-draft"])
        changes_output = False
    else:
        command.extend(["--saint-k", str(k)])
        changes_output = True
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

    if mode == "fixed" and getattr(args, "k_set", None) is not None:
        raise ValueError("--k-set is only valid with --mode adaptive")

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


def _print_os_notes(out):
    """Explain the detected OS and OS differences (normal spec-run output)."""
    from . import oslayer
    sensor = oslayer.detect(which=lambda _name: None,
                            read_text=lambda _path: None,
                            run=lambda _argv: None)
    detected_os = sensor.get("os", "unknown") if isinstance(sensor, dict) else "unknown"
    os_name = {"linux": "Linux", "windows": "Windows", "macos": "macOS"}.get(detected_os)
    if os_name is None:
        print("Saint could not confirm support on this machine, so it will not recommend this.",
              file=out)
    else:
        print(oslayer.detected_os_phrase(sensor), file=out)
        print("Detected OS: %s." % os_name, file=out)
    print("OS differences: Linux needs a Linux-compatible engine build, Windows "
          "a Windows-compatible build, and macOS a macOS-compatible build. "
          "The JSON label reader is the same; this run does not confirm engine "
          "or model support on the other systems.", file=out)


def _report_identity(identity, out):
    """Print recorded bounded labels without treating them as accepted claims."""
    print("Bounded identity evidence (not accepted):", file=out)
    if (not isinstance(identity, dict)
            or any(not isinstance(identity.get(label), str)
                   or not identity[label] for label in IDENTITY_LABELS)):
        print("Identity labels unavailable: identity object is missing or malformed.",
              file=out)
    else:
        for label in IDENTITY_LABELS:
            print("  %s: %s" % (label, identity[label]), file=out)
    print("No general output identity or speedup is claimed.", file=out)
    print("Why it helps: You can see whether this run's settings are covered by "
          "recorded identity evidence.", file=out)
    print("Pros: makes the recorded coverage visible. Cons: bounded evidence "
          "can be mistaken for a general guarantee.", file=out)
    print("Technical detail: reads the three string fields from the successful "
          "--saint-out JSON and prints each value verbatim.", file=out)
    _print_os_notes(out)


def _report_result(path, out):
    """Report counters, switch events, and identity labels present in the JSON."""
    try:
        with open(path, "r", encoding="utf-8") as result_file:
            result = json.load(result_file)
    except (OSError, ValueError) as exc:
        print("Engine result unavailable at %s: %s" % (path, exc), file=out)
        _report_identity(None, out)
        return
    if not isinstance(result, dict):
        print("Engine result is not a JSON object: %s" % path, file=out)
        _report_identity(None, out)
        return

    _report_identity(result.get("identity"), out)

    widths = result.get("k_hist")
    if isinstance(widths, dict):
        try:
            counts = sorted(
                (int(width), count) for width, count in widths.items()
                if not isinstance(count, bool) and isinstance(count, int)
                and int(width) >= 0 and count >= 0)
            if len(counts) != len(widths):
                raise ValueError("invalid width histogram")
            text = ", ".join("K=%d: %d" % (width, count)
                             for width, count in counts)
            print("Observed draft-width counts: %s" % (text or "none recorded"),
                  file=out)
        except (TypeError, ValueError):
            print("Observed draft-width counts unavailable: invalid k_hist.",
                  file=out)
    else:
        print("Observed draft-width counts unavailable: k_hist not present.",
              file=out)

    events = result.get("switch_events")
    if isinstance(events, list) and all(isinstance(event, str) for event in events):
        print("Live session early-stop events: %s" %
              (", ".join(events) if events else "none recorded"), file=out)
    else:
        print("Live session early-stop events unavailable: "
              "switch_events not present.", file=out)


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
        _print_os_notes(out)
        return 0

    print("Running only the caller-supplied saint-spec executable.", file=out)
    out.flush()
    result_path = command[command.index("--saint-out") + 1]
    try:
        tmpdir = os.environ.get("TMPDIR")
        uses_cwd_fallback = (
            not getattr(args, "result", None)
            and (tmpdir is None or _is_under_system_tmp(tmpdir)))
        if uses_cwd_fallback:
            os.makedirs(os.path.dirname(result_path), exist_ok=True)
        result = (subprocess.run if runner is None else runner)(command, check=False)
    except (OSError, ValueError) as exc:
        print("spec-run: could not run saint-spec: %s" % exc, file=err)
        return 2
    if result.returncode == 0:
        print("Engine result retained at: %s" % result_path, file=out)
        _report_result(result_path, out)
    return result.returncode
