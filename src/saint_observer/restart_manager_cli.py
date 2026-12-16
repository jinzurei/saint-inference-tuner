"""CLI for the report-only restart manager rules and explicit managed restarts.

The restart manager starts and stops only llama-server processes that Saint
started itself in this session, and every start or restart needs explicit
approval. By default this command only explains those rules and does not
create a run directory. An optional caller-supplied journal is read and
summarized. Managed mode is separately opt-in and interactive.
"""
import json
import math
import os
import re
import socket
import sys

from . import oslayer
from .knobs import SPEC_TYPES
from . import metrics_source, specdecode
from .spec_policy import KPolicy
from .restart_manager import NotApproved, NotOurs, RestartManager

UNKNOWN_PHRASE = oslayer.UNKNOWN_PHRASE
CONFIRMED_OS = ("linux", "windows", "macos")
_DRAFT_ACCEPTANCE = re.compile(
    r"draft acceptance\s*=\s*[0-9.]+\s*\(\s*(\d+)\s+accepted\s*/\s*(\d+)\s+generated\s*\)",
    re.IGNORECASE)
_DRAFT_COUNTER_NAMES = {
    "llamacpp:spec_decode_num_draft_tokens",
    "llamacpp_spec_decode_num_draft_tokens",
    "llamacpp:spec_decode_num_draft_tokens_total",
    "llamacpp_spec_decode_num_draft_tokens_total",
}
_ACCEPTED_COUNTER_NAMES = {
    "llamacpp:spec_decode_num_accepted_tokens",
    "llamacpp_spec_decode_num_accepted_tokens",
    "llamacpp:spec_decode_num_accepted_tokens_total",
    "llamacpp_spec_decode_num_accepted_tokens_total",
}


def _valid_rate(accepted, drafted):
    if not math.isfinite(accepted) or not math.isfinite(drafted) or drafted <= 0:
        return None
    rate = accepted / drafted
    return rate if 0.0 <= rate <= 1.0 else None


def _server_prometheus_acceptance(handle, fetch):
    text = fetch(handle.url.rstrip("/") + "/metrics")
    if text is None:
        return None
    samples = metrics_source.parse_prometheus(text)
    names = {sample.get("name") for sample in samples}
    if not names.intersection(_DRAFT_COUNTER_NAMES) or \
            not names.intersection(_ACCEPTED_COUNTER_NAMES):
        return None
    counters = specdecode.extract(samples)
    rate = _valid_rate(counters["accepted_tokens"], counters["draft_tokens"])
    if rate is None:
        return None
    return {"acceptance_rate": rate, "source": "prometheus",
            "accepted_tokens": counters["accepted_tokens"],
            "draft_tokens": counters["draft_tokens"]}


def _server_log_acceptance(handle):
    path = getattr(handle, "log_path", None)
    if not path:
        return None
    text = metrics_source.read_tail(path)
    if not text:
        return None
    latest = None
    for line in text.splitlines():
        match = _DRAFT_ACCEPTANCE.search(line)
        if not match:
            continue
        accepted, drafted = (float(match.group(1)), float(match.group(2)))
        rate = _valid_rate(accepted, drafted)
        if rate is not None:
            latest = {"acceptance_rate": rate, "source": "timing log",
                      "accepted_tokens": int(accepted), "draft_tokens": int(drafted)}
    return latest


def managed_server_acceptance(handle, metrics_fetch=None):
    """Prefer live counters, then the owned server's timing log."""
    fetch = metrics_fetch or metrics_source.default_fetch
    return (_server_prometheus_acceptance(handle, fetch) or
            _server_log_acceptance(handle))


def auto_draft_length(acceptance_rate):
    """Choose K from the measured rate using the existing conservative K policy."""
    policy = KPolicy(prior_accept=acceptance_rate, calib_steps=0, explore_every=0)
    return policy.best()


def os_explanation(sensor):
    """Explain the detected OS and how the restart manager differs by OS."""
    sensor = sensor if isinstance(sensor, dict) else {"os": "unknown"}
    os_name = sensor.get("os", "unknown")
    lines = ["Restart manager (read-only rules, no server is started or stopped):"]
    if os_name in CONFIRMED_OS:
        lines.append(oslayer.detected_os_phrase(sensor))
    else:
        lines.append(UNKNOWN_PHRASE)
    lines.extend((
        "  Linux: ownership is checked with the pid and the kernel start time from /proc/<pid>/stat, so a reused pid is refused.",
        "  Windows: there is no Linux /proc/<pid>/stat start time, so this ownership check is not confirmed on Windows.",
        "  macOS: there is no Linux /proc/<pid>/stat start time, so this ownership check is not confirmed on macOS.",
    ))
    if os_name == "linux":
        lines.append("This command only reports the rules. It does not start, stop, or restart a server.")
    elif os_name in ("windows", "macos"):
        lines.append("Saint will not recommend a restart on this OS, because the Linux pid start-time check is not confirmed here.")
    else:
        lines.append("Saint will not recommend a restart while OS support cannot be confirmed.")
    return "\n".join(lines)


def rules_text():
    return "\n".join((
        "Restart manager rules (read-only)",
        "Saint starts and stops only llama-server processes that Saint started itself in this session.",
        "Every start or restart needs explicit approval.",
        "Saint never touches systemd units, a server the user started, or any process it did not start.",
        "A stop checks both the pid and the kernel start time recorded at launch, so a reused pid is refused.",
        "A restart is skipped when the predicted gain is not greater than the restart cost.",
        "The journal is append-only. Nothing is ever deleted.",
        "This command does not start, stop, or restart a server, and it does not create a run directory.",
    ))


def summarize_journal(path):
    counts = {}
    lines_read = 0
    with open(path, "r", encoding="utf-8") as handle:
        for raw in handle:
            raw = raw.strip()
            if not raw:
                continue
            lines_read += 1
            try:
                row = json.loads(raw)
            except ValueError as error:
                raise ValueError("journal line %d is not JSON: %s" % (lines_read, error))
            if not isinstance(row, dict) or "event" not in row:
                raise ValueError("journal line %d has no event" % lines_read)
            event = str(row["event"])
            counts[event] = counts.get(event, 0) + 1
    return {"path": path, "lines": lines_read, "events": counts}


def render_journal(summary):
    lines = [
        "Journal summary (read-only): " + summary["path"],
        "Lines read: %d" % summary["lines"],
    ]
    if summary["events"]:
        for event in sorted(summary["events"]):
            lines.append("  %s: %d" % (event, summary["events"][event]))
    else:
        lines.append("  no events")
    lines.append("The journal was read only. Nothing was started, stopped, restarted, or written.")
    return "\n".join(lines)


def _read_approval(prompt, out, input_fn):
    print(prompt + " [y/N] ", end="", file=out, flush=True)
    return input_fn().strip().lower() in ("y", "yes")


def managed_port_error(port):
    """Return a refusal reason unless port is a free managed loopback port."""
    if not isinstance(port, int) or port < 1024 or port > 65535 or port == 8080:
        return "port must be 1024..65535 and cannot be 8080"
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(("127.0.0.1", port))
    except OSError as error:
        return "managed port is already in use or unavailable (%s)" % error
    return None


def _managed_restart(args, os_name, stream, error_stream, input_fn, manager_factory):
    if os_name != "linux":
        print("restart-manager: managed restarts require confirmed Linux /proc ownership checks",
              file=error_stream)
        return 2
    if not getattr(args, "approve_start", False):
        print("restart-manager: managed mode requires --approve-start", file=error_stream)
        return 2
    if getattr(args, "input_fn", None) is None and not sys.stdin.isatty():
        print("restart-manager: managed mode requires an interactive terminal; no server was started",
              file=error_stream)
        return 2
    model = getattr(args, "model", None)
    run_dir = getattr(args, "run_dir", None)
    port = getattr(args, "port", None)
    draft_length = getattr(args, "draft_length", None)
    gpu_layers = getattr(args, "gpu_layers", None)
    gpu_layers_draft = getattr(args, "gpu_layers_draft", None)
    spec_type = getattr(args, "spec_type", None) or "none"
    draft_model = getattr(args, "draft_model", None)
    argv_draft_layers = []
    if not model or not os.path.isfile(model):
        print("restart-manager: --model must name an existing model file", file=error_stream)
        return 2
    if not run_dir:
        print("restart-manager: managed mode requires --run-dir (a fresh directory)", file=error_stream)
        return 2
    port_error = managed_port_error(port)
    if port_error:
        print("restart-manager: --port %s" % port_error, file=error_stream)
        return 2
    if not isinstance(draft_length, int) or draft_length < 0:
        print("restart-manager: --draft-length must be a non-negative integer", file=error_stream)
        return 2
    if gpu_layers is not None and (not isinstance(gpu_layers, int) or gpu_layers < 0):
        print("restart-manager: --gpu-layers must be a non-negative integer", file=error_stream)
        return 2
    if gpu_layers_draft is not None and \
            (not isinstance(gpu_layers_draft, int) or gpu_layers_draft < 0):
        print("restart-manager: --gpu-layers-draft must be a non-negative integer",
              file=error_stream)
        return 2
    if spec_type not in SPEC_TYPES:
        print("restart-manager: --spec-type must be one of %s"
              % ", ".join(SPEC_TYPES), file=error_stream)
        return 2
    if spec_type.startswith("draft-"):
        if not draft_model or not os.path.isfile(draft_model):
            print("restart-manager: draft-based --spec-type requires an existing --draft-model",
                  file=error_stream)
            return 2
        if gpu_layers_draft is not None:
            argv_draft_layers = ["--gpu-layers-draft", str(gpu_layers_draft)]
    elif draft_model:
        print("restart-manager: --draft-model requires a draft-based --spec-type",
              file=error_stream)
        return 2
    elif gpu_layers_draft is not None:
        print("restart-manager: --gpu-layers-draft requires a draft-based --spec-type",
              file=error_stream)
        return 2

    def approval(text):
        if text.startswith("Saint wants to RESTART"):
            return _read_approval("Approve this restart?", stream, input_fn)
        if text.startswith("Saint wants to START"):
            return bool(getattr(args, "approve_start", False))
        return False

    try:
        manager = manager_factory(run_dir, approval)
    except OSError as error:
        print("restart-manager: could not create managed run directory (%s)" % error,
              file=error_stream)
        return 2
    argv = ["llama-server", "-m", model, "--host", "127.0.0.1",
            "--port", str(port), "--spec-type", spec_type,
            "--spec-draft-n-max", str(draft_length), "--metrics"]
    if gpu_layers is not None:
        argv.extend(["--gpu-layers", str(gpu_layers)])
    argv.extend(argv_draft_layers)
    if draft_model:
        argv.extend(["--model-draft", draft_model])
    print("Starting only the llama-server process launched by this command.", file=stream)
    try:
        handle = manager.start(argv, {}, port, "managed", "approved CLI-managed server")
    except (NotApproved, OSError, ValueError) as error:
        print("restart-manager: could not start managed server (%s)" % error, file=error_stream)
        return 2
    print("Managed server PID %s at %s; enter 'restart N', 'restart auto' "
          "between bursts, or 'quit' to stop."
          % (handle.pid, handle.url), file=stream)

    def argv_for_length(length):
        command = ["llama-server", "-m", model, "--host", "127.0.0.1",
                   "--port", str(port), "--spec-type", spec_type,
                   "--spec-draft-n-max", str(length), "--metrics"]
        if gpu_layers is not None:
            command.extend(["--gpu-layers", str(gpu_layers)])
        command.extend(argv_draft_layers)
        if draft_model:
            command.extend(["--model-draft", draft_model])
        return command

    while True:
        print("restart-manager> ", end="", file=stream, flush=True)
        raw_command = input_fn()
        if raw_command == "":
            print("Input closed; managed server remains running. Journal: %s"
                  % manager.journal, file=stream)
            return 0
        command = raw_command.strip()
        if command.lower() == "quit":
            if _read_approval("Approve stopping this Saint-started server?", stream, input_fn):
                try:
                    manager.stop(handle)
                except (NotOurs, OSError) as error:
                    print("restart-manager: could not stop managed server (%s)" % error,
                          file=error_stream)
                    return 2
                print("Managed server stopped.", file=stream)
                return 0
            print("Server remains managed; enter another command.", file=stream)
            continue
        parts = command.split()
        if len(parts) == 2 and parts[0].lower() == "restart" and \
                parts[1].lower() == "auto":
            measurement = managed_server_acceptance(
                handle, getattr(args, "metrics_fetch", None))
            if measurement is not None:
                manager.record_acceptance(
                    measurement["acceptance_rate"], measurement["source"],
                    server_log=getattr(handle, "log_path", None),
                    accepted_tokens=measurement["accepted_tokens"],
                    draft_tokens=measurement["draft_tokens"])
            else:
                try:
                    measurement = manager.latest_acceptance()
                except (OSError, ValueError) as error:
                    print("restart-manager: could not read recorded draft acceptance "
                          "(%s)" % error, file=error_stream)
                    continue
            if measurement is None:
                print("No measured draft acceptance is available from the managed "
                      "server's Prometheus counters, its timing log, or the restart "
                      "journal. Auto fallback: enter 'restart N' to choose a draft "
                      "length manually; no restart was attempted.", file=stream)
                continue
            rate = measurement["acceptance_rate"]
            new_length = auto_draft_length(rate)
            source = measurement.get("source", "journal")
            if source == "journal":
                source += " (%s)" % (measurement.get("measurement_source") or "prior measurement")
            if new_length == draft_length:
                print("Measured draft acceptance %.3f from %s; auto selected the "
                      "current draft length %d. No restart is needed."
                      % (rate, source, draft_length), file=stream)
                continue
            reason = ("restart auto used draft acceptance %.3f from %s to select "
                      "draft length %d; speculative decoding changes output"
                      % (rate, source, new_length))
            print("Measured draft acceptance %.3f from %s; restart auto proposes "
                  "draft length %d (changes output)."
                  % (rate, source, new_length), file=stream)
            try:
                updated = manager.restart(
                    handle, argv_for_length(new_length), {}, reason)
            except (NotApproved, NotOurs, OSError, ValueError) as error:
                print("restart-manager: restart failed (%s)" % error, file=error_stream)
                continue
            if updated is not None:
                handle = updated
                draft_length = new_length
                print("Managed server restarted with draft length %d (PID %s)."
                      % (new_length, handle.pid), file=stream)
            else:
                print("Restart was skipped; the current server remains running.", file=stream)
            continue
        if len(parts) == 2 and parts[0].lower() == "restart":
            try:
                new_length = int(parts[1])
                if new_length < 0:
                    raise ValueError()
            except ValueError:
                print("Enter a non-negative draft length: restart N", file=stream)
                continue
            try:
                updated = manager.restart(
                    handle, argv_for_length(new_length), {},
                    "approved CLI draft-length change (changes output)")
            except (NotApproved, NotOurs, OSError, ValueError) as error:
                print("restart-manager: restart failed (%s)" % error, file=error_stream)
                continue
            if updated is not None:
                handle = updated
                draft_length = new_length
                print("Managed server restarted with draft length %d (PID %s)."
                      % (new_length, handle.pid), file=stream)
            else:
                print("Restart was skipped; the current server remains running.", file=stream)
            continue
        if not command:
            print("Enter 'restart N', 'restart auto', or 'quit'.", file=stream)
        else:
            print("Unknown command. Enter 'restart N', 'restart auto', or 'quit'.",
                  file=stream)


def cmd_restart_manager(args, os_sensor=None, out=None, err=None):
    sensor = os_sensor if os_sensor is not None else oslayer.detect()
    stream = out if out is not None else sys.stdout
    error_stream = err if err is not None else sys.stderr
    if getattr(args, "manage", False):
        os_name = sensor.get("os", "unknown") if isinstance(sensor, dict) else "unknown"
        return _managed_restart(
            args, os_name, stream, error_stream,
            getattr(args, "input_fn", None) or sys.stdin.readline,
            getattr(args, "manager_factory", None) or RestartManager)
    journal = getattr(args, "journal", None)
    as_json = bool(getattr(args, "json", False))
    summary = None
    if journal:
        try:
            summary = summarize_journal(journal)
        except (OSError, ValueError) as error:
            print("restart-manager: could not read journal (%s)" % error, file=error_stream)
            print(os_explanation(sensor), file=error_stream)
            return 2
    os_name = sensor.get("os", "unknown") if isinstance(sensor, dict) else "unknown"
    if as_json:
        payload = {
            "read_only": True,
            "started_server": False,
            "stopped_server": False,
            "restarted_server": False,
            "os": os_name,
            "recommendation_withheld": os_name not in CONFIRMED_OS or os_name != "linux",
            "rules": rules_text().splitlines(),
            "journal": summary,
        }
        if os_name not in CONFIRMED_OS:
            payload["unsupported_notice"] = UNKNOWN_PHRASE
        print(json.dumps(payload, indent=2, sort_keys=True), file=stream)
        print(os_explanation(sensor), file=stream)
        return 0
    print(rules_text(), file=stream)
    if summary is not None:
        print(render_journal(summary), file=stream)
    print(os_explanation(sensor), file=stream)
    return 0
