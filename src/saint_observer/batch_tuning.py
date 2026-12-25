"""Batch and thread candidate grid (build step 17).

Builds a small grid of -b/--batch-size, -ub/--ubatch-size, -t/--threads,
-tb/--threads-batch and -fa/--flash-attn candidates from the machine's core
counts and the GPU offload state, prunes it with simple rules, and returns
the top 3 for a paired A/B. Saint only proposes; the restart manager applies
behind approval.

Pruning rules:
  -ub <= -b, and -ub only from {256, 512, 1024, 2048}.
  CPU experts (--n-cpu-moe/-cmoe active): threads are the P-core count and
      the P-core count minus 1; batch threads match.
  Partial offload: threads are the P-core count and P + E, two options.
  Everything on the GPU: threads matter little, so the grid keeps 2
      candidates and leaves threads at the current value.
  -fa is offered as a single toggle candidate when it is not already "on",
      labeled "output-neutral, identity-checked" (numerics can differ, so
      the identity check decides; see knobs.py).

Ranking: a caller-supplied predict(candidate) -> tok/s drives
cost_model.rank_candidates when given; with no predictor the grid order is
kept (cost_model has no batch predictor of its own). All flag strings were
checked against bench/kimi-prompts/ref/ (both ref help files are
byte-identical, so no flag is single-build).
"""

import json
import sys

from saint_observer import cost_model, cpu_topology, knobs, oslayer

OFFLOAD_STATES = ("gpu", "partial", "cpu_experts")

UBATCH_CHOICES = (256, 512, 1024, 2048)
BATCH_CHOICES = (1024, 2048, 4096)
MAX_CANDIDATES = 12
TOP_K = 3

LABEL = "output-neutral"
FA_LABEL = "output-neutral, identity-checked"

NEEDS_INPUTS = (
    "Inputs needed: pass --p-cores N --e-cores N --offload "
    "gpu|partial|cpu_experts. On Linux, omitted core counts are read from "
    "cpu_topology.detect (/sys); core counts are never invented when "
    "topology cannot be read, and --offload must always be chosen "
    "explicitly. This read-only command proposes -b/--batch-size, "
    "-ub/--ubatch-size, -t/--threads, -tb/--threads-batch and "
    "-fa/--flash-attn candidates for a paired A/B; nothing is started, "
    "applied, restarted or edited."
)

OS_DIFFERENCES = (
    "Batch size (-b/--batch-size and -ub/--ubatch-size):",
    "  Linux: llama-server takes these restart flags on CPU and CUDA builds; "
    "the restart manager applies them only behind approval. Not measured here.",
    "  Windows: llama-server takes the same flags, but there is no systemd "
    "drop-in; an approved change uses Saint's state-folder launcher. "
    "Simulated only, not tested on a real Windows machine.",
    "  macOS: llama-server takes the same flags with Metal, using Saint's "
    "state-folder launcher rather than systemd. Simulated only, not tested "
    "on a real Mac.",
    "CPU threads (-t/--threads and -tb/--threads-batch):",
    "  Linux: when --p-cores or --e-cores is omitted, cpu_topology.detect "
    "reads physical P-core and E-core counts from /sys.",
    "  Windows: Windows has no /sys, so Saint does not read core counts "
    "automatically; pass --p-cores and --e-cores.",
    "  macOS: macOS has no /sys, so Saint does not read core counts "
    "automatically; pass --p-cores and --e-cores (for example Apple Silicon "
    "performance and efficiency cores).",
    "Flash attention (-fa/--flash-attn, output-neutral, identity-checked):",
    "  Linux: offered as one toggle candidate when flash attention is not "
    "already on; numerics can differ, so the identity check decides.",
    "  Windows: -fa on is accepted by CUDA and Vulkan builds, but this "
    "advice was simulated only, not tested on a real Windows machine.",
    "  macOS: -fa on maps to Metal flash attention, but this advice was "
    "simulated only, not tested on a real Mac.",
    "Unknown OS: Saint cannot confirm how these flags behave here.",
)


def _check_inputs(p_cores, e_cores, offload):
    for name, v in (("p_cores", p_cores), ("e_cores", e_cores)):
        if not isinstance(v, int) or isinstance(v, bool):
            raise ValueError("%s must be an int, got %r" % (name, v))
    if p_cores < 1:
        raise ValueError("p_cores must be >= 1, got %r" % (p_cores,))
    if e_cores < 0:
        raise ValueError("e_cores must be >= 0, got %r" % (e_cores,))
    if offload not in OFFLOAD_STATES:
        raise ValueError("offload must be one of %s, got %r"
                         % (", ".join(OFFLOAD_STATES), offload))


def _thread_options(p_cores, e_cores, offload):
    if offload == "cpu_experts":
        opts = [p_cores]
        if p_cores > 1:
            opts.append(p_cores - 1)
        return opts
    if offload == "partial":
        return sorted(set((p_cores, p_cores + e_cores)))
    return []  # all on the GPU: threads matter little, leave them alone


def _batch_pairs(offload):
    if offload == "gpu":
        return [(2048, 512), (4096, 2048)]
    # 5 batch pairs times 2 thread options leaves room for the -fa toggle
    # inside MAX_CANDIDATES.
    return [(b, ub) for b in BATCH_CHOICES for ub in UBATCH_CHOICES
            if ub <= b][:5]


def grid(p_cores, e_cores, offload, current=None):
    """The pruned candidate grid, at most MAX_CANDIDATES long.

    current: {"batch_size":..., "ubatch_size":..., "threads":...,
    "threads_batch":..., "flash_attn":...} with the server's present values;
    knobs already at the candidate value are left out of that candidate's
    delta. Candidates identical to the current config are dropped.
    """
    _check_inputs(p_cores, e_cores, offload)
    current = dict(current or {})

    def delta(kvs):
        d = dict((k, v) for k, v in kvs.items() if current.get(k) != v)
        return d or None

    candidates = []
    seen = set()
    threads = _thread_options(p_cores, e_cores, offload)
    for b, ub in _batch_pairs(offload):
        for t in (threads or [None]):
            kvs = {"batch_size": b, "ubatch_size": ub}
            if t is not None:
                kvs["threads"] = t
                kvs["threads_batch"] = t
            d = delta(kvs)
            if d is None:
                continue
            key = tuple(sorted(d.items()))
            if key in seen:
                continue
            seen.add(key)
            candidates.append({
                "knobs": d,
                "argv": knobs.render_flags(d),
                "label": LABEL,
                "reason": ("-ub %d with -b %d%s" %
                           (ub, b, ", threads pinned to %d" % t
                            if t is not None else "")),
            })

    if current.get("flash_attn") != "on":
        candidates.append({
            "knobs": {"flash_attn": "on"},
            "argv": knobs.render_flags({"flash_attn": "on"}),
            "label": FA_LABEL,
            "reason": ("flash attention on; numerics can differ, so the "
                       "identity check decides"),
        })
    return candidates[:MAX_CANDIDATES]


def rank(candidates, predict=None, keep=TOP_K):
    """Top candidates for a paired A/B. predict(candidate) -> predicted
    tok/s (or None when it does not fit); without a predictor the grid
    order is kept."""
    if predict is None or not hasattr(cost_model, "rank_candidates"):
        return list(candidates)[:keep]
    return [c for _, c in cost_model.rank_candidates(candidates, predict,
                                                     keep=keep)]


def suggest(p_cores, e_cores, offload, current=None, predict=None):
    """Grid plus the top 3 picks, ready for a paired A/B."""
    g = grid(p_cores, e_cores, offload, current=current)
    top = rank(g, predict=predict)
    return {
        "offered": bool(g),
        "grid_size": len(g),
        "candidates": top,
        "label": LABEL,
        "reason": ("%d candidates after pruning (at most %d); top %d kept for "
                   "a paired A/B" % (len(g), MAX_CANDIDATES, len(top))),
    }


def os_explanation(sensor):
    """Explain which OS was detected and how Linux, Windows and macOS differ
    for batch size, CPU threads and flash attention.

    Prints oslayer.UNKNOWN_PHRASE when OS support cannot be confirmed.
    """
    if not isinstance(sensor, dict):
        sensor = {"os": "unknown", "features": {}}
    os_name = sensor.get("os", "unknown")
    lines = ["OS support for batch, threads and flash attention:"]
    if os_name in ("linux", "windows", "macos"):
        lines.append(oslayer.detected_os_phrase(sensor))
    else:
        lines.append(oslayer.UNKNOWN_PHRASE)
    lines.extend("  " + text for text in OS_DIFFERENCES)
    return "\n".join(lines)


def build_report(p_cores=None, e_cores=None, offload=None, current=None,
                 sensor=None, topo_fn=None):
    """Build the read-only report from caller inputs plus optional Linux
    CPU topology detection. Never invents core counts, starts an engine,
    applies a setting or edits weights."""
    if sensor is None:
        sensor = oslayer.detect()
    if not isinstance(sensor, dict):
        sensor = {"os": "unknown", "features": {}}
    os_name = sensor.get("os", "unknown")
    topo = None
    if p_cores is None or e_cores is None:
        if os_name == "linux":
            try:
                topo = (topo_fn or cpu_topology.detect)()
            except (OSError, ValueError):
                topo = {}
            if topo.get("physical_cores") and topo.get("p_cores", 0) >= 1:
                if p_cores is None:
                    p_cores = topo["p_cores"]
                if e_cores is None:
                    e_cores = topo.get("e_cores", 0)

    if offload is not None and offload not in OFFLOAD_STATES:
        raise ValueError("offload must be one of %s, got %r"
                         % (", ".join(OFFLOAD_STATES), offload))
    if p_cores is not None and e_cores is not None:
        _check_inputs(p_cores, e_cores, offload or "gpu")
    elif p_cores is not None and (not isinstance(p_cores, int)
                                  or isinstance(p_cores, bool) or p_cores < 1):
        raise ValueError("p_cores must be an int >= 1, got %r" % (p_cores,))
    elif e_cores is not None and (not isinstance(e_cores, int)
                                  or isinstance(e_cores, bool) or e_cores < 0):
        raise ValueError("e_cores must be an int >= 0, got %r" % (e_cores,))

    missing = []
    if p_cores is None or e_cores is None:
        missing.append("CPU P-core and E-core counts (--p-cores and --e-cores)")
    if offload is None:
        missing.append("--offload gpu|partial|cpu_experts")
    ready = not missing
    suggestion = (suggest(p_cores, e_cores, offload, current=current)
                  if ready else None)
    return {
        "label": LABEL,
        "fa_label": FA_LABEL,
        "stock_weights_only": True,
        "advice_only": True,
        "read_only": True,
        "applied": False,
        "started_nothing": True,
        "changed_nothing": True,
        "measured_speedup": None,
        "os": os_name,
        "os_confirmed": os_name in ("linux", "windows", "macos"),
        "os_explanation": os_explanation(sensor),
        "topology": topo,
        "inputs_ready": ready,
        "missing_inputs": missing,
        "needs_inputs": None if ready else NEEDS_INPUTS,
        "offload": offload,
        "p_cores": p_cores,
        "e_cores": e_cores,
        "suggestion": suggestion,
    }


def render_text(report):
    """Render the report as plain ASCII text, keeping the output-neutral
    labels and never claiming a measured speedup."""
    lines = [
        "Batch, threads and flash attention advice (read-only, %s)"
        % report["label"],
        "Stock weights only: nothing is started, applied, restarted or edited, "
        "and no measured speedup is claimed.",
        "",
        report["os_explanation"],
        "",
    ]
    topo = report.get("topology")
    if topo is not None and report.get("os") == "linux":
        if topo.get("physical_cores") and report.get("p_cores"):
            lines.append(
                "CPU topology from Linux /sys: %d P-core(s), %d E-core(s) "
                "(source: %s)." % (report["p_cores"], report["e_cores"],
                                   topo.get("source", "unknown")))
        else:
            lines.append("CPU topology could not be read from Linux /sys, "
                         "so no core counts were invented.")
        lines.append("")
    if not report.get("inputs_ready"):
        lines.append(report["needs_inputs"])
        lines.append("Missing: %s." % "; ".join(report["missing_inputs"]))
        return "\n".join(lines)
    s = report["suggestion"]
    lines.extend((
        "Inputs: %d P-core(s), %d E-core(s), offload=%s."
        % (report["p_cores"], report["e_cores"], report["offload"]),
        s["reason"] + ".",
    ))
    if not s["offered"]:
        lines.append("No new candidate differs from the current configuration.")
    for i, c in enumerate(s["candidates"], 1):
        lines.append("candidate %d [%s]: %s"
                     % (i, c["label"], " ".join(c["argv"])))
        lines.append("  reason: " + c["reason"])
    lines.append("Flash attention label: %s. Numerics can differ, so the "
                 "identity check decides." % report["fa_label"])
    return "\n".join(lines)


def cmd_batch_tuning(args, sensor=None, topo_fn=None, out=None, err=None):
    """Entry point for `saint-tuner batch-tuning`; exit 0 on advice or
    missing inputs, 2 on bad input. Always prints the per-feature OS
    explanation, including on error paths."""
    stream = out if out is not None else sys.stdout
    err_stream = err if err is not None else sys.stderr
    if sensor is None:
        try:
            sensor = oslayer.detect()
        except Exception:
            sensor = {"os": "unknown", "features": {}}
    current = {}
    for knob_name, attr in (("batch_size", "current_batch_size"),
                            ("ubatch_size", "current_ubatch_size"),
                            ("threads", "current_threads"),
                            ("threads_batch", "current_threads_batch"),
                            ("flash_attn", "current_flash_attn")):
        value = getattr(args, attr, None)
        if value is not None:
            current[knob_name] = value
    try:
        report = build_report(
            p_cores=getattr(args, "p_cores", None),
            e_cores=getattr(args, "e_cores", None),
            offload=getattr(args, "offload", None),
            current=current or None,
            sensor=sensor,
            topo_fn=topo_fn,
        )
    except (OSError, ValueError) as error:
        print("error: %s" % error, file=err_stream)
        print(os_explanation(sensor), file=err_stream)
        return 2
    if getattr(args, "json", False):
        print(json.dumps(report, indent=2), file=stream)
    else:
        print(render_text(report), file=stream)
    return 0
