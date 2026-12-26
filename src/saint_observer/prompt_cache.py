"""Prompt cache reuse advice (build step 16).

Pure analysis on a list of recent request prompts from one workload, passed
in by the caller. Nothing here sends a request, restarts a server, or reads
the machine. The advice maps to three existing pieces of llama-server:

  cache_prompt      per-request JSON field (knobs.py); the server side is
                    --cache-prompt, on by default in both ref builds.
  n_cache_reuse     per-request JSON field (knobs.py); the server side is
                    --cache-reuse N, "min chunk size to attempt reusing from
                    the cache via KV shifting".
  --slot-save-path PATH   restart flag; saves slot KV to disk so a prompt
                    survives a server restart.

All three strings were checked against bench/kimi-prompts/ref/ (the two ref
help files are byte-identical, so none of them is single-build).

Everything here is labeled "output-neutral": cache reuse returns the same
tokens for the same prompt. Saint only builds the candidate and the numbers;
the restart manager applies behind approval.
"""

import json
import sys
from statistics import median

from . import oslayer

LABEL = "output-neutral"

DEFAULT_CHUNK_SIZE = 256
SHARED_PREFIX_THRESHOLD = 0.3
SYSTEM_PREFIX_MIN_TOKENS = 512

MEASUREMENT_PLAN = (
    "measure prompt t/s and time-to-first-token on repeated-prefix workloads, "
    "before and after, on the same prompts, and keep the change only when both "
    "improve and the identity check passes")

OS_FEATURES = ("systemd_dropin_settings", "cuda_server_engines")

NEEDS_PROMPTS = (
    "No prompts supplied. This command analyzes recent request prompts from "
    "one workload and advises on cache_prompt, n_cache_reuse and "
    "--slot-save-path. Pass them with one or more --prompt \"your prompt\" "
    "arguments or --prompt-file PATH with one prompt per line. Saint does not "
    "invent prompts. Nothing is sent, applied, restarted or edited either way.")

OS_DIFFERENCES = (
    "Linux: llama-server usually runs under a systemd user unit here, so the "
    "restart manager can add --cache-prompt, --cache-reuse N or "
    "--slot-save-path PATH at the next restart. Saint has not verified or "
    "measured this on this machine.",
    "Windows: llama-server runs as a service or from a PowerShell window, so "
    "the same flags are written into a launcher script or service definition "
    "instead of a systemd drop-in. Saint has not verified or measured this on "
    "Windows.",
    "macOS: llama-server is usually started by launchd or from a terminal, so "
    "the same flags go into a launchd plist or shell snippet. Saint has not "
    "verified or measured this on macOS.",
    "When the OS itself is unknown, Saint cannot confirm any of these paths, "
    "so it will not recommend the feature.",
)


def as_tokens(prompt):
    """A prompt as a token list. Token lists pass through; strings are split
    on whitespace as a rough proxy (the caller with a real tokenizer should
    pass token lists for exact numbers)."""
    if isinstance(prompt, str):
        return prompt.split()
    try:
        return list(prompt)
    except TypeError:
        raise ValueError("prompt must be a string or a token list, got %r"
                         % (prompt,))


def common_prefix_len(a, b):
    """Length of the longest common prefix of two token lists."""
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def shared_prefix_fraction(a, b):
    """Longest common prefix over the longer prompt's length; 0.0 when both
    are empty."""
    if not a and not b:
        return 0.0
    denom = max(len(a), len(b))
    return common_prefix_len(a, b) / float(denom)


def best_chunk_match(a, b, chunk_size):
    """Detect a shifted edit between two token lists: a chunk of chunk_size
    tokens from b that appears verbatim in a at a different offset (an
    insertion or deletion shifted the tail, so a plain prefix match misses
    it). Returns (offset_in_a, offset_in_b) of the best shifted match, or
    None. Exact identity is not a shift and returns None."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1, got %r" % (chunk_size,))
    if len(a) < chunk_size or len(b) < chunk_size:
        return None
    index = {}
    for i in range(0, len(a) - chunk_size + 1):
        index.setdefault(tuple(a[i:i + chunk_size]), i)
    best = None
    for j in range(0, len(b) - chunk_size + 1):
        i = index.get(tuple(b[j:j + chunk_size]))
        if i is not None and i != j:
            if best is None or j < best[1]:
                best = (i, j)
    return best


def analyze(prompts, chunk_size=DEFAULT_CHUNK_SIZE,
            shared_prefix_threshold=SHARED_PREFIX_THRESHOLD,
            system_prefix_min_tokens=SYSTEM_PREFIX_MIN_TOKENS,
            restarts_seen=0):
    """Advise on prompt cache reuse for one workload.

    prompts: recent request prompts in arrival order (strings or token
    lists). restarts_seen: how many server restarts this workload has lived
    through (the caller counts; --slot-save-path only pays off across
    restarts).

    Returns a dict with the measured numbers, a plain reason, one entry per
    knob, and the measurement plan. Every knob entry carries the
    "output-neutral" label.
    """
    toks = [as_tokens(p) for p in prompts]
    n = len(toks)

    pairs = []
    shifted = False
    saved = 0
    for i in range(1, n):
        a, b = toks[i - 1], toks[i]
        pairs.append(shared_prefix_fraction(a, b))
        saved += common_prefix_len(a, b)
        if best_chunk_match(a, b, chunk_size) is not None:
            shifted = True
    med = median(pairs) if pairs else 0.0

    # A system prompt shared by every request: the prefix common to all.
    all_prefix = 0
    if n:
        all_prefix = len(toks[0])
        for t in toks[1:]:
            all_prefix = common_prefix_len(toks[0][:all_prefix], t)

    cache_prompt_on = med >= shared_prefix_threshold
    reuse_on = shifted and n >= 2
    slot_save = (all_prefix >= system_prefix_min_tokens and restarts_seen >= 1)

    reasons = []
    if cache_prompt_on:
        reasons.append(
            "median shared prefix between consecutive requests is %.2f (>= %.2f), "
            "so cache_prompt reuse should pay" % (med, shared_prefix_threshold))
    else:
        reasons.append(
            "median shared prefix between consecutive requests is %.2f (< %.2f), "
            "so prompt caching has little to reuse" % (med, shared_prefix_threshold))
    if reuse_on:
        reasons.append(
            "a shifted edit was found (a %d-token chunk matches at a different "
            "offset), so n_cache_reuse=%d lets the server shift-reuse it"
            % (chunk_size, chunk_size))
    if slot_save:
        reasons.append(
            "all requests share a %d-token prefix and the server has restarted "
            "%d time(s), so --slot-save-path would carry it across restarts"
            % (all_prefix, restarts_seen))

    return {
        "label": LABEL,
        "n_requests": n,
        "pair_fractions": pairs,
        "median_shared_prefix": med,
        "expected_prefill_saved_tokens": saved,
        "shared_prefix_all_requests": all_prefix,
        "shifted_edit_detected": shifted,
        "cache_prompt": {
            "recommended": cache_prompt_on,
            "kind": "per-request field",
            "field": "cache_prompt",
            "label": LABEL,
        },
        "n_cache_reuse": {
            "recommended": reuse_on,
            "kind": "per-request field",
            "field": "n_cache_reuse",
            "value": chunk_size if reuse_on else None,
            "label": LABEL,
        },
        "slot_save_path": {
            "recommended": slot_save,
            "kind": "restart flag",
            "argv": ["--slot-save-path", "SLOT_DIR"] if slot_save else [],
            "label": LABEL,
            "note": ("only for a repeated identical long system prompt across "
                     "restarts; SLOT_DIR is a placeholder the restart manager "
                     "fills with a fresh uniquely named directory"),
        },
        "reason": "; ".join(reasons),
        "measurement_plan": MEASUREMENT_PLAN,
    }


def os_explanation(sensor):
    """Explain which OS was detected and how Linux, Windows and macOS differ
    for carrying these llama-server flags into a restart.

    Prints oslayer.UNKNOWN_PHRASE when OS support cannot be confirmed.
    """
    if not isinstance(sensor, dict):
        sensor = {"os": "unknown", "features": {}}
    os_name = sensor.get("os", "unknown")
    lines = ["OS support for prompt cache reuse:"]
    if os_name in ("linux", "windows", "macos"):
        lines.append(oslayer.detected_os_phrase(sensor))
    else:
        lines.append(oslayer.UNKNOWN_PHRASE)
    lines.extend("  " + text for text in OS_DIFFERENCES)
    return "\n".join(lines)


def read_prompt_file(path):
    """Read a prompt file: one prompt per line, blank lines skipped."""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return [line.rstrip("\n").rstrip("\r") for line in f
                if line.strip()]


def build_report(prompts, restarts_seen=0, sensor=None):
    """Build the read-only report: the analyze() verdicts plus the OS
    explanation. prompts may be empty; the report then only explains what
    the command needs and how the OSes differ."""
    if sensor is None:
        sensor = oslayer.detect()
    if not isinstance(sensor, dict):
        sensor = {"os": "unknown", "features": {}}
    os_name = sensor.get("os", "unknown")
    prompts = list(prompts or [])
    return {
        "label": LABEL,
        "stock_weights_only": True,
        "advice_only": True,
        "read_only": True,
        "applied": False,
        "started_nothing": True,
        "changed_nothing": True,
        "sent_nothing": True,
        "measured_speedup": None,
        "prompts_supplied": bool(prompts),
        "n_requests": len(prompts),
        "needs_prompts": None if prompts else NEEDS_PROMPTS,
        "analysis": analyze(prompts, restarts_seen=restarts_seen) if prompts else None,
        "os": os_name,
        "os_confirmed": os_name in ("linux", "windows", "macos"),
        "os_explanation": os_explanation(sensor),
        "engine_os_notes": oslayer.engine_notes(sensor, OS_FEATURES),
    }


def render_text(report):
    """Render the report as plain ASCII text, keeping the output-neutral
    label and never claiming a measured speedup."""
    lines = [
        "Prompt cache reuse advice (read-only, %s)" % report["label"],
        "Stock weights only: nothing is sent, applied, restarted or edited, "
        "and no measured speedup is claimed.",
        "",
        report["os_explanation"],
        "",
    ]
    if not report.get("prompts_supplied"):
        lines.append(report["needs_prompts"])
        return "\n".join(lines)
    a = report["analysis"]
    lines.extend(report.get("engine_os_notes", []))
    lines.extend((
        "",
        "requests analyzed: %d" % a["n_requests"],
        "median shared prefix between consecutive requests: %.2f"
        % a["median_shared_prefix"],
        "expected prefill tokens reusable: %d"
        % a["expected_prefill_saved_tokens"],
        "shared prefix across all requests: %d tokens"
        % a["shared_prefix_all_requests"],
        "shifted edit detected: %s" % a["shifted_edit_detected"],
        "",
        "cache_prompt (per-request field, %s): %s" % (
            a["cache_prompt"]["label"],
            "recommended" if a["cache_prompt"]["recommended"]
            else "not recommended"),
        "n_cache_reuse (per-request field, %s): %s" % (
            a["n_cache_reuse"]["label"],
            ("recommended with value %d" % a["n_cache_reuse"]["value"])
            if a["n_cache_reuse"]["recommended"] else "not recommended"),
        "--slot-save-path (restart flag, %s): %s" % (
            a["slot_save_path"]["label"],
            "recommended" if a["slot_save_path"]["recommended"]
            else "not recommended"),
        "  note: " + a["slot_save_path"]["note"],
        "",
        "reason: " + a["reason"],
        "measurement plan: " + a["measurement_plan"],
    ))
    return "\n".join(lines)


def cmd_prompt_cache(args, sensor=None):
    """Entry point for `saint-tuner prompt-cache`; exit 0 on success, 2 on a
    bad prompt file. Never sends, applies, restarts or edits anything."""
    if getattr(args, "replay_convert", None) is not None:
        from .cache_hillclimb_cli import replay_convert
        return replay_convert(args)
    if getattr(args, "replay", None) is not None:
        from .cache_hillclimb_cli import replay
        return replay(args, sensor)
    prompts = list(getattr(args, "prompt", None) or [])
    for path in (getattr(args, "prompt_file", None) or []):
        try:
            prompts.extend(read_prompt_file(path))
        except OSError as exc:
            print("saint-tuner prompt-cache: cannot read %s: %s" % (path, exc),
                  file=sys.stderr)
            if sensor is None:
                try:
                    from . import oslayer
                    sensor = oslayer.detect()
                except Exception:
                    sensor = {"os": "unknown", "features": {}}
            print(os_explanation(sensor), file=sys.stderr)
            return 2
    restarts_seen = getattr(args, "restarts_seen", 0) or 0
    report = build_report(prompts, restarts_seen=restarts_seen, sensor=sensor)
    if getattr(args, "json", False):
        print(json.dumps(report, indent=2))
    else:
        print(render_text(report))
    return 0
