"""Idle-drafter self-check (advice only, CPU in this process, no speed claim).

Advice-only companion to the idle-hardware report: it reuses the existing
read-only idle-hardware detection (an idle integrated GPU, an NPU or a
second discrete GPU) and then runs a small in-process draft self-check in
pure Python standard-library code: from a fixed token history it proposes
draft tokens with a simple n-gram lookup, then verifies the draft against
the same lookup and against the true continuation of the fixed corpus. It
reports whether the draft matched.

Rules baked in:
  * The self-check runs on the CPU in this Python process. It never touches
    the GPU, never starts an engine and never claims the idle device ran
    the drafter or that anything is faster (no speedup is measured).
  * If no idle device is detected, it says so and still runs the CPU
    self-check, labeled as a CPU self-check.
  * Unknown means unavailable: when OS support cannot be confirmed it
    prints exactly: "Saint could not confirm support on this machine, so
    it will not recommend this."
  * Stock weights only. Nothing here reads, edits or swaps a model file.
  * Detection is injectable (probe result, OS sensor, accel list) so tests
    never touch the real machine.

Delete-nothing rule (verbatim): "nothing under the project directories
and nothing derived from measurements is ever deleted, and self-created
scratch is not deleted either. Leave it in place and let /tmp reap itself
on reboot. The rule stays absolute with zero cleanup actions."
"""
import sys

from . import idle_hardware, oslayer

DRAFT_DEVICE_IDS = ("igpu", "second_gpu", "npu")

DEVICE_LABELS = {
    "igpu": "an idle integrated GPU",
    "npu": "an NPU (neural processing unit)",
    "second_gpu": "a second discrete GPU",
}

NO_IDLE_DEVICE = ("No idle integrated GPU, NPU or second GPU was detected; "
                  "running the CPU self-check only.")

CPU_SELF_CHECK_LABEL = "CPU self-check"

CPU_LINE = ("This self-check ran on the CPU in this Python process; the idle "
            "device above did not run the drafter and no speedup is claimed.")

NOT_MEASURED = ("Saint has not measured any speedup from drafting on idle "
                "hardware on your machine, so none is promised.")

NGRAM_ORDER = 2
DRAFT_STEPS = 6

# A fixed, fully deterministic token corpus: a short cycle repeated, so every
# order-N context has exactly one successor. The fixed history is a window
# taken from inside the corpus.
_CORPUS_CYCLE = (2, 8, 7, 1, 4)
FIXED_CORPUS_TOKENS = _CORPUS_CYCLE * 6
FIXED_HISTORY = FIXED_CORPUS_TOKENS[3:3 + 8]


def build_ngram_table(tokens, order=NGRAM_ORDER):
    """Count successors per context tuple from a token sequence."""
    if order < 1:
        raise ValueError("order must be a positive integer, got %r" % (order,))
    tokens = tuple(tokens)
    if len(tokens) <= order:
        raise ValueError("need more than %d tokens to build an order-%d table"
                         % (order, order))
    table = {}
    for i in range(len(tokens) - order):
        key = tuple(tokens[i:i + order])
        nxt = tokens[i + order]
        successors = table.setdefault(key, {})
        successors[nxt] = successors.get(nxt, 0) + 1
    return table


def predict_next(table, context):
    """Most frequent successor of the context; ties go to the lowest token id."""
    successors = table.get(tuple(context))
    if not successors:
        return None
    return max(successors, key=lambda tok: (successors[tok], -tok))


def propose_draft(history, table, steps=DRAFT_STEPS, order=NGRAM_ORDER):
    """Greedily propose draft tokens by extending the history with the most
    likely successor at each step."""
    extended = list(history)
    draft = []
    for _ in range(steps):
        nxt = predict_next(table, extended[-order:])
        if nxt is None:
            break
        draft.append(nxt)
        extended.append(nxt)
    return draft


def verify_draft(history, draft, table, order=NGRAM_ORDER):
    """Check each drafted token against what the same lookup predicts at that
    position, walking over the draft like a speculative-decoding verify pass.
    Returns one bool per drafted token."""
    extended = list(history)
    results = []
    for tok in draft:
        results.append(predict_next(table, extended[-order:]) == tok)
        extended.append(tok)
    return results


def _find_subsequence(corpus, seq):
    """First index where seq occurs as a contiguous subsequence of corpus."""
    n = len(seq)
    for i in range(len(corpus) - n + 1):
        if corpus[i:i + n] == seq:
            return i
    raise ValueError("the fixed token history must occur in the corpus")


def self_check(history=FIXED_HISTORY, corpus=FIXED_CORPUS_TOKENS,
               steps=DRAFT_STEPS, order=NGRAM_ORDER):
    """Run the deterministic n-gram draft self-check and return its report."""
    history = tuple(history)
    corpus = tuple(corpus)
    table = build_ngram_table(corpus, order)
    draft = propose_draft(history, table, steps=steps, order=order)
    verified = verify_draft(history, draft, table, order=order)
    start = _find_subsequence(corpus, history) + len(history)
    true_continuation = list(corpus[start:start + len(draft)])
    matched_tokens = sum(1 for a, b in zip(draft, true_continuation) if a == b)
    return {
        "label": CPU_SELF_CHECK_LABEL,
        "order": order,
        "history": list(history),
        "draft": draft,
        "verified": verified,
        "matched": bool(draft) and all(verified),
        "drafted_tokens": len(draft),
        "verified_tokens": sum(1 for ok in verified if ok),
        "true_continuation": true_continuation,
        "matched_tokens": matched_tokens,
    }


def detect_idle_devices(probe_result=None, sensor=None, accel="read",
                        sys_root="/sys"):
    """Run the existing read-only idle-hardware detection (injectable for
    tests) and return (report, detected drafter devices, unknown ones)."""
    rep = idle_hardware.report(probe_result=probe_result, sensor=sensor,
                               accel=accel, sys_root=sys_root)
    drafters = [it for it in rep["items"] if it["id"] in DRAFT_DEVICE_IDS]
    detected = [it for it in drafters
                if it["status"] == idle_hardware.DETECTED]
    unknown = [it for it in drafters
               if it["status"] == idle_hardware.UNKNOWN]
    return rep, detected, unknown


def os_explanation(sensor):
    """Explain this self-check per feature on Linux, Windows and macOS."""
    os_name = sensor.get("os", "unknown") if isinstance(sensor, dict) else "unknown"
    lines = [oslayer.detected_os_phrase(sensor)
             if isinstance(sensor, dict) else oslayer.UNKNOWN_PHRASE]
    lines.append("  Linux: idle-device detection reads /sys and lsblk read-only; "
                 "the n-gram draft self-check runs on the CPU in this Python "
                 "process either way.")
    lines.append("  Windows: there is no /sys or lsblk, so an idle integrated "
                 "GPU, NPU or second GPU cannot be confirmed; the CPU "
                 "self-check still runs.")
    lines.append("  macOS: there is no /sys or lsblk, so an idle device cannot "
                 "be confirmed; the CPU self-check still runs.")
    if os_name not in ("linux", "windows", "macos"):
        lines.append("  " + oslayer.UNKNOWN_PHRASE)
    return lines


def build_report(probe_result=None, sensor=None, accel="read", sys_root="/sys"):
    """Detection plus the CPU self-check, as a plain dict."""
    ih_rep, detected, unknown = detect_idle_devices(
        probe_result=probe_result, sensor=sensor, accel=accel,
        sys_root=sys_root)
    check = self_check()
    support_confirmed = ih_rep["os"] == "linux" and not unknown
    device_lines = []
    for it in detected:
        device_lines.append("Idle device detected: %s (%s)"
                            % (DEVICE_LABELS[it["id"]], it["detail"]))
    return {
        "advice_only": True,
        "started_nothing": True,
        "changed_nothing": True,
        "os": ih_rep["os"],
        "support_confirmed": support_confirmed,
        "unknown_phrase": "" if support_confirmed else oslayer.UNKNOWN_PHRASE,
        "detected_devices": [{"id": it["id"], "title": it["title"],
                              "detail": it["detail"]} for it in detected],
        "no_idle_device": not detected,
        "device_lines": device_lines,
        "cpu_line": CPU_LINE if detected else "",
        "self_check": check,
        "os_notes": os_explanation(sensor if isinstance(sensor, dict)
                                   else {"os": ih_rep["os"]}),
    }


def render_text(rep):
    lines = ["Idle-drafter self-check (advice only: Saint started nothing and "
             "changed nothing; no speedup is claimed)"]
    if rep["device_lines"]:
        lines.extend(rep["device_lines"])
        lines.append(rep["cpu_line"])
    else:
        lines.append(NO_IDLE_DEVICE)
    check = rep["self_check"]
    lines.append("%s: from a fixed token history of %d tokens, proposed a "
                 "draft of %d tokens with an order-%d n-gram lookup, then "
                 "verified the draft against the same lookup: matched %s "
                 "(%d/%d verified; %d/%d also match the true continuation)."
                 % (check["label"], len(check["history"]),
                    check["drafted_tokens"], check["order"],
                    "YES" if check["matched"] else "NO",
                    check["verified_tokens"], check["drafted_tokens"],
                    check["matched_tokens"], check["drafted_tokens"]))
    lines.append("  history: %s" % (check["history"],))
    lines.append("  draft:   %s" % (check["draft"],))
    if not rep["support_confirmed"]:
        lines.append(rep["unknown_phrase"])
    lines.append(NOT_MEASURED)
    lines.extend(rep["os_notes"])
    return "\n".join(lines)


def cmd_idle_drafter(os_sensor=None, out=None):
    """Run the read-only idle-drafter self-check and print its report."""
    sensor = os_sensor if os_sensor is not None else oslayer.detect()
    rep = build_report(sensor=sensor)
    stream = out if out is not None else sys.stdout
    print(render_text(rep), file=stream)
    return 0 if rep["self_check"]["matched"] else 1
