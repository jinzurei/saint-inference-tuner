"""Interactive terminal CLI UI for Saint (Update 2), Python standard library only.
Saint v0.2.0 is the multi-engine, multi-OS tool: multi-engine recommendations through the engine recommender, engine catalog and adapters, with Linux verified live; runnable macOS and Windows commands are built and unit-tested, with live GPU benchmarks post-release.

Opens with a simple view: detected hardware and local models, the guided
plan in short plain words, plain "what to try" advice when a model does
not fit, and a numbered choice to open expert settings. Expert settings
expose the Update 2 advice and report features through numbered prompts:
operating system notes, the memory size setting, Basalt knobs, the Update 2
measured stack view and base vs update 1 vs update 2 benchmarks, the
existing slow-spot review,
the semi-trusted engine catalog, roofline and drafting break-even,
the advice-only Buckwell launch plan (explicit --run stays on the CLI),
offline cliff log replay, the opt-in GPU unlock yes-or-no flow, idle
hardware advice, the read-only integrated-GPU check, the read-only NPU check, the read-only idle-drafter CPU self-check, the read-only second-GPU inventory, the read-only tensor-split advisor, the read-only NVFP4 file hint (caller-supplied names, changes output), the read-only shared-expert dedup loop plan (caller-supplied GGUF header and optional engine log), the read-only looped-model drafting planner (pass-p agreement probe and shorter-draft defaults), a sanitize-and-preview results export, bottleneck
diagnosis, the engine recommender and speed ladder, speed levers, the
read-only TurboQuant KV support report per engine, prompt cache reuse
advice, batch, threads and flash-attention advice, time
to a finished answer, warm-pair routing advice, the reasoning context
guard, cold-expert cache planning, the read-only cold-stream cold-expert streaming self-check,
the opt-in thinking-budget hint, the bandwidth-pool expert split,
the read-only bandwidth-runtime two-scheme self-check,
and the read-only ternary-kernel self-check,
head-to-head engine result comparison, the read-only GGUF integrity
audit, the report-only weight-level tensor audit, the read-only
snapshot contents report, the read-only server adapter contract check,
and the preview-only daily observer report, plus the read-only
saint-tuner describe JSON manifest with its os and os_notes fields,
the read-only local Prometheus speculative-decoding counter comparison,
the read-only caller-supplied speculation memory headroom check,
the caller-supplied per-workload draft policy,
the read-only caller-supplied speculative decoding candidate list,
the caller-supplied n-gram RAM residency and prefix reuse hints,
the read-only per-step draft length policy and live early stop replay,
and the read-only saint-tuner once single sample printed here,
plus the read-only snapshot verify and snapshot speedup helpers, and the
read-only snapshot restore-proof token comparison, and the read-only paired
speed check replay from caller-supplied recorded pairs, and the read-only
looped-model storage A/B replay from a saved item 33 result.
Live engine sweeps (saint-tuner tune), server slot writes (saint-tuner
snapshot save and restore), and service restarts (saint-tuner apply and
rollback) stay as separate commands. The restart-manager expert entry offers an explicitly
approved, locally managed llama-server start/restart flow. The expert saint-spec runner is
preview-only by default and starts only a caller-supplied executable after
an explicit confirmation; this UI never starts or restarts a service.

Everything is advice or preview only by default. Managed llama-server operation needs
an explicit yes/no approval and is limited to the process Saint starts. The opt-in saint-spec
runner needs explicit confirmation before starting its caller-supplied
executable; Saint never starts, stops or reconfigures a service. Saves
(memory size, Basalt knobs, guided profile, export bundle) go through the
existing helpers and need the existing explicit approval. When stdin is
not a terminal, the simple plan or a clear message is printed and the
process exits without waiting for input.

Delete-nothing rule (verbatim): "nothing under the project directories
and nothing derived from measurements is ever deleted, and self-created
scratch is not deleted either. Leave it in place and let /tmp reap itself
on reboot. The rule stays absolute with zero cleanup actions."
"""
import contextlib
import io
import json
import os
import re
import shutil
import sys
import textwrap
import types

from . import apply as _apply
from . import oslayer

UNKNOWN_PHRASE = oslayer.UNKNOWN_PHRASE

GPU_WARNING_PLAIN = (
    "WARNING: Changing GPU power limits and clock speeds can crash your "
    "system, cause overheating, void your warranty, and may result in "
    "hardware damage. Proceed only if you fully understand the risks. "
    "You accept full responsibility for any hardware damage, overheating, "
    "crashes, data loss, or a voided warranty from a GPU power or clock "
    "change. You choose yes or no. "
    "Before you proceed, Saint shows the safety net: if the change does "
    "not work out, stop the GPU workload, answer yes to undo, and if the "
    "display or driver is unresponsive reboot the machine."
)

EXPERT_FEATURES = (
    ("os", "Operating system notes"),
    ("memory", "Memory setting"),
    ("basalt", "Basalt knobs"),
    ("benchmarks", "Benchmarks: base vs update 1 vs update 2 and stack view"),
    ("graph-bar", "Update 2 graph bar: retained lossless controls (read-only)"),
    ("findings", "Update 2 findings and bounded open evidence (read-only, not accepted)"),
    ("profile-slow", "Slow-spot review (existing measurements only)"),
    ("profile-store", "Profile store (caller-supplied JSONL, read-only)"),
    ("specdecode", "Speculative-decoding counters (two local files, read-only)"),
    ("draft-policy", "Draft policy (caller-supplied sweep records, read-only)"),
    ("cost-model", "Cost model (caller-supplied numbers, read-only estimate)"),
    ("spec-candidates", "Speculative decoding candidates (caller-supplied build inputs, read-only)"),
    ("spec-policy", "Spec policy: draft length and early stop (caller-supplied observations, read-only)"),
    ("spec-run", "Run caller-supplied saint-spec (preview first; K>0 changes output)"),
    ("restart-manager", "Restart manager (report-only by default; approved managed restart)"),
    ("metrics-source", "Metrics-path fallback (caller-supplied local files, read-only)"),
    ("dio-check", "Direct I/O keep-or-revert (recorded pairs only, read-only)"),
    ("headroom", "Speculation memory headroom (caller-supplied bytes, read-only)"),
    ("engine-catalog", "Semi-trusted engine catalog (advice only)"),
    ("engine-updates", "Engine update check (explicit online check only, report only)"),
    ("buckwell", "Buckwell launch plan (advice only; explicit --run stays on the CLI)"),
    ("roofline", "Roofline and drafting break-even (advice only)"),
    ("cliff-replay", "Cliff log replay (report only)"),
    ("cache-miss-warning", "Cache-miss warning replay (report only, experimental)"),
    ("cliff-sampler", "Cliff sampler: record or replay memory signals (report only)"),
    ("gpu-unlock", "GPU unlock (opt-in, at your own risk, yes or no)"),
    ("idle-hardware", "Idle hardware (advice only)"),
    ("igpu-check", "Integrated GPU check (read-only, no drafter run)"),
    ("npu-check", "NPU check (read-only inventory, no engine started)"),
    ("second-gpu", "Second GPU (read-only inventory and advice)"),
    ("cpu-topology", "CPU topology and NUMA placement (read-only, stock weights)"),
    ("nvfp4-hints", "NVFP4 file hint (caller-supplied names, read-only, changes output)"),
    ("autofit", "Auto-fit plan (caller-supplied GGUF and hardware, advice only)"),
    ("cuda-runtime-check", "CUDA runtime mismatch check (caller-supplied engine binary, advice only)"),
    ("speedcheck", "Paired speed check replay (caller-supplied recorded pairs, read-only)"),
    ("ab33-replay", "Looped-model storage comparison (saved A/B replay, read-only)"),
    ("loop-plan", "Shared-expert dedup loop plan (caller-supplied GGUF header, read-only)"),
    ("loop-drafting", "Looped-model drafting: pass-p agreement probe and shorter-draft defaults (caller-supplied inputs, read-only)"),
    ("memtruth", "Looped-model memory truth (caller-supplied GGUF header, read-only)"),
    ("output-labels", "Output labels: opt-in list of options that change output"),
    ("identity", "Output identity (two caller-supplied token files, read-only, stock weights)"),
    ("tensor-split", "Tensor split (caller-supplied sizes, advice only)"),
    ("optane-snapshot", "Optane snapshot placement check (read-only)"),
    ("optane-experts", "Optane cold-expert placement check (read-only)"),
    ("idle-drafter", "Idle drafter self-check (CPU in-process, advice only)"),
    ("export", "Export a result (sanitize and preview, no upload)"),
    ("diagnose", "Diagnose bottlenecks (advice first; memory fix asks y/N)"),
    ("engine-recommender", "Engine recommender and speed ladder (advice only)"),
    ("speed-levers", "Speed levers past 350 tok/s (stock weights, advice only)"),
    ("turboquant", "TurboQuant KV support per engine (read-only, changes output, opt-in)"),
    ("upgrade-stacker", "Upgrade stacker (caller-supplied engine, read-only, stock weights)"),
    ("prompt-cache", "Prompt cache reuse advice (read-only, output-neutral)"),
    ("reuse-hints", "N-gram RAM residency and prefix reuse hints (caller-supplied workload, read-only)"),
    ("batch-tuning", "Batch, threads and flash attention (read-only, output-neutral)"),
    ("time-to-answer", "Time to a finished answer (saved responses only)"),
    ("route", "Warm-pair routing advice (short vs long draft)"),
    ("reasoning-guard", "Reasoning context guard (advice only)"),
    ("thinking-budget", "Thinking-budget hint (changes output, opt-in)"),
    ("cold-experts", "Cold-expert cache plan (read-only GGUF advice)"),
    ("cold-stream", "Cold-expert streaming self-check (in-process, bytes streamed, no speed claim)"),
    ("bandwidth-pool", "Bandwidth pool and expert-layer split (advice only)"),
    ("bandwidth-runtime", "Bandwidth runtime self-check (two schemes, bytes moved, read-only)"),
    ("ternary-kernel", "Ternary kernel self-check (read-only, no speed claim)"),
    ("launch-snippets", "Local agent-CLI launch snippets (copy-only, no server or agent started)"),
    ("bench-engines", "Head-to-head engine results and engine list"),
    ("gguf-audit", "GGUF integrity audit (read-only, stock weights)"),
    ("weight-audit", "Weight-level tensor audit (report only, zero edits)"),
    ("weight-tune", "Weight-level tuning (opt-in, audited output edit)"),
    ("snapshot-describe", "Snapshot contents report (read-only, no server contact)"),
    ("check", "Server adapter contract check (read-only GETs, PASS/FAIL report)"),
    ("report", "Daily observer report (Markdown preview, optional unique save)"),
    ("find-models", "Find local models (read-only)"),
    ("ascend", "Ascend: live progress, Best of Saint summary, and safe apply"),
    ("rotate-logs", "Rotate logs (dry-run preview only, no changes)"),
    ("describe", "Describe this tool (JSON manifest, read-only, prints os and os_notes)"),
    ("once", "One observer sample, printed (read-only, same as saint-tuner once)"),
    ("snapshot-verify", "Snapshot verify (read-only, checks the saved file against the manifest SHA-256, no server contact)"),
    ("snapshot-speedup", "Snapshot speedup (cold ms vs warm ms ratio, prints the ratio only)"),
    ("snapshot-restore-proof", "Snapshot restore proof (read-only original vs restored token comparison, no server contact)"),
)

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _plain(text):
    return ANSI_RE.sub("", str(text))


# Hermes-inspired 256-colour palette (Saint is standard-library only).
GOLD = "\033[38;5;220m"
AMBER = "\033[38;5;178m"
BRONZE = "\033[38;5;216m"
CRIMSON = "\033[38;5;131m"
IVORY = "\033[38;5;255m"
BOLD = "\033[1m"
RESET = "\033[0m"


def _color_ok(stream):
    """True when ANSI color should be drawn: the stream is a terminal,
    NO_COLOR is unset and TERM is not 'dumb'."""
    if "NO_COLOR" in os.environ:
        return False
    if os.environ.get("TERM", "") == "dumb":
        return False
    try:
        return bool(stream.isatty())
    except (AttributeError, ValueError, OSError):
        return False


def _unicode_ok(stream):
    """True when the stream can render Unicode safely."""
    if not _color_ok(stream):
        return False
    if os.environ.get("TERM", "") == "dumb":
        return False
    enc = getattr(stream, "encoding", None)
    if enc is not None and "utf" not in str(enc).lower():
        return False
    return True


def _terminal_width():
    try:
        size = shutil.get_terminal_size()
        cols = int(size.columns)
        if cols > 0:
            return cols
    except Exception:
        pass
    return 80


def _frame_width():
    return max(28, min(_terminal_width(), 74))


def _center(text, width):
    text = str(text)
    if width <= 0:
        return text
    pad = max(0, (width - len(text)) // 2)
    return " " * pad + text


def _paint(line, color_code, ok_color):
    if not ok_color:
        return line
    return color_code + line + RESET


def _frame_span(body_lines, fit_terminal=False):
    span = _frame_width()
    if fit_terminal:
        return span
    longest = max((len(str(line)) for line in body_lines), default=0)
    return max(span, longest + 4, 40)


def _wrap_body_lines(body_lines, width):
    width = max(1, int(width))
    out = []
    for raw in body_lines:
        text = str(raw)
        if not text.strip():
            out.append("")
            continue
        indent = text[:len(text) - len(text.lstrip(" "))]
        wrapper = textwrap.TextWrapper(
            width=width, initial_indent=indent, subsequent_indent=indent,
            break_long_words=True, break_on_hyphens=False,
            expand_tabs=False, replace_whitespace=False)
        wrapped = wrapper.wrap(text.strip(" "))
        out.extend(wrapped or [""])
    return out


def _hermes_frame(title, body_lines, stream=None, fit_terminal=False):
    """Hermes-inspired framed panel: double-line box, diamond ornaments
    and an arch-like title band.

    Unicode borders (U+2554/2557/2551/255A/255D) and diamond ornaments are
    used only when the stream can render Unicode safely; otherwise plain
    ASCII. With fit_terminal=True the panel stays within the terminal width
    and wraps long lines inside the border instead of widening. No religious
    text is used."""
    color = _color_ok(stream)
    ok = _unicode_ok(stream)
    span = _frame_span(body_lines, fit_terminal=fit_terminal)
    if ok:
        rule = "═"
        deco = "◆"
        top_l, top_r, bot_l, bot_r = "╔", "╗", "╚", "╝"
        band = "║"
    else:
        rule = "="
        deco = "*"
        top_l, top_r, bot_l, bot_r = "+", "+", "+", "+"
        band = "|"
    inner = span - 2
    lines = []
    lines.append(_paint(top_l + rule * (span - 2) + top_r, BRONZE, color))
    lines.append(_paint(band + deco + rule * (inner - 2) + deco + band, BRONZE, color))
    if title:
        if fit_terminal:
            title_line = _center(str(title)[:inner], inner)
        else:
            title_line = _center(str(title), inner)
        lines.append(_paint(band + title_line + band, GOLD + BOLD, color))
    lines.append(_paint(band + rule * inner + band, BRONZE, color))
    body_iter = (_wrap_body_lines(body_lines, inner - 1) if fit_terminal
                 else body_lines)
    for line in body_iter:
        line = str(line)
        content = " " + line
        pad = inner - len(content)
        if pad > 0:
            content += " " * pad
        else:
            content = content[:inner]
        lines.append(_paint(band + content + band, IVORY, color))
    lines.append(_paint(band + rule * inner + band, BRONZE, color))
    lines.append(_paint(bot_l + rule * (span - 2) + bot_r, BRONZE, color))
    return lines


def _wordmark_lines(unicode_ok=True):
    glyphs = {
        "S": ("#####", "#    ", "#####", "    #", "#####"),
        "A": (" ### ", "#   #", "#####", "#   #", "#   #"),
        "I": ("#####", "  #  ", "  #  ", "  #  ", "#####"),
        "N": ("#   #", "##  #", "# # #", "#  ##", "#   #"),
        "T": ("#####", "  #  ", "  #  ", "  #  ", "  #  "),
    }
    fill = "█" if unicode_ok else "#"
    rows = []
    for r in range(5):
        row = "".join(glyphs[ch][r] + ("  " if ch != "T" else "")
                      for ch in "SAINT")
        rows.append(row.replace("#", fill))
    return rows


def _wings_emblem_lines(unicode_ok=True):
    rows = [
        "   /\\              /\\   ",
        "  /  \\________________/  \\  ",
        " /  /                   \\  \\ ",
        "/__/                     \\__\\",
    ]
    width = max(len(r) for r in rows)
    return [r + " " * (width - len(r)) for r in rows]


def _knotwork_rule(inner, unicode_ok=True):
    unit = "◈═◈" if unicode_ok else "<><>"
    return (unit * ((inner // len(unit)) + 2))[:inner]


def _pad_center(text, inner):
    text = str(text)[:inner]
    left = max(0, (inner - len(text)) // 2)
    right = max(0, inner - left - len(text))
    return " " * left + text + " " * right


def _hermes_header(title, subtitle, stream=None):
    """Architectural SAINT banner with knotwork, wings and version subtitle."""
    color = _color_ok(stream)
    ok = _unicode_ok(stream)
    body = [(str(title), GOLD + BOLD)]
    body.extend((row, GOLD + BOLD) for row in _wordmark_lines(ok))
    if subtitle:
        body.append((str(subtitle), AMBER))
    body.extend((row, IVORY) for row in _wings_emblem_lines(ok))
    span = max(_frame_width(), max(len(t) for t, _c in body) + 6, 40)
    if ok:
        rule = "═"
        deco = "◆"
        top_l, top_r, bot_l, bot_r = "╔", "╗", "╚", "╝"
        band = "║"
    else:
        rule = "="
        deco = "*"
        top_l, top_r, bot_l, bot_r = "+", "+", "+", "+"
        band = "|"
    inner = span - 2
    lines = [
        _paint(top_l + rule * (span - 2) + top_r, BRONZE, color),
        _paint(band + _knotwork_rule(inner, ok) + band, BRONZE, color),
    ]
    for text, colour in body:
        lines.append(_paint(band + _pad_center(text, inner) + band, colour, color))
    lines.append(_paint(band + _knotwork_rule(inner, ok) + band, BRONZE, color))
    lines.append(_paint(band + _pad_center(deco + "  " + deco + "  " + deco, inner) + band, BRONZE, color))
    lines.append(_paint(bot_l + rule * (span - 2) + bot_r, BRONZE, color))
    return lines


def _number(text):
    """Parse a float from a prompt answer, or None for blank/invalid."""
    if text is None or not str(text).strip():
        return None
    try:
        return float(str(text).strip())
    except ValueError:
        return None


def _int_or_none(text, label):
    """Parse an optional integer from a prompt answer, or None for blank."""
    if text is None or not str(text).strip():
        return None
    try:
        return int(str(text).strip())
    except ValueError:
        raise ValueError("%s must be an integer, got %r" % (label, text.strip()))


class CliUiDeps:
    """Injectable seams for the CLI UI. Defaults call the same read-only
    hardware probes, plan builder and command modules as saint-tuner."""

    def __init__(self, dirs=None, model=None, state_dir=None, hardware=None,
                 scan_fn=None, plan_fn=None, os_sensor=None, gpu_run=None,
                 gpu_cards=None, export_fn=None, gpu_apply=None, once_fn=None):
        self.dirs = dirs
        self.model = model
        self.state_dir = state_dir
        self.hardware = hardware
        self.scan_fn = scan_fn
        self.plan_fn = plan_fn
        self.os_sensor = os_sensor
        self.gpu_run = gpu_run
        self.gpu_cards = gpu_cards
        self.gpu_apply = gpu_apply
        self.export_fn = export_fn
        self.once_fn = once_fn
        self._sensor = None

    def sensor(self):
        if self._sensor is None:
            self._sensor = self.os_sensor if self.os_sensor is not None \
                else oslayer.detect()
        return self._sensor

    def scan(self):
        from . import find_models
        if self.scan_fn is not None:
            return self.scan_fn(self.dirs)
        return find_models.scan(dirs=self.dirs)

    def plan(self):
        from . import guided_start
        if self.plan_fn is not None:
            return self.plan_fn()
        deps = guided_start.Deps(hardware=self.hardware) \
            if self.hardware is not None else None
        return guided_start.build_plan(dirs=self.dirs, model=self.model,
                                       deps=deps, os_sensor=self.sensor())

    def stamps(self):
        return _apply.utc_stamp(), _apply.utc_iso()


class CliUi:
    """Numbered terminal menu. Streams and dependencies are injectable."""

    def __init__(self, stdin=None, stdout=None, stderr=None, deps=None,
                 is_tty=None, technical=False):
        self.stdin = stdin if stdin is not None else sys.stdin
        self.out = stdout if stdout is not None else sys.stdout
        self.err = stderr if stderr is not None else sys.stderr
        self.deps = deps or CliUiDeps()
        self._is_tty = is_tty
        self.technical = technical
        self.current_plan = None

    def tty_present(self):
        if self._is_tty is not None:
            return bool(self._is_tty() if callable(self._is_tty)
                        else self._is_tty)
        try:
            return bool(self.stdin.isatty())
        except (AttributeError, ValueError, OSError):
            return False

    def write(self, text=""):
        print(text, file=self.out)

    def ask(self, prompt):
        if not self.tty_present():
            return None
        self.out.write(prompt)
        self.out.flush()
        try:
            line = self.stdin.readline()
        except (EOFError, OSError):
            return None
        if not line:
            return None
        return line.strip()

    def ask_exact(self, prompt):
        if not self.tty_present():
            return None
        self.out.write(prompt)
        self.out.flush()
        try:
            line = self.stdin.readline()
        except (EOFError, OSError):
            return None
        if not line:
            return None
        return line.rstrip("\r\n")

    def ask_choice(self, prompt, low, high):
        raw = self.ask(prompt)
        if raw is None:
            return None
        raw = raw.strip()
        if not raw:
            return None
        if not raw.isdigit():
            self.write("Please enter a number from %d to %d." % (low, high))
            return None
        value = int(raw)
        if not (low <= value <= high):
            self.write("Please enter a number from %d to %d." % (low, high))
            return None
        return value

    def build_plan(self):
        if self.current_plan is None:
            self.current_plan = self.deps.plan()
        return self.current_plan

    def render_simple(self, plan):
        from . import find_models, guided_start, memory_cap
        lines = ["Saint CLI UI - Simple view", ""]
        d = plan.to_dict() if hasattr(plan, "to_dict") else dict(plan)
        lines.append("Your hardware:")
        hw = d.get("hardware") or {}
        for line in find_models.hardware_lines(hw):
            lines.append("  " + line)
        cpu = d.get("cpu") or {}
        if cpu.get("physical_cores"):
            bits = [b for b in (cpu.get("model_name"),
                                "%d performance cores (%d threads)" % (
                                    cpu.get("p_cores", 0),
                                    cpu.get("logical_cpus", 0)),
                                "%d efficiency cores" % cpu.get("e_cores", 0))
                    if b]
            lines.append("  CPU: " + ", ".join(bits))
        mem = d.get("memory") or {}
        if mem:
            lines.append("  Memory for Saint: %s GiB (recommended %s GiB, "
                         "safe max %.1f GiB, hard ceiling %.1f GiB)" % (
                             memory_cap._fmt_gib(mem["cap_gib"]),
                             memory_cap._fmt_gib(mem["recommended_gib"]),
                             mem["safe_max_gib"], mem["hard_ceiling_gib"]))
            if mem.get("warning"):
                lines.append("  warning: %s" % mem["warning"])
        lines.append("")
        lines.append("Operating system: " + oslayer.detected_os_phrase(self.deps.sensor()))
        os_notes = d.get("os_notes") or []
        if os_notes:
            lines.append("What this OS supports (how Linux, Windows and macOS differ per feature;")
            lines.append("open expert settings > 1 for the full list and apply/rollback notes):")
            lines.extend("  " + n for n in os_notes)
        lines.append("")
        lines.append("Your models (%d found):" % d.get("models_found", 0))
        chosen = d.get("chosen_model") or {}
        if chosen:
            fit = chosen.get("fit") or {}
            lines.append("  Chosen: %s (%s, %s)" % (
                chosen.get("label"), chosen.get("size_human"),
                fit.get("verdict")))
            lines.append("  path: %s" % chosen.get("path"))
        else:
            lines.append("  No local model was found in the usual folders.")
        lines.append("")
        lines.append("Your guided plan (advice only):")
        for a in d.get("actions", []):
            title = a.get("title", "")
            if a.get("label"):
                title += " [%s]" % a["label"]
            if a.get("changes_output"):
                title += " (changes output)"
            lines.append("  %d. %s" % (a.get("step", 0), title))
            if a.get("command"):
                lines.append("     command (you run it; Saint never does): %s"
                             % a["command"])
            if a.get("plain"):
                lines.append("     what to try if it does not fit:")
                for sub in str(a["plain"]).splitlines():
                    lines.append("       " + sub)
        if not d.get("actions"):
            lines.append("  No model plan yet. Try a smaller GGUF model or "
                         "run saint-tuner find-models for details.")
        notes = d.get("notes") or []
        if notes:
            lines.append("")
            lines.append("Notes:")
            lines.extend("  - " + n for n in notes)
        lines.append("")
        lines.append("Advice only: nothing was started, stopped or changed.")
        return "\n".join(lines)

    def simple_menu(self):
        options = [
            "Flagship workflows:",
            "5. Auto-Ascend: One-Command Best Setup (saint ascend)",
            "6. Custom Build Studio: interactive build lab (saint studio)",
            "7. Import & Inspect a SAINT1 build (saint import)",
            "",
            "1. Open expert settings",
            "2. Save this plan as a profile (asks for your approval)",
            "3. Refresh hardware and models",
            "4. Quit",
        ]
        if self.tty_present():
            for line in _hermes_frame("Simple view menu", options, self.out,
                                     fit_terminal=True):
                self.write(line)
            return
        for line in options:
            self.write(line)

    def expert_menu(self):
        lines = ["Expert settings (advice only unless you approve a save):"]
        for i, (_fid, title) in enumerate(EXPERT_FEATURES, 1):
            lines.append("  %d. %s" % (i, title))
        lines.append("  %d. Back to simple view" % (len(EXPERT_FEATURES) + 1))
        lines.append("  %d. Quit" % (len(EXPERT_FEATURES) + 2))
        if self.tty_present():
            for line in _hermes_frame("Expert settings", lines, self.out):
                self.write(line)
            return
        for line in lines:
            self.write(line)

    def save_profile(self):
        from . import guided_start
        plan = self.build_plan()
        self.write("Save this plan as a Saint profile JSON in the state "
                   "directory? No model file is touched and no service is "
                   "started or stopped.")
        answer = self.ask("Save this plan? [y/N] ")
        if not _apply.approved(answer):
            self.write("Not saved. Nothing was written.")
            return 2
        state_dir = self.deps.state_dir or guided_start.statelog.state_dir()
        stamp, iso = self.deps.stamps()
        try:
            profile_path, backup_path = guided_start._apply_writes(
                plan, state_dir, stamp, iso)
        except OSError as e:
            self.write("error: could not write the profile (%s)" % e)
            from . import guided_start
            self.write("\n".join(oslayer.engine_notes(
                self.deps.sensor(), guided_start.GUIDED_OS_FEATURES)))
            return 2
        self.write("Saved the plan as %s" % profile_path)
        self.write("Backup record: %s" % backup_path)
        self.write("Undo (never overwrites): mv -n %s %s.rolled-back-%s"
                   % (profile_path, profile_path, stamp))
        return 0

    def run(self):
        if not self.tty_present():
            try:
                plan = self.build_plan()
                self.write(guided_start_text(plan))
            except (ValueError, OSError) as e:
                self.write("Could not build the guided plan (%s)." % e)
                from . import guided_start
                self.write("\n".join(oslayer.engine_notes(
                    self.deps.sensor(), guided_start.GUIDED_OS_FEATURES)))
            self.write("Standard input is not a terminal, so the interactive "
                       "menu was not started. Run 'saint-tuner cli-ui' in a "
                       "terminal to use the menus.")
            return 0
        for line in _hermes_header("SAINT", "The Ascend Update (v0.2.0)", self.out):
            self.write(line)
        self.write("Saint CLI UI (standard library only)")
        intro = ("Linux is verified live; runnable macOS and Windows commands are built and unit-tested, with live GPU benchmarks post-release. "
                 "Stock weights stay the default; every changes output option is opt-in.")
        for wrapped in _wrap_body_lines([intro], _frame_width()):
            self.write(wrapped)
        while True:
            try:
                plan = self.build_plan()
            except (ValueError, OSError) as e:
                self.write("Could not build the guided plan: %s" % e)
                from . import guided_start
                self.write("\n".join(oslayer.engine_notes(
                    self.deps.sensor(), guided_start.GUIDED_OS_FEATURES)))
                return 2
            if self.tty_present():
                body = self.render_simple(plan).splitlines()
                if body and body[0] == "Saint CLI UI - Simple view":
                    body = body[1:]
                for line in _hermes_frame("Saint CLI UI - Simple view", body,
                                         self.out, fit_terminal=True):
                    self.write(line)
            else:
                self.write(self.render_simple(plan))
            self.simple_menu()
            raw_choice = self.ask("Enter a number [1-7]: ")
            if raw_choice is not None and raw_choice.strip().lower() in ("q", "quit"):
                return 0
            if raw_choice is None or not raw_choice.strip().isdigit() or not (1 <= int(raw_choice.strip()) <= 7):
                if raw_choice is not None:
                    self.write("Please enter a number from 1 to 7.")
                self.write("No selection made. Exiting.")
                return 0
            choice = int(raw_choice.strip())
            if choice == 1:
                if self.run_expert() == "quit":
                    return 0
            elif choice == 2:
                self.save_profile()
            elif choice == 3:
                self.current_plan = None
            elif choice == 4:
                self.write("")
                for line in _wrap_body_lines(
                        ["Goodbye. No service was started or restarted; "
                         "any confirmed saint-spec run has finished."],
                        _frame_width()):
                    self.write(line)
                return 0
            elif choice == 5:
                self.show_auto_ascend()
            elif choice == 6:
                self.show_studio()
            elif choice == 7:
                self.show_import_inspect()

    def show_auto_ascend(self):
        self.write("Auto-Ascend (One-Command Best Setup): running saint ascend "
                   "with live knot progress, Best of Saint summary and safe y/N prompts.")
        return self.show_ascend()

    def show_studio(self):
        from . import terminal_studio
        args = types.SimpleNamespace(
            model=getattr(self.deps, "model", None),
            dirs=getattr(self.deps, "dirs", None), no_scan=False,
            summary=False, json=False, export_spec=False, qr=False,
            include_hardware=False, technical=self.technical,
            context=None, kv_type=None, memory_cap_gib=None,
            gpu_layers=None, cpu_layers=None, engine=None,
            ssd_streaming=False, moe=None, quant_label=None,
            vram_gib=None, ram_gib=None, load_mode=None)
        rc = terminal_studio.cmd_studio(
            args, out=self.out, err=self.err, stdin=self.stdin,
            sensor=self.deps.sensor(), is_tty=self.tty_present())
        self.write("Studio closed. Nothing was applied or launched by Studio.")
        return rc

    def show_import_inspect(self):
        from . import share_profile
        raw = self.ask("Paste a SAINT1-... code or local code file path (blank cancels): ")
        if not raw:
            self.write("Import cancelled. Nothing was applied or launched.")
            return 0
        args = types.SimpleNamespace(
            code=raw.strip(), code_or_file=None, file=None, json=False, qr=False,
            technical=self.technical)
        rc = share_profile.cmd_import(
            args, out=self.out, err=self.err, sensor=self.deps.sensor())
        self.write("Import inspection only: nothing was auto-applied or auto-launched.")
        return rc

    def run_expert(self):
        from . import why_coverage
        back = len(EXPERT_FEATURES) + 1
        quit_ = len(EXPERT_FEATURES) + 2
        while True:
            self.expert_menu()
            choice = self.ask_choice(
                "Enter a number [1-%d]: " % quit_, 1, quit_)
            if choice is None or choice == quit_:
                self.write("")
                for line in _wrap_body_lines(
                        ["Goodbye. No service was started or restarted; "
                         "any confirmed saint-spec run has finished."],
                        _frame_width()):
                    self.write(line)
                return "quit"
            if choice == back:
                return
            fid = EXPERT_FEATURES[choice - 1][0]
            handler = getattr(self, "show_" + fid.replace("-", "_"))
            try:
                result = handler()
                if fid == "ascend" and result:
                    self.write("Engine launch confirmed; leaving the menu so engine output owns the terminal.")
                    return "quit"
                if (fid in why_coverage.WHY_COVERAGE
                        and fid not in why_coverage.SELF_EXPLAINED):
                    self.show_why_coverage(fid)
                elif fid in why_coverage.WORDING_PASS \
                        and fid not in why_coverage.SELF_EXPLAINED:
                    self.show_why_coverage(fid)
            except (ValueError, OSError) as e:
                self.write("error: %s" % e)
                if fid not in ("route", "reasoning-guard"):
                    self._write_expert_os_notes(fid)
            self.write("")

    def show_why_coverage(self, feature, sensor=None):
        from . import why_coverage
        sensor = self.deps.sensor() if sensor is None else sensor
        self.write(why_coverage.render_text(feature, sensor=sensor))
        command = why_coverage.MENU_COMMAND.get(feature, feature)
        self.write("Technical detail is available on request: "
                   "saint-tuner %s --technical" % command)

    def show_os(self):
        sensor = self.deps.sensor()
        report = oslayer.render_os_report(sensor)
        self.write(report)
        if sensor.get("os") == "unknown" and UNKNOWN_PHRASE not in report:
            self.write(UNKNOWN_PHRASE)
        self.write("")
        self.write("Apply and rollback across operating systems (explanation only;")
        self.write("this menu never runs apply or rollback, so it never restarts a service):")
        self.write("  Linux: saves the approved setting as a systemd user drop-in and can")
        self.write("    restart the user service after your y. Undo with saint-tuner rollback.")
        self.write("  Windows: there is no systemd, so apply saves the setting in the Saint state")
        self.write("    folder (engine-settings/saint-direct-io.env and saint-direct-io.ps1) after")
        self.write("    your y, logs it, and asks you to restart the engine from a PowerShell window")
        self.write("    that dot-sourced the launcher. Rollback restores the prior file after your y.")
        self.write("  macOS: same state-folder setting file plus saint-direct-io.sh (or launchd plist")
        self.write("    EnvironmentVariables). Saint cannot restart the engine; you restart it.")
        self.write("  Both Windows and macOS paths are runnable commands built and unit-tested;")
        self.write("  live Mac/Windows GPU benchmarks are post-release.")
        if sensor.get("os") == "unknown":
            self.write("  " + UNKNOWN_PHRASE)

    def _memory_io(self):
        from . import memory_cap
        return memory_cap.MemoryIo(state_dir=self.deps.state_dir,
                                   has_tty=self.tty_present,
                                   ask=self.ask)

    def show_memory(self):
        from . import memory_cap
        io_ = self._memory_io()
        view_args = types.SimpleNamespace(set_gib=None, reset=False,
                                          model=None, json=False)
        if memory_cap.cmd_memory(view_args, out=self.out, err=self.err,
                                 io=io_, os_sensor=self.deps.sensor()) != 0:
            return
        action = self.ask_choice(
            "Memory options: 1. Set size in GiB, 2. Reset to recommended, "
            "3. Back [1-3]: ", 1, 3)
        if action in (1, 2):
            set_gib = None
            if action == 1:
                raw = self.ask("New memory size in GiB (for example 13.5): ")
                if raw is None or not raw.strip():
                    self.write("Cancelled. Nothing was written.")
                    return
                set_gib = raw.strip()
            args = types.SimpleNamespace(set_gib=set_gib,
                                         reset=(action == 2),
                                         model=None, json=False)
            memory_cap.cmd_memory(args, out=self.out, err=self.err, io=io_,
                                  os_sensor=self.deps.sensor())

    def _write_os_notes(self, ids=oslayer.ENGINE_NOTE_IDS):
        self.write("\n".join(oslayer.engine_notes(self.deps.sensor(), ids)))

    def _write_file_os_note(self):
        from . import weight_audit
        self.write(weight_audit.os_explanation(self.deps.sensor().get("os")))

    def _write_expert_os_notes(self, fid):
        """Print an expert feature's existing OS explanation on an error path."""
        from . import (bandwidth_pool, check, cliff_warning, cold_expert_tuner,
                       diagnose, find_models, memory_cap, profile_slow,
                       profile_store_cli,
                       reasoning_guard, report, results_export, roofline_cmd,
                       speed_levers, time_to_answer_cmd, warm_router)
        if fid == "graph-bar":
            from . import graph_bar_cli
            sensor = (self.deps.os_sensor if self.deps.os_sensor is not None
                      else graph_bar_cli.detect_os_sensor())
        elif fid == "npu-check" and self.deps.os_sensor is None:
            from . import npu_check
            sensor = npu_check.detect_os()
        else:
            sensor = self.deps.sensor()
        if fid == "graph-bar":
            from . import graph_bar_cli
            self.write(graph_bar_cli.os_explanation(sensor))
        elif fid == "report":
            self.write("\n".join(report.os_notes(sensor)))
        elif fid == "cliff-replay":
            self.write("\n".join(cliff_warning.replay_os_notes(sensor)))
        elif fid == "cold-experts":
            self.write("\n".join(cold_expert_tuner.os_notes(sensor)))
        elif fid == "cold-stream":
            from . import cold_stream
            self.write(cold_stream.os_explanation(sensor))
        elif fid == "route":
            self._write_os_notes(warm_router.ROUTE_OS_FEATURES)
            self.write(warm_router.os_explanation(sensor))
        elif fid == "reasoning-guard":
            self._write_os_notes(reasoning_guard.REASONING_GUARD_OS_FEATURES)
            self.write(reasoning_guard.os_explanation(sensor))
        elif fid == "thinking-budget":
            from . import thinking_budget_cmd
            self.write(thinking_budget_cmd.os_explanation(sensor))
        elif fid == "roofline":
            self.write("\n".join(roofline_cmd.os_notes(sensor)))
        elif fid == "bandwidth-pool":
            self.write("\n".join(bandwidth_pool.os_notes(sensor)))
        elif fid == "bandwidth-runtime":
            from . import bandwidth_runtime
            self.write(bandwidth_runtime.os_explanation(sensor))
        elif fid == "idle-drafter":
            from . import idle_drafter
            self.write("\n".join(idle_drafter.os_explanation(sensor)))
        elif fid == "npu-check":
            self.write("\n".join(oslayer.engine_notes(sensor, ("npu_check",))))
        elif fid == "igpu-check":
            self.write("\n".join(oslayer.engine_notes(sensor, ("idle_hardware_probe",))))
        elif fid == "ternary-kernel":
            from . import ternary_kernel
            self.write(ternary_kernel.os_explanation(sensor))
        elif fid == "launch-snippets":
            from . import launch_snippets
            self.write(launch_snippets.os_explanation(sensor))
        elif fid == "bench-engines":
            self._write_os_notes()
        elif fid == "export":
            self.write(results_export.os_notes_text(sensor))
        elif fid == "profile-slow":
            self._write_os_notes(profile_slow.PROFILE_SLOW_OS_FEATURES)
            self.write(profile_slow.os_explanation(sensor))
        elif fid == "profile-store":
            self.write(profile_store_cli.os_explanation(
                sensor.get("os") if isinstance(sensor, dict) else None))
        elif fid == "specdecode":
            from . import specdecode_cli
            self.write(specdecode_cli.os_explanation(sensor))
        elif fid == "draft-policy":
            from . import draft_policy_cli
            self.write(draft_policy_cli.os_explanation(sensor))
        elif fid == "cost-model":
            from . import cost_model_cli
            self.write(cost_model_cli.os_explanation(sensor))
        elif fid == "spec-candidates":
            from . import spec_candidates_cli
            self.write(spec_candidates_cli.os_explanation(sensor))
        elif fid == "spec-policy":
            from . import spec_policy_cli
            self.write(spec_policy_cli.os_explanation(sensor))
        elif fid == "restart-manager":
            from . import restart_manager_cli
            self.write(restart_manager_cli.os_explanation(sensor))
        elif fid == "metrics-source":
            from . import metrics_source_cli
            self.write(metrics_source_cli.os_explanation(sensor))
        elif fid == "dio-check":
            from . import dio_check_cli
            self.write(dio_check_cli.os_explanation(sensor))
        elif fid == "headroom":
            from . import headroom_cli
            self.write(headroom_cli.os_explanation(sensor))
        elif fid == "memory":
            self._write_os_notes(memory_cap.MEMORY_OS_FEATURES)
        elif fid == "diagnose":
            self._write_os_notes(diagnose.DIAGNOSE_OS_FEATURES)
        elif fid == "find-models":
            self._write_os_notes(find_models.FIND_MODELS_OS_FEATURES)
        elif fid == "speed-levers":
            self._write_os_notes(speed_levers.SPEED_LEVERS_OS_FEATURES)
        elif fid == "turboquant":
            from . import turboquant
            self.write(turboquant.os_explanation(sensor))
        elif fid == "prompt-cache":
            from . import prompt_cache
            self.write(prompt_cache.os_explanation(sensor))
        elif fid == "reuse-hints":
            from . import reuse_hints_cli
            self.write(reuse_hints_cli.os_explanation(sensor))
        elif fid == "batch-tuning":
            from . import batch_tuning
            self.write(batch_tuning.os_explanation(sensor))
        elif fid == "engine-recommender":
            self._write_os_notes()
        elif fid == "gguf-audit":
            self._write_file_os_note()
        elif fid == "time-to-answer":
            self._write_file_os_note()
            self.write(time_to_answer_cmd.os_explanation(sensor))
        elif fid == "check":
            self.write("\n".join(check.os_notes(sensor)))
        elif fid == "second-gpu":
            from . import second_gpu
            self.write("\n".join(second_gpu.os_notes(sensor)))
        elif fid == "tensor-split":
            from . import tensor_split_cli
            self.write("\n".join(tensor_split_cli.os_explanation(sensor)))
        elif fid == "cpu-topology":
            from . import cpu_topology
            self.write(cpu_topology.usage_error_os_explanation(sensor))
        elif fid == "nvfp4-hints":
            from . import nvfp4_hints_cli
            self.write(nvfp4_hints_cli.os_explanation(sensor))
        elif fid == "loop-plan":
            from . import loop_plan_cli
            self.write(loop_plan_cli.os_explanation(sensor))
        elif fid == "memtruth":
            from . import memtruth_cli
            self.write(memtruth_cli.os_explanation(sensor))
        elif fid == "output-labels":
            from . import output_labels_cli
            self.write(output_labels_cli.os_explanation(sensor))
        else:
            from . import cli
            command = {
                "benchmarks": "findings",
                "engine-recommender": "engine-catalog",
                "export": "export-results",
                "snapshot-describe": "snapshot describe",
                "snapshot-restore-proof": "snapshot restore-proof",
                "snapshot-speedup": "snapshot speedup",
                "snapshot-verify": "snapshot verify",
            }.get(fid, fid)
            self.write(cli.usage_error_os_notes(command.split()))

    def _basalt_io(self):
        from . import basalt_tune
        return basalt_tune.TuneIo(state_dir=self.deps.state_dir,
                                  has_tty=self.tty_present,
                                  ask=self.ask)

    def show_basalt(self):
        from . import basalt_tune
        io_ = self._basalt_io()
        args = types.SimpleNamespace(basalt_action="show", name=None,
                                     value=None, yes=False, json=False)
        if basalt_tune.cmd_basalt(args, out=self.out, err=self.err,
                                  io=io_, include_os_notes=False) != 0:
            return
        self._write_os_notes(("basalt",))
        action = self.ask_choice(
            "Basalt options: 1. Set a knob, 2. Reset a knob to auto, "
            "3. Back [1-3]: ", 1, 3)
        if action not in (1, 2):
            return
        name = self.ask("Knob name (for example adapt-swaps): ")
        if not name:
            self.write("Cancelled. Nothing was written.")
            return
        value = None
        if action == 1:
            value = self.ask("New value: ")
            if value is None or not value.strip():
                self.write("Cancelled. Nothing was written.")
                return
            value = value.strip()
        args = types.SimpleNamespace(
            basalt_action="set" if action == 1 else "reset",
            name=name, value=value, yes=False, json=False)
        basalt_tune.cmd_basalt(args, out=self.out, err=self.err, io=io_)

    def show_benchmarks(self):
        from . import update2_findings
        self.write(update2_findings.render_text(os_sensor=self.deps.sensor()))

    def show_ascend(self):
        import types
        from . import ascend
        sensor = self.deps.sensor()
        args = types.SimpleNamespace(
            model=getattr(self.deps, "model", None),
            dirs=list(getattr(self.deps, "dirs", None) or []),
            goal=None, big_moe=False, context=None,
            technical=self.technical, full=False, json=False,
            dry_run=False, no_prompt=False, no_progress=False,
            yes=False, launch=False, apply_dir=None,
            engine_path=None, prompt=None, prompt_file=[],
            restarts_seen=0, active_gib=None, bandwidth_gbs=None,
            measured_tps=None, acceptance=None, draft_cost=None, draft_k=None,
            spec_type="ngram", shared_prefix_tokens=512,
            is_reasoning_model=False, budget_tokens=None, n_cpu_moe=False,
        )
        ascend.cmd_ascend(args, out=self.out, err=self.err, sensor=sensor,
                          stdin=self.stdin, input_fn=self.stdin.readline)
        return bool(getattr(args, "_launched", False))

    def show_findings(self):
        from . import update2_findings
        self.write(update2_findings.render_text(os_sensor=self.deps.sensor()))

    def show_profile_slow(self):
        from . import profile_slow
        report = profile_slow.build_report()
        self.write(profile_slow.render_text(report))
        self._write_os_notes(profile_slow.PROFILE_SLOW_OS_FEATURES)
        self.write(profile_slow.os_explanation(self.deps.sensor()))

    def show_profile_store(self):
        from . import profile_store_cli
        sensor = self.deps.sensor()
        self.write(profile_store_cli.os_explanation(
            sensor.get("os") if isinstance(sensor, dict) else None))
        path = self.ask("Path to caller-supplied profile store (blank to cancel): ")
        if not path:
            self.write("Cancelled. Nothing was written.")
            return
        key_hash = self.ask("Optional key hash (blank to list only): ")
        try:
            report = profile_store_cli.read_report(path, key_hash or None)
        except (OSError, ValueError) as exc:
            self.write("error: cannot read profile store %s: %s" % (path, exc))
            return
        self.write(profile_store_cli.render_text(report))

    def show_engine_catalog(self):
        from . import engine_recommender, guided_start
        sensor = self.deps.sensor()
        self.write("Operating system: " +
                   oslayer.detected_os_phrase(sensor))
        self._write_os_notes()
        result = engine_recommender.semi_trusted_catalog(sensor)
        self.write(engine_recommender.render_catalog_lay_text(result))

        model_path = self.ask(
            "Optional local GGUF model path (blank to skip): ")
        model_result = None
        if model_path:
            try:
                hardware = self._plan_dict().get("hardware") or {}
                model_result = engine_recommender.recommend(
                    guided_start._machine_from_hardware(hardware),
                    {"path": model_path.strip()}, os_sensor=sensor)
            except (KeyError, OSError, TypeError, ValueError) as exc:
                self.write("Cannot build model-aware engine advice for %r: %s"
                           % (model_path, exc))
            else:
                self.write(engine_recommender.render_lay_text(model_result))

        if _apply.approved(self.ask("Show technical detail? [y/N]: ")):
            self.write("\nTechnical detail:")
            self.write(result["text"])
            if model_result is not None:
                self.write("\nMachine and model-aware engine detail:")
                self.write(engine_recommender.render_text(model_result))

    def show_engine_updates(self):
        from . import engine_updates
        sensor = self.deps.sensor()
        self.write(oslayer.detected_os_phrase(sensor))
        self._write_os_notes()
        for line in _wrap_body_lines([
            "OS framing: Linux live-verified; runnable macOS and Windows commands are built and unit-tested, with live GPU benchmarks post-release.",
            "Offline-first: normal tuning, ascend, studio, share, import and "
            "benchmarks never contact update servers.",
        ], _frame_width()):
            self.write(line)
        answer = self.ask("Contact upstream release APIs online now? [y/N]: ")
        self.write("")
        if not _apply.approved(answer):
            for line in _wrap_body_lines([
                "Online update check skipped. Nothing was contacted. Run "
                "'saint check-updates' or answer y here for an explicit update "
                "check.",
            ], _frame_width()):
                self.write(line)
            return 0
        report = engine_updates.scan(os_sensor=sensor)
        width = min(max(40, _frame_width()), max(40, _terminal_width()))
        for line in engine_updates.render_text(report, width=width).splitlines():
            self.write(line)
        return 0

    def show_buckwell(self):
        import argparse

        from . import buckwell_cli
        from .engines import buckwell
        sensor = self.deps.sensor()
        self.write("Buckwell from this menu is advice only: Saint prints a "
                   "copy-only launch plan and never starts the engine. The "
                   "explicit one-shot generation run stays behind "
                   "'saint-tuner buckwell --model PATH --tokens ID,ID --run'.")
        matched_answer = self.ask(
            "Show the read-only matched one-shot/resident comparison plan? (yes/no): ")
        if matched_answer is None:
            return
        if matched_answer.lower() in ("y", "yes"):
            matched_plan = True
        elif matched_answer.lower() in ("n", "no"):
            matched_plan = False
        else:
            self.write("error: answer yes or no")
            return
        model = self.ask("Existing .basalt model path (blank to skip): ")
        if model is None:
            return
        model = model.strip() or None
        raw_tokens = self.ask("Prompt token IDs, comma-separated "
                              "(blank to skip): ")
        if raw_tokens is None:
            return
        tokens = None
        if raw_tokens.strip():
            try:
                tokens = buckwell_cli.parse_token_ids(raw_tokens)
            except argparse.ArgumentTypeError as exc:
                self.write("error: %s" % exc)
                return
        if matched_plan and tokens is None:
            self.write("error: matched comparison requires explicit prompt token IDs")
            return
        raw_max_new = self.ask(
            "Tokens to generate, 1..%d%s: "
            % (buckwell.MAX_NEW_LIMIT,
               " (required for matched comparison)" if matched_plan
               else " (blank for engine default)"))
        if raw_max_new is None:
            return
        try:
            if matched_plan:
                if not raw_max_new.strip():
                    self.write(
                        "error: matched comparison requires explicit --max-new")
                    return
                max_new = buckwell_cli.parse_int_in_range(
                    1, buckwell.MAX_NEW_LIMIT, "--max-new")(raw_max_new)
            else:
                max_new = _int_or_none(raw_max_new, "--max-new")
        except (ValueError, argparse.ArgumentTypeError) as exc:
            self.write("error: %s" % exc)
            return
        kv = self.ask("KV cache format %s (blank for engine default): "
                      % "/".join(buckwell.KV_TYPES))
        if kv is None:
            return
        kv = kv.strip() or None
        if kv is not None and kv not in buckwell.KV_TYPES:
            self.write("error: --kv must be one of %s"
                       % "/".join(buckwell.KV_TYPES))
            return
        reproducible = False
        if matched_plan:
            reproducible_answer = self.ask(
                "Request reproducible mode for both launches? [y/N]: ")
            if reproducible_answer is None:
                return
            if reproducible_answer.strip().lower() in ("y", "yes"):
                reproducible = True
            elif reproducible_answer.strip().lower() not in ("", "n", "no"):
                self.write("error: answer yes or no")
                return
        args = types.SimpleNamespace(model=model, tokens=tokens,
                                     max_new=max_new, kv=kv, run=False,
                                     matched_plan=matched_plan,
                                     reproducible=reproducible)
        text, _rc = buckwell_cli.render_with_status(args, sensor=sensor)
        self.write(text)

    def show_roofline(self):
        from . import roofline_cmd
        sensor = self.deps.sensor()
        notes = oslayer.engine_notes(
            sensor, ("llama_cpp_cuda", "llama_cpp_metal", "mlx"))
        if notes:
            self.write("OS notes:\n" + "\n".join(notes))
        active = _number(self.ask("Weight bytes read per token in GiB "
                                  "(blank to cancel): "))
        if active is None:
            self.write("Cancelled.")
            return
        bw = _number(self.ask("Memory bandwidth in GB/s (blank to use a "
                              "GPU spec sheet): "))
        gpu = None
        if bw is None:
            gpu = self.ask("GPU name for the spec-sheet table (for example "
                           "NVIDIA GeForce RTX 5060 Ti): ") or None
        tps = _number(self.ask("Your measured decode tok/s (optional): "))
        acc = _number(self.ask("Measured draft acceptance, 0 to 1 "
                               "(optional): "))
        cost = _number(self.ask("Cost of one drafted token, as a fraction "
                                "of a decode step (optional): "))
        res = roofline_cmd.analyze(
            active_gib=active, bandwidth_gbs=bw, gpu=gpu, measured_tps=tps,
            acceptance=acc, draft_cost=cost, os_sensor=sensor)
        text = roofline_cmd.render_text(res)
        self.write(text)

    def show_cache_miss_warning(self):
        from . import cliff_cli
        self.write(cliff_cli.os_explanation(
            self.deps.os_sensor if self.deps.os_sensor is not None else None))
        path = self.ask("Path to a server log (JSON Lines) to replay "
                        "(blank to cancel): ")
        if not path:
            self.write("Cancelled.")
            return
        args = types.SimpleNamespace(logfile=path.strip(), cache_ram=None,
                                     long_tokens=cliff_cli.cmw.LONG_PROMPT_TOKENS,
                                     json=False, technical=False)
        cliff_cli.cmd_cache_miss_warning(args, out=self.out, err=self.out)

    def show_cliff_sampler(self):
        from . import cliff_cli
        self.write(cliff_cli.os_explanation(
            self.deps.os_sensor if self.deps.os_sensor is not None else None))
        path = self.ask("Path to a cliff sampler log to replay "
                        "(blank to cancel): ")
        if not path:
            self.write("Cancelled.")
            return
        episodes = self.ask("Episode times, seconds since epoch, comma-separated: ")
        if not episodes:
            self.write("Cancelled.")
            return
        args = types.SimpleNamespace(logfile=path.strip(), episodes=episodes.strip(),
                                     lookback=30.0, change_pct=5.0, min_abs=1.0,
                                     interval=0.2, duration=None, out=None,
                                     json=False, technical=False)
        cliff_cli.cmd_cliff_sampler(args, out=self.out, err=self.out)

    def show_cliff_replay(self):
        from . import cliff_warning
        sensor = self.deps.sensor()
        self.write("\n".join(cliff_warning.replay_os_notes(sensor)))
        path = self.ask("Path to a measurement log to replay offline "
                        "(blank to cancel): ")
        if not path:
            self.write("Cancelled.")
            return
        experimental_latched = _apply.approved(self.ask(
            "Also show the experimental latched replay result? [y/N] "))
        args = types.SimpleNamespace(logfile=path, json=False,
                                     experimental_latched=experimental_latched)
        buf = io.StringIO()
        err_buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err_buf):
            rc = cliff_warning.cmd_cliff_replay(args, os_sensor=sensor)
        if buf.getvalue():
            self.write(buf.getvalue().rstrip("\n"))
        if err_buf.getvalue():
            self.write(err_buf.getvalue().rstrip("\n"))

    def _gpu_can_touch_hardware(self):
        # An injected query runner means a test or simulation. Do not touch
        # the real GPU unless an apply step was injected too.
        if self.deps.gpu_apply is not None:
            return True
        return self.deps.gpu_run is None

    def _gpu_try_power(self, watts, index):
        from . import gpu_unlock
        apply_fn = self.deps.gpu_apply
        if apply_fn is None and self.deps.gpu_run is not None:
            return False, "no apply step was provided"
        return gpu_unlock.try_power_limit(watts, apply_fn=apply_fn, index=index)

    def _gpu_try_clock(self, mhz, index, reset=False):
        from . import gpu_unlock
        apply_fn = getattr(self.deps, "gpu_clock_apply", None)
        if apply_fn is None and (self.deps.gpu_run is not None or self.deps.gpu_apply is not None):
            return False, "no clock apply step was provided"
        return gpu_unlock.try_sm_clock(mhz, apply_fn=apply_fn, index=index, reset=reset)

    def show_gpu_unlock(self):
        from . import gpu_unlock
        sensor = self.deps.sensor()
        gate = gpu_unlock.os_gate(sensor)
        if gate["status"] != "available":
            head = ("gpu-unlock is not available here."
                    if gate["status"] == "unavailable" else UNKNOWN_PHRASE)
            self.write(head)
            for line in gate["lines"]:
                self.write(line)
            self.write("Nothing was changed.")
            return
        self.write("\n".join(gate["lines"]))
        self.write(GPU_WARNING_PLAIN)
        self.write("\n".join(gpu_unlock.render_lay_lines()))
        info = gpu_unlock.preflight(run=self.deps.gpu_run,
                                    cards=self.deps.gpu_cards)
        if info.get("ok"):
            self.write("\n".join(gpu_unlock.render_gpu_lines(info)))
        else:
            self.write("GPU listing unavailable: %s"
                       % info.get("reason", "unknown error"))
            self.write("No GPU change can be offered. Nothing was changed.")
            return
        self.write(gpu_unlock.NO_MEASURED_SPEEDUP)
        self.write("Safety net if a change does not work out:")
        self.write("  Stop the GPU workload before you undo a failed change.")
        self.write("  Saint asks yes or no for each GPU and for each part that can be updated.")
        self.write("  Those parts are the power limit, the core clock, and the memory clock.")
        self.write("  After a yes, Saint asks yes or no to undo that same part.")
        self.write("  Undo restores the reported default power limit, or resets the core clock.")
        self.write("  If the display or driver is unresponsive, reboot the machine to return stock settings.")
        self.write("  Saint does not change a memory clock, so there is no memory-clock undo from Saint.")

        gpus = info.get("gpus") or []
        if not gpus:
            gpus = [info]
        changed = []
        asked = False
        for number, gpu in enumerate(gpus, 1):
            name = gpu.get("name") or "GPU"
            if not gpu.get("tunable", gpu.get("vendor") == "nvidia"):
                self.write("GPU %d: %s cannot be updated by GPU unlock." % (number, name))
                reason = gpu.get("reason") or getattr(gpu_unlock, "NOT_TUNABLE_REASON", "")
                if reason:
                    self.write("  " + str(reason))
                continue
            index = gpu.get("index", 0)
            self.write("")
            self.write("GPU %d: %s" % (number, name))
            self.write("  Saint detected this GPU. Each part below is a separate yes or no.")

            current = gpu.get("power_limit_w")
            maximum = gpu.get("power_max_limit_w")
            default = gpu.get("power_default_limit_w")
            self.write("  Power limit")
            self.write("    current %s, default %s, maximum %s"
                       % (gpu_unlock._fmt_w(current), gpu_unlock._fmt_w(default),
                          gpu_unlock._fmt_w(maximum)))
            headroom = gpu.get("power_limit_headroom_pct")
            if headroom is not None and current is not None and maximum is not None:
                self.write("    power-limit headroom: %.1f%% (from %.0f W up to %.0f W). "
                           "This is electrical headroom, not a measured speed gain."
                           % (headroom, current, maximum))
            for line in gpu_unlock._published_lines_for_gpu(gpu):
                if "memory clock" in line or "core clock" in line:
                    continue
                self.write("  " + line if not line.startswith("  ") else line)
            if current is None or default is None or maximum is None:
                self.write("    A current, default, or maximum power limit is unknown, so Saint will not recommend a change that it cannot safely undo.")
            else:
                if maximum <= current:
                    self.write("    The power limit is already at the card maximum of %.0f W." % maximum)
                    target = current
                else:
                    target = maximum
                    self.write("    Suggested change: raise the power limit from %.0f W to %.0f W."
                               % (current, maximum))
                asked = True
                answer = self.ask(
                    "Apply the power limit change on GPU %d (%s)%s? [y/N]: "
                    % (number, name,
                       "" if maximum <= current else ", from %.0f W to %.0f W" % (current, maximum)))
                if not _apply.approved(answer):
                    self.write("No. The power limit on GPU %d was not changed." % number)
                else:
                    ok, detail = self._gpu_try_power(target, index)
                    if ok and maximum > current:
                        changed.append(("power", number, name, index, default, current))
                        self.write("Yes. The power limit on GPU %d was set to %.0f W." % (number, target))
                    elif ok:
                        self.write("Yes. The power limit on GPU %d was already %.0f W." % (number, target))
                    else:
                        self.write("Yes. The power limit on GPU %d was not changed." % number)
                        self.write("Saint could not apply the power limit: %s"
                                   % (detail or "no diagnostic detail was returned"))

            sm = gpu.get("clocks_max_sm_mhz")
            self.write("  Core clock")
            if sm is None:
                self.write("    The maximum core clock was not reported, so Saint will not recommend a core-clock change.")
            else:
                self.write("    reported maximum core clock: %.0f MHz" % sm)
                self.write("    A yes locks the core clock at that reported maximum.")
                asked = True
                answer = self.ask(
                    "Apply the core clock lock on GPU %d (%s), at %.0f MHz? [y/N]: "
                    % (number, name, sm))
                if not _apply.approved(answer):
                    self.write("No. The core clock on GPU %d was not changed." % number)
                else:
                    ok, detail = self._gpu_try_clock(sm, index, reset=False)
                    if ok:
                        changed.append(("core", number, name, index, None, sm))
                        self.write("Yes. The core clock on GPU %d was locked at %.0f MHz." % (number, sm))
                    else:
                        self.write("Yes. The core clock on GPU %d was not changed." % number)
                        self.write("Saint could not lock the core clock: %s"
                                   % (detail or "no diagnostic detail was returned"))

            mem = gpu.get("clocks_max_mem_mhz")
            self.write("  Memory clock")
            if mem is not None:
                self.write("    reported maximum memory clock: %.0f MHz" % mem)
            clocks = gpu_unlock.match_published_clock_results(name)
            if clocks:
                for entry in clocks:
                    self.write("    published %s (%s, %s): %s Source: %s"
                               % (entry["changed"], entry["gpu"], entry["source"],
                                  entry["detail"], entry["url"]))
            else:
                self.write("    No published memory-clock speed result matched this GPU.")
            self.write("    Saint does not change the memory clock.")
            asked = True
            answer = self.ask("Apply a memory clock change on GPU %d (%s)? [y/N]: "
                              % (number, name))
            if not _apply.approved(answer):
                self.write("No. The memory clock on GPU %d was not changed." % number)
            else:
                self.write("Yes. The memory clock on GPU %d was not changed." % number)
                self.write("Saint does not change the memory clock, so nothing was changed.")

        if not asked:
            self.write("No updatable GPU part was found. Nothing was changed.")
            return

        if not changed:
            self.write("No GPU part was changed in this session, so there is nothing to undo.")
            return

        for kind, number, name, index, default, previous in changed:
            if kind == "power":
                undo = self.ask(
                    "Undo the power limit change on GPU %d (%s) and restore the default%s? [y/N]: "
                    % (number, name, "" if default is None else " of %.0f W" % default))
                if not _apply.approved(undo):
                    self.write("No undo. The power limit on GPU %d was left as it is." % number)
                    continue
                if default is None:
                    self.write("The default power limit is unknown, so Saint will not guess a restore value.")
                    continue
                ok, detail = self._gpu_try_power(default, index)
                if ok:
                    self.write("Yes. The power limit on GPU %d was restored to %.0f W." % (number, default))
                else:
                    self.write("Yes. Saint could not restore the power limit on GPU %d: %s"
                               % (number, detail or "no diagnostic detail was returned"))
            else:
                undo = self.ask(
                    "Undo the core clock lock on GPU %d (%s) and reset the core clock? [y/N]: "
                    % (number, name))
                if not _apply.approved(undo):
                    self.write("No undo. The core clock on GPU %d was left as it is." % number)
                    continue
                ok, detail = self._gpu_try_clock(None, index, reset=True)
                if ok:
                    self.write("Yes. The core clock on GPU %d was reset." % number)
                else:
                    self.write("Yes. Saint could not reset the core clock on GPU %d: %s"
                               % (number, detail or "no diagnostic detail was returned"))

    def show_idle_hardware(self):
        from . import idle_hardware
        rep = idle_hardware.report(sensor=self.deps.sensor())
        self.write(idle_hardware.render_text(rep))

    def show_igpu_check(self):
        from . import igpu_check
        rep = igpu_check.report(sensor=self.deps.sensor())
        self.write(igpu_check.render_text(rep))

    def show_npu_check(self):
        from . import npu_check
        sensor = (self.deps.os_sensor if self.deps.os_sensor is not None
                  else npu_check.detect_os())
        self.write(npu_check.render_text(npu_check.report(sensor=sensor)))

    def show_second_gpu(self):
        from . import second_gpu
        rep = second_gpu.report(sensor=self.deps.sensor())
        self.write(second_gpu.render_text(rep))

    def show_cpu_topology(self):
        from . import cpu_topology
        self.write(cpu_topology.render_text(
            cpu_topology.build_report(sensor=self.deps.sensor())))

    def show_nvfp4_hints(self):
        from . import nvfp4_hints_cli
        sensor = self.deps.sensor()
        self.write(nvfp4_hints_cli.os_explanation(sensor))
        gpu_name = self.ask("GPU name (blank for missing input, Ctrl-D to cancel): ")
        if gpu_name is None:
            return
        compute_capability = self.ask(
            "Compute capability MAJOR.MINOR, for example 12.0: ")
        if compute_capability is None:
            return
        model_file = self.ask("Current model file name or path: ")
        if model_file is None:
            return
        quant = self.ask("Current GGUF quant, for example Q4_K_M: ")
        if quant is None:
            return
        published = []
        while True:
            item = self.ask("Published NVFP4 file name (blank when finished): ")
            if not item:
                break
            published.append(item)
        args = types.SimpleNamespace(
            gpu_name=gpu_name, compute_capability=compute_capability,
            model_file=model_file, quant=quant,
            published_nvfp4=published or None, json=False)
        nvfp4_hints_cli.cmd_nvfp4_hints(
            args, sensor=sensor, out=self.out, err=self.out)

    def show_loop_plan(self):
        from . import loop_plan_cli
        sensor = self.deps.sensor()
        self.write(loop_plan_cli.os_explanation(sensor))
        gguf = self.ask("GGUF model path to inspect read-only "
                        "(blank for missing input, Ctrl-D to cancel): ")
        if gguf is None:
            return
        log = self.ask("Optional engine log path to scan "
                       "(blank to skip): ")
        if log is None:
            return
        args = types.SimpleNamespace(
            gguf=gguf, engine_log=log or None, json=False)
        loop_plan_cli.cmd_loop_plan(
            args, sensor=sensor, out=self.out, err=self.out)

    def show_loop_drafting(self):
        from . import loop_drafting_cli
        sensor = self.deps.sensor()
        self.write(loop_drafting_cli.os_explanation(sensor))
        action = self.ask_choice(
            "Looped-model drafting: 1. Pass-p agreement probe from a JSON file, "
            "2. Shorter-draft K set from a GGUF header, 3. Shorter-draft K set "
            "from a yes/no looped answer [1-3]: ", 1, 3)
        if action is None:
            return
        if action == 1:
            path = self.ask("Caller-supplied pass-agreement JSON path "
                            "(blank to explain required input): ")
            args = types.SimpleNamespace(
                inputs=(path or "").strip() or None, gguf=None,
                looped=False, not_looped=False, json=False)
        elif action == 2:
            path = self.ask("Caller-supplied GGUF path to inspect read-only "
                            "(blank to explain required input): ")
            args = types.SimpleNamespace(
                inputs=None, gguf=(path or "").strip() or None,
                looped=False, not_looped=False, json=False)
        else:
            looped = _apply.approved(self.ask(
                "Is the model looped (repeats a core layer range)? [y/N]: "))
            args = types.SimpleNamespace(
                inputs=None, gguf=None, looped=looped,
                not_looped=not looped, json=False)
        loop_drafting_cli.cmd_loop_drafting(
            args, sensor=sensor, out=self.out, err=self.out)

    def show_graph_bar(self):
        from . import graph_bar_cli
        sensor = (self.deps.os_sensor if self.deps.os_sensor is not None
                  else graph_bar_cli.detect_os_sensor())
        graph_bar_cli.cmd_graph_bar(
            types.SimpleNamespace(json=False), sensor=sensor,
            out=self.out, err=self.err)

    def show_autofit(self):
        from . import autofit_cli
        sensor = self.deps.sensor()

        def cancelled():
            self.write(autofit_cli.os_explanation(sensor))

        model = self.ask("Caller-supplied GGUF model path (required): ")
        if model is None:
            cancelled()
            return
        vram = self.ask("Total GPU VRAM in MiB (required): ")
        if vram is None:
            cancelled()
            return
        cap = self.ask("RAM memory cap in GiB (required): ")
        if cap is None:
            cancelled()
            return
        total_ram = self.ask("Optional total system RAM in MiB (blank to skip): ")
        if total_ram is None:
            cancelled()
            return
        context = self.ask("Optional requested context in tokens (blank to skip): ")
        if context is None:
            cancelled()
            return
        args = types.SimpleNamespace(
            model=model, vram_mib=vram, cap_gib=cap,
            total_ram_mib=total_ram or None, context=context or None)
        autofit_cli.cmd_autofit(
            args, sensor=sensor, out=self.out, err=self.out)

    def show_cuda_runtime_check(self):
        from . import cuda_runtime_cli
        sensor = self.deps.sensor()

        def cancelled():
            self.write(cuda_runtime_cli.os_explanation(sensor))

        engine = self.ask("Caller-supplied engine binary path (required): ")
        if engine is None:
            cancelled()
            return
        bundled = self.ask("Bundled CUDA runtime directory (blank to auto-detect next to the engine or in the parent opt directory): ")
        if bundled is None:
            cancelled()
            return
        args = types.SimpleNamespace(
            engine=engine, bundled=bundled or None, technical=False)
        cuda_runtime_cli.cmd_cuda_runtime_check(
            args, sensor=sensor, out=self.out, err=self.out)

    def show_speedcheck(self):
        from . import speedcheck_cli
        sensor = self.deps.sensor()
        path = self.ask("Caller-supplied recorded pairs JSON path "
                        "(blank to explain required input): ")
        if path is None:
            self.write(speedcheck_cli.os_explanation(sensor))
            return
        metric = self.ask("Metric (decode_tps or prompt_tps) [decode_tps]: ")
        if metric is None:
            self.write(speedcheck_cli.os_explanation(sensor))
            return
        args = types.SimpleNamespace(
            inputs=path.strip() or None,
            metric=metric.strip() or "decode_tps")
        speedcheck_cli.cmd_speedcheck(
            args, sensor=sensor, out=self.out, err=self.out)

    def show_ab33_replay(self):
        from . import ab33_cli
        sensor = self.deps.sensor()
        self.write(ab33_cli.os_explanation(sensor))
        path = self.ask("Caller-supplied saved ab_result.json path "
                        "(blank to explain required input): ")
        if path is None:
            return
        if not path.strip():
            self.write(ab33_cli.NEEDS_INPUTS)
            return
        paths = [path.strip()]
        while True:
            path = self.ask("Additional saved ab_result.json path "
                            "(blank to replay): ")
            if path is None:
                return
            if not path.strip():
                break
            paths.append(path.strip())
        args = types.SimpleNamespace(inputs=paths)
        ab33_cli.cmd_ab33_replay(
            args, out=self.out, err=self.out)

    def show_memtruth(self):
        from . import memtruth_cli
        sensor = self.deps.sensor()
        self.write(memtruth_cli.os_explanation(sensor))
        model = self.ask("GGUF model path to read the header of read-only "
                         "(blank for missing input, Ctrl-D to cancel): ")
        if model is None:
            return
        log = self.ask("Optional engine log path to scan "
                       "(blank to skip): ")
        if log is None:
            return
        args = types.SimpleNamespace(
            model=model, log_file=log or None, json=False)
        memtruth_cli.cmd_memtruth(
            args, os_sensor=sensor, out=self.out, err=self.out)

    def show_output_labels(self):
        from . import output_labels_cli
        sensor = self.deps.sensor()
        self.write(output_labels_cli.os_explanation(sensor))
        include = _apply.approved(self.ask(
            "Also list options labeled 'changes output'? [y/N] "))
        baseline = self.ask(
            "Baseline token ids, comma-separated or JSON list "
            "(blank to skip the quality delta): ")
        if baseline is None:
            return
        candidate = ""
        if baseline.strip():
            candidate = self.ask("Candidate token ids: ")
            if candidate is None:
                return
            if not candidate.strip():
                # Let the command report the missing pairing instead of
                # silently cancelling.
                args = types.SimpleNamespace(
                    include_output_changing=include,
                    baseline_tokens=baseline.strip(),
                    candidate_tokens=None, baseline_probs=None,
                    candidate_probs=None, json=False)
                output_labels_cli.cmd_output_labels(
                    args, sensor=sensor, out=self.out, err=self.out)
                return
        baseline_probs = self.ask(
            "Baseline per-position probabilities as a JSON list of "
            "{token: probability} dicts (blank to skip): ")
        if baseline_probs is None:
            return
        candidate_probs = None
        if baseline_probs.strip():
            candidate_probs = self.ask("Candidate per-position probabilities: ")
            if candidate_probs is None:
                return
        args = types.SimpleNamespace(
            include_output_changing=include,
            baseline_tokens=baseline.strip() or None,
            candidate_tokens=(candidate or "").strip() or None,
            baseline_probs=baseline_probs.strip() or None,
            candidate_probs=(candidate_probs or "").strip() or None,
            json=False)
        output_labels_cli.cmd_output_labels(
            args, sensor=sensor, out=self.out, err=self.out)

    def show_identity(self):
        from . import identity_cli
        sensor = self.deps.sensor()
        self.write(identity_cli.os_explanation(sensor))
        baseline = self.ask("Caller-supplied baseline token JSON path: ")
        if baseline is None:
            return
        candidate = self.ask("Caller-supplied candidate token JSON path: ")
        if candidate is None:
            return
        args = types.SimpleNamespace(
            baseline=baseline.strip() or None,
            candidate=candidate.strip() or None)
        identity_cli.cmd_identity(
            args, os_sensor=sensor, out=self.out, err=self.out)

    def show_optane_snapshot(self):
        from . import optane_snapshot
        sensor = self.deps.sensor()
        directory = self.ask("Snapshot directory to check (blank for detection only): ")
        if directory is None:
            return
        result = optane_snapshot.report(
            directory=directory.strip() or None, sensor=sensor)
        self.write(optane_snapshot.render_text(result))
    def show_optane_experts(self):
        from . import optane_experts
        sensor = self.deps.sensor()
        directory = self.ask("Cold-expert or model directory to check (blank for detection only): ")
        if directory is None:
            return
        result = optane_experts.report(
            directory=directory.strip() or None, sensor=sensor)
        self.write(optane_experts.render_text(result))
    def show_idle_drafter(self):
        from . import idle_drafter
        sensor = self.deps.sensor()
        rep = idle_drafter.build_report(sensor=sensor)
        self.write(idle_drafter.render_text(rep))
        self.write("Read-only self-check: no engine was started, no GPU was "
                   "touched, and no speedup is claimed.")

    def show_export(self):
        from . import results_export
        self._write_file_os_note()
        self.write(results_export.os_notes_text(self.deps.sensor()))
        path = self.ask("Path to one measurement JSON file (blank to "
                        "cancel): ")
        if not path:
            self.write("Cancelled.")
            return
        with open(path, "r", encoding="utf-8") as f:
            measurement = json.load(f)
        extra = self.ask("Extra text to redact, such as your hostname or "
                         "user name (optional): ")
        private = tuple(x.strip() for x in (extra or "").split(",")
                        if x.strip())
        if self.deps.export_fn is not None:
            bundle = self.deps.export_fn(measurement, private=private)
        else:
            bundle = results_export.build_bundle(measurement, private=private)
        text = results_export.to_markdown(bundle)
        self.write(text)
        self.write("preview only: nothing was written or uploaded.")
        out_path = self.ask("Save this bundle to a NEW file? Enter a path, "
                            "or leave blank to keep preview only: ")
        if not out_path:
            return
        answer = self.ask("Write the sanitized bundle to %s? [y/N] " % out_path)
        if not _apply.approved(answer):
            self.write("Not written.")
            return
        results_export.write_new_file(out_path, text)
        self.write("wrote %s. Nothing was uploaded." % out_path)

    def _plan_dict(self):
        plan = self.build_plan()
        return plan.to_dict() if hasattr(plan, "to_dict") else dict(plan)

    def _gguf_path_prompt(self, label, default_path=""):
        prompt = ("%s (blank to use %s): " % (label, default_path)
                  if default_path else "%s (blank to cancel): " % label)
        raw = self.ask(prompt)
        if raw is None:
            return None
        return raw.strip() or default_path

    def _diagnose_io(self):
        from . import diagnose
        return diagnose.DiagnoseIo(state_dir=self.deps.state_dir,
                                   has_tty=self.tty_present,
                                   ask=self.ask)

    def show_diagnose(self):
        from . import diagnose
        io_ = self._diagnose_io()
        sensor = self.deps.sensor()
        args = types.SimpleNamespace(fix=None, json=False)
        if diagnose.cmd_diagnose(args, out=self.out, err=self.err,
                                 io=io_, os_sensor=sensor) != 0:
            return
        action = self.ask_choice(
            "Diagnose options: 1. Apply a memory-cap fix (asks y/N), "
            "2. Back [1-2]: ", 1, 2)
        if action != 1:
            return
        fix_id = self.ask("Finding id to fix (for example memory_cap_low): ")
        if not fix_id:
            self.write("Cancelled. Nothing was written.")
            return
        fix_args = types.SimpleNamespace(fix=fix_id.strip(), json=False)
        if diagnose.cmd_diagnose(fix_args, out=self.out, err=self.err,
                                 io=io_, os_sensor=sensor) == 0:
            self.current_plan = None

    def show_engine_recommender(self):
        from . import engine_recommender, guided_start
        self.write("Operating system: " +
                   oslayer.detected_os_phrase(self.deps.sensor()))
        self._write_os_notes()
        d = self._plan_dict()
        hw = d.get("hardware") or {}
        chosen = d.get("chosen_model") or {}
        path = self._gguf_path_prompt("GGUF model path", chosen.get("path"))
        if not path:
            self.write("Cancelled.")
            return
        recorded_path = self.ask(
            "Optional recorded ladder results JSON path (blank to skip): ")
        recorded = {}
        if recorded_path:
            try:
                with open(recorded_path, "r", encoding="utf-8") as source:
                    recorded = json.load(source)
            except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                self.write("Cannot read recorded results file %r: %s"
                           % (recorded_path, exc))
                return
            if not isinstance(recorded, dict):
                self.write("Invalid recorded results: expected a JSON object.")
                return
            unknown = set(recorded) - {
                "measured_current", "upgrades", "priors"}
            if unknown:
                self.write("Invalid recorded results: unknown field(s): %s"
                           % ", ".join(sorted(unknown)))
                return
            if not recorded:
                self.write("Invalid recorded results: expected at least one "
                           "of measured_current, upgrades, or priors.")
                return
            measured = recorded.get("measured_current")
            if "measured_current" in recorded and (
                    not isinstance(measured, dict) or
                    not {"prompt_tps", "decode_tps"}.issubset(measured)):
                self.write("Invalid recorded results: measured_current must "
                           "contain prompt_tps and decode_tps.")
                return
            upgrades = recorded.get("upgrades")
            if "upgrades" in recorded and (
                    not isinstance(upgrades, list) or
                    not upgrades or
                    any(not isinstance(upgrade, dict) for upgrade in upgrades)):
                self.write("Invalid recorded results: upgrades must be a "
                           "non-empty list of objects.")
                return
            priors = recorded.get("priors")
            if "priors" in recorded and (
                    not isinstance(priors, dict) or
                    not priors or
                    any(not isinstance(prior, dict)
                        for prior in priors.values())):
                self.write("Invalid recorded results: priors must map engine "
                           "names to a non-empty set of objects.")
                return
        files = [chosen["label"]] if chosen.get("label") else []
        try:
            result = engine_recommender.recommend(
                guided_start._machine_from_hardware(hw), {"path": path},
                measured_current=recorded.get("measured_current"),
                upgrades=recorded.get("upgrades", ()),
                priors=recorded.get("priors"),
                available_files=files, os_sensor=self.deps.sensor())
        except (KeyError, TypeError, ValueError) as exc:
            self.write("Invalid recorded results: %s" % exc)
            return
        self.write(engine_recommender.render_lay_text(result))
        if self.technical:
            self.write("\nTechnical detail:")
            self.write(engine_recommender.render_text(result, technical=True))
        else:
            choice = self.ask_choice(
                "Technical detail dropdown: 1. Show technical detail, "
                "2. Continue [1-2]: ", 1, 2)
            if choice == 1:
                self.write("\nTechnical detail:")
                self.write(engine_recommender.render_text(result))
                self.write(engine_recommender.render_technical_text(result))

    def show_speed_levers(self):
        from . import speed_levers
        report = speed_levers.build_report(os_sensor=self.deps.sensor())
        self.write(speed_levers.render_text(report))

    def show_turboquant(self):
        from . import turboquant
        report = turboquant.build_report(sensor=self.deps.sensor())
        self.write(turboquant.render_text(report))

    def show_upgrade_stacker(self):
        from . import upgrade_stacker_cli
        sensor = self.deps.sensor()
        engine = self.ask("Engine adapter name (for example llama.cpp; blank "
                          "to explain what is needed): ")
        if engine is None:
            self.write(upgrade_stacker_cli.os_explanation(sensor))
            return
        methods = self.ask("Optional comma-separated method ids to stack "
                           "(blank for the applicability matrix): ")
        if methods is None:
            self.write(upgrade_stacker_cli.os_explanation(sensor))
            return
        args = types.SimpleNamespace(
            engine=engine.strip() or None,
            methods=methods.strip() or None, json=False)
        upgrade_stacker_cli.show_upgrade_stacker(
            args, sensor=sensor, out=self.out, err=self.out)

    def show_prompt_cache(self):
        from . import prompt_cache
        sensor = self.deps.sensor()
        self.write(prompt_cache.os_explanation(sensor))
        raw = self.ask("Prompt file with one prompt per line, separated by "
                       "spaces for several (blank to skip the analysis): ")
        paths = raw.split() if raw else []
        prompts = []
        for path in paths:
            try:
                prompts.extend(prompt_cache.read_prompt_file(path))
            except OSError as exc:
                self.write("Cannot read %s: %s" % (path, exc))
        report = prompt_cache.build_report(prompts, sensor=sensor)
        self.write(prompt_cache.render_text(report))

    def show_reuse_hints(self):
        from . import reuse_hints_cli
        sensor = self.deps.sensor()
        self.write(reuse_hints_cli.os_explanation(sensor))
        spec_type = self.ask("Caller-supplied drafting spec type "
                             "(blank if no n-gram drafting): ")
        if spec_type is None:
            return
        agent_loop = self.ask("Is this an agent-loop workload? [y/N]: ")
        if agent_loop is None:
            return
        shared_prefix = self.ask("Caller-supplied shared prefix tokens "
                                 "(blank for 0): ")
        if shared_prefix is None:
            return
        minimum = self.ask("Minimum shared prefix tokens (blank for 512): ")
        if minimum is None:
            return
        try:
            shared_prefix_tokens = _int_or_none(
                shared_prefix, "shared prefix tokens")
            min_prefix_tokens = _int_or_none(minimum, "minimum prefix tokens")
        except ValueError as error:
            self.write("error: %s" % error)
            self._write_expert_os_notes("reuse-hints")
            return
        args = types.SimpleNamespace(
            spec_type=spec_type.strip() or None,
            agent_loop=agent_loop.strip().lower() in ("y", "yes"),
            shared_prefix_tokens=(0 if shared_prefix_tokens is None
                                  else shared_prefix_tokens),
            min_prefix_tokens=(512 if min_prefix_tokens is None
                               else min_prefix_tokens))
        reuse_hints_cli.show_reuse_hints(
            args, sensor=sensor, out=self.out)

    def show_batch_tuning(self):
        from . import batch_tuning
        offload = self.ask("Offload state (gpu, partial or cpu_experts; "
                           "blank to explain inputs): ")
        if offload is not None:
            offload = offload.strip() or None
        raw_p = self.ask("Physical P-cores (blank to detect on Linux): ")
        raw_e = self.ask("Physical E-cores (blank to detect on Linux): ")
        try:
            p_cores = _int_or_none(raw_p, "P-cores")
            e_cores = _int_or_none(raw_e, "E-cores")
        except ValueError as error:
            self.write("error: %s" % error)
            self._write_expert_os_notes("batch-tuning")
            return
        fa_on = self.ask("Is flash attention already on? [y/N]: ")
        args = types.SimpleNamespace(
            p_cores=p_cores, e_cores=e_cores, offload=offload,
            current_flash_attn="on" if _apply.approved(fa_on) else None,
            json=False)
        batch_tuning.cmd_batch_tuning(
            args, sensor=self.deps.sensor(), out=self.out, err=self.out)

    def show_time_to_answer(self):
        from . import time_to_answer_cmd
        self._write_file_os_note()
        self.write(time_to_answer_cmd.os_explanation(self.deps.sensor()))
        raw = self.ask("Saved completion response JSON file(s), separated by "
                       "spaces (blank to cancel): ")
        if not raw:
            self.write("Cancelled.")
            return
        report = time_to_answer_cmd.build_report(raw.split())
        self.write(time_to_answer_cmd.render_text(report))

    def show_route(self):
        from . import warm_router
        self._write_os_notes(warm_router.ROUTE_OS_FEATURES)
        self.write(warm_router.os_explanation(self.deps.sensor()))
        config_path = self.ask("Path to a warm-pair JSON config (blank for "
                               "the default 8081/8082 pair): ")
        if config_path is None:
            return
        cfg = (warm_router.load_config_file(config_path.strip())
               if config_path.strip() else warm_router.DEFAULT_CONFIG)
        workload = self.ask(
            "Workload (%s) [auto]: " % ", ".join(warm_router.WORKLOADS))
        if workload is None:
            return
        max_tokens = _number(
            self.ask("Expected answer length in tokens [256]: "))
        decision = warm_router.route(
            cfg, workload=workload.strip() or "auto",
            max_tokens=int(max_tokens) if max_tokens is not None else 256)
        self.write(warm_router.render_text(decision))

    def show_reasoning_guard(self):
        from . import reasoning_guard
        self._write_os_notes(reasoning_guard.REASONING_GUARD_OS_FEATURES)
        self.write(reasoning_guard.os_explanation(self.deps.sensor()))
        n_ctx = _number(self.ask("Context size n_ctx in tokens "
                                 "(blank to cancel): "))
        if n_ctx is None:
            self.write("Cancelled.")
            return
        prompt = _number(self.ask("Prompt tokens [0]: ")) or 0
        reasoning = _number(self.ask("Reasoning tokens [0]: ")) or 0
        answer = _number(self.ask("Answer tokens so far [0]: ")) or 0
        reserve = _number(self.ask("Answer tokens to keep free [512]: "))
        tracker = reasoning_guard.ReasoningTracker(
            int(n_ctx),
            reserve_answer_tokens=int(reserve) if reserve is not None else 512)
        tracker.add_prompt(int(prompt))
        tracker.add_reasoning(int(reasoning))
        tracker.add_answer(int(answer))
        self.write(reasoning_guard.render_text(tracker.check()))

    def show_thinking_budget(self):
        from . import thinking_budget_cmd
        sensor = self.deps.sensor()
        self.write(thinking_budget_cmd.os_explanation(sensor))
        reasoning = _apply.approved(
            self.ask("Is the model marked as a reasoning model? [y/N]: "))
        args = types.SimpleNamespace(
            reasoning_model=reasoning,
            budget_tokens=_int_or_none(
                self.ask("Thinking budget tokens (blank for suggested): "),
                "thinking budget"),
            think_end_token_id=_int_or_none(
                self.ask("End-of-thinking token id (blank to skip): "),
                "think-end token id"),
            bias=_number(self.ask(
                "Logit bias paired with that token id (blank to skip): ")),
            n_ctx=None, prompt_tokens=None, answer_reserve=None)
        report = thinking_budget_cmd.build_report(args, sensor)
        self.write(thinking_budget_cmd.render_text(report, include_os=False))

    def show_cold_experts(self):
        from . import cold_expert_tuner as cet
        self._write_os_notes(("direct_io", "llama_cpp_cuda", "llama_cpp_metal"))
        d = self._plan_dict()
        hw = d.get("hardware") or {}
        chosen = d.get("chosen_model") or {}
        path = self._gguf_path_prompt("GGUF model path", chosen.get("path"))
        if not path:
            self.write("Cancelled.")
            return
        vram = _number(self.ask("Free VRAM in MiB [%.0f]: "
                                % (hw.get("vram_free_mib") or 0)))
        ram = _number(self.ask("Free RAM in MiB [%.0f]: "
                               % (hw.get("ram_free_mib") or 0)))
        plan = cet.analyze(
            path,
            vram_free_mib=(vram if vram is not None
                           else (hw.get("vram_free_mib") or 0)),
            ram_free_mib=(ram if ram is not None
                          else (hw.get("ram_free_mib") or 0)))
        self.write(cet.render_text(plan))

    def show_cold_stream(self):
        from . import cold_stream
        rc = cold_stream.cmd_cold_stream(os_sensor=self.deps.sensor(),
                                         out=self.out)
        if rc != 0:
            self.write("Cold-stream streamed and in-memory expert outputs did not match.")

    def show_tensor_split(self):
        from . import tensor_split, tensor_split_cli
        sensor = tensor_split_cli.os_sensor_without_gpu_probe(
            self.deps.os_sensor)
        gpus = []
        while True:
            description = self.ask(
                "GPU description NAME,FREE_VRAM_MIB,BANDWIDTH_GBPS "
                "(blank when finished): ")
            if not description:
                break
            try:
                gpus.append(tensor_split_cli.parse_gpu_description(description))
            except ValueError as error:
                self.write(tensor_split_cli.render_report(
                    None, sensor, "error: %s" % error))
                return

        if len(gpus) < 2:
            try:
                result = tensor_split.propose(gpus, 0, 0)
            except ValueError as error:
                self.write(tensor_split_cli.render_report(
                    None, sensor, "error: %s" % error))
            else:
                self.write(tensor_split_cli.render_report(result, sensor))
            return

        model = self.ask("Model size in bytes (blank to cancel): ")
        kv = self.ask("KV cache size in bytes (blank to cancel): ")
        try:
            if not model or not kv:
                raise ValueError("model and KV cache sizes are required")
            result = tensor_split.propose(gpus, float(model), float(kv))
        except ValueError as error:
            self.write(tensor_split_cli.render_report(
                None, sensor, "Tensor split not offered: %s." % error))
            return
        self.write(tensor_split_cli.render_report(result, sensor))

    def show_bandwidth_pool(self):
        from . import bandwidth_pool as bp
        from . import gpu_bandwidth
        notes = oslayer.engine_notes(self.deps.sensor())
        if notes:
            self.write("OS notes:\n" + "\n".join(notes))
        hw = self._plan_dict().get("hardware") or {}
        budget = _number(self.ask("VRAM MiB available for resident expert "
                                  "layers [4000]: "))
        kwargs = {"silicon": bp.silicon_section(sensor=self.deps.sensor())}
        if budget is not None:
            kwargs["vram_budget_mib"] = budget
        if hw.get("gpu_name"):
            spec = gpu_bandwidth.lookup(hw["gpu_name"])
            if spec:
                kwargs["vram_gbs"] = spec["bandwidth_gbs"]
        plan = bp.plan(**kwargs)
        self.write(bp.render_text(plan))

    def show_bench_engines(self):
        from . import engine_runner as er
        self._write_os_notes()
        action = self.ask_choice(
            "Engine comparison: 1. List engines and OS notes, "
            "2. Compare a saved results JSON file [1-2]: ", 1, 2)
        if action is None:
            return
        if action == 1:
            for key, desc in er.ENGINES.items():
                self.write("%s: %s" % (key, desc))
            self.write("")
            return
        path = self.ask("Path to engine results JSON (blank to cancel): ")
        if not path:
            self.write("Cancelled.")
            return
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        baseline = self.ask("Baseline engine name [llama-server]: ")
        self.write(er.compare_table(er.summarize(data),
                                    (baseline or "").strip() or "llama-server"))

    def show_restart_manager(self):
        from . import restart_manager_cli
        sensor = self.deps.sensor()
        self.write(restart_manager_cli.os_explanation(sensor))
        journal = self.ask("Optional restart journal path to summarize "
                           "(blank to skip): ")
        if journal is None:
            return
        args = types.SimpleNamespace(journal=journal.strip() or None, json=False)
        code = restart_manager_cli.cmd_restart_manager(
            args, os_sensor=sensor, out=self.out, err=self.out)
        if code != 0:
            return
        if not _apply.approved(self.ask(
                "Enter approved managed-restart setup? [y/N]: ")):
            self.write("Report-only mode. No server was started.")
            return

        model = self.ask("Model GGUF path: ")
        port_text = self.ask("Loopback port (not 8080): ")
        draft_text = self.ask("Initial draft length: ")
        run_dir = self.ask("Fresh managed run-directory path: ")
        if None in (model, port_text, draft_text, run_dir):
            self.write("Managed restart cancelled. No server was started.")
            return
        try:
            port = _int_or_none(port_text, "Port")
        except ValueError as error:
            self.write("Managed restart refused: %s. No server was started." % error)
            return
        if port is None:
            self.write("Managed restart refused: port must be an integer. "
                       "No server was started.")
            return
        port_error = restart_manager_cli.managed_port_error(port)
        if port_error:
            self.write("Managed restart refused: %s. No server was started."
                       % port_error)
            return
        try:
            draft_length = _int_or_none(draft_text, "Draft length")
        except ValueError as error:
            self.write("Managed restart refused: %s. No server was started." % error)
            return
        if draft_length is None or draft_length < 0:
            self.write("Managed restart refused: draft length must be a "
                       "non-negative integer. No server was started.")
            return

        spec_types = restart_manager_cli.SPEC_TYPES
        spec_text = self.ask(
            "Speculative type (blank for none; choices: %s): "
            % ", ".join(spec_types))
        draft_model_text = self.ask(
            "Draft model GGUF path (required for draft-* types; blank otherwise): ")
        if spec_text is None or draft_model_text is None:
            self.write("Managed restart cancelled. No server was started.")
            return
        spec_type = spec_text.strip() or "none"
        draft_model = draft_model_text.strip() or None
        if spec_type not in spec_types:
            self.write("Managed restart refused: unsupported speculative type %r. "
                       "No server was started." % spec_type)
            return
        if spec_type.startswith("draft-"):
            if not draft_model or not os.path.isfile(draft_model):
                self.write("Managed restart refused: draft-based speculative types "
                           "require an existing draft model file. No server was started.")
                return
        elif draft_model:
            self.write("Managed restart refused: a draft model is only used with "
                       "a draft-* speculative type. No server was started.")
            return

        self.write("This will start llama-server on 127.0.0.1:%s with draft "
                   "length %s, speculative type %s%s. The run directory must be "
                   "new: %s"
                   % (port, draft_length, spec_type,
                      " and draft model %s" % draft_model if draft_model else "",
                      run_dir.strip()))
        if not _apply.approved(self.ask("Approve starting this server? [y/N]: ")):
            self.write("Start declined. No server was started.")
            return
        managed_args = types.SimpleNamespace(
            manage=True, approve_start=True, model=model.strip(),
            port=port, draft_length=draft_length, run_dir=run_dir.strip(),
            spec_type=spec_type, draft_model=draft_model,
            input_fn=self.stdin.readline)
        restart_manager_cli.cmd_restart_manager(
            managed_args, os_sensor=sensor, out=self.out, err=self.out)

    def show_specdecode(self):
        from . import specdecode_cli
        previous = self.ask("Previous Prometheus metrics file path: ")
        current = self.ask("Current Prometheus metrics file path: ")
        args = types.SimpleNamespace(previous=previous, current=current,
                                     tokens_per_step=None, cost_ratio=None)
        specdecode_cli.cmd_specdecode(args, os_sensor=self.deps.sensor(),
                                      out=self.out, err=self.out)

    def show_cost_model(self):
        from . import cost_model_cli
        sensor = self.deps.sensor()
        self.write(cost_model_cli.os_explanation(sensor))
        inputs = self.ask("Caller-supplied cost-model inputs JSON path "
                          "(blank to explain required input): ")
        if inputs is None:
            return
        args = types.SimpleNamespace(inputs=inputs.strip(), json=False)
        cost_model_cli.cmd_cost_model(
            args, sensor=sensor, out=self.out, err=self.out)

    def show_spec_policy(self):
        from . import spec_policy_cli
        sensor = self.deps.sensor()
        inputs = self.ask("Caller-supplied spec-policy observations JSON path "
                          "(blank to explain required input): ")
        if inputs is None:
            return
        args = types.SimpleNamespace(inputs=inputs.strip(), json=False)
        spec_policy_cli.show_spec_policy(
            args, sensor=sensor, out=self.out, err=self.out)

    def show_spec_run(self):
        from . import spec_run_cli
        sensor = self.deps.sensor()
        self.write(oslayer.render_os_report(sensor))
        self.write("Why it helps: keeps result JSON out of the system temp area "
                   "and available for later review.")
        self.write("Pros: previews write nothing, and approved results are retained.")
        self.write("Cons: an unsafe TMPDIR falls back to the current directory; "
                   "if that is under /tmp, set TMPDIR outside /tmp.")
        self.write("Technical detail: canonical paths resolving under /tmp are "
                   "refused; fallback names are unique and the folder is created "
                   "only after approval.")
        self.write("OS differences: Linux commonly uses /tmp; macOS may resolve "
                   "/tmp through /private/tmp; Windows normally uses %TEMP% "
                   "instead of POSIX /tmp.")
        if sensor.get("os", "unknown") == "unknown":
            self.write(oslayer.UNKNOWN_PHRASE)
        self.write("Live saint-spec runner; preview is the default. "
                   "K>0 changes output and has no general identity guarantee.")
        engine = self.ask_exact("Caller-supplied saint-spec executable path: ")
        model = self.ask_exact("Caller-supplied target model file path: ")
        prompt = self.ask_exact("Prompt text: ")
        n_predict_text = self.ask("Maximum generated tokens [128]: ")
        adaptive = self.ask_exact(
            "Type yes to opt in to adaptive K selection (changes output): ") == "yes"
        k_text = None if adaptive else self.ask(
            "Fixed draft length K [0, drafting off]: ")
        try:
            n_predict = 128 if not n_predict_text else int(n_predict_text)
            k = 0 if adaptive or not k_text else int(k_text)
        except ValueError:
            self.write("spec-run: token count and K must be integers")
            return

        enabled = False
        draft_model = spec_type = None
        max_k = None
        k_set = None
        if adaptive:
            draft_model = self.ask_exact("Caller-supplied draft model path: ")
            spec_type = self.ask("Speculative type (for example draft-mtp): ")
            max_k_text = self.ask("Positive maximum K: ")
            k_set = self.ask(
                "Adaptive K set including 0 [%s]: " %
                spec_run_cli.DEFAULT_ADAPTIVE_K_SET)
            if k_set is None:
                return
            k_set = k_set.strip() or spec_run_cli.DEFAULT_ADAPTIVE_K_SET
            try:
                max_k = int(max_k_text) if max_k_text else None
            except ValueError:
                self.write("spec-run: maximum K must be an integer")
                return
        elif k > 0:
            enabled = self.ask_exact(
                "Type yes to enable K>0 drafting (changes output): ") == "yes"
            if enabled:
                draft_model = self.ask_exact("Caller-supplied draft model path: ")
                spec_type = self.ask("Speculative type (for example draft-mtp): ")
                max_k_text = self.ask("Positive maximum K: ")
                try:
                    max_k = int(max_k_text) if max_k_text else None
                except ValueError:
                    self.write("spec-run: maximum K must be an integer")
                    return
            else:
                self.write("K>0 drafting was not enabled; nothing was run.")
                return

        args = types.SimpleNamespace(
            engine=engine, model=model, prompt=prompt, n_predict=n_predict,
            k=k, enable_drafting=enabled, draft_model=draft_model,
            spec_type=spec_type, max_k=max_k, mode="adaptive" if adaptive else "fixed",
            k_set=k_set, ctx_size=None, threads=None, n_gpu_layers=None, yes=False)
        spec_run_cli.cmd_spec_run(
            args, out=self.out, err=self.out,
            confirm=lambda: self.ask_exact(
                "Type yes to run this caller-supplied saint-spec: ") == "yes")

    def show_draft_policy(self):
        from . import draft_policy_cli
        sensor = self.deps.sensor()
        self.write(draft_policy_cli.os_explanation(sensor))
        records = self.ask("Caller-supplied sweep records JSON path "
                           "(blank to explain required input): ")
        if records is None:
            return
        args = types.SimpleNamespace(records=records.strip(),
                                     min_gain_pct=None)
        draft_policy_cli.cmd_draft_policy(
            args, sensor=sensor, out=self.out, err=self.out)

    def show_spec_candidates(self):
        from . import spec_candidates_cli
        sensor = self.deps.sensor()
        self.write(spec_candidates_cli.os_explanation(sensor))
        inputs = self.ask("Caller-supplied spec-candidates inputs JSON path "
                          "(blank to explain required input): ")
        if inputs is None:
            return
        args = types.SimpleNamespace(inputs=inputs.strip() or None)
        spec_candidates_cli.cmd_spec_candidates(
            args, sensor=sensor, out=self.out, err=self.out)

    def show_metrics_source(self):
        from . import metrics_source_cli
        metrics_file = self.ask("Prometheus metrics file path (blank to skip): ")
        log_file = self.ask("llama.cpp timing log path (blank to skip): ")
        args = types.SimpleNamespace(metrics_file=metrics_file or None,
                                     log_file=log_file or None)
        metrics_source_cli.cmd_metrics_source(
            args, os_sensor=self.deps.sensor(), out=self.out, err=self.out)
    def show_dio_check(self):
        from . import dio_check_cli
        path = self.ask("Path to recorded direct I/O paired measurements JSON: ")
        args = types.SimpleNamespace(measurements=path)
        dio_check_cli.cmd_dio_check(args, os_sensor=self.deps.sensor(),
                                    out=self.out, err=self.out)

    def show_headroom(self):
        from . import headroom_cli
        self.write(headroom_cli.os_explanation(self.deps.sensor()))
        values = {}
        for attr, prompt in (
                ("free_vram", "Free VRAM after target model and KV, in bytes: "),
                ("draft_weights", "Draft weights, in bytes: "),
                ("draft_kv", "Draft KV and compute buffer, in bytes: "),
                ("verify_buffer", "Verify buffer, in bytes: "),
                ("safety_margin", "Optional safety margin in bytes (blank for 512 MiB): ")):
            raw = self.ask(prompt)
            if raw is None or not raw.strip():
                values[attr] = None
                continue
            try:
                values[attr] = int(raw.strip())
            except ValueError:
                values[attr] = raw.strip()
        direct_io = self.ask("Is direct I/O active? [y/N]: ")
        churn = self.ask("Is the page cache churning? [y/N]: ")
        args = types.SimpleNamespace(
            **values,
            direct_io=(direct_io or "").strip().lower() == "y",
            page_cache_churn=(churn or "").strip().lower() == "y")
        headroom_cli.cmd_headroom(args, os_sensor=self.deps.sensor(),
                                  out=self.out, err=self.out)

    def show_gguf_audit(self):
        from . import gguf_audit
        self._write_file_os_note()
        path = self.ask("Path to the GGUF file to audit (blank to cancel): ")
        if not path:
            self.write("Cancelled.")
            return
        pin = self.ask("Expected SHA-256 pin (blank to skip the pin check): ")
        if pin is None:
            return
        skip_hash = self.ask("Skip hashing the whole file and check the "
                             "header only? [y/N]: ")
        if skip_hash is None:
            return
        result = gguf_audit.audit(
            path.strip(), pin=pin.strip() or None,
            hash_file=not _apply.approved(skip_hash))
        self.write(gguf_audit.render_text(result))

    def show_weight_audit(self):
        from . import weight_audit
        self.write(weight_audit.os_explanation(self.deps.sensor().get("os")))
        path = self.ask("Path to the GGUF file to inspect (blank to cancel): ")
        if not path:
            self.write("Cancelled.")
            return
        report = weight_audit.build_report(
            path.strip(), platform=self.deps.sensor().get("os"))
        self.write(weight_audit.render_text(report))

    def show_weight_tune(self):
        from . import weight_tune
        self.write(weight_tune.os_explanation(self.deps.sensor().get("os")))
        source = self.ask("Path to the source GGUF (blank for report only): ")
        if not source:
            self.write(weight_tune.render_text(weight_tune.build_report(
                platform=self.deps.sensor().get("os"))))
            return
        report = weight_tune.build_report(
            source.strip(), platform=self.deps.sensor().get("os"))
        self.write(weight_tune.render_text(report))
        if report["status"] == "error":
            return
        tensor = self.ask("Exact tensor name to replace (blank for report only): ")
        replacement = self.ask("Replacement file path (blank for report only): ")
        output = self.ask("New output GGUF path (blank for report only): ")
        if not tensor or not replacement or not output:
            self.write(weight_tune.NO_WRITE)
            return
        answer = self.ask_exact(
            "Write edited output? Type exact y to approve [y/N]: ")
        if answer != "y":
            self.write(weight_tune.NO_WRITE)
            return
        result = weight_tune.tune_weights(
            source.strip(), tensor.strip(), replacement.strip(), output.strip())
        self.write(result["message"])
        if result["status"] == "written":
            self.write("Result: changes output.")
        elif result["status"] == "refused":
            self.write(weight_tune.NO_WRITE)
        else:
            self.write("The source was not modified. Check the output path before retrying.")

    def show_ternary_kernel(self):
        from . import ternary_kernel
        sensor = self.deps.sensor()
        rc = ternary_kernel.cmd_ternary_kernel(os_sensor=sensor, out=self.out)
        if rc != 0:
            self.write("Ternary packed and reference self-check did not match.")

    def show_launch_snippets(self):
        from . import launch_snippets
        self.write(launch_snippets.render_text(self.deps.sensor()))

    def show_bandwidth_runtime(self):
        from . import bandwidth_runtime
        sensor = self.deps.sensor()
        rc = bandwidth_runtime.cmd_bandwidth_runtime(os_sensor=sensor,
                                                     out=self.out)
        if rc != 0:
            self.write("Bandwidth-runtime schemes 1 and 2 did not match.")

    def show_snapshot_describe(self):
        from . import prefix_snapshot as ps
        self.write(ps.os_explanation(self.deps.sensor().get("os")))
        path = self.ask("Path to the saved snapshot file (blank to cancel): ")
        if not path:
            self.write("Cancelled.")
            return
        result = ps.describe_snapshot(path.strip(),
                                      platform=self.deps.sensor().get("os"))
        self.write(ps.render_describe_text(result))

    def show_check(self):
        from . import adapters, check
        sensor = self.deps.sensor()
        self.write("\n".join(check.os_notes(sensor)))
        try:
            ad = adapters.load()
        except ValueError as e:
            self.write("error: %s" % e)
            return
        raw_backend = self.ask(
            "Running server base URL (blank for %s): " % ad.backend)
        if raw_backend is None:
            return
        raw_log = self.ask(
            "Timing log file path (blank uses the adapter's configured log "
            "source): ")
        if raw_log is None:
            return
        backend = raw_backend.strip() or ad.backend
        if not re.match(r"^https?://\S+$", backend):
            self.write("error: backend must be an http:// or https:// URL")
            return
        backend = backend.rstrip("/")
        log_spec = raw_log.strip()
        if log_spec and not log_spec.startswith("file:"):
            log_spec = "file:" + log_spec
        results, trace = check.run_check(ad, backend, log_spec=log_spec or None)
        conf = os.path.basename(ad.conf_file) if ad.conf_file else None
        self.write("saint-tuner check: adapter=%s backend=%s%s"
                   % (ad.name, backend, " config=%s" % conf if conf else ""))
        for r in results:
            self.write("%s %-9s %s" % ("PASS" if r["passed"] else "FAIL",
                                       r["requirement"], r["detail"]))
        self.write("Result: %d/%d requirements passed"
                   % (sum(1 for r in results if r["passed"]), len(results)))
        self.write("Read-only report: only the observer GETs were sent (%s). "
                   "No inference was sent, no engine was started or changed, "
                   "and no check-log.jsonl history line was written."
                   % (", ".join(trace) or "none"))

    def show_report(self):
        from . import report
        sensor = self.deps.sensor()
        self.write("\n".join(report.os_notes(sensor)))
        raw_date = self.ask("Day to report, YYYY-MM-DD (blank to cancel): ")
        if not raw_date or not raw_date.strip():
            self.write("Cancelled.")
            return
        date = raw_date.strip()
        if not re.match(r"^\d{4}-\d{2}-\d{2}$", date):
            self.write("error: date must be YYYY-MM-DD")
            return
        raw_data_dir = self.ask("Observer data folder (blank for data): ")
        if raw_data_dir is None:
            return
        data_dir = raw_data_dir.strip() or "data"
        raw_profiles = self.ask(
            "Profiles JSON file (blank for profiles/profiles.example.json): ")
        if raw_profiles is None:
            return
        profiles_path = raw_profiles.strip() or "profiles/profiles.example.json"
        try:
            rep = report.build_report(date, data_dir, profiles_path,
                                      os_sensor=sensor)
        except (FileNotFoundError, ValueError) as e:
            self.write("error: %s" % e)
            self.write("\n".join(report.os_notes(sensor)))
            return
        self.write(report.render_md(rep))
        save = self.ask("Save uniquely named report files to reports/? [yes/no]: ")
        if save is None:
            return
        if save.lower() == "no":
            self.write("Preview only: no report files were written or overwritten.")
            return
        if save.lower() != "yes":
            self.write("error: answer yes or no")
            self.write("Preview only: no report files were written or overwritten.")
            return
        try:
            md_path, json_path = report.write_reports(rep, "reports")
        except OSError as e:
            self.write("error: unable to save report files: %s" % e)
            self.write("\n".join(report.os_notes(sensor)))
            return
        self.write("Saved uniquely named report files: %s and %s"
                   % (md_path, json_path))
    def show_find_models(self):
        from . import find_models
        result = self.deps.scan()
        self.write(find_models.render_text(result, os_sensor=self.deps.sensor()))

    def show_rotate_logs(self):
        from . import logrotate
        self.write("rotate-logs dry-run preview (no files changed):")
        with contextlib.redirect_stdout(self.out):
            logrotate.main(["--dry-run"])

    def show_describe(self):
        from . import describe
        sensor = self.deps.sensor()
        manifest = describe.build_manifest()
        manifest["os"] = sensor.get("os", "unknown")
        manifest["os_notes"] = describe._os_notes(sensor)
        self.write(json.dumps(manifest, indent=2))
        self.write("Read-only: the manifest was printed to the terminal; "
                   "no file was written.")

    def show_once(self):
        from . import observer
        sensor = self.deps.sensor()
        self.write("OS notes for saint-tuner once (one sample of everything, "
                   "printed here):")
        for line in oslayer.engine_notes(
                sensor, ("proc_sys_readings", "zram", "game_detection",
                         "systemd_journal", "engine_unit_detection")):
            self.write(line)
        self.write("How Linux, Windows and macOS differ for once: the sample "
                   "itself is read-only probing everywhere and never appends "
                   "observer history, never starts the poll loop and never "
                   "changes a setting. On Linux it reads /proc and /sys, "
                   "engine health, and the systemd journal and unit state. "
                   "On Windows and macOS there is no systemd journal and the "
                   "engine service is not inspected, so the engine unit state "
                   "and game detection can only warn and those fields may say "
                   "unknown; the sample still prints. It may only warn when "
                   "the OS or a reading cannot be confirmed. Windows and "
                   "macOS notes are runnable commands built and unit-tested; live GPU benchmarks are post-release.")
        if sensor.get("os") == "unknown":
            self.write(UNKNOWN_PHRASE)
        self.write("")
        self.write("One sample (same as saint-tuner once):")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            if self.deps.once_fn is not None:
                self.deps.once_fn()
            else:
                observer.once(None)
        if buf.getvalue():
            self.write(buf.getvalue().rstrip("\n"))
        self.write("Read-only: no observer history line was written, the "
                   "poll loop was not started, and no setting was changed.")

    def show_snapshot_verify(self):
        from . import prefix_snapshot as ps
        sensor = self.deps.sensor()
        self.write(ps.verify_os_explanation(sensor))
        if sensor.get("os", "unknown") == "unknown":
            self.write("How Linux, Windows and macOS differ: the hashing is "
                       "the same computation on all three; only reading the "
                       "manifest and the snapshot file differs.")
        manifest = self.ask("Path to the manifest JSON file (blank to "
                            "cancel): ")
        if not manifest:
            self.write("Cancelled.")
            return
        filename = self.ask("Snapshot file name inside the slot directory "
                            "(blank to cancel): ")
        if not filename:
            self.write("Cancelled.")
            return
        slot_dir = self.ask("Server slot save path directory, the "
                            "--slot-save-path (blank to cancel): ")
        if not slot_dir:
            self.write("Cancelled.")
            return
        manifest_path = manifest.strip()
        snapshot_name = filename.strip()
        slot_path = slot_dir.strip()
        try:
            if os.path.isdir(manifest_path):
                raise IsADirectoryError(
                    "manifest path is a directory, not a manifest file: %s"
                    % manifest_path)
            if not os.path.isfile(manifest_path):
                raise FileNotFoundError(
                    "manifest file not found: %s" % manifest_path)
            snapshot_path = os.path.join(slot_path, snapshot_name)
            if os.path.isdir(snapshot_path):
                raise IsADirectoryError(
                    "snapshot path is a directory, not a snapshot file: %s"
                    % snapshot_path)
            if not os.path.isfile(snapshot_path):
                raise FileNotFoundError(
                    "snapshot file not found: %s" % snapshot_path)
            snapshot_manifest = ps.SnapshotManifest(manifest_path)
            if not any(entry["name"] == snapshot_name
                       for entry in snapshot_manifest.entries):
                self.write("Snapshot name is not in the manifest: %s"
                           % snapshot_name)
                self.write("Read-only: no server was contacted and nothing "
                           "was changed.")
                return
            ok = snapshot_manifest.verify(snapshot_name, slot_path)
        except (OSError, ValueError, KeyError) as e:
            self.write("\nerror: %s" % e)
            return
        self.write("verified: SHA-256 matches" if ok
                   else "MISMATCH: file differs from the manifest")
        self.write("Read-only: no server was contacted and nothing was "
                   "changed.")

    def show_snapshot_speedup(self):
        from . import prefix_snapshot as ps
        sensor = self.deps.sensor()
        self.write(ps.speedup_os_explanation(sensor))
        if sensor.get("os", "unknown") == "unknown":
            self.write("How Linux, Windows and macOS differ: the ratio is "
                       "the same arithmetic on all three; only where the "
                       "timings and the snapshot file live differs.")
        cold = _number(self.ask("Cold time to first token in ms (blank to "
                                "cancel): "))
        if cold is None:
            self.write("Cancelled.")
            return
        if cold <= 0:
            self.write("\nerror: times must be positive numbers")
            return
        warm = _number(self.ask("Restored (warm) time to first token in ms "
                                "(blank to cancel): "))
        if warm is None:
            self.write("Cancelled.")
            return
        if warm <= 0:
            self.write("\nerror: times must be positive numbers")
            return
        self.write("Restored prefix is %.1fx faster to first token "
                   "(%.0f ms cold, %.0f ms restored)."
                   % (ps.ttft_speedup(cold, warm), cold, warm))

    def show_snapshot_restore_proof(self):
        from . import prefix_snapshot as ps
        sensor = self.deps.sensor()
        self.write(ps.restore_proof_os_explanation(sensor))
        if sensor.get("os", "unknown") == "unknown":
            self.write("How Linux, Windows and macOS differ: the token "
                       "comparison is the same arithmetic on all three; only "
                       "how the original and restored runs were produced "
                       "differs.")
        original = self.ask("Original run token ids, comma-separated (blank "
                            "to cancel): ")
        if original is None or not original.strip():
            self.write("Cancelled.")
            return
        restored = self.ask("Restored run token ids, comma-separated (blank "
                            "to cancel): ")
        if restored is None or not restored.strip():
            self.write("Cancelled.")
            return
        try:
            result = ps.compare_restore_tokens(
                ps.parse_token_ids(original),
                ps.parse_token_ids(restored),
                sensor=sensor,
            )
        except ValueError as e:
            self.write("\nerror: %s" % e)
            self.write(ps.restore_proof_os_explanation(sensor))
            return
        self.write(ps.render_restore_proof_text(result))


def guided_start_text(plan):
    from . import guided_start
    return guided_start.render_text(plan, expert=False)


def cmd_cli_ui(args, stdin=None, stdout=None, stderr=None, deps=None,
               is_tty=None):
    """Entry point for `saint-tuner cli-ui`."""
    deps = deps or CliUiDeps(
        dirs=getattr(args, "dirs", None),
        model=getattr(args, "model", None),
        state_dir=getattr(args, "state_dir", None))
    ui = CliUi(stdin=stdin, stdout=stdout, stderr=stderr, deps=deps,
               is_tty=is_tty, technical=getattr(args, "technical", False))
    return ui.run()


def main(argv=None):
    from . import cli
    ap = cli.build_parser()
    ns = ap.parse_args(["cli-ui"] + list(sys.argv[1:] if argv is None else argv))
    return cmd_cli_ui(ns)


if __name__ == "__main__":
    sys.exit(main())
