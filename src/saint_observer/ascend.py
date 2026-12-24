"""saint-tuner ascend: one pass over every upgrade check on the machine.

run_ascend is always read-only: it runs or aggregates every upgrade check in-process
and returns one ranked, grouped plan plus a launch plan as data. cmd_ascend prints a
live progress bar on TTYs and a machine-tailored Ascend Summary by default, keeps full
per-check detail under --technical or --full, and can write a Tier 1 profile plus an
OS-appropriate launcher script only after an interactive y (or explicit --yes
for the Tier 1 profile). Launching a local engine is never automatic: it needs an interactive 'Launch now? y/N' answer of y and an
installed binary. --dry-run, --json and --no-prompt never apply or launch.

Tier 1: Stock-weight upgrades (stock weights and f16 KV stay unchanged;
CPU MoE expert placement via --n-cpu-moe can still change greedy output).
Tier 2: Opt-in "changes output" upgrades (explicit opt-in only).
Tier 3: Opt-in at-your-own-risk hardware upgrades (each with a warning, a fallback,
and a note that applying needs explicit yes per GPU and per part; the wording never
removes legal liability).
The OS is detected once and the plan labels Linux, Windows and macOS differences the
same way the other commands do; Linux is verified live; runnable macOS and Windows commands are built and unit-tested,
with live GPU benchmarks post-release. Unknown OS prints Saint could not confirm support on this machine,
so it will not recommend this.
"""
import json
import os
import shlex
import subprocess
from pathlib import Path

TIER_STOCK = 1
TIER_OUTPUT = 2
TIER_HARDWARE = 3

TIER_LABEL = {
    TIER_STOCK: "Stock-weight upgrades (stock weights and f16 KV)",
    TIER_OUTPUT: "Opt-in \"changes output\" upgrades",
    TIER_HARDWARE: "Opt-in at-your-own-risk hardware upgrades",
}

ADVICE_ONLY = ("plan checks are read-only and start nothing; applying the saved "
               "Tier 1 profile or launching an installed engine happens only after "
               "separate explicit confirmation (never on --dry-run or --json)")


MIN_AUTO_MODEL_BYTES = 10 * 1024 * 1024
AUTO_MODEL_EXTS = (".gguf", ".strata", ".basalt")
AUTO_MODEL_FORMATS = ("gguf", "strata", "basalt")

NO_MODEL_GUIDANCE = (
    "No runnable local model was found automatically. Saint looked for real "
    ".gguf, .strata or .basalt files of at least 10 MiB and skipped "
    "ggml-vocab files, 0-byte stubs, .pth checkpoints and venv folders. "
    "Pass --model /path/to/model.gguf, or place a model in ~/models (or an "
    "Ollama, LM Studio or Hugging Face model folder), or pass --dirs DIR "
    "to tell ascend where your models live."
)

PROGRESS_STAGES = (
    "Detecting operating system",
    "Detecting GPU and memory hardware",
    "Scanning local models",
    "Checking OS support",
    "Checking model search folders",
    "Selecting the best local model",
    "Computing memory cap",
    "Checking CPU topology",
    "Checking installed engine adapters",
    "Recommending local engine",
    "Checking engine upgrade stack",
    "Reviewing speed levers",
    "Probing idle hardware",
    "Computing autofit split",
    "Computing bandwidth bounds",
    "Analyzing cold experts",
    "Checking CUDA runtime guidance",
    "Planning prompt cache",
    "Estimating roofline ceiling",
    "Checking opt-in output-changing hints",
    "Checking GPU power-limit safety",
    "Checking idle hardware parts",
    "Planning big-MoE SSD streaming",
    "Balancing context vs quant",
    "Building Ascend Summary",
)


def _is_tty(stream):
    try:
        return bool(stream is not None and stream.isatty())
    except (AttributeError, OSError, ValueError):
        return False


def format_progress_bar(done, total, label, width=20):
    """Legacy plain ASCII formatter kept for callers that import it directly.

    Live TTY progress uses format_celtic_knot_bar via AscendProgressBar.
    """
    total = max(1, int(total or 1))
    done_i = max(0, min(total, int(done)))
    width = max(4, int(width or 20))
    filled = int(round(width * done_i / float(total)))
    bar = "#" * filled + "-" * (width - filled)
    text = "[%s] %d/%d  %s" % (bar, done_i, total, label or "")
    return text[:200]


def _encoding_supports_unicode(encoding):
    if not encoding:
        return True
    norm = str(encoding).strip().lower().replace("_", "-")
    if "utf" in norm:
        return True
    if "ascii" in norm or "ansi-x3.4" in norm or norm.startswith("ansi"):
        return False
    return norm not in ("latin1", "latin-1", "iso-8859-1", "cp1252", "windows-1252")


def _stream_supports_unicode(stream):
    return _encoding_supports_unicode(getattr(stream, "encoding", None))


def format_celtic_knot_bar(done, total, label, width=20, unicode_knot=True):
    """Growing Celtic-knot weave line (no carriage return or ANSI codes).

    Unicode mode weaves completed '◈═' links toward an active '⟡' head with a
    '··' uncompleted track. ASCII-only mode weaves '<>'/'><' links with '+' head
    and '-' track. At done == total every link is complete and the head is gone.
    """
    total = max(1, int(total or 1))
    done_i = max(0, min(total, int(done)))
    width = max(4, int(width or 20))
    segments = width
    if done_i >= total:
        completed = segments
        active = -1
    else:
        completed = min(segments - 1, (done_i * segments + total - 1) // total)
        active = completed
    parts = []
    if unicode_knot:
        for i in range(segments):
            if i < completed:
                parts.append("◈═")
            elif i == active:
                parts.append("⟡═")
            else:
                parts.append("··")
    else:
        for i in range(segments):
            if i < completed:
                parts.append("<>" if i % 2 == 0 else "><")
            elif i == active:
                parts.append("+")
            else:
                parts.append("-")
    text = "[%s] %d/%d  %s" % ("".join(parts), done_i, total, label or "")
    return text[:160]


class AscendProgressBar:
    """Single-line '\\r' refresh Celtic-knot bar that writes only on TTYs when enabled."""

    def __init__(self, total=len(PROGRESS_STAGES), stream=None, enabled=None,
                 width=20, unicode_knot=None, encoding=None):
        import sys
        self.total = max(1, int(total or len(PROGRESS_STAGES)))
        self.stream = stream if stream is not None else sys.stdout
        self.enabled = (_is_tty(self.stream) if enabled is None else bool(enabled))
        self.width = width
        if unicode_knot is not None:
            self.unicode_knot = bool(unicode_knot)
        elif encoding is not None:
            self.unicode_knot = _encoding_supports_unicode(encoding)
        else:
            self.unicode_knot = _stream_supports_unicode(self.stream)
        self.count = 0
        self._last_len = 0
        self._finished = False

    def update(self, done, total=None, label=""):
        if self._finished or not self.enabled:
            return
        if total is not None and total:
            self.total = max(1, int(total))
        self.count = max(0, min(self.total, int(done)))
        text = format_celtic_knot_bar(
            self.count, self.total, label, self.width,
            unicode_knot=self.unicode_knot)
        pad = " " * max(0, self._last_len - len(text))
        self.stream.write("\r" + text + pad)
        self.stream.flush()
        self._last_len = max(self._last_len, len(text))

    def advance(self, label=""):
        self.update(min(self.total, self.count + 1), self.total, label)

    def finish(self, label="Checking complete"):
        if self._finished:
            return
        self._finished = True
        if not self.enabled:
            return
        self.count = self.total
        text = format_celtic_knot_bar(
            self.total, self.total, label, self.width,
            unicode_knot=self.unicode_knot)
        pad = " " * max(0, self._last_len - len(text))
        self.stream.write("\r" + text + pad + "\n")
        self.stream.flush()
        self._last_len = 0


def _progress_reporter(progress):
    def report(index, total, label):
        if progress is None:
            return
        try:
            if callable(progress):
                try:
                    progress(index, total, label)
                except TypeError:
                    progress(label)
            elif hasattr(progress, "update"):
                progress.update(index, total, label)
            elif hasattr(progress, "advance"):
                progress.advance(label)
        except Exception:
            return
    return report


def _item_value(item, key, default=None):
    if isinstance(item, dict):
        return item.get(key, default)
    return getattr(item, key, default)


def _is_venv_or_junk_path(path):
    low_base = os.path.basename(path).lower()
    if "ggml-vocab" in low_base:
        return True
    parts = [p.lower() for p in os.path.normpath(path).split(os.sep) if p]
    for part in parts[:-1]:
        if part in ("venv", ".venv", "site-packages") or part.startswith("venv-") \
                or part.endswith("-venv") or part.startswith(".venv-"):
            return True
    return False


def auto_model_entry(item, min_size_bytes=MIN_AUTO_MODEL_BYTES):
    """Return (path, size_bytes, fmt) when item is a usable model, else None."""
    path = _item_value(item, "path")
    if not path or not isinstance(path, (str, os.PathLike)):
        return None
    path = str(path)
    base = os.path.basename(path).lower()
    ext = os.path.splitext(base)[1]
    fmt = str(_item_value(item, "format") or "").lower().lstrip(".")
    if _is_venv_or_junk_path(path) or ext in (".pth", ".pt") or fmt == "pytorch":
        return None
    if ext:
        if ext not in AUTO_MODEL_EXTS:
            return None
    elif fmt not in AUTO_MODEL_FORMATS:
        return None
    size = _item_value(item, "size_bytes")
    if not isinstance(size, (int, float)) or isinstance(size, bool):
        size = None
    if size is None and os.path.isfile(path):
        try:
            size = os.stat(path).st_size
        except OSError:
            return None
    if size is None or size < min_size_bytes or size <= 0:
        return None
    actual_fmt = ext.lstrip(".") if ext in AUTO_MODEL_EXTS else (fmt or ext.lstrip("."))
    return path, int(size), actual_fmt


def select_local_model(scan_result, min_size_bytes=MIN_AUTO_MODEL_BYTES):
    """Pick the largest runnable local .gguf/.strata/.basalt model >= 10 MiB.

    Returns a dict {path, size_bytes, format, label, fit} or None. Accepts a
    find_models.ScanResult, a dict with 'models', or a list of models.
    """
    if scan_result is None:
        return None
    if isinstance(scan_result, dict):
        models = scan_result.get("models")
    elif isinstance(scan_result, (list, tuple)):
        models = scan_result
    else:
        models = getattr(scan_result, "models", None)
    eligible = []
    for item in models or ():
        entry = auto_model_entry(item, min_size_bytes=min_size_bytes)
        if entry is None:
            continue
        path, size, fmt = entry
        fmt_rank = {"gguf": 0, "strata": 1, "basalt": 2}.get(fmt, 3)
        fit = _item_value(item, "fit") or {}
        eligible.append(((-size, fmt_rank, path), {
            "path": path,
            "size_bytes": size,
            "size_gib": round(size / float(1 << 30), 3),
            "format": fmt,
            "label": _item_value(item, "label") or os.path.basename(path),
            "fit": dict(fit) if isinstance(fit, dict) else {},
        }))
    if not eligible:
        return None
    eligible.sort(key=lambda pair: pair[0])
    return eligible[0][1]


def auto_select_model(dirs=None, hardware=None, scan_fn=None,
                      min_size_bytes=MIN_AUTO_MODEL_BYTES):
    """Discover local models with find_models.scan and pick the best one.

    Returns (selected_dict_or_None, scan_result_or_None).
    """
    from saint_observer import find_models
    scan_fn = scan_fn or find_models.scan
    roots = list(dirs or ())
    try:
        try:
            result = scan_fn(dirs=roots or None, hardware=hardware)
        except TypeError:
            result = scan_fn(dirs=roots or None)
    except Exception:
        return None, None
    return select_local_model(result, min_size_bytes=min_size_bytes), result


def _fallback_model_facts(model_path, size_bytes=None):
    """Approximate facts for non-GGUF packs so planners can still advise."""
    if size_bytes is None and os.path.isfile(model_path):
        try:
            size_bytes = os.path.getsize(model_path)
        except OSError:
            size_bytes = None
    size = float(size_bytes or (40 * (1 << 30)))
    n_layers = 40
    per_exp = size * 0.75 / n_layers
    return {
        "name": os.path.basename(str(model_path)),
        "path": str(model_path),
        "architecture": "",
        "file_bytes": size,
        "other_bytes": size * 0.25,
        "host_table_bytes": 0,
        "active_share": 8.0 / 256.0,
        "layers": [{"index": i, "expert_bytes": per_exp, "passes": 1}
                   for i in range(n_layers)],
        "kv": {"layers": n_layers, "kv_heads": 4, "head_dim": 128},
        "approximate_from_file_size": True,
    }


def _fmt_gib(gib):
    if gib is None:
        return "unknown"
    return "%g GiB" % round(float(gib), 2)


def _gpu_name_from_hw(hw):
    name = (hw or {}).get("gpu_name")
    return name if name else "unknown GPU"


def _label_for(record):
    label = record.get("measured_label", "")
    return label or "advice only, not measured by Saint yet"


def _check_record(name, status, reason="", why="", pros="", cons="",
                  technical="", measured_label="", changes_output=False,
                  tier=TIER_STOCK, warning="", fallback="",
                  apply_note="", details=None):
    rec = {
        "name": name,
        "status": status,
        "reason": reason,
        "why": why,
        "pros": pros,
        "cons": cons,
        "technical": technical,
        "measured_label": measured_label,
        "changes_output": bool(changes_output),
        "tier": tier,
        "warning": warning,
        "fallback": fallback,
        "apply_note": apply_note,
    }
    if details:
        rec["details"] = details
    return rec


def _run_list_check(name, fn, tier, changes_output=False, warning="", fallback="",
                   apply_note=""):
    try:
        recs = fn()
        if isinstance(recs, list):
            if not recs:
                return [_check_record(name, "unavailable", "check returned nothing",
                                     tier=tier, changes_output=changes_output,
                                     warning=warning, fallback=fallback,
                                     apply_note=apply_note)]
            return recs
        if recs is not None:
            return [recs]
        return [_check_record(name, "unavailable", "check returned nothing",
                             tier=tier, changes_output=changes_output,
                             warning=warning, fallback=fallback,
                             apply_note=apply_note)]
    except Exception as exc:
        return [_check_record(name, "unavailable", "%s: %s" % (type(exc).__name__, exc),
                             tier=tier, changes_output=changes_output,
                             warning=warning, fallback=fallback,
                             apply_note=apply_note)]


def _run_check(name, fn, tier, changes_output=False, warning="", fallback="",
               apply_note=""):
    """Run one check, returning a record. Any failure is recorded unavailable."""
    try:
        record = fn()
        if record is None:
            return _check_record(name, "unavailable", "check returned nothing",
                                 tier=tier, changes_output=changes_output,
                                 warning=warning, fallback=fallback,
                                 apply_note=apply_note)
        return record
    except Exception as exc:
        return _check_record(name, "unavailable", "%s: %s" % (type(exc).__name__, exc),
                             tier=tier, changes_output=changes_output,
                             warning=warning, fallback=fallback,
                             apply_note=apply_note)


def _os_phrase_and_notes(sensor, engine_features=None):
    from saint_observer import oslayer
    os_name = (sensor or {}).get("os", "unknown")
    phrase = oslayer.detected_os_phrase(sensor or {"os": os_name, "features": {}})
    features = list(engine_features or ())
    notes = oslayer.engine_notes(sensor, features) if features else oslayer.engine_notes(sensor)
    simulated = os_name in ("windows", "macos")
    return os_name, phrase, notes, simulated


def run_ascend(args, sensor=None, hw=None, model_path=None, dirs=None,
               engine_path=None, prompts=None, restarts_seen=0,
               active_gib=None, bandwidth_gbs=None, measured_tps=None,
               acceptance=None, draft_cost=None, draft_k=None,
               progress=None, progress_stream=None):
    """Run every upgrade check once, in-process, read-only, and return the plan.

    Never installs, downloads, starts, applies or edits anything. Any check that
    fails or is unavailable is recorded as unavailable with the reason and the
    rest continues.
    """
    import saint_observer.oslayer as oslayer
    from saint_observer import find_models, speed_levers, memory_cap, cpu_topology
    from saint_observer import idle_hardware, gpu_unlock, hints, upgrade_stacker
    from saint_observer import engine_recommender, engines as engines_pkg
    from saint_observer import prompt_cache, roofline_cmd, bandwidth_pool
    from saint_observer import context_quant as context_quant_mod

    import sys as _sys
    own_bar = None
    if progress is False:
        progress = None
    elif progress is None and progress_stream is not None:
        own_bar = AscendProgressBar(total=len(PROGRESS_STAGES), stream=progress_stream)
        progress = own_bar
    elif progress is None and progress_stream is None:
        if not getattr(args, "json", False) and not getattr(args, "no_progress", False) and _is_tty(_sys.stdout):
            own_bar = AscendProgressBar(total=len(PROGRESS_STAGES), stream=_sys.stdout)
            progress = own_bar
    report_progress = _progress_reporter(progress)
    stage_state = {"index": 0}

    def stage():
        stage_state["index"] += 1
        idx = stage_state["index"]
        label = PROGRESS_STAGES[idx - 1] if idx <= len(PROGRESS_STAGES) else "Checking"
        report_progress(idx, len(PROGRESS_STAGES), label)

    stage()
    goal_arg = getattr(args, "goal", None)
    goal_norm = str(goal_arg).strip().lower() if goal_arg is not None and str(goal_arg).strip() else None
    big_moe_arg = bool(getattr(args, "big_moe", False))
    context_arg = getattr(args, "context", None)

    if sensor is None:
        try:
            sensor = oslayer.detect()
        except Exception:
            sensor = {"os": "unknown", "features": {}}
    os_name = (sensor or {}).get("os", "unknown")
    confirmed_os = os_name in ("linux", "windows", "macos")

    stage()
    machine = {"gpu_name": None, "vram_mb": None, "ram_mb": None}
    if hw is None:
        try:
            hw = find_models.detect_hardware()
        except Exception:
            hw = {}
    try:
        from saint_observer import guided_start
        machine = guided_start._machine_from_hardware(hw or {})
    except Exception:
        machine = {
            "gpu_name": (hw or {}).get("gpu_name"),
            "vram_mb": (hw or {}).get("vram_total_mib"),
            "ram_mb": (hw or {}).get("ram_total_mib"),
        }
    if not machine.get("vram_mb"):
        try:
            v_mib, v_name, v_note = find_models.non_nvidia_vram_mib(
                hw=hw, sensor=sensor)
            if v_mib:
                machine["vram_mb"] = v_mib
                if not machine.get("gpu_name") and v_name:
                    machine["gpu_name"] = v_name
                machine["vram_source_note"] = v_note
                if hw is not None and isinstance(hw, dict) and not hw.get("vram_total_mib"):
                    hw["vram_total_mib"] = v_mib
        except Exception:
            pass

    if model_path is None and getattr(args, "model", None):
        model_path = getattr(args, "model")
    selected_model = None
    scan_cache = None
    model_auto_selected = False
    stage()
    if model_path is None and confirmed_os:
        selected_model, scan_cache = auto_select_model(
            dirs=dirs, hardware=hw, scan_fn=find_models.scan)
        if selected_model is not None:
            model_path = selected_model["path"]
            model_auto_selected = True

    model_note = None
    if model_auto_selected:
        model_note = ("model auto-selected from local models: %s (%.2f GiB, %s)"
                      % (model_path, selected_model["size_bytes"] / float(1 << 30),
                         selected_model["format"]))
    elif model_path:
        model_note = "model supplied explicitly: %s" % model_path
    else:
        model_note = NO_MODEL_GUIDANCE

    plan = {
        "advice_only": True,
        "starts_nothing": True,
        "changed_nothing": True,
        "os": os_name,
        "os_confirmed": confirmed_os,
        "os_phrase": None,
        "os_notes": [],
        "simulated_os_note": "Runnable macOS and Windows commands are built and unit-tested; live Mac/Windows GPU benchmarks are post-release.",
        "checks": [],
        "sections": {TIER_STOCK: [], TIER_OUTPUT: [], TIER_HARDWARE: []},
        "advice": ADVICE_ONLY,
        "unknown_os_phrase": oslayer.UNKNOWN_PHRASE,
        "model_path": model_path,
        "model_auto_selected": model_auto_selected,
        "model_selected_info": selected_model,
        "model_note": model_note,
        "no_model_message": None if model_path else NO_MODEL_GUIDANCE,
        "ssd_moe": None,
        "context_quant": None,
        "memory_cap": None,
        "autofit_summary": None,
        "engine_pick": None,
        "launch_plan": None,
        "scan_summary": None,
        "machine": machine,
        "n_checks": 0,
        "n_available": 0,
        "n_unavailable": 0,
    }

    notes_all = []
    if confirmed_os:
        notes_all, os_phrase = [], None
        os_phrase = oslayer.detected_os_phrase(sensor)
        notes_all = oslayer.engine_notes(sensor)
        plan["os_phrase"] = os_phrase
        plan["os_notes"] = notes_all
        plan["simulated_os_note"] = "Runnable macOS and Windows commands are built and unit-tested; live Mac/Windows GPU benchmarks are post-release." if os_name in ("windows", "macos") else ("Linux is verified live.")
    else:
        plan["os_phrase"] = oslayer.UNKNOWN_PHRASE
        plan["os_notes"] = []

    # ---- os / find-models -------------------------------------------------
    def os_check():
        if confirmed_os:
            return _check_record(
                "os", "ok", "",
                why="Saint confirms the OS so the plan can recommend only for this machine.",
                pros="One read-only probe; nothing changes.",
                cons="Unknown OS cannot be recommended.",
                measured_label="measured by Saint (OS detection, source: saint-tuner os)",
                technical="OS detected: %s. Linux is verified live; runnable macOS and Windows commands are built and unit-tested, with live GPU benchmarks post-release." % os_name,
                tier=TIER_STOCK,
                details={"os": os_name, "phrase": plan["os_phrase"]},
            )
        return _check_record(
            "os", "unavailable", oslayer.UNKNOWN_PHRASE,
            why="Saint cannot confirm support on this machine.",
            pros="Reports honestly.",
            cons="Nothing can be recommended.",
            measured_label="simulated",
            technical=oslayer.UNKNOWN_PHRASE,
            tier=TIER_STOCK,
            details={"os": "unknown", "phrase": oslayer.UNKNOWN_PHRASE},
        )

    stage()
    plan["checks"].append(_run_check("os", os_check, TIER_STOCK))

    def find_models_check():
        if confirmed_os:
            roots = list(dirs or [])
            if model_auto_selected and scan_cache is not None:
                result = scan_cache
            else:
                if model_path:
                    if os.path.isdir(os.path.expanduser(str(model_path))):
                        roots = [os.path.expanduser(str(model_path))]
                    else:
                        parent = os.path.dirname(os.path.expanduser(str(model_path)))
                        if parent:
                            roots = [parent]
                result = find_models.scan(dirs=roots, hardware=hw)
            n_found = len(result.models) if result and result.models else 0
            return _check_record(
                "find-models", "ok", "",
                why="Finds the local models and their fitting verdicts (read-only).",
                pros="Recommends the best-fitting local model without starting anything.",
                cons="Depends on the directory of models; unknown model paths are reported unavailable.",
                measured_label="measured by Saint (model files found on disk, source: saint-tuner find-models)",
                technical="hardware probe done by find_models; %d models found." % n_found,
                tier=TIER_STOCK,
                details={"n_found": n_found},
            )
        return _check_record(
            "find-models", "unavailable", oslayer.UNKNOWN_PHRASE,
            why="Saint cannot confirm support on this machine.",
            pros="Reports honestly.",
            cons="Nothing can be recommended.",
            measured_label="simulated",
            technical=oslayer.UNKNOWN_PHRASE,
            tier=TIER_STOCK,
        )

    stage()
    plan["checks"].append(_run_check("find-models", find_models_check, TIER_STOCK))

    def model_selection_check():
        if model_path:
            how = ("auto-selected from local models (largest real .gguf, "
                   ".strata or .basalt of at least 10 MiB)"
                   if model_auto_selected else "passed explicitly with --model")
            return _check_record(
                "model-selection", "ok", "",
                why="Picks one concrete model so model-aware checks can run together.",
                pros="Saves you from repeating --model on every check.",
                cons="Largest file is a size heuristic, not a measured speed or quality ranking.",
                measured_label="measured by Saint (local model file scan, read-only)" if model_auto_selected else "advice only, user-supplied model path",
                technical="model %s (%s)" % (model_path, how),
                tier=TIER_STOCK,
                details={"model_path": model_path,
                         "model_auto_selected": model_auto_selected,
                         "selection": selected_model},
            )
        return _check_record(
            "model-selection", "unavailable", NO_MODEL_GUIDANCE,
            why="Model-aware checks need a model path to read headers and sizes.",
            pros="Explains exactly where to place models or how to pass --model.",
            cons="Without a model those checks cannot compute per-model numbers.",
            measured_label="measured by Saint (local model scan found no eligible file)",
            technical=NO_MODEL_GUIDANCE,
            tier=TIER_STOCK,
            details={"model_path": None, "model_auto_selected": False},
        )

    plan["scan_summary"] = _scan_summary(scan_cache, model_auto_selected)
    stage()
    plan["checks"].append(_run_check("model-selection", model_selection_check, TIER_STOCK))

    # ---- memory -----------------------------------------------------------
    def _saved_cap_gib():
        try:
            return memory_cap.saved_setting_gib()
        except Exception:
            return None

    def _ram_cap_gib():
        ram_mib = machine.get("ram_mb") or (hw or {}).get("ram_total_mib")
        cap_override = (getattr(args, "memory_cap", None)
                        or getattr(args, "memory_cap_gib", None))
        saved_cap = _saved_cap_gib()
        if ram_mib:
            try:
                assessed = memory_cap.assess(
                    ram_mib, override=cap_override, saved=saved_cap)
                return (assessed.get("cap_gib")
                        or assessed.get("recommended_gib")
                        or assessed.get("recommended_cap_gib"))
            except Exception:
                pass
        if saved_cap is not None:
            try:
                return float(saved_cap)
            except (TypeError, ValueError):
                pass
        return float(ram_mib) / 1024.0 * 0.65 if ram_mib else None

    def memory_check():
        mem = memory_cap.machine_memory()
        saved_cap = _saved_cap_gib()
        cap_override = (getattr(args, "memory_cap", None)
                        or getattr(args, "memory_cap_gib", None))
        cap = memory_cap.assess(mem["total_mib"], override=cap_override, saved=saved_cap)
        chosen_cap = (cap.get("cap_gib") if cap else None)
        plan["memory_cap"] = {
            "cap_gib": chosen_cap if chosen_cap is not None else _ram_cap_gib(),
            "saved_gib": saved_cap,
            "active": bool((chosen_cap if chosen_cap is not None else _ram_cap_gib()) is not None),
            "total_gib": mem.get("total_gib"),
            "available_gib": mem.get("available_gib"),
            "safe_max_gib": mem.get("safe_max_gib"),
            "hard_ceiling_gib": mem.get("hard_ceiling_gib"),
        }
        return _check_record(
            "memory", "ok", "",
            why="Reads total/available RAM, tmpfs and swap, then picks a cap Saint can use.",
            pros="Fit verdicts without launching engines.",
            cons="Depends on /proc/meminfo and vram probe; unreadable numbers are left unknown.",
            measured_label="measured by Saint (RAM/VRAM, source: saint-tuner memory)",
            technical="total %s, available %s, recommended cap %s, safe max %s, hard ceiling %s" % (
                _fmt_gib(mem["total_gib"]), _fmt_gib(mem["available_gib"]),
                _fmt_gib((cap.get("recommended_gib") or cap.get("cap_gib")) if cap else None),
                _fmt_gib(mem["safe_max_gib"]), _fmt_gib(mem["hard_ceiling_gib"])),
            tier=TIER_STOCK,
            details={"total_gib": mem["total_gib"], "available_gib": mem["available_gib"],
                        "recommended_cap_gib": ((cap.get("recommended_gib") or cap.get("cap_gib")) if cap else None),
                        "vram_total_gib": mem["vram_total_gib"]},
        )

    stage()
    plan["checks"].append(_run_check("memory", memory_check, TIER_STOCK))

    # ---- cpu topology ---------------------------------------------------
    def cpu_check():
        report = cpu_topology.build_report(sensor=sensor)
        topological_cpu = report.get("topology", {}) or {}
        return _check_record(
            "cpu-topology", "ok", "",
            why="Detects physical vs logical cores and P/E hybrid split so thread pinning fits the machine.",
            pros="Safer thread/batch-thread pinning when the CPU is hybrid.",
            cons="Detection depends on /proc/cpuinfo; runnable commands on Windows and macOS are unit-tested only (no live GPU benchmarks yet).",
            measured_label="measured by Saint (cpu topology, source: saint-tuner cpu-topology)",
            technical="%s logical cpus, %s physical, hybrid %s" % (
                topological_cpu.get("logical_cpus", "unknown"),
                topological_cpu.get("physical_cores", "unknown"),
                topological_cpu.get("is_hybrid", False)),
            tier=TIER_STOCK,
            details={"logical_cpus": topological_cpu.get("logical_cpus"),
                        "physical_cores": topological_cpu.get("physical_cores"),
                        "is_hybrid": topological_cpu.get("is_hybrid")},
        )

    stage()
    plan["checks"].append(_run_check("cpu-topology", cpu_check, TIER_STOCK))

    # ---- engine-recommender / engine-catalog ------------------------------
    def engine_check():
        model = model_path if model_path else None
        if model is not None:
            try:
                model_facts = engine_recommender.model_facts_from_gguf(model)
            except Exception as exc:
                return _check_record(
                    "engine-recommender", "unavailable",
                    "could not read model: %s" % exc,
                    why="Advice engine, never installs/downloads/switches anything.",
                    pros="Reads local model facts without launching anything.",
                    cons="Requires a readable local model.",
                    measured_label="advice only, not measured by Saint yet",
                    tier=TIER_STOCK,
                )
        else:
            model_facts = None
        if confirmed_os and model_facts is not None:
            result = engine_recommender.semi_trusted_catalog(sensor, machine=machine, model=model_facts)
            choice = result.get("choice") or {}
            engines_tuple = list(result.get("general", ())) + list(result.get("specialized", ()))
            plan["engine_pick"] = _choose_engine(
                sensor, machine, model_path, _model_format_for(model_path, selected_model), result)
            return _check_record(
                "engine-recommender", "ok", "",
                why="Advice engine choice for the machine; never installs, downloads, or switches anything.",
                pros="Per-engine lay notes with hardware fit and formats.",
                cons="Advice only, not measured by Saint yet.",
                measured_label="advice only, not measured by Saint yet",
                technical="advice-only engine choice: %s (%s)" % (
                    choice.get("engine") or "withheld", choice.get("status") or "unknown"),
                tier=TIER_STOCK,
                details={"choice": choice, "engines": len(engines_tuple),
                         "top_engine": plan["engine_pick"]["name"]},
            )
        result = engine_recommender.semi_trusted_catalog(sensor)
        engines_tuple = list(result.get("general", ())) + list(result.get("specialized", ()))
        plan["engine_pick"] = _choose_engine(
            sensor, machine, model_path, _model_format_for(model_path, selected_model), result)
        return _check_record(
            "engine-recommender", "ok", "",
            why="Advice engine catalog, never installs, downloads, or switches anything.",
            pros="Reads the public catalog without launching anything.",
            cons="Advice only, not measured by Saint yet.",
            measured_label="advice only, not measured by Saint yet",
            technical="%d engines in the catalog." % len(engines_tuple),
            tier=TIER_STOCK,
            details={"engines": len(engines_tuple), "choice": None,
                     "top_engine": (plan.get("engine_pick") or {}).get("name")},
        )

    stage()
    stage()
    plan["checks"].append(_run_check("engine-recommender", engine_check, TIER_STOCK))

    # ---- upgrade-stacker -------------------------------------------------
    def stacker_check():
        engine = "llama.cpp"
        combos = upgrade_stacker.stackable_combinations(engine)
        stack = upgrade_stacker.stack(engine, tuple(combos["full_stack"]))
        neutral = upgrade_stacker.stack(engine, tuple(combos["neutral_stack"]))
        return _check_record(
            "upgrade-stacker", "ok", "",
            why="Stacks the supported methods per engine as advice data; nothing is applied.",
            pros="Neutral stack and full stack (changes output) are both readable.",
            cons="Advice only, not measured by Saint yet; speed factors come from stack.",
            measured_label="advice only, not measured by Saint yet",
            technical="full stack: %s; neutral stack: %s" % (
                ", ".join(combos["full_stack"]) or "none",
                ", ".join(combos["neutral_stack"]) or "none"),
            tier=TIER_STOCK,
            changes_output=bool(combos["full_stack_changes_output"]),
            details={"full_stack": combos["full_stack"],
                        "neutral_stack": combos["neutral_stack"],
                        "combined": (stack.get("combined") or {}).get("label", "none"),
                        "neutral_combined": (neutral.get("combined") or {}).get("label", "none")},
        )

    stage()
    plan["checks"].append(_run_check("upgrade-stacker", stacker_check, TIER_STOCK))

    # ---- speed-levers ---------------------------------------------------
    def speed_check():
        report = speed_levers.build_report()
        levers = report.get("levers") or []
        measured = [l for l in levers if l.get("status") == "measured"]
        return _check_record(
            "speed-levers", "ok", "",
            why="Reads existing measurements and repo findings so only measured levers are labeled.",
            pros="No number is invented; unmeasured levers say not measured.",
            cons="Depends on existing bench files in the repo.",
            measured_label="measured by Saint (bench files/recorded findings) when present; otherwise advice only",
            technical="%d levers, %d measured." % (len(levers), len(measured)),
            tier=TIER_STOCK,
            details={"n_levers": len(levers), "n_measured": len(measured),
                        "os": report.get("os", "unknown")},
        )

    stage()
    plan["checks"].append(_run_check("speed-levers", speed_check, TIER_STOCK))

    # ---- idle-hardware -------------------------------------------------
    def idle_hardware_check():
        report = idle_hardware.report(sensor=sensor)
        items = report.get("items") or []
        detected = [it for it in items if it.get("status") == idle_hardware.DETECTED]
        unknown = [it for it in items if it.get("status") == idle_hardware.UNKNOWN]
        return _check_record(
            "idle-hardware", "ok", "",
            why="Reads iGPU, NPU, Optane and second GPU in a read-only probed pass.",
            pros="Each item is either detected, not detected, or could not confirm.",
            cons="Linux probe only; runnable macOS and Windows commands are built and unit-tested, with live GPU benchmarks post-release.",
            measured_label="measured by Saint (read-only probes, source: saint-tuner idle-hardware)" if confirmed_os else "simulated",
            technical="%d items detected (%s), %d unknown" % (
                len(detected), ", ".join(it.get("id", "?") for it in detected) or "none", len(unknown)),
            tier=TIER_STOCK,
            details={"items": [{"id": it.get("id"), "status": it.get("status"),
                                   "detail": it.get("detail", "")} for it in items]},
        )

    stage()
    plan["checks"].append(_run_check("idle-hardware", idle_hardware_check, TIER_STOCK))

    # ---- autofit --------------------------------------------------------
    def autofit_check():
        if model_path is None:
            return _check_record(
                "autofit", "unavailable", "no local model supplied (--model) and none auto-selected. " + NO_MODEL_GUIDANCE,
                why="Read-only fit verdict for a local model.",
                pros="Fits the model against VRAM without changing anything.",
                cons="Needs --model or an eligible local model found by scanning.",
                measured_label="advice only, not measured by Saint yet",
                tier=TIER_STOCK,
                details={"model_path": None, "model_auto_selected": False},
            )
        from saint_observer import autofit
        facts = autofit.model_facts_from_gguf(model_path)
        vram_total_mib = machine.get("vram_mb") or (hw or {}).get("vram_total_mib") or 0
        if not vram_total_mib:
            return _check_record(
                "autofit", "unavailable", "could not read VRAM from the machine probe",
                why="Read-only fit verdict for a local model.",
                pros="Fits the model against VRAM without changing anything.",
                cons="Requires a readable VRAM probe.",
                measured_label="advice only, not measured by Saint yet",
                tier=TIER_STOCK,
                details={"model_path": model_path, "model_auto_selected": model_auto_selected},
            )
        cap_gib = _ram_cap_gib()
        if cap_gib is None:
            return _check_record(
                "autofit", "unavailable", "could not compute a recommended cap from RAM",
                why="Read-only fit verdict for the local model against VRAM.",
                pros="Fits the model against VRAM without changing anything.",
                cons="Needs a readable RAM probe.",
                measured_label="advice only, not measured by Saint yet",
                tier=TIER_STOCK,
                details={"model_path": model_path, "model_auto_selected": model_auto_selected},
            )
        plan_data = autofit.plan(
            facts, vram_total_mib, cap_gib, requested_context=context_arg,
            total_ram_mib=machine.get("ram_mb"), goal=goal_norm, big_moe=big_moe_arg)
        plan["autofit_summary"] = _autofit_summary(plan_data, model_path)
        src_note = "auto-selected from local models" if model_auto_selected else "supplied model"
        return _check_record(
            "autofit", "ok", "",
            why="Read-only fit verdict for the local model against VRAM.",
            pros="Recommends a fit plan without changing anything.",
            cons="Only advice, not measured by Saint yet.",
            measured_label="advice only, not measured by Saint yet",
            technical="%s candidates fitting, %s rejected; model %s (%s)." % (
                len(plan_data.get("candidates") or []),
                len(plan_data.get("rejected") or []), model_path, src_note),
            tier=TIER_STOCK,
            details={"model_path": model_path,
                     "model_auto_selected": model_auto_selected,
                     "candidates": len(plan_data.get("candidates") or []),
                     "rejected": len(plan_data.get("rejected") or []),
                     "fits": plan_data.get("fits")},
        )

    stage()
    plan["checks"].append(_run_check("autofit", autofit_check, TIER_STOCK))

    # ---- bandwidth-pool -------------------------------------------------
    def bandwidth_check():
        plan_data = bandwidth_pool.plan()
        silicon = bandwidth_pool.silicon_section(sensor=sensor) if confirmed_os else None
        links = plan_data.links or {}
        bounds = plan_data.bounds or {}
        return _check_record(
            "bandwidth-pool", "ok", "",
            why="Computes PCIe/VRAM/RAM/expert-byte bounds to advise how a model can be streamed without changing anything.",
            pros="Plain bounds in GiB/s; no number is invented.",
            cons="Silicon/VRAM sections are read-only probes, not measured on this machine yet.",
            measured_label="advice only, not measured by Saint yet",
            technical="PCIe bound %s, VRAM bound %s, RAM bound %s" % (
                _fmt_gib(links.get("pcie_gbs")) if isinstance(links.get("pcie_gbs"), (int, float)) else "unknown",
                _fmt_gib(links.get("vram_gbs")) if isinstance(links.get("vram_gbs"), (int, float)) else "unknown",
                _fmt_gib(links.get("ram_gbs")) if isinstance(links.get("ram_gbs"), (int, float)) else "unknown"),
            tier=TIER_STOCK,
            details={"links": links, "bounds": bounds, "silicon_section": silicon},
        )

    stage()
    plan["checks"].append(_run_check("bandwidth-pool", bandwidth_check, TIER_STOCK))

    # ---- cold-experts ----------------------------------------------------
    def cold_check():
        if model_path is None:
            return _check_record(
                "cold-experts", "unavailable", "no local model supplied (--model) and none auto-selected",
                why="Read-only advice for cold-expert pinning.",
                pros="Reads the model, never applies anything.",
                cons="Needs --model or an auto-selected local GGUF model.",
                measured_label="advice only, not measured by Saint yet",
                tier=TIER_STOCK,
                details={"model_path": None, "model_auto_selected": False},
            )
        from saint_observer import cold_expert_tuner
        plan_data = cold_expert_tuner.analyze(model_path)
        src_note = "auto-selected from local models" if model_auto_selected else "supplied model"
        return _check_record(
            "cold-experts", "ok", "",
            why="Read-only cold-expert caching advice; never pins anything.",
            pros="Reads the model; no number is invented.",
            cons="Advice only, not measured by Saint yet.",
            measured_label="measured by Saint (cold-expert plan, source: saint-tuner cold-experts)",
            technical="%s experts, %s moe layers, %.1f MiB total expert bytes; model %s (%s)" % (
                plan_data.n_expert_used or "unknown",
                plan_data.n_moe_layers or 0,
                plan_data.expert_bytes_total / (1 << 20),
                model_path, src_note),
            tier=TIER_STOCK,
            details={"model_path": model_path,
                     "model_auto_selected": model_auto_selected,
                     "n_expert_used": plan_data.n_expert_used,
                     "n_moe_layers": plan_data.n_moe_layers,
                     "expert_bytes_total": plan_data.expert_bytes_total},
        )

    stage()
    plan["checks"].append(_run_check("cold-experts", cold_check, TIER_STOCK))

    # ---- cuda-runtime-check ----------------------------------------------
    def cuda_check():
        if not engine_path:
            if model_path:
                src_note = ("model auto-selected from local models"
                            if model_auto_selected else "model passed with --model")
                return _check_record(
                    "cuda-runtime-check", "ok", "",
                    why="Gives CUDA runtime compatibility guidance for the selected model without spawning any engine.",
                    pros="Read-only and never runs --list-devices on an unrequested binary; names the model it applies to.",
                    cons="Binary-specific libcudart resolution is not probed until you pass --engine-path PATH.",
                    measured_label="advice only, not measured by Saint yet",
                    technical="model %s (%s); pass --engine-path PATH to check ldd libcudart and bundled CUDA runtime" % (
                        model_path, src_note),
                    tier=TIER_STOCK,
                    details={"model_path": model_path,
                             "model_auto_selected": model_auto_selected,
                             "engine_path": None,
                             "status": "advice-only-model-context",
                             "advice": "Match your llama.cpp CUDA build and cudart major version to the GPU driver; pass --engine-path PATH for a per-binary check."},
                )
            return _check_record(
                "cuda-runtime-check", "unavailable", "no engine path supplied (--engine-path) and no model available",
                why="Reads the engine's bundled vs system CUDA runtime.",
                pros="Advice only; never launches anything.",
                cons="Requires --engine-path.",
                measured_label="advice only, not measured by Saint yet",
                tier=TIER_STOCK,
                details={"model_path": None},
            )
        from saint_observer import cuda_runtime
        result = cuda_runtime.check(engine_path)
        return _check_record(
            "cuda-runtime-check", "ok", "",
            why="Advice-only CUDA runtime check; never launches the engine.",
            pros="Reads the engine once to report bundled vs system CUDA.",
            cons="Depends on engine path; may be unavailable when engine is missing.",
            measured_label="measured by Saint (bundled vs system runtime, source: saint-tuner cuda-runtime-check)",
            technical="status %s; system cudart %s, bundled %s; model %s" % (
                result.get("status", "unknown"),
                result.get("system_cudart") or "unknown",
                result.get("bundled") or "unknown",
                model_path or "not specified"),
            tier=TIER_STOCK,
            details={"model_path": model_path,
                     "model_auto_selected": model_auto_selected,
                     "status": result.get("status"),
                     "system_cudart": result.get("system_cudart"),
                     "bundled": result.get("bundled")},
        )

    stage()
    plan["checks"].append(_run_check("cuda-runtime-check", cuda_check, TIER_STOCK))

    # ---- prompt-cache ----------------------------------------------------
    def prompt_check():
        local_prompts = list(prompts or ())
        if not local_prompts and not model_path:
            return _check_record(
                "prompt-cache", "unavailable", "no prompts supplied (--prompt or --prompt-file) and no model selected",
                why="Reads recent prompts to suggest cache-reuse flags.",
                pros="Read-only; never sends or edits anything.",
                cons="Requires prompts or a model for baseline cache guidance.",
                measured_label="advice only, not measured by Saint yet",
                tier=TIER_STOCK,
            )
        report = prompt_cache.build_report(local_prompts, restarts_seen=restarts_seen, sensor=sensor)
        analysis = report.get("analysis") or {}
        src_note = ("model auto-selected from local models"
                    if model_auto_selected else "model passed with --model") if model_path else "no model"
        if not local_prompts:
            return _check_record(
                "prompt-cache", "ok", "",
                why="Baseline prompt-cache advice for the selected model when no sample prompts are given.",
                pros="Ready --cache-prompt guidance without inventing user prompts or claiming measured prefill savings.",
                cons="Shared-prefix savings are not estimated until you pass --prompt or --prompt-file.",
                measured_label="advice only, not measured by Saint yet",
                technical="0 user prompts supplied; baseline cache guidance for model %s (%s)" % (
                    model_path, src_note),
                tier=TIER_STOCK,
                details={"model_path": model_path,
                         "model_auto_selected": model_auto_selected,
                         "prompts_supplied": False,
                         "n_requests": 0,
                         "baseline_flags": ["--cache-prompt"]},
            )
        return _check_record(
            "prompt-cache", "ok", "",
            why="Read-only advice for cache-reuse flags.",
            pros="Recommends --cache-prompt / --n-cache-reuse / --slot-save-path when they fit.",
            cons="Advice only; not measured by Saint yet.",
            measured_label="measured by Saint (prompt analysis, source: saint-tuner prompt-cache)",
            technical="%d requests, median shared prefix %.2f, prefill tokens reusable %d; model %s (%s)" % (
                analysis.get("n_requests", 0),
                analysis.get("median_shared_prefix", 0.0),
                analysis.get("expected_prefill_saved_tokens", 0),
                model_path or "not specified", src_note),
            tier=TIER_STOCK,
            details={"model_path": model_path,
                     "model_auto_selected": model_auto_selected,
                     "n_requests": analysis.get("n_requests", 0),
                     "median_shared_prefix": analysis.get("median_shared_prefix", 0.0),
                     "expected_prefill_saved_tokens": analysis.get("expected_prefill_saved_tokens", 0)},
        )

    stage()
    plan["checks"].append(_run_check("prompt-cache", prompt_check, TIER_STOCK))

    # ---- roofline ---------------------------------------------------------
    def roofline_check():
        effective_active = active_gib
        active_estimated = False
        if effective_active is None and model_path:
            try:
                from saint_observer import autofit
                mf = autofit.model_facts_from_gguf(model_path)
                exp_total = sum(float(l.get("expert_bytes") or 0)
                                for l in mf.get("layers") or ())
                share = mf.get("active_share") or 1.0
                active_bytes = float(mf.get("other_bytes") or 0) + exp_total * share
                if active_bytes <= 0:
                    active_bytes = float(mf.get("file_bytes") or 0)
                if active_bytes <= 0 and os.path.isfile(model_path):
                    active_bytes = float(os.path.getsize(model_path))
                if active_bytes > 0:
                    effective_active = active_bytes / float(1 << 30)
                    active_estimated = True
            except Exception:
                if os.path.isfile(model_path):
                    size = os.path.getsize(model_path)
                    if size > 0:
                        effective_active = size / float(1 << 30)
                        active_estimated = True
        if effective_active is None:
            return _check_record(
                "roofline", "unavailable", "no --active-gib supplied and no model size available to estimate it",
                why="Read-only roofline advice.",
                pros="Advice only.",
                cons="Requires --active-gib or a local model to size active weights.",
                measured_label="advice only, not measured by Saint yet",
                tier=TIER_STOCK,
                details={"model_path": model_path},
            )
        result = roofline_cmd.analyze(model=model_path, active_gib=effective_active,
                                       bandwidth_gbs=bandwidth_gbs,
                                       gpu=machine.get("gpu_name"),
                                       measured_tps=measured_tps,
                                       acceptance=acceptance, draft_cost=draft_cost,
                                       draft_k=draft_k or roofline_cmd.DEFAULT_DRAFT_K,
                                       os_sensor=sensor)
        src_note = ("model auto-selected from local models"
                    if model_auto_selected else "model passed with --model") if model_path else "explicit --active-gib"
        basis = "active GiB estimated from model header/size" if active_estimated else "active GiB supplied with --active-gib"
        ceiling_desc = result.get("ceiling") or "unknown (pass --bandwidth-gbs or a known GPU name for a numeric ceiling)"
        return _check_record(
            "roofline", "ok", "",
            why="Read-only roofline advice with a guard and OS notes.",
            pros="Advice only; uses the selected model for active-weight size when --active-gib is omitted.",
            cons="Depends on bandwidth source and estimated active bytes per token; not measured.",
            measured_label="advice only, not measured by Saint yet",
            technical="active_gib %.3f (%s); model %s (%s); ceiling %s" % (
                effective_active, basis, model_path or "not specified",
                src_note, ceiling_desc),
            tier=TIER_STOCK,
            details={"model_path": model_path,
                     "model_auto_selected": model_auto_selected,
                     "active_gib": round(effective_active, 4),
                     "active_gib_estimated": active_estimated,
                     "ceiling": result.get("ceiling"),
                     "fraction_reached": result.get("fraction_reached"),
                     "guard": result.get("guard")},
        )

    stage()
    plan["checks"].append(_run_check("roofline", roofline_check, TIER_STOCK))

    # ---- tier 2 output-changing hints ------------------------------------
    def tier2_hint(spec_type, shared_prefix_tokens, reasoning, budget_tokens, n_cpu_moe=False):
        from saint_observer import hints
        hints_out = {}
        recs = []
        try:
            ngram = hints.ngram_ram_residency_hint(spec_type=spec_type)
            if ngram.get("applies"):
                recs.append(_check_record(
                    "ngram-ram-residency", "ok", "",
                    why="Keeps an n-gram drafting model in RAM and advises residency.",
                    pros="RAM savings when n-gram drafting is in use.",
                    cons="Changes output; opt-in only.",
                    measured_label="advice only, not measured by Saint yet",
                    technical="%s" % ngram.get("hint", ""),
                    changes_output=True,
                    tier=TIER_OUTPUT,
                    warning="changes output; opt-in only",
                    apply_note="Apply needs explicit --i-accept-the-risk per GPU; never auto-applied.",
                    details=ngram,
                ))
        except Exception as exc:
            recs.append(_check_record(
                "ngram-ram-residency", "unavailable", "%s" % exc,
                why="Keeps an n-gram drafting model in RAM.",
                pros="RAM savings when n-gram drafting is in use.",
                cons="Changes output; opt-in only.",
                measured_label="advice only, not measured by Saint yet",
                technical=str(exc),
                changes_output=True,
                tier=TIER_OUTPUT,
                warning="changes output; opt-in only",
            ))
        try:
            prefix = hints.prefix_reuse_hint(agent_loop=True, shared_prefix_tokens=shared_prefix_tokens)
            if prefix.get("applies"):
                recs.append(_check_record(
                    "prefix-reuse", "ok", "",
                    why="Reuses the long shared prefix between consecutive agent-loop requests.",
                    pros="Saves prefill tokens when a loop repeats a long shared prefix.",
                    cons="Changes output; opt-in only.",
                    measured_label="advice only, not measured by Saint yet",
                    technical="%s" % prefix.get("hint", ""),
                    changes_output=True,
                    tier=TIER_OUTPUT,
                    warning="changes output; opt-in only",
                    apply_note="Apply needs explicit yes per GPU; never auto-applied.",
                    details=prefix,
                ))
        except Exception as exc:
            recs.append(_check_record(
                "prefix-reuse", "unavailable", "%s" % exc,
                why="Reuses the long shared prefix.",
                pros="Saves prefill tokens.",
                cons="Changes output; opt-in only.",
                measured_label="advice only, not measured by Saint yet",
                technical=str(exc),
                changes_output=True,
                tier=TIER_OUTPUT,
                warning="changes output; opt-in only",
            ))
        try:
            thinking = hints.thinking_budget_hint(is_reasoning_model=reasoning, budget_tokens=budget_tokens)
            if thinking.get("applies"):
                recs.append(_check_record(
                    "thinking-budget", "ok", "",
                    why="Lowers thinking budget for a reasoning model.",
                    pros="Shorter thinking can lower answer quality on hard problems; lower cost.",
                    cons="Changes output; opt-in only.",
                    measured_label="advice only, not measured by Saint yet",
                    technical="%s" % thinking.get("hint", ""),
                    changes_output=True,
                    tier=TIER_OUTPUT,
                    warning="changes output; opt-in only",
                    apply_note="Apply needs explicit yes per GPU; never auto-applied.",
                    details=thinking,
                ))
        except Exception as exc:
            recs.append(_check_record(
                "thinking-budget", "unavailable", "%s" % exc,
                why="Lowers thinking budget for a reasoning model.",
                pros="Shorter thinking can lower answer quality on hard problems.",
                cons="Changes output; opt-in only.",
                measured_label="advice only, not measured by Saint yet",
                technical=str(exc),
                changes_output=True,
                tier=TIER_OUTPUT,
                warning="changes output; opt-in only",
            ))
        if n_cpu_moe:
            recs.append(_check_record(
                "n-cpu-moe", "ok", "",
                why="Keeps some MoE experts on CPU to reduce VRAM pressure.",
                pros="Fits more models in RAM without changing weights.",
                cons="Changes output; opt-in only.",
                measured_label="advice only, not measured by Saint yet",
                technical="n-cpu-moe is opt-in and changes output; never auto-applied.",
                changes_output=True,
                tier=TIER_OUTPUT,
                warning="changes output; opt-in only",
                apply_note="Apply needs explicit yes per GPU; never auto-applied.",
                details={"opt_in": True, "changes_output": True},
            ))
        return recs

    stage()
    tier2_records = tier2_hint(
        getattr(args, "spec_type", "ngram"),
        getattr(args, "shared_prefix_tokens", 512),
        getattr(args, "is_reasoning_model", False),
        getattr(args, "budget_tokens", None),
        getattr(args, "n_cpu_moe", False),
    )
    plan["checks"].extend(tier2_records)

    # ---- tier 3 opt-in at-your-own-risk hardware -------------------------
    def gpu_unlock_check():
        preflight = gpu_unlock.preflight()
        if not preflight.get("ok"):
            return _check_record(
                "gpu-unlock", "unavailable", preflight.get("reason", "preflight failed"),
                why="Advice-only per-GPU power-limit and clock suggestion; never applied.",
                pros="Per-GPU lay notes with warning and fallback.",
                cons="Changes only electrical settings; advice only; never applied by ascend.",
                measured_label="advice only, not measured by Saint yet",
                technical="preflight: %s" % preflight.get("reason", "unknown"),
                tier=TIER_HARDWARE,
                changes_output=False,
                warning="at-your-own-risk hardware: apply needs explicit yes per GPU and per part; wording never removes legal liability.",
                fallback="rollback: sudo nvidia-smi -rgc",
                apply_note="Apply needs explicit yes per GPU and per part before anything changes; never auto-applied.",
            )
        gpus = preflight.get("gpus") or []
        nvidia = [g for g in gpus if g.get("vendor") == "nvidia" and g.get("tunable")]
        other = [g for g in gpus if not (g.get("vendor") == "nvidia" and g.get("tunable"))]
        recs = []
        for g in nvidia:
            headroom = g.get("power_limit_headroom_pct")
            current = g.get("power_limit_w")
            maximum = g.get("power_max_limit_w")
            suggestion = gpu_unlock.suggest(g)
            recs.append(_check_record(
                "gpu-unlock-gpu%s" % g.get("index", "?"), "ok", "",
                why="Advice-only power-limit and clock suggestion for this specific GPU.",
                pros="Read-only; nothing is applied.",
                cons="Only per-GPU advice; no measured speedup here.",
                measured_label="advice only, not measured by Saint yet",
                technical="%s: %.1f W current, %.1f W max, %s headroom" % (
                    g.get("name") or "unknown", current or 0.0, maximum or 0.0,
                    "%.1f%%" % headroom if headroom is not None else "unknown"),
                tier=TIER_HARDWARE,
                changes_output=False,
                warning="at-your-own-risk hardware: apply needs explicit yes per GPU and per part; never auto-applied.",
                fallback="rollback: sudo nvidia-smi -rgc",
                apply_note="Apply needs explicit yes per GPU and per part before anything changes.",
                details={"index": g.get("index"), "name": g.get("name"),
                            "power_limit_w": current, "power_max_limit_w": maximum,
                            "suggestion_apply": suggestion.get("apply", [])},
            ))
        for g in other:
            recs.append(_check_record(
                "gpu-unlock-gpu%s" % g.get("index", "?"), "unavailable", "not tunable: nvidia-smi cannot tune this GPU",
                why="Non-tunable GPU; no power-limit suggestion.",
                pros="Reports honestly.",
                cons="Advice only.",
                measured_label="advice only, not measured by Saint yet",
                technical="non-tunable: %s" % g.get("name", "unknown"),
                tier=TIER_HARDWARE,
                changes_output=False,
                warning="at-your-own-risk hardware: apply needs explicit yes per GPU and per part; never auto-applied.",
                fallback="rollback: no tunable path for this GPU",
            ))
        return recs

    stage()
    tier3_records = _run_list_check("gpu-unlock", gpu_unlock_check, TIER_HARDWARE, False)
    plan["checks"].extend(tier3_records)

    # second-gpu / iGPU / NPU / Optane (per-part, tier 3)
    def idle_part_check():
        report = idle_hardware.report(sensor=sensor)
        items = report.get("items") or []
        recs = []
        for item in items:
            status = item.get("status")
            recs.append(_check_record(
                "idle-hardware-%s" % item.get("id", "?"),
                "ok" if status == idle_hardware.DETECTED else "unavailable",
                item.get("detail", "") if status == idle_hardware.DETECTED else (item.get("detail", "") or oslayer.UNKNOWN_PHRASE),
                why=item.get("title", ""),
                pros="Read-only detection; no work on this hardware.",
                cons="At-your-own-risk hardware: apply needs explicit yes per part; never auto-applied.",
                measured_label="measured by Saint (read-only probes, source: saint-tuner idle-hardware)" if confirmed_os else "simulated",
                technical=item.get("technical", ""),
                tier=TIER_HARDWARE,
                changes_output=False,
                warning="at-your-own-risk hardware: apply needs explicit yes per GPU and per part; never auto-applied.",
                fallback="rollback: nothing should be applied; stop any planned work first",
                apply_note="Apply needs explicit yes per part; never auto-applied.",
                details={"id": item.get("id"), "status": status,
                            "detail": item.get("detail", "")},
            ))
        return recs

    stage()
    ok_idle = _run_list_check("idle-hardware-parts", idle_part_check, TIER_HARDWARE, False)
    plan["checks"].extend(ok_idle)

    # ---- big-MoE SSD streaming and context/quant balancer ----------------
    from saint_observer import autofit as _autofit_mod
    vram_detected = machine.get("vram_mb") or (hw or {}).get("vram_total_mib")
    ram_detected = machine.get("ram_mb") or (hw or {}).get("ram_total_mib")
    vram_eff = float(vram_detected) if vram_detected else 8192.0
    ram_total_eff = float(ram_detected) if ram_detected else 32768.0
    cap_gib_eff = _ram_cap_gib() or (ram_total_eff / 1024.0 * 0.65)
    explicit_ssd = bool(big_moe_arg or goal_norm == "ssd-moe")

    facts_for_upgrades = None
    if model_path:
        try:
            facts_for_upgrades = _autofit_mod.model_facts_from_gguf(model_path)
        except Exception:
            facts_for_upgrades = _fallback_model_facts(
                model_path,
                size_bytes=(selected_model or {}).get("size_bytes"))

    def ssd_moe_check():
        if facts_for_upgrades is None and not explicit_ssd:
            return _check_record(
                "ssd-moe", "unavailable", NO_MODEL_GUIDANCE,
                why="Big-MoE SSD streaming needs a model size to compute the expert and cache split.",
                pros="Triggers automatically on models larger than VRAM + RAM or via --goal ssd-moe / --big-moe.",
                cons="Without a model file it cannot size layers or KV cache.",
                measured_label="advice only, not measured by Saint yet",
                tier=TIER_STOCK,
                changes_output=False,
                details={"active": False, "model_path": None},
            )
        facts_in = facts_for_upgrades or _fallback_model_facts("<pass --model PATH>")
        path_in = model_path or "<pass --model PATH>"
        data = _autofit_mod.ssd_moe_plan(
            facts_in, vram_total_mib=vram_eff, cap_gib=cap_gib_eff,
            total_ram_mib=ram_total_eff, context=context_arg,
            model_path=path_in, goal=goal_norm, big_moe=big_moe_arg)
        if not vram_detected or not ram_detected:
            data["assumed_memory_note"] = (
                "VRAM or RAM probe was incomplete; used assumed VRAM %.1f GiB "
                "and RAM %.1f GiB for this estimate." % (
                    vram_eff / 1024.0, ram_total_eff / 1024.0))
        plan["ssd_moe"] = data
        render_lines = _autofit_mod.render_ssd_moe(data, technical=False)
        if data.get("assumed_memory_note"):
            render_lines.insert(2, "  note: " + data["assumed_memory_note"])
        det = dict(data)
        det["render_lines"] = render_lines
        det["model_auto_selected"] = model_auto_selected
        return _check_record(
            "ssd-moe", "ok", "",
            why=data["why"],
            pros=data["pros"],
            cons=data["cons"],
            measured_label="estimated from model size and memory budgets, not measured by Saint",
            technical=data["technical"],
            tier=TIER_STOCK,
            changes_output=False,
            details=det,
        )

    stage()
    plan["checks"].append(_run_check("ssd-moe", ssd_moe_check, TIER_STOCK))

    def context_quant_check():
        if facts_for_upgrades is None:
            return _check_record(
                "context-quant", "unavailable",
                "no model available for context/quant sizing. " + NO_MODEL_GUIDANCE,
                why="Context/quant balancing needs model weight and KV dimensions.",
                pros="Compares IQ4_NL, Q4_K_M, Q6_K and Q8_0 across 4096 to 32768 context.",
                cons="Without a model file quant weights and KV size are unknown.",
                measured_label="advice only, not measured by Saint yet",
                tier=TIER_STOCK,
                changes_output=False,
                details={"model_path": None},
            )
        data = context_quant_mod.balance_context_quant(
            facts_for_upgrades, vram_mib=vram_eff, ram_mib=ram_total_eff,
            cap_gib=cap_gib_eff, context=context_arg,
            current_quant=facts_for_upgrades.get("quant_label"),
            layer_budget=_autofit_layer_budget(plan.get("autofit_summary")))
        data["model_auto_selected"] = model_auto_selected
        plan["context_quant"] = data
        det = dict(data)
        det["render_lines"] = context_quant_mod.render_context_quant(data, technical=False)
        return _check_record(
            "context-quant", "ok", "",
            why=data["why"],
            pros=data["pros"],
            cons=data["cons"],
            measured_label="estimated from nominal quant bit-widths and memory budgets, not measured by Saint",
            technical=data["technical"],
            tier=TIER_STOCK,
            changes_output=False,
            details=det,
        )

    stage()
    plan["checks"].append(_run_check("context-quant", context_quant_check, TIER_STOCK))
    if plan.get("context_quant") is not None:
        _cq_budget = _autofit_layer_budget(plan.get("autofit_summary"))
        if _cq_budget is not None:
            context_quant_mod.apply_layer_budget(
                plan["context_quant"], _cq_budget)

    # ---- group by tier --------------------------------------------------
    for rec in plan["checks"]:
        plan["sections"][rec["tier"]].append(rec)

    plan["n_checks"] = len(plan["checks"])
    plan["n_available"] = sum(1 for r in plan["checks"] if r["status"] == "ok")
    plan["n_unavailable"] = sum(1 for r in plan["checks"] if r["status"] != "ok")
    if plan.get("engine_pick") is None:
        plan["engine_pick"] = _fallback_engine_pick(plan, sensor)
    if plan.get("memory_cap") is None:
        plan["memory_cap"] = {"cap_gib": cap_gib_eff, "total_gib": ram_total_eff / 1024.0,
                              "active": True}
    stage()
    plan["launch_plan"] = _build_launch_plan(plan, args, engine_path=engine_path)

    if own_bar is not None:
        own_bar.finish()
    return plan


def _render_full_text(plan, technical=False):
    """Full per-check text render of the plan (used by --technical and --full)."""
    lines = [
        "saint-tuner ascend - full read-only upgrade plan",
        "read-only plan checks: nothing installed, downloaded or started; apply and launch below ask separately",
        "",
        plan.get("os_phrase", ""),
        "",
    ]
    gp = plan.get("os_phrase", "")
    is_unknown = not plan.get("os_confirmed")
    if is_unknown:
        lines.append("Saint could not confirm support on this machine, so it will not recommend this.")
        lines.append("The plan below is read-only and recommends nothing changes.")
        lines.append("")
    elif plan.get("simulated_os_note") and plan.get("os") in ("windows", "macos"):
        lines.append(plan["simulated_os_note"])
        lines.append("")
    for note in plan.get("os_notes", []) or []:
        lines.append(note)
    lines.append("")
    machine = plan.get("machine") or {}
    vram = machine.get("vram_mb")
    ram = machine.get("ram_mb")
    lines.append("machine: %s, VRAM %s, RAM %s" % (
        machine.get("gpu_name") or "unknown GPU",
        _fmt_gib((vram / 1024.0) if vram else 0.0),
        _fmt_gib((ram / 1024.0) if ram else 0.0)))
    if plan.get("model_auto_selected") and plan.get("model_path"):
        lines.append("model: %s (auto-selected from local models)" % plan["model_path"])
    elif plan.get("model_path"):
        lines.append("model: %s (from --model)" % plan["model_path"])
    else:
        lines.append(plan.get("no_model_message") or NO_MODEL_GUIDANCE)
    lines.append("")

    for tier in (TIER_STOCK, TIER_OUTPUT, TIER_HARDWARE):
        lines.append(TIER_LABEL[tier])
        recs = plan["sections"].get(tier, [])
        if not recs:
            lines.append("  (none)")
            continue
        for rec in recs:
            status = "ok" if rec["status"] == "ok" else "unavailable"
            lines.append("  [%s] %s" % (status, rec["name"]))
            if rec["reason"]:
                lines.append("    reason: %s" % rec["reason"])
            if rec.get("why"):
                lines.append("    why: %s" % rec["why"])
            if rec.get("pros"):
                lines.append("    pros: %s" % rec["pros"])
            if rec.get("cons"):
                lines.append("    cons: %s" % rec["cons"])
            if rec.get("measured_label"):
                lines.append("    label: %s" % rec["measured_label"])
            if rec.get("warning"):
                lines.append("    warning: %s" % rec["warning"])
            if rec.get("fallback"):
                lines.append("    fallback: %s" % rec["fallback"])
            if rec.get("apply_note"):
                lines.append("    apply: %s" % rec["apply_note"])
            if rec.get("changes_output"):
                lines.append("    changes output: opt-in")
            extra_lines = (rec.get("details") or {}).get("render_lines")
            if extra_lines:
                for line in extra_lines:
                    lines.append("    " + line)
            if technical and rec.get("technical"):
                lines.append("    technical: %s" % rec["technical"])
        lines.append("")
    launch = plan.get("launch_plan") or {}
    if launch.get("command") and plan.get("os_confirmed", True):
        lines.append("ready-to-run command: %s" % launch["command"])
    lines.append("checks: %d ok, %d unavailable" % (plan["n_available"], plan["n_unavailable"]))
    lines.append(plan.get("advice", ADVICE_ONLY))
    return "\n".join(lines)


def _scan_summary(scan_result, model_auto_selected=False):
    from saint_observer import ascend_summary
    return ascend_summary.scan_summary(scan_result, model_auto_selected=model_auto_selected)


def _model_format_for(model_path, selected_model=None):
    from saint_observer import ascend_summary
    return ascend_summary.model_format_for(model_path, selected_model)


def _autofit_summary(plan_data, model_path):
    from saint_observer import ascend_summary
    return ascend_summary.autofit_summary(plan_data, model_path)


def _autofit_layer_budget(autofit_sum):
    top = (autofit_sum or {}).get("top") or {}
    gpu_n = top.get("n_gpu_layers")
    cpu_n = top.get("n_cpu_layers")
    if gpu_n is None or cpu_n is None:
        return None
    return {"gpu_layers": int(gpu_n), "cpu_layers": int(cpu_n),
            "context": top.get("context")}


def _choose_engine(sensor, machine, model_path, model_format, result):
    from saint_observer import ascend_summary
    return ascend_summary.choose_engine(sensor, machine, model_path, model_format, result)


def _fallback_engine_pick(plan, sensor):
    from saint_observer import ascend_summary
    return ascend_summary.fallback_engine_pick(plan, sensor)


def find_engine_binary(engine_name=None, binary_names=None, engine_path=None,
                       os_name=None, which=None):
    """Public injectable binary lookup; returns a path or None, never runs it."""
    from saint_observer import ascend_summary
    return ascend_summary.find_engine_binary(
        engine_name, binary_names=binary_names, engine_path=engine_path,
        os_name=os_name, which=which)


def _build_launch_plan(plan, args, engine_path=None):
    from saint_observer import ascend_summary
    return ascend_summary.build_launch_plan(
        plan, args, engine_path=engine_path, binary_finder=find_engine_binary)


def render_summary(plan):
    """Public dynamic Best of Saint summary renderer."""
    from saint_observer import ascend_summary
    return ascend_summary.render_summary(plan)


def render_text(plan, technical=False, full=False):
    """Dynamic summary by default; full per-check text with technical=True/full=True."""
    if technical or full:
        return _render_full_text(plan, technical=True)
    return render_summary(plan)


def render_json(plan):
    """JSON render of the plan."""
    return json.dumps(plan, indent=2)


def render_technical_text(plan):
    """Plain technical detail block for the plan."""
    lines = ["Technical details (per check)"]
    for rec in plan.get("checks", []):
        lines.append("  %s: %s" % (rec["name"], rec.get("technical", "")))
    return "\n".join(lines)


def _default_apply_dir():
    env = os.environ.get("SAINT_ASCEND_DIR")
    if env:
        return os.path.expanduser(str(env))
    return os.path.expanduser("~/.config/saint-tuner/ascend")


def _timestamp():
    from datetime import datetime
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def _profile_payload(plan, tier1_recs, machine, timestamp, opt_in_changes_output=False,
                     tier2_recs=None):
    tier1 = []
    for rec in tier1_recs:
        tier1.append({
            "name": rec.get("name"),
            "status": rec.get("status"),
            "why": rec.get("why"),
            "pros": rec.get("pros"),
            "cons": rec.get("cons"),
            "measured_label": rec.get("measured_label"),
        })
    tier2 = []
    if opt_in_changes_output and tier2_recs:
        for rec in tier2_recs:
            tier2.append({
                "name": rec.get("name"),
                "status": rec.get("status"),
                "technical": rec.get("technical"),
                "changes_output": True,
            })
    model = plan.get("model_path")
    machine = plan.get("machine") or {}
    launch_plan = plan.get("launch_plan") or {}
    launch = launch_plan.get("command") or ("saint-tuner start --model %s" % model if model else "saint-tuner find-models")
    return {
        "version": "saint-tuner ascend Tier 1",
        "timestamp": timestamp,
        "os": plan.get("os"),
        "os_phrase": plan.get("os_phrase"),
        "machine": {
            "gpu_name": machine.get("gpu_name"),
            "vram_mb": machine.get("vram_mb"),
            "ram_mb": machine.get("ram_mb"),
        },
        "tier1_recommendations": tier1,
        "opt_in_changes_output": bool(opt_in_changes_output),
        "tier2_recommendations": tier2,
        "recommended_launch_command": launch,
        "recommended_engine": (plan.get("engine_pick") or {}).get("name"),
        "memory_cap_gib": (plan.get("memory_cap") or {}).get("cap_gib"),
        "launch_argv": list(launch_plan.get("argv") or []),
        "recommended_profile": {
            "model_path": model,
            "command": launch,
            "tier1_count": len(tier1),
        },
    }


def _unique_backup_path(directory, stem, suffix, timestamp):
    base = os.path.join(directory, "%s.backup-%s%s" % (stem, timestamp, suffix))
    if not os.path.exists(base):
        return base
    n = 1
    while True:
        candidate = os.path.join(directory, "%s.backup-%s-%d%s" % (stem, timestamp, n, suffix))
        if not os.path.exists(candidate):
            return candidate
        n += 1


def _launcher_script_text(plan, launcher_name):
    from saint_observer import ascend_summary
    launch = plan.get("launch_plan") or {}
    is_windows = plan.get("os") == "windows"
    lines = []
    if not is_windows:
        lines.append("#!/bin/sh")
    if launch.get("ready") and launch.get("argv"):
        lines.append("# Generated by saint-tuner ascend. Stock weights by default.")
        lines.append("# Profile rollback: see ascend-audit.jsonl backup_path or the undo line printed by ascend.")
        cap_note = launch.get("memory_cap_note") or ascend_summary.memory_cap_note(plan)
        lines.append("# %s" % cap_note.replace("\n", " "))
        if is_windows:
            lines.append(ascend_summary.format_command(launch["argv"], os_name="windows"))
        else:
            exec_argv = launch.get("scoped_argv") or launch["argv"]
            lines.append("exec %s" % shlex.join(str(a) for a in exec_argv))
    else:
        msg = "No confirmed model and OS plan. Re-run saint-tuner ascend --model /path/to/model.gguf"
        lines.append("# %s" % msg)
        if is_windows:
            lines.append("Write-Host '%s'" % msg.replace("'", "''"))
        else:
            lines.append("printf '%s\n' '%s'" % ("%s", msg.replace("'", "'\''")))
        lines.append("exit 2")
    return "\n".join(lines) + "\n"


def _write_profile(plan, args, apply_dir, out, tier2_opt_in=False, tier2_recs=None):
    import shutil
    from saint_observer import apply as _apply_mod
    os.makedirs(apply_dir, exist_ok=True)
    profile_path = os.path.join(apply_dir, "ascend-profile.json")
    audit_path = os.path.join(apply_dir, "ascend-audit.jsonl")
    is_windows = plan.get("os") == "windows"
    launcher_ext = ".ps1" if is_windows else ".sh"
    timestamp = _timestamp()
    tier1_recs = plan.get("sections", {}).get(TIER_STOCK, [])
    backup_path = None
    if os.path.exists(profile_path):
        backup_path = _unique_backup_path(apply_dir, "ascend-profile", ".json", timestamp)
        shutil.copy2(profile_path, backup_path)

    script_text = _launcher_script_text(
        plan, "ascend-launch" + launcher_ext)
    launcher_path = None
    attempt = 0
    while launcher_path is None:
        if attempt == 0:
            name = "ascend-launch" + launcher_ext
        elif attempt == 1:
            name = "ascend-launch-%s%s" % (timestamp, launcher_ext)
        else:
            name = "ascend-launch-%s-%d%s" % (timestamp, attempt - 1, launcher_ext)
        candidate = os.path.join(apply_dir, name)
        try:
            _apply_mod.write_new(candidate, script_text,
                                 mode=0o644 if is_windows else 0o755)
            launcher_path = candidate
        except FileExistsError:
            attempt += 1

    profile = _profile_payload(plan, tier1_recs, plan.get("machine") or {}, timestamp,
                              opt_in_changes_output=tier2_opt_in, tier2_recs=tier2_recs)
    restore_cmd = ('cp "%s" "%s"' % (backup_path, profile_path)) if backup_path else None
    disable_cmd = 'mv "%s" "%s.disabled"' % (profile_path, profile_path)
    profile["launcher_script"] = launcher_path
    profile["launcher_backup_path"] = None
    profile["rollback"] = {
        "restore_command": restore_cmd,
        "disable_command": disable_cmd,
        "audit_log": audit_path,
    }
    with open(profile_path, "w") as fh:
        json.dump(profile, fh, indent=2)

    tier_name = "tier2" if tier2_opt_in else "tier1"
    line = {
        "timestamp": timestamp,
        "action": "apply",
        "profile_path": profile_path,
        "backup_path": backup_path,
        "launcher_path": launcher_path,
        "launcher_backup_path": None,
        "tier": tier_name,
    }
    if tier2_opt_in:
        line["opt_in_changes_output"] = True
    with open(audit_path, "a") as fh:
        fh.write(json.dumps(line) + "\n")

    undo = restore_cmd or disable_cmd
    print("saved profile: %s" % profile_path, file=out)
    print("launcher script: %s" % launcher_path, file=out)
    if backup_path:
        print("backup: %s" % backup_path, file=out)
    print("audit log: %s" % audit_path, file=out)
    print("undo: %s" % undo, file=out)
    return profile_path, backup_path, audit_path

def _ask_yes_no(prompt_text, out, input_fn=None):
    reader = input_fn or input
    label = prompt_text.rstrip() + " "
    print(label, file=out, end="", flush=True)
    try:
        answer = reader()
    except (KeyboardInterrupt, EOFError, StopIteration):
        print(file=out)
        return ""
    return str(answer or "").strip()


def _spawn_engine(argv):
    """Run the confirmed engine command in the foreground. Isolated for test mocks."""
    return subprocess.run(list(argv), check=False)


def _offer_launch(plan, args, out, engine_path=None, input_fn=None):
    """Offer an interactive launch only when binary exists and user answers y."""
    from saint_observer import ascend_summary

    launch = plan.get("launch_plan") or {}
    if not launch or not plan.get("os_confirmed"):
        print("Launch skipped: OS support was not confirmed. %s" % (launch.get("command") or ""), file=out)
        return False
    if not launch.get("ready"):
        print("Launch skipped: no confirmed model and OS plan. Re-run with --model PATH. %s"
              % (launch.get("command") or ""), file=out)
        return False

    found = None
    if not engine_path and launch.get("binary_path"):
        found = launch.get("binary_path")
    if not found:
        found = find_engine_binary(
            launch.get("engine"),
            binary_names=launch.get("binary_names") or [],
            engine_path=engine_path,
            os_name=plan.get("os"),
        )
    if not found:
        print("Engine binary for %s was not found on PATH or known local paths; nothing was launched."
              % (launch.get("engine") or "recommended engine"), file=out)
        print("Exact command to run once installed: %s" % launch.get("command"), file=out)
        print("Install guidance: %s" % (launch.get("install_hint") or "Install the engine binary and add it to PATH."), file=out)
        print("OS launch differences: %s" % (launch.get("os_note") or ""), file=out)
        return False

    raw_argv = list(launch.get("argv") or [])
    if not raw_argv:
        print("Launch skipped: no launch command was built.", file=out)
        return False
    mem_cap = plan.get("memory_cap") or {}
    cap_active = bool(launch.get("memory_cap_active")) or (
        mem_cap.get("cap_gib") is not None and float(mem_cap.get("cap_gib")) > 0
        and mem_cap.get("active") is not False)
    if cap_active:
        launch_argv = list(launch.get("scoped_argv") or launch.get("capped_argv")
                          or ascend_summary.scoped_argv_for(plan, raw_argv))
    else:
        launch_argv = raw_argv
    try:
        from saint_observer import engines
        kind = engines.by_name(launch.get("engine")).kind
    except Exception:
        kind = "binary"
    engine_idx = 0
    if launch_argv[0] == "systemd-run" and raw_argv[0] in launch_argv:
        engine_idx = launch_argv.index(raw_argv[0])
    if kind != "python" or os.path.basename(launch_argv[engine_idx]) == os.path.basename(found):
        launch_argv[engine_idx] = found
    exact_command = ascend_summary.format_command(launch_argv, os_name=plan.get("os"))

    answer = _ask_yes_no("Launch now? y/N", out, input_fn=input_fn)
    if answer.lower() not in ("y", "yes"):
        print("Launch skipped (user did not confirm y). Exact command: %s" % exact_command, file=out)
        return False

    try:
        result = _spawn_engine(launch_argv)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print("Launch failed (%s: %s). Exact command: %s" % (type(exc).__name__, exc, exact_command), file=out)
        print("Install guidance: %s" % (launch.get("install_hint") or ""), file=out)
        return False
    code = getattr(result, "returncode", None)
    if isinstance(code, int):
        print("Engine process finished (exit code %d). Exact command: %s" % (code, exact_command), file=out)
    else:
        print("Launch command completed. Exact command: %s" % exact_command, file=out)
    print("OS launch note: %s" % (launch.get("os_note") or ""), file=out)
    try:
        setattr(args, "_launched", True)
    except Exception:
        pass
    return True


def _is_safe_flag_token(token):
    import re
    s = str(token or "")
    if not s or len(s) > 200:
        return False
    if not re.fullmatch(r"[A-Za-z0-9_.,=+:/@-]+", s):
        return False
    bad = ("rm", "sudo", "power", "clock", "voltage", "exec")
    if s in bad:
        return False
    return True


def _tier2_launcher_flags(tier2_recs):
    """Extract safe allowlisted launcher tokens from approved Tier 2 recs."""
    flags = []

    def add_tokens(raw):
        if not isinstance(raw, (list, tuple)) or not raw:
            return
        toks = [str(t) for t in raw]
        if all(_is_safe_flag_token(t) for t in toks):
            flags.extend(toks)

    for rec in tier2_recs or ():
        details = rec.get("details") if isinstance(rec.get("details"), dict) else {}
        for src in (rec, details):
            for key in ("launcher_flags", "launch_flags", "argv", "flags"):
                add_tokens(src.get(key))
        kv = details.get("kv") or rec.get("kv")
        if kv in ("q8_0", "q4_0") and not any(
                flags[i:i + 2] == ["-ctk", kv] for i in range(len(flags) - 1)):
            flags.extend(["-ctk", kv, "-ctv", kv])
        ncm = details.get("n_cpu_moe")
        if isinstance(ncm, int) and not isinstance(ncm, bool) and ncm > 0:
            flags.extend(["--n-cpu-moe", str(ncm)])
    return flags


def _merge_tier2_into_launch(plan, extra_flags):
    from saint_observer import ascend_summary
    launch = plan.get("launch_plan") or {}
    if not launch or not extra_flags:
        return launch
    base = list(launch.get("argv") or [])
    merged = ascend_summary.apply_tier2_argv(base, extra_flags, os_name=plan.get("os"))
    os_name = plan.get("os")
    launch["argv"] = merged
    launch["command"] = ascend_summary.format_command(merged, os_name=os_name)
    launch["changes_output"] = True
    launch["tier2_opt_in"] = True
    launch["tier2_merged_flags"] = list(extra_flags)
    note = launch.get("command_note") or ""
    launch["command_note"] = (note + " Approved Tier 2 flags merged (changes output).").strip()
    launch["scoped_argv"] = ascend_summary.scoped_argv_for(plan, merged)
    launch["capped_argv"] = launch["scoped_argv"]
    launch["capped_command"] = ascend_summary.format_command(
        launch["scoped_argv"], os_name=os_name)
    plan["launch_plan"] = launch
    return launch


def cmd_ascend(args, out=None, err=None, sensor=None, stdin=None, input_fn=None):
    """Entry point for saint-tuner ascend: read-only scan, optional confirmed apply/launch."""
    import sys
    out = out if out is not None else sys.stdout
    err = err if err is not None else sys.stderr
    stdin = stdin if stdin is not None else sys.stdin
    model_path = getattr(args, "model", None)
    dirs = list(getattr(args, "dirs", None) or [])
    prompts = list(getattr(args, "prompt", None) or [])
    prompt_file = list(getattr(args, "prompt_file", None) or [])
    engine_path = getattr(args, "engine_path", None)
    restarts_seen = getattr(args, "restarts_seen", 0) or 0
    active_gib = getattr(args, "active_gib", None)
    bandwidth_gbs = getattr(args, "bandwidth_gbs", None)
    measured_tps = getattr(args, "measured_tps", None)
    acceptance = getattr(args, "acceptance", None)
    draft_cost = getattr(args, "draft_cost", None)
    draft_k = getattr(args, "draft_k", None)
    json_mode = bool(getattr(args, "json", False))
    technical_mode = bool(getattr(args, "technical", False))
    full_mode = bool(getattr(args, "full", False))
    dry_run = bool(getattr(args, "dry_run", False))
    no_prompt = bool(getattr(args, "no_prompt", False))
    no_progress = bool(getattr(args, "no_progress", False))
    yes = bool(getattr(args, "yes", False))
    launch_requested = bool(getattr(args, "launch", False))
    apply_dir = getattr(args, "apply_dir", None) or _default_apply_dir()

    if prompt_file:
        from saint_observer.prompt_cache import read_prompt_file
        for path in prompt_file:
            try:
                prompts.extend(read_prompt_file(path))
            except OSError as exc:
                print("saint-tuner ascend: cannot read %s: %s" % (path, exc), file=err)
                return 2

    bar = AscendProgressBar(
        total=len(PROGRESS_STAGES), stream=out,
        enabled=(not json_mode and not no_progress and _is_tty(out)))
    try:
        plan = run_ascend(
            args, sensor=sensor, model_path=model_path, dirs=dirs,
            engine_path=engine_path, prompts=prompts, restarts_seen=restarts_seen,
            active_gib=active_gib, bandwidth_gbs=bandwidth_gbs,
            measured_tps=measured_tps, acceptance=acceptance,
            draft_cost=draft_cost, draft_k=draft_k,
            progress=(bar if bar.enabled else False))
    finally:
        bar.finish()

    if plan.get("engine_pick") is None:
        plan["engine_pick"] = _fallback_engine_pick(plan, sensor or {"os": plan.get("os", "unknown")})
    if plan.get("launch_plan") is None:
        plan["launch_plan"] = _build_launch_plan(plan, args, engine_path=engine_path)

    try:
        from saint_observer import engine_exec
        lset = engine_exec.platform_launch_set(sensor=sensor, model=model_path)
    except Exception:
        lset = None

    if json_mode:
        plan_out = dict(plan)
        if lset is not None:
            plan_out["runnable_launch_commands"] = lset
        print(json.dumps(plan_out, indent=2), file=out)
    elif technical_mode or full_mode:
        print(render_text(plan, technical=True, full=True) + "\n\n" + render_technical_text(plan), file=out)
        if lset is not None:
            try:
                print(engine_exec.active_engines_prefix_text(), end='', file=out)
            except Exception:
                pass
            print("\n" + engine_exec.render_platform_set_text(lset), file=out)
            if engine_exec.strata_shown_in_launch_set(lset):
                try:
                    ctx = getattr(args, 'context', None) or 131072
                    ctx_default = getattr(args, 'context', None) is None
                    guard = engine_exec.strata_guard_lines(engine_exec.sensor_vram_mib(sensor), ctx, (sensor or {}).get('os') or plan.get('os'), ctx_default, True)
                    if guard:
                        print(guard, end='', file=out)
                except Exception:
                    pass
    else:
        print(render_text(plan), file=out)
        if lset is not None:
            try:
                print(engine_exec.active_engines_prefix_text(), end='', file=out)
            except Exception:
                pass
            print("\n" + engine_exec.render_platform_set_text(lset), file=out)
            if engine_exec.strata_shown_in_launch_set(lset):
                try:
                    ctx = getattr(args, 'context', None) or 131072
                    ctx_default = getattr(args, 'context', None) is None
                    guard = engine_exec.strata_guard_lines(engine_exec.sensor_vram_mib(sensor), ctx, (sensor or {}).get('os') or plan.get('os'), ctx_default, True)
                    if guard:
                        print(guard, end='', file=out)
                except Exception:
                    pass

    if json_mode or dry_run or no_prompt:
        return 0

    os_confirmed = bool(plan.get("os_confirmed"))
    stdin_tty = _is_tty(stdin)

    if yes:
        if not os_confirmed:
            print("No changes applied: Saint could not confirm support on this machine.", file=out)
            return 0
        _write_profile(plan, args, apply_dir, out)
        print("Tier 3 (hardware) stays manual: per-GPU/per-part tweaks are never auto-applied; apply each explicitly with its own rollback command.", file=out)
        if launch_requested and stdin_tty:
            _offer_launch(plan, args, out, engine_path=engine_path, input_fn=input_fn)
        elif launch_requested:
            print("Launch skipped: standard input is not a terminal, so launch needs an interactive y. Command is shown above.", file=out)
        return 0

    if not os_confirmed:
        print("No changes applied: Saint could not confirm support on this machine.", file=out)
        return 0
    if not stdin_tty:
        print("Standard input is not a terminal, so nothing was applied or launched. Run interactively for prompts or --dry-run for a read-only plan.", file=out)
        return 0

    answer = _ask_yes_no("Apply? y/N", out, input_fn=input_fn)
    applied = answer.lower() in ("y", "yes")
    if not applied:
        print("No changes applied.", file=out)
        if launch_requested:
            print("Launch skipped: Apply was refused, so nothing launches even with --launch.", file=out)
        return 0

    if launch_requested:
        _write_profile(plan, args, apply_dir, out)
        _offer_launch(plan, args, out, engine_path=engine_path, input_fn=input_fn)
        print("Opt-in \"changes output\" Tier 2 tweaks stay off in --launch mode; rerun without --launch to review them separately.", file=out)
    else:
        t2_answer = _ask_yes_no(
            "Include opt-in \"changes output\" tweaks? This changes model output. y/N",
            out, input_fn=input_fn)
        if t2_answer.lower() in ("y", "yes"):
            tier2_recs = plan.get("sections", {}).get(TIER_OUTPUT, [])
            extra_flags = _tier2_launcher_flags(tier2_recs)
            _merge_tier2_into_launch(plan, extra_flags)
            _write_profile(plan, args, apply_dir, out, tier2_opt_in=True, tier2_recs=tier2_recs)
            if extra_flags:
                print("Merged approved Tier 2 flags (changes output): %s" % " ".join(extra_flags), file=out)
        else:
            _write_profile(plan, args, apply_dir, out)
        _offer_launch(plan, args, out, engine_path=engine_path, input_fn=input_fn)

    if applied:
        print("Tier 3 (hardware) stays manual: per-GPU/per-part tweaks are never auto-applied; apply each explicitly with its own rollback command.", file=out)
    return 0
