"""Interactive terminal Custom Build Studio and reproducible build specs.

Pure Python standard library, offline, and stdout-only. Stock weights and f16
KV are the default; every option that can change model tokens is labeled
"changes output". SAINT1 codes omit PC hardware specs, file paths, usernames
and hostnames unless --include-hardware is explicitly enabled.
"""
import hashlib
import json
import math
import os
import re
import sys

from . import ascend, ascend_summary, oslayer, share_profile
from .engines import catalog as engine_catalog

CONTEXT_CHOICES = share_profile.CONTEXT_CHOICES
KV_CHOICES = ("f16", "q8_0", "q4_0")
ENGINE_NAMES = tuple(row["name"] for row in engine_catalog.CATALOG)
STOCK_BADGE = "STOCK: stock weights and f16 KV"
MOE_STOCK_BADGE = STOCK_BADGE + " (greedy output not guaranteed)"
OPT_IN_BADGE = "OPT-IN: changes output"
UNKNOWN_PHRASE = oslayer.UNKNOWN_PHRASE
STUDIO_KIND = "saint-custom-build-spec"
RAM_WORKING_SET_GIB = 2.0
SAFE_OVERHEAD_GIB = share_profile.MOE_COMPUTE_OVERHEAD_GIB


def knot_loading_bar(done, total, label="checking", width=20, unicode_ok=True):
    return ascend.format_celtic_knot_bar(
        done, total, label, width=width, unicode_knot=bool(unicode_ok))


def stream_unicode_ok(stream):
    enc = getattr(stream, "encoding", None)
    if enc is None:
        return True
    return ascend._encoding_supports_unicode(enc)


def _bar_cells(frac, width, unicode_ok):
    width = max(6, int(width))
    f = max(0.0, min(1.0, float(frac)))
    filled = int(round(width * f))
    if unicode_ok:
        return "█" * filled + "░" * (width - filled)
    return "#" * filled + "-" * (width - filled)


def vram_tradeoff_bar(used_gib, total_gib, budget_gib=None, width=24,
                      unicode_ok=True):
    used = max(0.0, float(used_gib))
    total = max(0.0, float(total_gib))
    limit = float(budget_gib) if budget_gib is not None else total
    frac = (used / total) if total > 0 else (1.0 if used > 0 else 0.0)
    over = total > 0 and used > total * 0.95
    tight = (not over) and ((limit > 0 and used > limit) or (total > 0 and used > total * 0.85))
    if total <= 0:
        status = "VRAM unconfirmed"
    elif over:
        status = "OOM HAZARD (used exceeds safe VRAM capacity)"
    elif tight:
        status = "TIGHT (little KV headroom left)"
    else:
        status = "FIT OK"
    cells = _bar_cells(frac, width, unicode_ok)
    return ("VRAM fit bar: [%s] %.2f / %.2f GiB - %s"
            % (cells, used, total, status))


def ram_spill_bar(ram_used_gib, ram_total_gib, page_cache_gib, ssd_spill_gib,
                  ram_budget_gib=None, width=24, unicode_ok=True):
    used = max(0.0, float(ram_used_gib))
    total = max(0.0, float(ram_total_gib))
    budget = (float(ram_budget_gib) if ram_budget_gib is not None
              else max(0.0, total * 0.8))
    frac = (used / total) if total > 0 else 1.0
    if ssd_spill_gib > 0.005:
        status = "SSD SPILL ACTIVE (cold experts exceed RAM page cache)"
    elif budget > 0 and used > budget * 0.95:
        status = "HIGH RAM PRESSURE near memory cap"
    else:
        status = "RAM FIT OK"
    cells = _bar_cells(frac, width, unicode_ok)
    return ("RAM pressure & SSD spill bar: [%s] RAM %.2f / %.2f GiB "
            "(budget %.2f GiB), page cache %.2f GiB, SSD spill %.2f GiB - %s"
            % (cells, used, total, budget, max(0.0, page_cache_gib),
               max(0.0, ssd_spill_gib), status))


def sweet_spot_context(kv_type="f16", kv_budget_gib=3.0):
    fitting = [c for c in CONTEXT_CHOICES
               if share_profile.kv_gib_estimate(c, kv_type, kv_type) <= kv_budget_gib]
    return max(fitting) if fitting else CONTEXT_CHOICES[0]


def context_cliff_graph(current_context, kv_type="f16", vram_total_gib=16.0,
                        kv_budget_gib=None, width=20, unicode_ok=True):
    if kv_budget_gib is None:
        kv_budget_gib = max(0.5, float(vram_total_gib) * 0.20)
    sweet = sweet_spot_context(kv_type, kv_budget_gib)
    need = float(kv_budget_gib)
    lines = [
        "Context-vs-Quant tradeoff / cliff graph (KV %s, KV budget %.2f GiB):"
        % (kv_type, kv_budget_gib)
    ]
    max_kv = max(share_profile.kv_gib_estimate(c, kv_type, kv_type)
                 for c in CONTEXT_CHOICES)
    for ctx in CONTEXT_CHOICES:
        kv = share_profile.kv_gib_estimate(ctx, kv_type, kv_type)
        cells = _bar_cells(kv / max(1e-6, max_kv), width, unicode_ok)
        marks = []
        if ctx == int(current_context):
            marks.append("CURRENT operating point")
        if ctx == sweet:
            marks.append("no-slowdown sweet spot")
        if kv > need:
            marks.append("past cliff: KV pressure")
        suffix = (" < " + "; ".join(marks)) if marks else ""
        lines.append("  %5d |%s| %.2f GiB%s" % (ctx, cells, kv, suffix))
    lines.append("  Current context: %d tokens | no-slowdown sweet spot: %d tokens"
                 % (int(current_context), sweet))
    return lines


def _safe_family_label(text):
    base = os.path.basename(str(text or "model"))
    if base.lower().endswith(".gguf"):
        base = base[:-5]
    clean = re.sub(r"[^A-Za-z0-9_. -]", "-", base).strip(" .-")
    if not clean or not clean[0].isalnum():
        clean = "Model-" + (clean or "custom")
    clean = re.sub(r"\s+", " ", clean)
    return clean[:48]


def _model_info_from_path(path):
    """Read-only GGUF model facts; never raises on unreadable files."""
    path = str(path)
    info = {
        "path": path,
        "filename": os.path.basename(path),
        "label": os.path.basename(path),
        "family": _safe_family_label(path),
        "is_moe": None,
        "model_layers": None,
        "size_gib": None,
        "expert_gib": None,
        "nonexpert_gib": None,
        "quant_label": None,
    }
    try:
        size_bytes = os.path.getsize(path)
        info["size_gib"] = max(0.01, round(size_bytes / float(1 << 30), 2))
    except OSError:
        pass
    if path.lower().endswith(".gguf") and os.path.isfile(path):
        try:
            from . import autofit
            facts = autofit.model_facts_from_gguf(path)
            layers = facts.get("layers") or []
            exp_bytes = sum(float(l.get("expert_bytes") or 0.0) for l in layers)
            gib = float(1 << 30)
            info["size_gib"] = max(0.01, round(
                float(facts.get("file_bytes") or size_bytes or 1) / gib, 2))
            info["quant_label"] = facts.get("quant_label")
            if exp_bytes > 0:
                info["is_moe"] = True
                info["model_layers"] = max(1, len(layers))
                info["expert_gib"] = round(max(0.0005, exp_bytes / gib), 3)
                other = max(0.0, float(facts.get("other_bytes") or 0.0)
                            - float(facts.get("host_table_bytes") or 0.0))
                info["nonexpert_gib"] = round(other / gib, 3)
            else:
                info["is_moe"] = False
                kv_layers = (facts.get("kv") or {}).get("layers")
                info["model_layers"] = int(kv_layers) if kv_layers else 32
        except Exception:
            pass
    if info["is_moe"] is None:
        low = info["label"].lower()
        if "moe" in low or "a3b" in low:
            info["is_moe"] = True
    return info


def scan_models(dirs=None, scan_fn=None):
    """Return sorted local model summaries without raising on scan errors."""
    try:
        if scan_fn is not None:
            raw = scan_fn(dirs)
        else:
            from . import find_models
            raw = find_models.scan(dirs=dirs)
        items = raw.get("models") if isinstance(raw, dict) else getattr(raw, "models", None)
        out = []
        for m in items or ():
            path = m.get("path") if isinstance(m, dict) else getattr(m, "path", None)
            size_b = m.get("size_bytes") if isinstance(m, dict) else getattr(m, "size_bytes", 0)
            label = (m.get("label") if isinstance(m, dict) else getattr(m, "label", "")) or ""
            if path:
                out.append({
                    "path": str(path),
                    "label": label or os.path.basename(str(path)),
                    "size_gib": round(max(0, int(size_b or 0)) / float(1 << 30), 2),
                })
        out.sort(key=lambda d: d["path"])
        return out
    except Exception:
        return []


def os_studio_notes(sensor=None, technical=False):
    if sensor is None:
        try:
            sensor = oslayer.detect()
        except Exception:
            sensor = {"os": "unknown", "features": {}}
    phrase = oslayer.detected_os_phrase(sensor)
    os_name = sensor.get("os") if isinstance(sensor, dict) else "unknown"
    if not technical:
        if os_name in ("linux", "windows", "macos"):
            return [phrase, "OS framing: Linux is live-verified; runnable macOS and Windows commands are built and unit-tested, with live GPU benchmarks post-release."]
        return [phrase]
    lines = list(share_profile.os_share_notes(sensor, technical=True))
    lines.append(
        "OS framing: Linux launches and systemd MemoryMax caps are live-verified; "
        "runnable macOS and Windows commands are built and unit-tested, with live GPU benchmarks post-release.")
    if os_name not in ("linux", "windows", "macos"):
        if UNKNOWN_PHRASE not in lines:
            lines.append(UNKNOWN_PHRASE)
    return lines


def _default_memory_cap_gib(ram_gib):
    total_mib = int(round(max(1.0, float(ram_gib)) * 1024.0))
    try:
        from . import memory_cap
        assessed = memory_cap.assess(total_mib)
        cap = assessed.get("cap_gib") or assessed.get("recommended_gib")
        if cap is not None:
            return float(cap)
    except Exception:
        pass
    try:
        from . import memory_cap
        return float(memory_cap.default_cap_gib(total_mib))
    except Exception:
        return max(4.0, min(13.0, round(float(ram_gib) * 0.65, 1)))


def _default_model_choice(models, dirs=None, scan_fn=None, auto_select_fn=None):
    """Pick studio's default model: ascend auto-select, then first .gguf LLM.

    Never falls back to .safetensors (for example an image LoRA) unless the user
    explicitly passed --model.
    """
    _outer_dirs = dirs
    try:
        if auto_select_fn is not None:
            res = auto_select_fn(dirs=dirs)
            sel = res[0] if isinstance(res, tuple) else res
        else:
            def _scan(dirs=None, hardware=None):
                chosen_dirs = dirs if dirs is not None else _outer_dirs
                if scan_fn is not None:
                    return scan_fn(chosen_dirs)
                from . import find_models
                return find_models.scan(dirs=chosen_dirs or None,
                                        hardware=hardware)
            sel, _scan_result = ascend.auto_select_model(dirs=dirs, scan_fn=_scan)
        if isinstance(sel, dict) and sel.get("path"):
            path = str(sel["path"])
            if not path.lower().endswith(".safetensors"):
                return path
    except Exception:
        pass
    for m in models or ():
        path = m.get("path") if isinstance(m, dict) else None
        if path and str(path).lower().endswith(".gguf"):
            return str(path)
    return None


def _sensor_os_kind(sensor):
    name = sensor.get("os") if isinstance(sensor, dict) else None
    return name if name in ("linux", "windows", "macos") else "unknown"


def format_cap_gib(value):
    v = float(value)
    return str(int(v)) if v == int(v) else ("%.2f" % v).rstrip("0").rstrip(".")


class StudioSession:
    """One editable Studio build plus deterministic estimates and exports."""

    def __init__(self, model=None, model_info=None, is_moe=None,
                 model_layers=None, size_gib=None, expert_gib=None,
                 nonexpert_gib=None, quant_label=None, native_quant=None,
                 context=4096, kv_type="f16", memory_cap_gib=None,
                 gpu_layers=None, cpu_layers=None, engine="llama.cpp",
                 ssd_streaming=False, include_hardware=False, technical=False,
                 local_hw=None, sensor=None, models=None, load_mode=None):
        self.sensor = sensor if sensor is not None else oslayer.detect()
        self.os_name = _sensor_os_kind(self.sensor)
        hw = share_profile.local_hardware_summary(local_hw)
        self.hw = hw
        self.models = list(models or [])
        info = dict(model_info or {})
        if model and not info:
            info = _model_info_from_path(model)
        self.model_path = (model or info.get("path"))
        self.model_filename = info.get("filename") or (
            os.path.basename(self.model_path) if self.model_path else "model.gguf")
        self.model_label = info.get("label") or self.model_filename
        self.family = info.get("family") or _safe_family_label(self.model_label)
        moe = info.get("is_moe") if is_moe is None else bool(is_moe)
        self.is_moe = bool(moe)
        self.model_layers = max(1, int(
            model_layers or info.get("model_layers") or (40 if self.is_moe else 32)))
        default_size = 24.0 if self.is_moe else 12.0
        self.size_gib = round(max(0.01, float(
            size_gib or info.get("size_gib") or default_size)), 2)
        try:
            ctx_int = int(context)
        except (TypeError, ValueError):
            ctx_int = 4096
        self.context = ctx_int if ctx_int in CONTEXT_CHOICES else 4096
        self.kv_type = kv_type if kv_type in KV_CHOICES else "f16"

        self._moe_cpu_user_set = bool(cpu_layers is not None)
        if self.is_moe:
            default_exp = info.get("expert_gib")
            self.expert_gib = round(float(
                default_exp if default_exp is not None
                else self.size_gib * share_profile.MOE_EXPERT_FRACTION), 3)
            default_nonexp = info.get("nonexpert_gib")
            self.nonexpert_gib = round(float(
                default_nonexp if default_nonexp is not None
                else min(2.0, self.size_gib * 0.06)), 3)
            self.cpu_layers = (max(0, min(self.model_layers, int(cpu_layers)))
                               if cpu_layers is not None else 0)
            self.gpu_layers = max(0, self.model_layers - self.cpu_layers)
        else:
            self.expert_gib = 0.0
            self.nonexpert_gib = 0.0
            self.cpu_layers = 0
            self.gpu_layers = max(0, min(self.model_layers, int(
                gpu_layers if gpu_layers is not None
                else self._default_dense_gpu_layers())))

        quant = (quant_label or info.get("quant_label") or "Q4_K_M")
        if quant not in share_profile.QUANT_ALLOWLIST:
            raise ValueError("quant_label %r is not on the allowlist" % quant)
        self.quant_label = quant
        self.native_quant = (native_quant or info.get("quant_label") or "Q4_K_M")
        if self.native_quant not in share_profile.QUANT_ALLOWLIST:
            self.native_quant = "Q4_K_M"
        ram_gib = max(4.0, float(self.hw.get("ram_gib") or 16.0))
        default_cap = _default_memory_cap_gib(ram_gib)
        self.memory_cap_gib = round(max(1.0, min(1024.0, float(
            memory_cap_gib if memory_cap_gib is not None else default_cap))), 2)
        if self.is_moe and not self._moe_cpu_user_set:
            self.cpu_layers = self._default_moe_cpu_layers()
            self.gpu_layers = max(0, self.model_layers - self.cpu_layers)
        default_lm = "mmap" if self.is_moe else "auto"
        self.load_mode = (load_mode if load_mode in share_profile.LOAD_MODES
                          else default_lm)
        self.engine = engine if engine in ENGINE_NAMES else "llama.cpp"
        self.ssd_streaming_opt = bool(ssd_streaming)
        self.include_hardware = bool(include_hardware)
        self.technical = bool(technical)

    def share_engine(self):
        return (self.engine if self.engine in share_profile.ENGINE_ALLOWLIST
                else "llama.cpp")

    def set_model_path(self, path):
        info = _model_info_from_path(path)
        self.apply_model_info(info)
        return info

    def _default_dense_gpu_layers(self):
        """All dense layers on GPU when they fit VRAM; lower only for VRAM fit."""
        ml = max(1, int(self.model_layers))
        vram_total = max(0.0, float(self.hw.get("vram_gib") or 0.0))
        if vram_total <= 0:
            return ml
        kv_gib = share_profile.kv_gib_estimate(
            self.context, self.kv_type, self.kv_type)
        budget = vram_total * 0.95
        overhead = SAFE_OVERHEAD_GIB
        if float(self.size_gib) + kv_gib + overhead <= budget:
            return ml
        avail_weights = max(0.0, budget - kv_gib - overhead)
        per_layer = max(0.01, float(self.size_gib) / float(ml))
        fit_layers = int(avail_weights / per_layer)
        return max(0, min(ml - 1, fit_layers))

    def _default_moe_cpu_layers(self):
        """MoE --n-cpu-moe default from ascend's fit/SSD-streaming math.

        Uses autofit.ssd_moe_plan for this model and machine (VRAM total, RAM
        budget and context) so the default studio split matches the Ascend
        SSD expert split instead of starting in a VRAM OOM hazard. Falls back
        to the legacy heuristic only when planning inputs are unavailable.
        """
        from . import autofit
        vram_gib = float(self.hw.get("vram_gib") or 0.0)
        ram_gib = float(self.hw.get("ram_gib") or 0.0)
        fallback = min(14, max(1, self.model_layers * 2 // 5))
        if vram_gib <= 0 or not self.model_layers:
            return fallback
        gib = float(1 << 30)
        facts = None
        path = self.model_path
        if path and str(path).lower().endswith(".gguf") and os.path.isfile(path):
            try:
                facts = autofit.model_facts_from_gguf(path)
            except Exception:
                facts = None
        if facts is None:
            n = max(1, int(self.model_layers))
            per_layer = float(self.expert_gib) / n * gib
            facts = {
                "name": self.model_label,
                "path": path,
                "file_bytes": float(self.size_gib) * gib,
                "other_bytes": float(self.nonexpert_gib) * gib,
                "host_table_bytes": 0.0,
                "architecture": "",
                "layers": [{"expert_bytes": per_layer} for _ in range(n)],
                "kv": {"layers": n},
            }
        cap_gib = float(self.memory_cap_gib or _default_memory_cap_gib(max(1.0, ram_gib)))
        ram_mib = (ram_gib if ram_gib > 0 else cap_gib) * 1024.0
        try:
            sp = autofit.ssd_moe_plan(
                facts, vram_total_mib=vram_gib * 1024.0, cap_gib=cap_gib,
                total_ram_mib=max(1.0, ram_mib), context=int(self.context))
            ncm = (sp.get("split") or {}).get("n_cpu_moe")
            if isinstance(ncm, int) and not isinstance(ncm, bool):
                return max(0, min(self.model_layers, ncm))
        except Exception:
            pass
        return fallback

    def partial_offload_note(self):
        if not self.is_moe and self.gpu_layers < self.model_layers:
            n_cpu = self.model_layers - self.gpu_layers
            return ("Partial offload: %d of %d layers left on CPU; partial offload "
                    "can change speed and floating point results."
                    % (n_cpu, self.model_layers))
        return None

    def apply_model_info(self, info, is_moe=None):
        self.model_path = info.get("path")
        self.model_filename = info.get("filename") or (
            os.path.basename(str(self.model_path)) if self.model_path else "model.gguf")
        self.model_label = info.get("label") or self.model_filename
        self.family = info.get("family") or _safe_family_label(self.model_label)
        moe = info.get("is_moe") if is_moe is None else bool(is_moe)
        if is_moe is None and moe is None:
            moe = self.is_moe
        self.is_moe = bool(moe)
        self.model_layers = max(1, int(info.get("model_layers") or (
            40 if self.is_moe else 32)))
        self.size_gib = round(max(0.01, float(info.get("size_gib") or self.size_gib)), 2)
        self.native_quant = info.get("quant_label") if info.get("quant_label") in share_profile.QUANT_ALLOWLIST else self.native_quant
        self.quant_label = self.native_quant
        if self.is_moe:
            self.expert_gib = float(info.get("expert_gib") or round(
                self.size_gib * share_profile.MOE_EXPERT_FRACTION, 3))
            self.nonexpert_gib = float(info.get("nonexpert_gib") or round(
                min(2.0, self.size_gib * 0.06), 3))
            self.cpu_layers = self._default_moe_cpu_layers()
            self._moe_cpu_user_set = False
            self.gpu_layers = max(0, self.model_layers - self.cpu_layers)
        else:
            self.expert_gib = 0.0
            self.nonexpert_gib = 0.0
            self.cpu_layers = 0
            self.gpu_layers = self._default_dense_gpu_layers()
        self.load_mode = "mmap" if self.is_moe else (self.load_mode if hasattr(self, "load_mode") else "auto")

    def changes_output(self):
        return (self.kv_type != "f16"
                or self.quant_label != self.native_quant)

    def has_cpu_moe_split(self):
        return bool(self.is_moe and int(self.cpu_layers) > 0)

    def output_badge(self):
        if self.changes_output():
            return OPT_IN_BADGE
        return MOE_STOCK_BADGE if self.has_cpu_moe_split() else STOCK_BADGE

    def profile(self):
        prof = {
            "engine": self.share_engine(),
            "context_length": int(self.context),
            "gpu_layers": int(self.gpu_layers),
            "cpu_layers": int(self.cpu_layers),
            "memory_cap_gib": round(float(self.memory_cap_gib), 2),
            "load_mode": (self.load_mode if self.load_mode in share_profile.LOAD_MODES
                          else ("mmap" if self.is_moe else "auto")),
            "kv_cache_k": self.kv_type,
            "kv_cache_v": self.kv_type,
            "quant_label": self.quant_label,
            "ssd_streaming": bool(self.is_moe and self.ssd_streaming_enabled()),
            "stock_only": not self.changes_output(),
            "opt_in_flags": [],
            "size_gib": max(0.01, round(float(self.size_gib), 2)),
        }
        if self.family:
            try:
                fam = _safe_family_label(self.family)
                prof["model_family"] = fam
            except Exception:
                pass
        if self.model_layers:
            prof["model_layers"] = int(self.model_layers)
        if self.is_moe:
            prof["expert_gib"] = round(float(self.expert_gib), 3)
            prof["nonexpert_gib"] = round(float(self.nonexpert_gib), 3)
        if self.include_hardware:
            os_for_hw = self.os_name if self.os_name in share_profile.OS_NAMES else "linux"
            gpu_clean = re.sub(r"[^A-Za-z0-9_. -]", " ", str(self.hw.get("gpu_name") or "Local GPU"))
            gpu_clean = re.sub(r"\s+", " ", gpu_clean).strip(" .-")[:80]
            if not gpu_clean or not gpu_clean[0].isalnum():
                gpu_clean = "Local GPU"
            prof["hardware"] = {
                "gpu_name": gpu_clean,
                "vram_gib": max(0.0, round(float(self.hw.get("vram_gib") or 0.0), 2)),
                "ram_gib": max(0.1, round(float(self.hw.get("ram_gib") or 1.0), 2)),
                "os_name": os_for_hw,
            }
        return share_profile.validate_profile(prof)

    def flags(self):
        return share_profile.profile_to_flags(self.profile())

    def ssd_streaming_enabled(self):
        if not self.is_moe:
            return False
        if self.ssd_streaming_opt:
            return True
        cpu_exp = self.cpu_expert_gib()
        page_room = max(0.0, min(self.memory_cap_gib, float(self.hw.get("ram_gib") or 0.0)) - RAM_WORKING_SET_GIB)
        if cpu_exp > page_room + 1e-6:
            return True
        return self.size_gib > max(1.0, float(self.hw.get("vram_gib") or 0.0) * 3.0)

    def cpu_expert_gib(self):
        if not self.is_moe or not self.model_layers:
            return 0.0
        cpu_n = max(0, min(self.model_layers, self.cpu_layers))
        return float(self.expert_gib) * (cpu_n / float(self.model_layers))

    def metrics(self):
        prof = self.profile()
        kv_gib = share_profile.kv_gib_estimate(
            self.context, self.kv_type, self.kv_type)
        vram_total = max(0.0, float(self.hw.get("vram_gib") or 0.0))
        ram_total = max(0.0, float(self.hw.get("ram_gib") or 0.0))
        if self.is_moe:
            vram_used = share_profile.moe_vram_need_gib(
                prof, self.model_layers, self.cpu_layers, kv_gib=kv_gib)
            cpu_experts = self.cpu_expert_gib()
            weight_ram = cpu_experts
        else:
            gpu_frac = min(1.0, self.gpu_layers / float(max(1, self.model_layers)))
            weight_gpu = self.size_gib * gpu_frac
            vram_used = round(weight_gpu + kv_gib + SAFE_OVERHEAD_GIB, 2)
            cpu_experts = 0.0
            weight_ram = max(0.0, self.size_gib - weight_gpu)
        ram_budget = self.memory_cap_gib
        page_room = max(0.0, min(ram_budget, ram_total) - RAM_WORKING_SET_GIB)
        page_cache = min(cpu_experts, page_room) if self.is_moe else min(weight_ram * 0.5, page_room)
        ssd_spill = (max(0.0, cpu_experts - page_room) if self.is_moe else
                     max(0.0, weight_ram - max(0.0, ram_total - RAM_WORKING_SET_GIB)))
        ram_used = round(min(ram_total or ram_budget, weight_ram + RAM_WORKING_SET_GIB * 0.5), 2)
        vram_hazard = bool(vram_total > 0 and vram_used > vram_total * 0.95)
        ssd_active = bool(self.is_moe and (
            ssd_spill > 0.005 or self.ssd_streaming_enabled()))
        if ssd_active:
            speed = ("SSD-bound (unmeasured: page-cache misses stream cold experts "
                     "from disk; warm-cache tok/s is not claimed)")
        else:
            speed = ("Resident VRAM/RAM fit (unmeasured tok/s; run a paired benchmark "
                     "before claiming a speed number)")
        sweet = sweet_spot_context(self.kv_type, max(0.5, vram_total * 0.20))
        return {
            "vram_used_gib": round(vram_used, 2),
            "vram_total_gib": round(vram_total, 2),
            "vram_hazard": vram_hazard,
            "kv_gib": round(kv_gib, 3),
            "ram_used_gib": ram_used,
            "ram_total_gib": round(ram_total, 2),
            "ram_budget_gib": round(ram_budget, 2),
            "cpu_expert_gib": round(cpu_experts, 3),
            "page_cache_gib": round(page_cache, 3),
            "ssd_spill_gib": round(ssd_spill, 3),
            "ssd_streaming": ssd_active,
            "sweet_spot_context": sweet,
            "speed_label": speed,
        }

    def launch_argv(self):
        base = ["llama-server", "-m", self.model_filename] + self.flags()
        plan = {
            "os": self.os_name,
            "memory_cap": {"cap_gib": self.memory_cap_gib, "active": True},
        }
        return list(ascend_summary.scoped_argv_for(plan, base))

    def launch_command(self):
        argv = self.launch_argv()
        if self.os_name in ("linux", "windows", "macos"):
            return ascend_summary.format_command(argv, os_name=self.os_name)
        return " ".join(argv)

    def memory_cap_note(self):
        if self.os_name in ("linux", "windows", "macos"):
            return ascend_summary.memory_cap_note(
                {"os": self.os_name, "memory_cap": {"cap_gib": self.memory_cap_gib}},
                self.memory_cap_gib)
        return "Memory cap scope could not be confirmed on this OS. " + UNKNOWN_PHRASE

    def os_framing(self):
        if self.os_name == "linux":
            return ("Linux live-verified for llama.cpp flags and MemoryMax launch scope; "
                    "Runnable macOS and Windows commands are built and unit-tested; live Mac/Windows GPU benchmarks are post-release.")
        if self.os_name in ("windows", "macos"):
            return ("Runnable macOS and Windows commands are built and unit-tested; live Mac/Windows GPU benchmarks are post-release; "
                    "Linux is the live-verified platform.")
        return UNKNOWN_PHRASE

    def export_code(self):
        prof = self.profile()
        hw = None
        if self.include_hardware and "hardware" in prof:
            hw = prof["hardware"]
        return share_profile.encode_profile(
            prof, include_hardware_specs=self.include_hardware, hardware=hw)

    def manifest(self, include_qr=False):
        prof = self.profile()
        code = self.export_code()
        flags = self.flags()
        digest_prof = {k: v for k, v in prof.items() if k != "hardware"}
        digest_payload = json.dumps(
            {"profile": digest_prof, "flags": flags},
            sort_keys=True, separators=(",", ":")).encode("utf-8")
        digest = hashlib.sha256(digest_payload).hexdigest()
        m = self.metrics()
        co = self.changes_output()
        notes = os_studio_notes(self.sensor, technical=self.technical)
        launch_note = ("Run from the model directory or substitute the full model path; "
                       "model filename shown without directory for privacy.")
        partial_note = self.partial_offload_note()
        if self.is_moe:
            why = ("Why it helps: -ngl 99 keeps non-expert layers on GPU and "
                   "offloads %d MoE expert layers to RAM." % self.cpu_layers)
        else:
            ngl_val = flags[flags.index("-ngl") + 1] if "-ngl" in flags else str(self.gpu_layers)
            why = ("Why it helps: -ngl %s puts all %d dense blocks plus the output layer on GPU so decode stays on the GPU."
                   % (ngl_val, self.model_layers) if not partial_note else
                   "Why it helps: -ngl %s fits GPU memory. %s" % (ngl_val, partial_note))
        pros = [
            "Deterministic SHA-256 spec digest and checksummed offline SAINT1 code.",
            ("Stock weights and f16 KV preserve stock output defaults."
             if not co else "Opt-in memory tradeoff fits larger context with smaller KV."),
        ]
        cons = [
            "Estimates are planning math, not measured tokens per second.",
            "Every option labeled changes output requires explicit opt-in.",
        ]
        if m["ssd_streaming"]:
            cons.append("SSD-bound streaming makes decode depend on disk latency and page-cache hits.")
        if partial_note:
            cons.append(partial_note)
        payload = {
            "schema_version": 1,
            "kind": STUDIO_KIND,
            "engine": self.engine,
            "model_label": self.model_filename,
            "profile": prof,
            "flags": flags,
            "is_moe": self.is_moe,
            "changes_output": co,
            "stock_only": not co,
            "output_badge": self.output_badge(),
            "output_status": ("changes output" if co else
                              ("stock weights and f16 KV (greedy output not guaranteed with CPU offload)"
                               if self.has_cpu_moe_split() else "stock weights and f16 KV")),
            "placement_output_note": (share_profile.MOE_PLACEMENT_NOTE if self.has_cpu_moe_split() else None),
            "memory_cap_gib": float(self.memory_cap_gib),
            "launch_argv": self.launch_argv(),
            "launch_command": self.launch_command(),
            "capped_launch_command": self.launch_command(),
            "launch_model_note": launch_note,
            "memory_cap_note": self.memory_cap_note(),
            "code": code,
            "spec_sha256": digest,
            "digest_algorithm": "sha256",
            "include_hardware": self.include_hardware,
            "privacy_note": ("Hardware summary included by explicit opt-in; never paths, usernames or hostnames."
                             if self.include_hardware else
                             "Privacy-first: SAINT1 code omits PC hardware specs, file paths, usernames and hostnames."),
            "metrics": m,
            "why_it_helps": why,
            "pros": pros,
            "cons": cons,
            "os": {
                "name": self.os_name,
                "framing": self.os_framing(),
                "simulated": self.os_name != "linux",
                "recommend_launch": self.os_name != "unknown",
                "notes": notes,
            },
            "os_notes": notes,
            "notes": notes,
        }
        if self.include_hardware and "hardware" in prof:
            payload["hardware"] = prof["hardware"]
        if include_qr:
            payload["qr_terminal"] = share_profile.qr_terminal(code, ecc="L")
        return payload

    def render(self, unicode_ok=True, technical=None, qr=False):
        technical = self.technical if technical is None else bool(technical)
        m = self.metrics()
        flags = self.flags()
        ngl_val = flags[flags.index("-ngl") + 1] if "-ngl" in flags else str(self.gpu_layers)
        partial_note = self.partial_offload_note()
        model_kind = ("MoE (%d layers)" % self.model_layers) if self.is_moe else ("dense (%d layers)" % self.model_layers)
        lines = [
            "Saint Custom Build Studio - Terminal Build Lab",
            "Model: %s | %s | weight quant %s%s" % (
                self.model_label, model_kind, self.quant_label,
                " (changes output)" if self.quant_label != self.native_quant else " (stock quant)"),
            "Output badge: " + self.output_badge(),
            "Knobs: context %d | KV %s | MemoryMax %.2f GiB | %s | engine %s" % (
                self.context, self.kv_type, self.memory_cap_gib,
                ("--n-cpu-moe %d, -ngl 99" % self.cpu_layers) if self.is_moe
                else (("-ngl %s dense GPU layers" % ngl_val) if partial_note
                      else ("-ngl %s (all %d dense blocks plus output layer)" % (ngl_val, self.model_layers))),
                self.engine),
            vram_tradeoff_bar(m["vram_used_gib"], m["vram_total_gib"],
                              unicode_ok=unicode_ok),
        ]
        lines.extend(ram_spill_bar(
            m["ram_used_gib"], m["ram_total_gib"], m["page_cache_gib"],
            m["ssd_spill_gib"], ram_budget_gib=m["ram_budget_gib"],
            unicode_ok=unicode_ok).splitlines())
        lines.append("RAM spill detail: RAM budget %.2f GiB vs page cache %.2f GiB vs SSD spill %.2f GiB."
                     % (m["ram_budget_gib"], m["page_cache_gib"], m["ssd_spill_gib"]))
        lines.extend(context_cliff_graph(
            self.context, self.kv_type, m["vram_total_gib"],
            unicode_ok=unicode_ok))
        lines.append("Speed: " + m["speed_label"])
        if self.is_moe:
            lines.append("Why it helps: -ngl 99 keeps all non-expert layers on GPU while --n-cpu-moe %d moves only expert weights to host RAM, protecting KV VRAM headroom." % self.cpu_layers)
            if self.has_cpu_moe_split():
                lines.append("Output note: " + share_profile.MOE_PLACEMENT_NOTE)
        elif partial_note:
            lines.append("Why it helps: -ngl %s places dense layers that fit on GPU." % ngl_val)
            lines.append(partial_note)
        else:
            lines.append("Why it helps: -ngl %s puts all %d dense blocks plus the output layer on GPU so layer offload is explicit and predictable." % (ngl_val, self.model_layers))
        pros = [
            "Offline checksummed SAINT1 export and exact allowlisted flags.",
            ("Stock weights and f16 KV stay unchanged (MoE CPU placement can still change greedy output)."
             if (self.has_cpu_moe_split() and not self.changes_output()) else
             ("Stock weights and f16 KV default to stock-preserving precision."
              if not self.changes_output() else "Smaller KV or alternate quant trades memory for context capacity.")),
        ]
        cons = ["Estimates are planning math, never a measured tok/s guarantee."]
        if m["ssd_streaming"]:
            cons.append("SSD spill streams cold experts from disk, so decode speed can drop sharply.")
        if partial_note:
            cons.append(partial_note)
        if self.changes_output():
            cons.append("Active KV or quant setting changes output; confirm separately before applying.")
        lines.append("Pros: " + "; ".join(pros))
        lines.append("Cons: " + "; ".join(cons))
        lines.append("Exact flags: " + " ".join(self.flags()))
        lines.append("Copy-ready launch command: " + self.launch_command())
        lines.append(self.memory_cap_note())
        lines.append("Launch model note: run from the model directory or replace %s with your local path." % self.model_filename)
        if self.is_moe and self.gpu_layers < 0:
            lines.append("Layer split warning: invalid GPU layer count.")
        code = self.export_code()
        lines.append("SAINT1 code (offline, checksummed): " + code)
        lines.append("Privacy: " + ("hardware summary included by explicit opt-in (never paths, usernames or hostnames)."
                                   if self.include_hardware else
                                   "no PC hardware specs, file paths, usernames or hostnames in the SAINT1 code."))
        if qr:
            lines.append("Terminal QR:")
            lines.append(share_profile.qr_terminal(code, ecc="L"))
        if technical:
            lines.append("Technical detail (canonical profile + flags):")
            lines.append(json.dumps({"profile": dict(self.profile()),
                                     "flags": self.flags(),
                                     "metrics": m}, sort_keys=True))
        lines.extend(os_studio_notes(self.sensor, technical=technical))
        return "\n".join(lines)


def controls_text():
    return "\n".join([
        "Studio controls (single key or number; optional value inline, e.g. 'c 8192'):",
        "  1 / m : model selection (local scanned list or path)",
        "  2 / r : MemoryMax memory cap in GiB",
        "  3 / c : context length (2048, 4096, 8192, 16384, 32768, 65536)",
        "  4 / k : KV cache f16 (stock) or q8_0 / q4_0 (changes output)",
        "  5 / g : GPU/CPU layer split (MoE --n-cpu-moe N with -ngl 99; dense -ngl N partial or -ngl 99 full including output layer)",
        "  6 / e : engine from the 44-engine catalog (compare engines)",
        "  7 / t : toggle technical detail",
        "  8 / p : toggle hardware specs in export (opt-in)",
        "  9 / o : print SAINT1 code and terminal QR",
        "  w     : weight quant label (alternate quant changes output)",
        "  10 / q: finish and print export summary",
    ])


def _relative_or_value(raw, current):
    s = str(raw).strip()
    if s.startswith("+") or s.startswith("-"):
        return current + float(s)
    return float(s)


def _apply_command(session, key, arg, reader, out):
    """Apply one interactive command. Returns 'quit' or 'redraw' or 'stay'."""
    key = (key or "").strip().lower()
    mapping = {
        "1": "model", "m": "model",
        "2": "cap", "r": "cap", "memory": "cap",
        "3": "ctx", "c": "ctx", "context": "ctx",
        "4": "kv", "k": "kv",
        "5": "split", "g": "split", "layers": "split",
        "6": "engine", "e": "engine",
        "7": "tech", "t": "tech",
        "8": "hw", "p": "hw",
        "9": "export", "o": "export",
        "10": "quit", "q": "quit", "quit": "quit", "exit": "quit",
        "w": "quant", "quant": "quant",
    }
    cmd = mapping.get(key, key)

    def get_arg(prompt_text):
        if arg and str(arg).strip():
            return str(arg).strip()
        out.write(prompt_text)
        try:
            out.flush()
        except Exception:
            pass
        line = reader()
        if not line:
            return None
        return line.strip()

    try:
        if cmd == "quit":
            return "quit"
        if cmd == "tech":
            session.technical = not session.technical
            out.write("Technical detail: %s\n" % ("on" if session.technical else "off"))
            return "redraw"
        if cmd == "hw":
            session.include_hardware = not session.include_hardware
            out.write("Hardware specs in export: %s (changes exported privacy scope, never changes output)\n"
                      % ("included (opt-in)" if session.include_hardware else "omitted (privacy default)"))
            return "redraw"
        if cmd == "export":
            code = session.export_code()
            out.write("SAINT1 export: %s\n" % code)
            out.write(share_profile.qr_terminal(code, ecc="L") + "\n")
            return "stay"
        if cmd == "model":
            models = session.models
            if not arg:
                out.write("Local scanned models:\n")
                for idx, item in enumerate(models[:20], 1):
                    out.write("  %d. %s\n" % (idx, item.get("label") or item.get("path")))
                raw = get_arg("Model number or GGUF path (blank cancels): ")
            else:
                raw = str(arg).strip()
            if not raw:
                return "stay"
            if raw.isdigit() and 1 <= int(raw) <= len(models):
                chosen = models[int(raw) - 1]["path"]
                session.set_model_path(chosen)
            else:
                session.set_model_path(raw)
            return "redraw"
        if cmd == "cap":
            raw = get_arg("New MemoryMax cap in GiB (or +N / -N): ")
            if raw is None:
                return "stay"
            val = _relative_or_value(raw, session.memory_cap_gib)
            session.memory_cap_gib = round(max(1.0, min(1024.0, val)), 2)
            return "redraw"
        if cmd == "ctx":
            raw = arg or ""
            if not raw:
                out.write("Context choices: %s (blank cycles): "
                          % ", ".join(str(c) for c in CONTEXT_CHOICES))
                try:
                    out.flush()
                except Exception:
                    pass
                line = reader()
                raw = (line or "").strip()
            if not raw:
                idx = CONTEXT_CHOICES.index(session.context)
                session.context = CONTEXT_CHOICES[(idx + 1) % len(CONTEXT_CHOICES)]
            else:
                val = int(float(raw))
                if val not in CONTEXT_CHOICES:
                    raise ValueError("context must be one of %s" % (list(CONTEXT_CHOICES),))
                session.context = val
            return "redraw"
        if cmd == "kv":
            raw = arg
            if not raw:
                out.write("KV choices f16 (stock), q8_0 (changes output), q4_0 (changes output) [f16/q8_0/q4_0]: ")
                try:
                    out.flush()
                except Exception:
                    pass
                raw = (reader() or "").strip()
            if not raw:
                idx = KV_CHOICES.index(session.kv_type)
                session.kv_type = KV_CHOICES[(idx + 1) % len(KV_CHOICES)]
            else:
                if raw not in KV_CHOICES:
                    raise ValueError("KV cache must be one of f16, q8_0, q4_0")
                session.kv_type = raw
            if session.kv_type != "f16":
                out.write("KV cache %s is opt-in: changes output.\n" % session.kv_type)
            return "redraw"
        if cmd == "split":
            raw = get_arg(
                ("MoE expert layers on CPU for --n-cpu-moe (0..%d): " % session.model_layers)
                if session.is_moe else
                ("Dense GPU layer count for -ngl (0..%d, %d for full including output layer): " % (session.model_layers, session.model_layers)))
            if raw is None:
                return "stay"
            if session.is_moe:
                val = int(_relative_or_value(raw, session.cpu_layers))
                session.cpu_layers = max(0, min(session.model_layers, val))
                session.gpu_layers = max(0, session.model_layers - session.cpu_layers)
            else:
                val = int(_relative_or_value(raw, session.gpu_layers))
                session.gpu_layers = max(0, min(session.model_layers, val))
                session.cpu_layers = 0
            return "redraw"
        if cmd == "engine":
            if not arg:
                out.write("Engine catalog (%d engines):\n" % len(ENGINE_NAMES))
                for idx, name in enumerate(ENGINE_NAMES, 1):
                    out.write("  %2d. %s\n" % (idx, name))
                raw = get_arg("Engine number or name: ")
            else:
                raw = str(arg).strip()
            if not raw:
                return "stay"
            if raw.isdigit() and 1 <= int(raw) <= len(ENGINE_NAMES):
                session.engine = ENGINE_NAMES[int(raw) - 1]
            elif raw in ENGINE_NAMES:
                session.engine = raw
            else:
                raise ValueError("engine must be one of the %d catalog names" % len(ENGINE_NAMES))
            if session.engine not in share_profile.ENGINE_ALLOWLIST:
                out.write("Note: %s selected for engine comparison; SAINT1 share code uses allowlisted llama.cpp flags.\n" % session.engine)
            return "redraw"
        if cmd == "quant":
            raw = get_arg("Weight quant label (allowlisted GGUF token): ")
            if not raw:
                return "stay"
            if raw not in share_profile.QUANT_ALLOWLIST:
                raise ValueError("quant label is not on the allowlist")
            session.quant_label = raw
            if session.quant_label != session.native_quant:
                out.write("Alternate weight quant %s is opt-in: changes output.\n" % raw)
            return "redraw"
    except (ValueError, TypeError, share_profile.ShareProfileError) as exc:
        out.write("Knob not applied (%s). Values unchanged or clamped safely.\n" % exc)
        return "stay"
    out.write("Unknown control %r. Type a number 1-10 or key from the control list.\n" % key)
    return "stay"


def cmd_studio(args, out=None, err=None, stdin=None, local_hw=None, sensor=None,
               is_tty=None, scan_fn=None):
    """CLI entry point for `saint studio`."""
    out = out if out is not None else sys.stdout
    err = err if err is not None else sys.stderr
    stdin = stdin if stdin is not None else sys.stdin
    if sensor is None:
        sensor = oslayer.detect()

    json_mode = bool(getattr(args, "json", False) or getattr(args, "export_spec", False))
    summary_mode = bool(getattr(args, "summary", False))
    include_qr = bool(getattr(args, "qr", False))
    include_hw = bool(getattr(args, "include_hardware", False))
    technical = bool(getattr(args, "technical", False))

    model_arg = getattr(args, "model", None)
    dirs = getattr(args, "dirs", None)
    no_scan = bool(getattr(args, "no_scan", False))
    models = []
    if not no_scan and (model_arg is None or getattr(args, "scan_models", False)):
        models = scan_models(dirs=dirs, scan_fn=scan_fn)
    elif model_arg and not no_scan and getattr(args, "interactive_scan", False):
        models = scan_models(dirs=dirs, scan_fn=scan_fn)

    if model_arg:
        chosen_path = model_arg
    elif models:
        chosen_path = _default_model_choice(
            models, dirs=dirs, scan_fn=scan_fn,
            auto_select_fn=getattr(args, "auto_select_fn", None))
    else:
        chosen_path = None
    model_info = _model_info_from_path(chosen_path) if chosen_path else None
    if chosen_path and not any(m.get("path") == chosen_path for m in models):
        models.insert(0, {"path": chosen_path,
                          "label": os.path.basename(chosen_path), "size_gib": 0.0})

    hw = share_profile.local_hardware_summary(local_hw)
    if getattr(args, "vram_gib", None) is not None:
        hw["vram_gib"] = float(args.vram_gib)
    if getattr(args, "ram_gib", None) is not None:
        hw["ram_gib"] = float(args.ram_gib)
    os_kind = _sensor_os_kind(sensor)
    if local_hw and local_hw.get("os_name") and not isinstance(sensor, dict):
        os_kind = local_hw["os_name"]

    context_arg = getattr(args, "context", None)
    engine_arg = getattr(args, "engine", None) or "llama.cpp"
    moe_flag = getattr(args, "moe", None)

    try:
        session = StudioSession(
            model=chosen_path, model_info=model_info, is_moe=moe_flag,
            context=(context_arg if context_arg is not None else 4096),
            kv_type=(getattr(args, "kv_type", None) or "f16"),
            memory_cap_gib=getattr(args, "memory_cap_gib", None),
            gpu_layers=getattr(args, "gpu_layers", None),
            cpu_layers=getattr(args, "cpu_layers", None),
            quant_label=getattr(args, "quant_label", None),
            engine=engine_arg, ssd_streaming=bool(getattr(args, "ssd_streaming", False)),
            include_hardware=include_hw, technical=technical,
            local_hw=hw, sensor=sensor, models=models,
            load_mode=getattr(args, "load_mode", None))
        session.hw = hw
        session.os_name = os_kind
        # Re-validate profile and export early so invalid flags fail cleanly.
        session.manifest(include_qr=False)
    except (ValueError, share_profile.ShareProfileError) as exc:
        notes = os_studio_notes(sensor, technical=technical)
        if json_mode:
            print(json.dumps({"ok": False, "error": str(exc), "os_notes": notes},
                             indent=2, sort_keys=True), file=out)
        else:
            print("error: %s" % exc, file=err)
            print("\n".join(notes), file=err)
        return 2

    uni = stream_unicode_ok(out)
    if json_mode:
        try:
            manifest = session.manifest(include_qr=include_qr)
            manifest["ok"] = True
            print(json.dumps(manifest, indent=2, sort_keys=True), file=out)
            return 0
        except (ValueError, share_profile.ShareProfileError) as exc:
            print(json.dumps({"ok": False, "error": str(exc)}, sort_keys=True), file=out)
            return 2

    if summary_mode:
        try:
            text = session.render(unicode_ok=uni, technical=technical, qr=include_qr)
        except share_profile.ShareProfileError as exc:
            print("error: %s" % exc, file=err)
            print("\n".join(os_studio_notes(sensor, technical=technical)), file=err)
            return 2
        print(text, file=out)
        try:
            from . import engine_exec
            canon = engine_exec.canonical_engine_name(engine_arg)
            if canon is not None:
                launch = engine_exec.build_launch(canon, model=chosen_path, sensor=sensor)
                print(engine_exec.render_launch_text(
                    launch, heading="Runnable launch command"), file=out)
        except Exception:
            pass
        try:
            from . import engine_exec
            print(engine_exec.active_engines_prefix_text(), end='', file=out)
        except Exception:
            pass
        try:
            from . import engine_exec
            canon = engine_exec.canonical_engine_name(engine_arg)
            if canon == 'strata':
                if getattr(args, 'context', None) is not None:
                    ctx = getattr(args, 'context')
                    ctx_default = False
                else:
                    ctx = 131072
                    ctx_default = True
                guard = engine_exec.strata_guard_lines(engine_exec.sensor_vram_mib(sensor), ctx, getattr(session, 'os_name', None) or (sensor or {}).get('os'), ctx_default, True)
                if guard:
                    print(guard, end='', file=out)
        except Exception:
            pass
        return 0

    interactive_tty = (bool(is_tty) if is_tty is not None
                       else (bool(getattr(stdin, "isatty", lambda: False)())
                             and bool(getattr(out, "isatty", lambda: False)())))
    if interactive_tty:
        print(knot_loading_bar(2, 3, "Studio model and knob defaults ready",
                               width=16, unicode_ok=uni), file=out)
        print(knot_loading_bar(3, 3, "Studio tradeoff model ready",
                               width=16, unicode_ok=uni), file=out)

    print(session.render(unicode_ok=uni, technical=technical, qr=include_qr), file=out)
    print(controls_text(), file=out)
    while True:
        out.write("Studio choice [1-10 or key]: ")
        try:
            out.flush()
        except Exception:
            pass
        line = stdin.readline()
        if not line:
            out.write("\nEnd of input: Studio session closed without applying anything.\n")
            break
        parts = line.strip().split(None, 1)
        if not parts:
            continue
        key = parts[0]
        arg = parts[1] if len(parts) > 1 else ""
        action = _apply_command(session, key, arg, stdin.readline, out)
        if action == "quit":
            out.write("Final SAINT1 export: %s\n" % session.export_code())
            out.write("Copy-ready launch command: %s\n" % session.launch_command())
            out.write("Output badge: %s\n" % session.output_badge())
            break
        if action == "redraw":
            try:
                out.write("\n" + session.render(
                    unicode_ok=uni, technical=session.technical) + "\n")
            except share_profile.ShareProfileError as exc:
                out.write("Redraw skipped (%s); previous valid settings retained.\n" % exc)
        elif action == "stay" and key.lower() not in ("o", "9", "export"):
            out.write("\nCurrent view:\n")
            out.write("\n".join(session.render(
                unicode_ok=uni, technical=session.technical).splitlines()[:8]) + "\n")
    return 0
