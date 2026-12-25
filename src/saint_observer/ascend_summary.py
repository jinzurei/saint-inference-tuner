"""Dynamic Best of Saint summary, engine pick, and launch plan helpers for ascend.

All functions here are read-only and return plain JSON-serializable data or text.
Stock weights and KV f16 stay the default; rows that alter model output are labeled
"changes output". Launch commands are built as data and never executed here.
"""
import glob
import os
import re
import shlex
import shutil
import subprocess

STOCK_ENGINES_EXCLUDED = ("qwengine", "basalt", "buckwell")

CATALOG_BINARIES = {
    "llama.cpp": ("llama-server",),
    "llama.cpp-crossover": ("llama-server-crossover", "llama-server"),
    "ik_llama.cpp": ("ik_llama", "ik-llama-server"),
    "koboldcpp": ("koboldcpp",),
    "ollama": ("ollama",),
    "lm-studio": ("lm-studio", "lms"),
    "mistral.rs": ("mistralrs", "mistral-server"),
    "mlx": ("mlx_lm.server",),
    "mlx-lm": ("mlx_lm.server",),
    "tensorrt-llm": ("trtllm-serve",),
    "onnxruntime-genai": ("onnxruntime-genai",),
}


def _value(obj, key, default=None):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _safe_which(which, name):
    if not name or which is None:
        return None
    try:
        return which(name)
    except Exception:
        return None


def binary_names_for_engine(engine_name):
    names = []
    try:
        from saint_observer import engines
        spec = engines.by_name(engine_name)
        names.extend(spec.binaries or ())
    except Exception:
        pass
    for name in CATALOG_BINARIES.get(engine_name, ()):
        if name not in names:
            names.append(name)
    if not names and engine_name:
        fallback = str(engine_name).replace(".", "-")
        names.append(fallback)
    return names


def find_engine_binary(engine_name=None, binary_names=None, engine_path=None,
                       os_name=None, which=None):
    """Locate an engine executable on PATH or common local paths, read-only.

    Never runs the binary. Returns the found path string or None.
    """
    which = which or shutil.which
    if engine_path:
        expanded = os.path.expanduser(str(engine_path))
        hit = _safe_which(which, expanded)
        if hit:
            return hit
        if os.path.isfile(expanded):
            return expanded
    names = list(binary_names or binary_names_for_engine(engine_name))
    windows_like = (os_name == "windows") or os.name == "nt"
    for name in names:
        hit = _safe_which(which, name)
        if hit:
            return hit
        if windows_like and not str(name).lower().endswith((".exe", ".cmd", ".bat")):
            hit = _safe_which(which, str(name) + ".exe")
            if hit:
                return hit
    local_dirs = [
        os.path.expanduser("~/.local/bin"),
        "/usr/local/bin",
        "/opt/llama.cpp/build/bin",
        os.path.join(os.getcwd(), "build", "bin"),
    ]
    if os_name in ("macos", None):
        local_dirs.append("/opt/homebrew/bin")
    exts = ("", ".exe") if windows_like else ("",)
    for name in names:
        base = os.path.basename(str(name))
        for directory in local_dirs:
            for ext in exts:
                candidate = os.path.join(directory, base + ext)
                try:
                    if os.path.isfile(candidate):
                        return candidate
                except OSError:
                    continue
    return None


def parse_llama_build_number(version_text):
    """Extract the numeric llama.cpp build number from --version text."""
    m = re.search(r"\bbuild\s+(\d+)", str(version_text or ""), flags=re.IGNORECASE)
    if m:
        return int(m.group(1))
    m = re.search(r"\bb(\d{3,6})\b", str(version_text or ""))
    return int(m.group(1)) if m else None


def read_llama_build_number(binary_path, runner=None, timeout=5):
    """Read a llama-server build number via --version only (never loads a model)."""
    run = runner or subprocess.run
    try:
        proc = run([str(binary_path), "--version"], capture_output=True,
                   text=True, timeout=timeout, check=False)
    except Exception:
        return None
    out = "%s\n%s" % (getattr(proc, "stdout", "") or "",
                      getattr(proc, "stderr", "") or "")
    return parse_llama_build_number(out)


def llama_server_candidates(current_path=None, home=None, which=None, glob_fn=None):
    """Collect candidate llama-server paths from PATH and standard install dirs."""
    home_dir = os.path.expanduser("~") if home is None else str(home)
    which_fn = which or shutil.which
    glob_f = glob_fn or glob.glob
    raw = []
    path_hit = _safe_which(which_fn, "llama-server")
    if path_hit:
        raw.append(path_hit)
    if current_path:
        raw.append(str(current_path))
    raw.append(os.path.join(home_dir, ".local", "bin", "llama-server"))
    raw.extend(sorted(glob_f(os.path.join(
        home_dir, "llama.cpp", "opt", "llama-b*", "llama-server"))))
    raw.extend(sorted(glob_f(os.path.join(
        home_dir, "llama.cpp", "build*", "bin", "llama-server"))))
    seen = []
    for item in raw:
        if not item:
            continue
        path = os.path.abspath(os.path.expanduser(str(item)))
        if path not in seen:
            seen.append(path)
    return seen


def prefer_newest_llama_server(current_path=None, engine_path=None,
                               candidates=None, version_reader=None,
                               home=None, which=None, runner=None):
    """Return (chosen_path, note_or_None), preferring the newest llama.cpp build.

    Explicit engine_path stays top priority and is never probed. Otherwise
    candidates are checked with --version only; the newest known build wins
    when the current/PATH build is older or its build number is unreadable.
    """
    if engine_path:
        return os.path.expanduser(str(engine_path)), None
    reader = version_reader or (
        lambda p: read_llama_build_number(p, runner=runner))
    paths = list(candidates) if candidates is not None else llama_server_candidates(
        current_path=current_path, home=home, which=which)
    uniq = []
    for p in paths:
        if p and p not in uniq:
            uniq.append(p)
    builds = {}
    for p in uniq:
        try:
            exists = os.path.isfile(p)
        except OSError:
            exists = False
        if not exists:
            continue
        try:
            b = reader(p)
        except Exception:
            b = None
        if isinstance(b, int) and not isinstance(b, bool) and b > 0:
            builds[p] = b
    if not builds:
        return current_path, None
    cur_build = builds.get(current_path) if current_path else None
    best_build = max(builds.values())
    if cur_build is not None and cur_build >= best_build:
        return current_path, None
    best_paths = sorted(p for p, b in builds.items() if b == best_build)
    best_path = best_paths[0]
    if cur_build is not None:
        why = "PATH build b%d is older" % cur_build
    else:
        why = "newest installed build and PATH build number was not readable"
    note = ("Chose llama-server build b%d (%s) because %s (--version only, no model loaded)."
            % (best_build, best_path, why))
    return best_path, note


def scan_summary(scan_result, model_auto_selected=False):
    searched_raw = _value(scan_result, "searched", None) or []
    notes_raw = list(_value(scan_result, "notes", None) or [])
    models = _value(scan_result, "models", None)
    searched = []
    missing_mounts = []
    for item in searched_raw:
        path = _value(item, "path")
        if not path:
            continue
        entry = {
            "path": str(path),
            "source": str(_value(item, "source", "") or ""),
            "exists": bool(_value(item, "exists", False)),
        }
        searched.append(entry)
        low = entry["path"].lower().replace("\\", "/")
        if not entry["exists"] and (low == "/mnt/models" or low.startswith("/mnt/")):
            if entry["path"] not in missing_mounts:
                missing_mounts.append(entry["path"])
    notes = [str(n) for n in notes_raw][:40]
    mount_notes = []
    for path in missing_mounts:
        mount_notes.append(
            "Drive/folder %s is missing or unmounted; if your models live there, "
            "mount the drive first, then rerun or pass --model PATH." % path)
    if not mount_notes and scan_result is not None and not os.path.isdir("/mnt/models") \
            and os.path.isdir("/mnt") and os.name == "posix":
        mount_notes.append(
            "/mnt/models is not present or not mounted (a model drive such as "
            "/mnt/models may be unmounted). Mount that drive before scanning, "
            "or pass --dirs DIR to the mounted folder.")
    for note in notes:
        low = note.lower()
        if ("not found" in low or "could not read" in low) and ("/mnt/" in note or "mount" in low):
            if note not in mount_notes:
                mount_notes.append(note)
    return {
        "n_models_seen": len(models) if models is not None else None,
        "searched": searched,
        "notes": notes,
        "mount_notes": mount_notes,
        "model_auto_selected": bool(model_auto_selected),
    }


def model_format_for(model_path, selected_model=None):
    fmt = (selected_model or {}).get("format") if isinstance(selected_model, dict) else None
    if fmt:
        return str(fmt).lower()
    ext = os.path.splitext(str(model_path or ""))[1].lower().lstrip(".")
    return {"gguf": "gguf", "strata": "strata", "basalt": "basalt"}.get(ext, ext or "unknown")


def autofit_summary(plan_data, model_path):
    top = (plan_data.get("active_budget_candidate")
           or plan_data.get("lossless_top") or plan_data.get("top"))
    top_out = None
    if isinstance(top, dict):
        cpu_layers = top.get("cpu_layers") or []
        gpu_layers = top.get("gpu_layers") or []
        top_out = {
            "context": top.get("context"),
            "kv": top.get("kv"),
            "kv_label": top.get("kv_label"),
            "style": top.get("style"),
            "load_mode": top.get("load_mode"),
            "vram_mib": top.get("vram_mib"),
            "ram_gib": top.get("ram_gib"),
            "est_tps": top.get("est_tps"),
            "argv": list(top.get("argv") or []),
            "n_cpu_layers": len(cpu_layers),
            "n_gpu_layers": len(gpu_layers),
            "streamed": bool(top.get("streamed")),
        }
    split_text = plan_data.get("split")
    if top_out is not None and (top_out["n_cpu_layers"] or top_out["n_gpu_layers"]):
        placement = "%d GPU / %d CPU expert layers" % (
            top_out["n_gpu_layers"], top_out["n_cpu_layers"])
        split_text = placement + (", " + str(split_text) if split_text else "")
    return {
        "model_path": model_path,
        "fits": plan_data.get("fits"),
        "split": split_text,
        "cap_gib": plan_data.get("cap_gib"),
        "needed_cap_gib": plan_data.get("needed_cap_gib"),
        "n_fitting": plan_data.get("n_fitting"),
        "n_rejected": len(plan_data.get("rejected") or ()),
        "top": top_out,
        "gpu_layers": top_out["n_gpu_layers"] if top_out else None,
        "cpu_layers": top_out["n_cpu_layers"] if top_out else None,
        "context": top_out["context"] if top_out else None,
        "layer_budget": ({"gpu_layers": top_out["n_gpu_layers"],
                          "cpu_layers": top_out["n_cpu_layers"],
                          "context": top_out["context"]}
                         if top_out else None),
        "stock_lossless_default": not bool(top and top.get("kv_label")),
        "over_limit_message": (plan_data.get("over_limit") or {}).get("message"),
    }


def _catalog_row_map(rows):
    out = {}
    for row in rows or ():
        if isinstance(row, dict) and row.get("name"):
            out[row["name"]] = row
    return out


def _model_name_text(model_path):
    return os.path.basename(str(model_path or "")).lower()


def choose_engine(sensor, machine, model_path, model_format, result):
    """Pick a dynamic stock-default engine from catalog rows and adapter rows."""
    from saint_observer.engines import catalog as engine_catalog

    os_name = (sensor or {}).get("os", "unknown")
    if os_name not in ("linux", "windows", "macos"):
        from saint_observer import oslayer
        return {
            "name": None, "status": "withheld", "installed": False,
            "why": oslayer.UNKNOWN_PHRASE, "pros": "Withholding avoids a bad engine recommendation.",
            "cons": "No launch recommendation on an unknown OS.",
            "technical": oslayer.UNKNOWN_PHRASE, "reason": oslayer.UNKNOWN_PHRASE,
            "changes_output": False, "binary_names": [],
        }

    general = list(result.get("general") or ())
    specialized = list(result.get("specialized") or ())
    catalog_by_name = _catalog_row_map(general + specialized)
    rec = result.get("recommendation") or {}
    adapter_rows = list(rec.get("engine_rows") or ())
    adapter_by_name = {}
    for row in adapter_rows:
        if isinstance(row, dict) and row.get("engine"):
            adapter_by_name[row["engine"]] = row
    choice = result.get("choice") or {}
    choice_engine = choice.get("engine")
    os_blocked = rec.get("os_blocked") or {}
    which = shutil.which

    ordered_names = []
    for row in adapter_rows:
        name = row.get("engine") if isinstance(row, dict) else None
        if name and name not in ordered_names:
            ordered_names.append(name)
    for row in general + specialized:
        name = row.get("name") if isinstance(row, dict) else None
        if name and name not in ordered_names:
            ordered_names.append(name)

    model_low = _model_name_text(model_path)
    model_fmt = str(model_format or "unknown").lower()
    candidates = []
    for idx, name in enumerate(ordered_names):
        crow = catalog_by_name.get(name) or {}
        arow = adapter_by_name.get(name) or {}
        formats = str(crow.get("formats") or ("GGUF" if name == "llama.cpp" else ""))
        formats_low = formats.lower()
        hardware = str(crow.get("hardware") or "")
        hardware_low = hardware.lower()

        if name in ("mlx", "mlx-lm", "mlx-vlm") and os_name != "macos":
            continue
        if name == "prismml-llama.cpp" and "prism" not in model_low and "bonsai" not in model_low:
            continue
        if name == "bitnet.cpp" and "bitnet" not in model_low:
            continue
        support = arow.get("support")
        if support == "no":
            continue

        installed = bool(arow.get("installed"))
        probe_bins = (CATALOG_BINARIES.get(name, ())
                      if not adapter_by_name.get(name) else binary_names_for_engine(name))
        for bname in probe_bins:
            hit = _safe_which(which, bname)
            if hit:
                installed = True
                break

        changes_output = bool(arow.get("changes_output")) or name in STOCK_ENGINES_EXCLUDED
        if name in ("mlx", "mlx-lm") and model_fmt not in ("mlx", "safetensors"):
            changes_output = True

        score = 0.0
        score += 120.0 if installed else 0.0
        if support == "yes":
            score += 35.0
        elif support == "unknown":
            score += 8.0
        else:
            score += 5.0
        mem_verdict = (arow.get("memory_fit") or {}).get("verdict")
        score += {"yes": 20.0, "tight": 12.0, "unknown": 4.0, "no": -20.0}.get(mem_verdict, 0.0)
        score += 25.0 if not changes_output else -60.0
        if model_fmt == "gguf":
            score += 30.0 if "gguf" in formats_low else (10.0 if support == "yes" else -35.0)
        elif model_fmt in ("safetensors", "bin", "pytorch"):
            score += 25.0 if ("safetensors" in formats_low or "awq" in formats_low) else 0.0
        else:
            score += 25.0 if model_fmt and model_fmt in formats_low else 0.0
            if model_fmt in name.lower() or model_fmt in formats_low:
                score += 20.0

        if name in os_blocked:
            score -= 80.0
        if os_name == "macos" and ("metal" in hardware_low or "apple silicon" in hardware_low):
            score += 30.0
        if os_name == "linux" and ("cuda" in hardware_low or "rocm" in hardware_low or "vulkan" in hardware_low):
            score += 5.0
        if name == "llama.cpp":
            score += 6.0
        if choice_engine == name and choice.get("status") != "withheld":
            score += 25.0 if choice.get("status") == "keep current" else 110.0
        score -= idx * 0.01

        try:
            lay = engine_catalog.lay_for(name)
        except Exception:
            lay = {}
        lay = lay if isinstance(lay, dict) else {}
        why = lay.get("why") or crow.get("wins_when") or choice.get("reason") or "Compatible local engine."
        pros = lay.get("pros") or "Uses the local model without an engine download here."
        cons = lay.get("cons") or "Performance depends on this model and GPU; not measured by Saint yet."
        technical = lay.get("technical") or ("adapter support %s, memory fit %s" % (support or "catalog-only", mem_verdict or "unknown"))
        candidates.append({
            "name": name,
            "status": choice.get("status") if choice_engine == name else ("installed" if installed else "not installed"),
            "installed": installed,
            "support": support or "catalog",
            "memory_fit": mem_verdict or "unknown",
            "why": str(why),
            "pros": str(pros),
            "cons": str(cons),
            "technical": str(technical),
            "reason": str(choice.get("reason") if choice_engine == name and choice.get("reason") else (crow.get("wins_when") or why)),
            "wins_when": str(crow.get("wins_when") or ""),
            "hardware": hardware,
            "source": str(crow.get("source") or ""),
            "changes_output": bool(changes_output),
            "binary_names": binary_names_for_engine(name),
            "score": round(score, 3),
        })

    non_output = [c for c in candidates if not c["changes_output"]]
    pool = non_output or candidates
    chosen = None
    if choice_engine and any(c["name"] == choice_engine and not c["changes_output"] for c in pool):
        choice_cand = next(c for c in pool if c["name"] == choice_engine)
        if (choice.get("status") in ("measured candidate", "compatible candidate")
                or choice_cand["installed"] or choice_engine != "llama.cpp"):
            chosen = choice_cand
    if chosen is None and pool:
        chosen = max(pool, key=lambda c: c["score"])
    if chosen is None:
        name = choice_engine or "llama.cpp"
        chosen = {
            "name": name, "status": "advice fallback", "installed": False,
            "support": "unknown", "memory_fit": "unknown",
            "why": "Fallback catalog reference while no adapter row scored above zero.",
            "pros": "Names a concrete engine to investigate without launching it.",
            "cons": "Compatibility and memory fit were not confirmed by the adapter probe.",
            "technical": "no candidate scored positively in choose_engine",
            "reason": choice.get("reason") or "adapter fallback",
            "wins_when": "", "hardware": "", "source": "",
            "changes_output": name in STOCK_ENGINES_EXCLUDED,
            "binary_names": binary_names_for_engine(name), "score": 0,
        }
    chosen.pop("score", None)
    return chosen


def fallback_engine_pick(plan, sensor):
    from saint_observer.engines import catalog as engine_catalog
    os_name = (sensor or {}).get("os", "unknown")
    pseudo = {
        "general": tuple(engine_catalog.GENERAL_ENGINES),
        "specialized": tuple(engine_catalog.SPECIALIZED_ENGINES),
        "choice": {},
        "recommendation": {"engine_rows": [], "os_blocked": {}},
    }
    return choose_engine(
        sensor, plan.get("machine") or {}, plan.get("model_path"),
        model_format_for(plan.get("model_path"), plan.get("model_selected_info")), pseudo)


def os_launch_note(os_name):
    common = (
        "Linux: ELF binary on PATH or an explicit path, optional systemd-run --user memory scope, foreground terminal logs. "
        "Windows: .exe binary and PATH or full path in PowerShell, no systemd-run scope. "
        "macOS: Mach-O/Homebrew binary on PATH, zsh foreground launch and unified memory pressure, no systemd-run scope."
    )
    if os_name == "windows":
        return "Windows: run in PowerShell (or the generated .ps1), check execution policy for local scripts. Runnable macOS and Windows commands are built and unit-tested; live Mac/Windows GPU benchmarks are post-release. " + common
    if os_name == "macos":
        return "macOS: launch from zsh/Terminal (or the generated .sh); unified memory means large RAM use can trigger swap. Runnable macOS and Windows commands are built and unit-tested; live Mac/Windows GPU benchmarks are post-release. " + common
    if os_name != "linux":
        from saint_observer import oslayer
        return oslayer.UNKNOWN_PHRASE
    return common


def _ps_quote(arg):
    return "'" + str(arg).replace("'", "''") + "'"


def format_command(argv, os_name=None):
    if os_name == "windows":
        return "& " + " ".join(_ps_quote(a) for a in argv)
    return shlex.join(str(a) for a in argv)


def install_guidance(engine_name, pick, binary_names):
    install_hint = ""
    try:
        from saint_observer import engines
        install_hint = engines.by_name(engine_name).install_hint or ""
    except Exception:
        pass
    source = (pick or {}).get("source") or ""
    names_txt = ", ".join(binary_names[:4])
    base = install_hint or ("Install %s (%s) from its official release or source build." % (engine_name, names_txt))
    url_part = (" Source: %s." % source) if source else ""
    os_part = (
        " Put the binary on PATH (or in ~/.local/bin on Linux/macOS), or pass --engine-path /full/path. "
        "On Windows download the .exe build and add its folder to PATH; on macOS Apple Silicon use a native arm64 build."
    )
    return base + url_part + os_part


def _fmt_cap_gib(value):
    v = float(value)
    return ("%d" % int(v)) if v == int(v) else ("%.2f" % v).rstrip("0").rstrip(".")


def scoped_argv_for(plan, argv):
    """Wrap a launch argv in systemd-run MemoryMax scope on Linux when a cap is active.

    Windows and macOS keep the plain argv and explain their notes in
    memory_cap_note(plan, cap)."""
    plan = plan or {}
    mem = plan.get("memory_cap") or {}
    cap = mem.get("cap_gib")
    active = bool(cap is not None and float(cap) > 0 and mem.get("active") is not False)
    if plan.get("os") == "linux" and active:
        return ["systemd-run", "--user", "--scope", "-p",
                "MemoryMax=%sG" % _fmt_cap_gib(cap)] + list(argv)
    return list(argv)


def memory_cap_note(plan, cap=None):
    plan = plan or {}
    mem = plan.get("memory_cap") or {}
    if cap is None:
        cap = mem.get("cap_gib")
    active = bool(cap is not None and float(cap) > 0 and mem.get("active") is not False)
    os_name = plan.get("os")
    if not active:
        return "No active memory cap; launch is not wrapped in a MemoryMax scope."
    cap_s = _fmt_cap_gib(cap)
    if os_name == "linux":
        return ("Linux memory cap active: launch wrapper runs under "
                "systemd-run --user --scope -p MemoryMax=%sG so the engine "
                "process is capped at %s GiB RAM." % (cap_s, cap_s))
    if os_name == "windows":
        return ("Windows note: no systemd-run on "
                "Windows; the %s GiB memory cap maps to a Job Object memory "
                "limit in a native wrapper. Runnable macOS and Windows commands are built and unit-tested; live Mac/Windows GPU benchmarks are post-release." % cap_s)
    if os_name == "macos":
        return ("macOS note: no systemd-run on macOS; "
                "the %s GiB memory cap is an advisory budget on unified memory. Runnable macOS and Windows commands are built and unit-tested; live Mac/Windows GPU benchmarks are post-release." % cap_s)
    from saint_observer import oslayer
    return oslayer.UNKNOWN_PHRASE


def apply_tier2_argv(base_argv, extra_flags, os_name=None):
    """Merge approved opt-in flag tokens into a launch argv, replacing flag values."""
    argv = list(base_argv or [])
    extra = list(extra_flags or [])
    i = 0
    while i < len(extra):
        tok = str(extra[i])
        val = None
        if (i + 1 < len(extra) and tok.startswith("-")
                and not str(extra[i + 1]).startswith("-")):
            val = str(extra[i + 1])
            i += 2
        else:
            i += 1
        if val is not None and tok in argv:
            idx = argv.index(tok)
            if idx + 1 < len(argv):
                argv[idx + 1] = val
                continue
        if val is not None and tok in argv:
            continue
        if val is None and tok in argv:
            continue
        argv.append(tok)
        if val is not None:
            argv.append(val)
    return argv


def build_launch_plan(plan, args, engine_path=None, binary_finder=None,
                      llama_selector=None):
    binary_finder = binary_finder or find_engine_binary
    pick = plan.get("engine_pick") or {}
    engine_name = pick.get("name") or "llama.cpp"
    model_path = plan.get("model_path")
    os_name = plan.get("os") or "unknown"
    machine = plan.get("machine") or {}
    ram_mb = machine.get("ram_mb")
    ssd = plan.get("ssd_moe") or {}
    ctxq = plan.get("context_quant") or {}
    af = plan.get("autofit_summary") or {}
    stock_cq = ctxq.get("stock_recommendation") or {}
    context_tokens = (ssd.get("context") if ssd.get("active") else None) \
        or stock_cq.get("context") or getattr(args, "context", None) or 8192

    binary_names = list(pick.get("binary_names") or binary_names_for_engine(engine_name))
    base_binary = binary_names[0] if binary_names else "llama-server"
    command_verified = True
    note = ""

    if engine_name in ("llama.cpp", "llama.cpp-crossover"):
        if ssd.get("active") and ssd.get("launch_argv"):
            base = list(ssd["launch_argv"])
            base[0] = "llama-server-crossover" if engine_name == "llama.cpp-crossover" else base[0]
        elif af.get("top") and af["top"].get("argv"):
            base = ["llama-server", "-m", str(model_path or "<MODEL_PATH>"),
                    "-ngl", "99", "-fa", "on", "--cache-ram", "0", "-np", "1"] + list(af["top"]["argv"])
        else:
            try:
                from saint_observer import engines
                base = list(engines.build_argv(engine_name, str(model_path or "<MODEL_PATH>"), ctx_size=int(context_tokens)))
            except Exception:
                base = [base_binary, "-m", str(model_path or "<MODEL_PATH>"), "-c", str(int(context_tokens))]
                command_verified = False
    else:
        try:
            from saint_observer import engines
            built = engines.build_argv(engine_name, str(model_path or "<MODEL_PATH>"), ctx_size=int(context_tokens))
            if isinstance(built, dict):
                base = list(built.get("argv") or [])
                note = str(built.get("note") or "adapter launch sketch")
            else:
                base = list(built or [])
        except Exception:
            base = []
        if not base:
            base = [base_binary, "--model", str(model_path or "<MODEL_PATH>")]
            command_verified = False
            note = "generic launch argument sketch; verify flags for this engine CLI"

    lookup_names = list(binary_names)
    if not lookup_names and base:
        lookup_names = [os.path.basename(str(base[0]))]
    binary_path = binary_finder(
        engine_name, binary_names=lookup_names, engine_path=engine_path, os_name=os_name)

    argv = list(base)
    kind = "binary"
    if engine_path and binary_path:
        argv[0] = binary_path
    elif binary_path:
        try:
            from saint_observer import engines
            kind = engines.by_name(engine_name).kind
        except Exception:
            kind = "binary"
        if kind != "python" or os.path.basename(str(base[0])) == os.path.basename(str(binary_path)):
            argv[0] = binary_path

    binary_note = None
    if (engine_name == "llama.cpp" and not engine_path
            and os_name in (None, "linux")
            and binary_path is not None and os.path.isfile(str(binary_path))):
        selector = llama_selector or prefer_newest_llama_server
        try:
            chosen_bin, binary_note = selector(binary_path, engine_path=None)
        except Exception:
            chosen_bin, binary_note = binary_path, None
        if (chosen_bin and os.path.isfile(str(chosen_bin))
                and chosen_bin != binary_path):
            binary_path = chosen_bin
            if argv and kind != "python":
                argv[0] = binary_path

    spec_port = 18080
    try:
        from saint_observer import engines
        spec_port = engines.by_name(engine_name).default_port
    except Exception:
        pass

    ready = bool(model_path and os_name in ("linux", "windows", "macos"))
    command = format_command(argv, os_name=os_name)
    mem = plan.get("memory_cap") or {}
    cap_gib = mem.get("cap_gib")
    cap_active = bool(cap_gib is not None and float(cap_gib) > 0
                      and mem.get("active") is not False)
    scoped_argv = scoped_argv_for(plan, argv)
    cap_note = memory_cap_note(plan, cap_gib)
    install_hint = install_guidance(engine_name, pick, binary_names)
    if note:
        command_note = note
    elif not command_verified:
        command_note = "Command flags are a sketch because this engine CLI is not verified in the local adapter."
    else:
        command_note = "Tuned flags come from the stock-weight autofit or SSD streaming plan."
    if binary_note:
        command_note = (command_note + " " + binary_note).strip()

    return {
        "engine": engine_name,
        "model_path": model_path,
        "binary_names": binary_names,
        "binary_path": binary_path,
        "binary_note": binary_note,
        "binary_installed": bool(binary_path),
        "argv": argv,
        "scoped_argv": scoped_argv,
        "capped_argv": scoped_argv,
        "capped_command": format_command(scoped_argv, os_name=os_name),
        "memory_cap_gib": (float(cap_gib) if cap_active else None),
        "memory_cap_active": cap_active,
        "memory_cap_note": cap_note,
        "command": command,
        "powershell_command": "& " + " ".join(_ps_quote(a) for a in argv),
        "context_tokens": context_tokens,
        "port": spec_port,
        "ready": ready,
        "command_verified": bool(command_verified),
        "command_note": command_note,
        "install_hint": install_hint,
        "os_note": os_launch_note(os_name),
        "changes_output": bool(pick.get("changes_output", False)),
        "ram_total_mib": ram_mb,
    }


def _check_by_name(plan, name):
    return next((r for r in plan.get("checks", []) if r.get("name") == name), None)


def _engine_summary_lines(plan):
    pick = plan.get("engine_pick") or {}
    launch = plan.get("launch_plan") or {}
    lines = ["Best local engine:"]
    if not pick.get("name"):
        lines.append("  Top engine: withheld (%s)" % (pick.get("reason") or "no confirmed engine"))
        lines.append("  why it helps: %s" % (pick.get("why") or "Withholding avoids an unsupported recommendation."))
        lines.append("  pros: %s" % (pick.get("pros") or "Avoids guessing on an unconfirmed platform."))
        lines.append("  cons: %s" % (pick.get("cons") or "You must choose an engine manually."))
        return lines
    where = launch.get("binary_path")
    state = ("installed: %s" % where) if where else "binary not found on PATH or known local paths"
    label = ("changes output (not a stock-weight default)" if pick.get("changes_output")
             else "stock weights by default (weights unchanged)")
    lines.append("  Top engine: %s (%s; %s)" % (pick["name"], state, label))
    if pick.get("reason"):
        lines.append("  why this pick: %s" % pick["reason"])
    lines.append("  why it helps: %s" % (pick.get("why") or "Fits this machine and model."))
    lines.append("  pros: %s" % (pick.get("pros") or "Runs locally."))
    lines.append("  cons: %s" % (pick.get("cons") or "Not benchmarked here."))
    return lines


def _placement_summary_lines(plan):
    machine = plan.get("machine") or {}
    cap = plan.get("memory_cap") or {}
    af = plan.get("autofit_summary") or {}
    ssd = plan.get("ssd_moe") or {}
    ctxq = plan.get("context_quant") or {}
    vram_mb = machine.get("vram_mb")
    ram_mb = machine.get("ram_mb")
    vram_txt = ("%.1f GiB" % (float(vram_mb) / 1024.0)) if vram_mb else "unknown"
    ram_txt = ("%.1f GiB" % (float(ram_mb) / 1024.0)) if ram_mb else "unknown"
    cap_gib = cap.get("cap_gib") or af.get("cap_gib")
    cap_txt = ("%.1f GiB" % float(cap_gib)) if cap_gib is not None else "unknown"
    cur_q = ctxq.get("current_quant") or "current quant"
    from saint_observer import share_profile as _sp
    lines = ["Memory and placement (stock weights and f16 KV defaults):"]
    stock_rec = ctxq.get("stock_recommendation") or {}
    ssd_split = ssd.get("split") or {}
    af_top = af.get("top") or {}
    n_cpu_moe = 0
    if ssd.get("active"):
        n_cpu_moe = ssd_split.get("n_cpu_moe") or 0
    if not n_cpu_moe:
        n_cpu_moe = af_top.get("n_cpu_moe") or af.get("n_cpu_moe") or 0
    if not n_cpu_moe:
        n_cpu_moe = stock_rec.get("cpu_layers") or 0
    if n_cpu_moe and int(n_cpu_moe) > 0:
        lines.append("  Placement output note: " + _sp.MOE_PLACEMENT_NOTE)
    lines.append("  Memory cap: %s RAM budget for model weights (VRAM %s, total RAM %s, safe max %s)."
                 % (cap_txt, vram_txt, ram_txt, _fmt_opt_gib(cap.get("safe_max_gib"))))
    if af:
        fit_txt = ("fits (%s candidates)" % af.get("n_fitting")) if af.get("fits") else (
            af.get("over_limit_message") or "no strict fitting layout in the tried set")
        af_ctx = af.get("context")
        af_ctx_txt = (" (context %s)" % af_ctx) if af_ctx is not None else ""
        if not af.get("fits") and ssd.get("active"):
            lines.append("  Autofit split: resident auto-fit does not fit this card "
                         "and memory budget (resident over the limit)%s." % af_ctx_txt)
            lines.append("  Plan instead: big-MoE SSD streaming (active below) is "
                         "the plan for this model and machine; the resident auto-fit "
                         "line above is not a launch command and is not used.")
        else:
            lines.append("  Autofit split: %s%s; %s" % (
                af.get("split") or "layout split unavailable", af_ctx_txt, fit_txt))
        if ssd.get("active"):
            from saint_observer import autofit as _af_mod
            ssd_lbl = (ssd.get("expected_speed_label") or _af_mod.SSD_MOE_SPEED_LABEL)
            lines.append("  Expected decode speed: %s." % ssd_lbl)
        elif af.get("top") and af["top"].get("est_tps") is not None:
            lines.append("  Autofit cost-model estimate: %.2f tok/s (estimated with warm page cache, not measured here); KV %s at context %s."
                         % (af["top"]["est_tps"], af["top"].get("kv"), af["top"].get("context")))
    else:
        af_check = _check_by_name(plan, "autofit")
        lines.append("  Autofit split: unavailable (%s)." % ((af_check or {}).get("reason") or "no model"))

    if ssd.get("active"):
        sp = ssd.get("split") or {}
        mp = ssd.get("mmap") or {}
        trig = ", ".join(ssd.get("triggered_by") or ()) or ("auto" if ssd.get("auto_triggered") else "explicit")
        lines.append("  BIG-MoE SSD STREAMING: ACTIVE (%s)" % trig)
        lines.append("  SSD expert split: %s MoE layers on GPU, --n-cpu-moe %s on CPU; -lm mmap on, about %.2f GiB cached in RAM page cache and %.2f GiB streamed from SSD."
                     % (sp.get("n_gpu_moe_layers", "?"), sp.get("n_cpu_moe", "?"),
                        float(mp.get("ram_cached_expert_gib") or 0.0), float(mp.get("ssd_spill_gib") or 0.0)))
        lines.append("  SSD streaming why it helps: %s" % (ssd.get("why") or "Lets oversized MoE weights run past VRAM+RAM."))
        lines.append("  SSD streaming pros: %s" % (ssd.get("pros") or "Fits huge models on one desktop."))
        lines.append("  SSD streaming cons: %s" % (ssd.get("cons") or "Cold SSD reads can mean low tok/s until page cache warms."))
        try:
            from saint_observer import autofit as _af_sq
            sq_line = _af_sq.smaller_quant_suggestion_line(
                ssd.get("model_path") or plan.get("model_path"),
                current_quant=cur_q,
                nvme_upper_tps=(ssd.get("disk_bounds") or {}).get("nvme_upper_tps"))
            if sq_line:
                lines.append("  " + sq_line)
        except Exception:
            pass

    lines.append("  Context/quant: dynamic context vs quant balance for current quant %s." % cur_q)
    stock = ctxq.get("stock_recommendation")
    if (stock and af.get("top") and af["top"].get("n_gpu_layers") is not None
            and stock.get("context") == af["top"].get("context")):
        from saint_observer import context_quant as _context_quant
        ctxq_view = _context_quant.apply_layer_budget(
            dict(ctxq), af.get("layer_budget") or {
                "gpu_layers": af["top"]["n_gpu_layers"],
                "cpu_layers": af["top"]["n_cpu_layers"],
                "context": af["top"].get("context"),
            })
        stock = (ctxq_view or {}).get("stock_recommendation") or stock
    contexts = ctxq.get("contexts") or ([ctxq.get("recommended_context")] if ctxq.get("recommended_context") else [])
    if stock:
        lines.append("  No-slowdown sweet spot (no slowdown on the fast side, stock weights, KV f16, changes output: no): %s at context %d tokens (%d GPU / %d CPU layers)."
                     % (stock["quant"], stock["context"], stock["gpu_layers"], stock["cpu_layers"]))
    elif contexts:
        lines.append("  No-slowdown sweet spot at stock %s: none of the tried layouts stayed on the fast side; try context %d tokens or a smaller quant (changes output if the quant file changes)."
                     % (cur_q, min(contexts)))
    else:
        lines.append("  No-slowdown sweet spot: unavailable without model KV and weight dimensions.")

    lines.append("Opt-in \"changes output\" levers (kept separate, off by default):")
    best = ctxq.get("recommendation")
    if best and best.get("changes_output"):
        lines.append("  - Weight quant option: %s at context %d changes output relative to your current %s file."
                     % (best["quant"], best["context"], cur_q))
    else:
        lines.append("  - Switching weight quant file (for example Q6_K or IQ4_NL instead of %s) changes output relative to this file." % cur_q)
    lines.append("  - Quantized KV cache (-ctk q8_0 -ctv q8_0) saves KV memory but changes output; stock default stays f16.")
    tier2 = [r["name"] for r in (plan.get("sections", {}).get(2) or ()) if r.get("status") == "ok"]
    if tier2:
        lines.append("  - Tier 2 hints present (%s): all change output; never auto-applied without their own yes."
                     % ", ".join(tier2[:5]))
    return lines


def _fmt_opt_gib(value):
    try:
        return "%.1f GiB" % float(value)
    except (TypeError, ValueError):
        return "unknown"


def render_summary(plan):
    """Crisp machine-specific Ascend Summary for default non-technical runs."""
    from saint_observer import oslayer

    os_name = plan.get("os") or "unknown"
    os_labels = {"linux": "Linux (live, verified by Saint)",
                 "windows": "Windows (runnable commands built and unit-tested; live GPU benchmarks post-release)",
                 "macos": "macOS (runnable commands built and unit-tested; live GPU benchmarks post-release)"}
    lines = [
        "saint-tuner ascend - Ascend Summary (Best of Saint for this machine)",
        "",
        "OS and hardware:",
    ]
    lines.append("  OS: %s" % os_labels.get(os_name, "unknown OS"))
    if plan.get("os_phrase"):
        lines.append("  %s" % plan["os_phrase"])
    if not plan.get("os_confirmed"):
        lines.append("  " + (plan.get("unknown_os_phrase") or oslayer.UNKNOWN_PHRASE))
    else:
        lines.append("  Status note: %s" % (plan.get("simulated_os_note") or "Linux is verified live."))
    machine = plan.get("machine") or {}
    vram_mb = machine.get("vram_mb")
    ram_mb = machine.get("ram_mb")
    vram_txt = ("%.1f GiB" % (float(vram_mb) / 1024.0)) if vram_mb else "unknown"
    ram_txt = ("%.1f GiB" % (float(ram_mb) / 1024.0)) if ram_mb else "unknown"
    lines.append("  GPU: %s | VRAM: %s | RAM: %s" % (machine.get("gpu_name") or "unknown GPU", vram_txt, ram_txt))
    if plan.get("os_confirmed", os_name in ("linux", "windows", "macos")):
        lines.append("  OS differences: Linux uses CUDA/ROCm and separate VRAM + RAM; Windows uses WDDM paging and PowerShell/.exe; macOS uses Apple unified memory and Metal.")
    else:
        lines.append("  OS support comparison: Linux is live-verified; runnable macOS and Windows commands are built and unit-tested, with live GPU benchmarks post-release.")

    lines.append("")
    lines.append("Model:")
    if plan.get("model_path"):
        if plan.get("model_auto_selected"):
            extra = "auto-selected from local models"
        else:
            extra = "from --model"
        size_gib = None
        info = plan.get("model_selected_info") or {}
        if info.get("size_gib") is not None:
            size_gib = info["size_gib"]
        elif info.get("size_bytes"):
            size_gib = info["size_bytes"] / float(1 << 30)
        size_txt = (", %.2f GiB" % float(size_gib)) if size_gib is not None else ""
        fmt = model_format_for(plan.get("model_path"), info)
        lines.append("  Model: %s (%s%s, %s)" % (plan["model_path"], extra, size_txt, fmt))
        sel_check = _check_by_name(plan, "model-selection")
        if sel_check and sel_check.get("technical") and not plan.get("model_auto_selected"):
            lines.append("  Selection note: %s" % sel_check["technical"])
    else:
        lines.append("  " + (plan.get("no_model_message") or plan.get("model_note") or "Pass --model /path/to/model.gguf to run model-aware checks."))
    for note in (plan.get("scan_summary") or {}).get("mount_notes") or ():
        lines.append("  Model drive note: %s" % note)

    lines.append("")
    lines.extend(_engine_summary_lines(plan))
    lines.append("")
    lines.extend(_placement_summary_lines(plan))

    launch = plan.get("launch_plan") or {}
    lines.append("")
    if not plan.get("os_confirmed", os_name in ("linux", "windows", "macos")):
        lines.append("Launch recommendation withheld:")
        lines.append("  " + oslayer.UNKNOWN_PHRASE)
    else:
        lines.append("Ready-to-run command (stock default, printed only until you confirm):")
        if launch.get("command"):
            lines.append("  %s" % launch["command"])
            if not launch.get("ready"):
                lines.append("  Note: replace <MODEL_PATH> / pass --model with a real model and confirm OS support before running.")
        else:
            lines.append("  saint-tuner find-models")
        if launch.get("command_note"):
            lines.append("  Command note: %s" % launch["command_note"])
        lines.append("  Memory cap wrapper: %s" % (launch.get("memory_cap_note") or memory_cap_note(plan)))
        if launch.get("memory_cap_active") and launch.get("capped_command"):
            lines.append("  Capped launch command: %s" % launch["capped_command"])
        lines.append("  Launch OS notes: %s" % launch.get("os_note", os_launch_note(os_name)))

    cold = _check_by_name(plan, "cold-experts")
    roof = _check_by_name(plan, "roofline")
    pcache = _check_by_name(plan, "prompt-cache")
    extras = []
    if cold and cold.get("status") == "ok":
        cd = cold.get("details") or {}
        extras.append("cold experts %s used across %s layers" % (cd.get("n_expert_used"), cd.get("n_moe_layers")))
    if pcache and pcache.get("status") == "ok":
        extras.append("prompt cache guidance --cache-prompt")
    if roof and roof.get("status") == "ok":
        ceiling = (roof.get("details") or {}).get("ceiling")
        if isinstance(ceiling, dict) and ceiling.get("ceiling_tps") is not None:
            extras.append("roofline ceiling about %.1f tok/s (%s, not measured)" % (ceiling["ceiling_tps"], ceiling.get("basis") or "estimate"))
        else:
            extras.append("roofline ceiling %s" % (ceiling or "qualitative"))
    if extras:
        lines.append("  Other checks: " + "; ".join(extras) + ".")

    lines.append("")
    lines.append("Why this plan helps: it combines model, OS and memory probes into one stock-safe setup instead of guessing flags one by one.")
    lines.append("Pros: stock weights and KV f16 by default, stock-weight placement first (greedy output can still vary with --n-cpu-moe), every opt-in change labeled, and rollback copies for applied files.")
    lines.append("Cons: speed and fit figures are estimates until measured on your engine build; SSD streaming and CPU offload can be much slower than pure VRAM.")
    n_ok = plan.get("n_available", 0)
    n_un = plan.get("n_unavailable", 0)
    ready_txt = ("yes (Tier 1 stock profile only; asks first)" if plan.get("os_confirmed")
                 else "no (OS support unconfirmed)")
    lines.append("Readiness: %d checks ok, %d unavailable. Plan ready to apply: %s." % (n_ok, n_un, ready_txt))
    lines.append("Detail: rerun with --technical or --full for every per-check reason, pros, cons and technical value; --dry-run never writes or launches.")
    return "\n".join(lines)
