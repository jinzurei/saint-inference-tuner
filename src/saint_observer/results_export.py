"""Saint opt-in shared results export (checklist item 34).

Turns ONE local measurement JSON into a sanitized, reproducible benchmark
bundle (JSON or Markdown) that the user can choose to share.

Strictly opt-in: it only runs when the user types the command, it NEVER
uploads anything (no network code at all), it never overwrites a file, and
it leaks no secrets, hostnames, user names or filesystem paths.
"""

import json
import math
import os
import re

SCHEMA_VERSION = 1

RESULTS_EXPORT_LAY = {
    "what": "writes a small shareable file with your speed numbers and setup",
    "pros": "lets others compare on equal terms, reproducible because it records the flags, the model checksum and whether the output was identical",
    "cons": "it reveals your hardware model and settings, so read it before sharing, and numbers from different setups are not directly comparable",
    "who": "people who want to post or compare Saint results",
}

SIMULATED_NOTE = ("Windows and macOS notes are simulated only, not tested on a "
                  "real machine.")

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

_SECRET_FLAGS = frozenset({
    "--api-key", "--api-key-file", "--hf-token", "-hft", "--token",
    "--password", "--host", "--log-file", "--path", "-m", "--model",
    "--model-draft", "-md", "--slot-save-path",
})

_PATH_FLAGS = frozenset({"--log-file", "--path", "--slot-save-path"})
_HOST_FLAGS = frozenset({"--host"})

# Regex patterns for leak detection / redaction
_RE_HOME = re.compile(r"/home/[^\s/]+")
_RE_USERS = re.compile(r"/Users/[^\s/]+")
_RE_WIN_USERS = re.compile(r"[A-Z]:\\Users\\[^\s\\]+", re.IGNORECASE)
_RE_ABS_PATH = re.compile(r"(?:/[^\s]+|[A-Z]:\\[^\s]+)", re.IGNORECASE)
_RE_IPV4 = re.compile(r"\b(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})\b")
_RE_MAC = re.compile(r"\b([0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}\b")
_RE_BEARER = re.compile(r"Bearer\s+\S+", re.IGNORECASE)
_RE_HOSTNAME = re.compile(r"\b([A-Za-z0-9][-A-Za-z0-9]*\.(?:local|lan))\b", re.IGNORECASE)
_RE_EMAIL = re.compile(r"\b([A-Za-z0-9_.+-]+@[A-Za-z0-9-]+\.[A-Za-z]{2,})\b")
_RE_LONG_TOKEN = re.compile(r"\b([A-Za-z0-9_-]{32,})\b")
_RE_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_RE_HEX32 = re.compile(r"^[0-9a-f]{32}$")


def _is_pure_hex(token):
    """Return True if token is purely lowercase hex of length 32 or 64."""
    if len(token) == 64 and _RE_HEX64.match(token):
        return True
    if len(token) == 32 and _RE_HEX32.match(token):
        return True
    return False


def _is_ipv4_loopback(ip):
    return ip == "127.0.0.1"


def _validate_number(value, field_name):
    """Validate that value is a finite, non-negative number (not bool)."""
    if isinstance(value, bool):
        raise ValueError(f"{field_name}: got bool, expected a finite non-negative number")
    if not isinstance(value, (int, float)):
        raise ValueError(f"{field_name}: got {type(value).__name__}, expected a number")
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            raise ValueError(f"{field_name}: got {value}, expected a finite number")
    if value < 0:
        raise ValueError(f"{field_name}: got {value}, expected non-negative")
    return value


def _validate_hex(value, length, field_name):
    """Return lowercase hex string of given length, or None if invalid."""
    if not isinstance(value, str):
        return None
    v = value.lower()
    if len(v) != length:
        return None
    if not re.match(r"^[0-9a-f]+$", v):
        return None
    return v


def _basename(path):
    """Extract base name from a path string."""
    if not isinstance(path, str):
        return str(path) if path is not None else None
    # Handle both forward and backslash separators
    p = path.replace("\\", "/")
    parts = p.rsplit("/", 1)
    return parts[-1] if parts else path


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def redact_text(text, private=()):
    """Replace sensitive patterns in text with placeholders.

    Returns (clean_text, n_redactions).
    """
    if not isinstance(text, str):
        text = str(text)

    count = 0

    # 1) Private strings (case-insensitive, skip empties)
    for priv in private:
        if not priv or not isinstance(priv, str):
            continue
        # Case-insensitive replacement
        pattern = re.compile(re.escape(priv), re.IGNORECASE)
        new_text, n = pattern.subn("<redacted>", text)
        if n > 0:
            text = new_text
            count += n

    # 2) Home directories /home/NAME, /Users/NAME, C:\Users\NAME
    for pat in (_RE_HOME, _RE_USERS, _RE_WIN_USERS):
        new_text, n = pat.subn("<path>", text)
        if n > 0:
            text = new_text
            count += n

    # 3) Other absolute paths (starts with / or drive letter)
    #    Be careful not to double-redact already replaced placeholders
    def _replace_abs_path(m):
        s = m.group(0)
        # Skip if it looks like a placeholder already
        if s.startswith("<"):
            return s
        return "<path>"

    # Match paths starting with / (not //) or drive letter
    _re_other_path = re.compile(r"(?<!<)(/[^\s<>]+|[A-Z]:\\[^\s<>]+)", re.IGNORECASE)
    new_text, n = _re_other_path.subn(_replace_abs_path, text)
    if n > 0:
        text = new_text
        count += n

    # 4) IPv4 addresses other than 127.0.0.1
    def _replace_ip(m):
        ip = m.group(1)
        if _is_ipv4_loopback(ip):
            return m.group(0)
        return "<ip>"

    new_text, n = _RE_IPV4.subn(_replace_ip, text)
    if n > 0:
        text = new_text
        count += n

    # 5) MAC addresses
    new_text, n = _RE_MAC.subn("<mac>", text)
    if n > 0:
        text = new_text
        count += n

    # 6) Bearer tokens
    new_text, n = _RE_BEARER.subn("Bearer <secret>", text)
    if n > 0:
        text = new_text
        count += n

    # 7) Hostnames like name.local or name.lan
    new_text, n = _RE_HOSTNAME.subn("<host>", text)
    if n > 0:
        text = new_text
        count += n

    # 8) Email addresses
    new_text, n = _RE_EMAIL.subn("<email>", text)
    if n > 0:
        text = new_text
        count += n

    # 9) Runs of 32+ chars of [A-Za-z0-9_-] that are not purely hex
    def _replace_long_token(m):
        token = m.group(1)
        if _is_pure_hex(token):
            return m.group(0)
        return "<secret>"

    new_text, n = _RE_LONG_TOKEN.subn(_replace_long_token, text)
    if n > 0:
        text = new_text
        count += n

    return text, count


def sanitize_flags(flags, private=()):
    """Sanitize a list of command-line tokens.

    Returns (list_of_strings, n_redactions).
    """
    if not isinstance(flags, list):
        return [], 0

    result = []
    total_redactions = 0
    i = 0

    while i < len(flags):
        token = flags[i]
        if not isinstance(token, str):
            token = str(token)

        # Check if this token is a secret-bearing flag
        if token in _SECRET_FLAGS:
            result.append(token)
            # The next token is the value -- redact it
            if i + 1 < len(flags):
                val = flags[i + 1]
                if not isinstance(val, str):
                    val = str(val)
                if token in _PATH_FLAGS:
                    result.append("<path>")
                    total_redactions += 1
                elif token in _HOST_FLAGS:
                    result.append("<host>")
                    total_redactions += 1
                else:
                    result.append("<redacted>")
                    total_redactions += 1
                i += 2
            else:
                i += 1
            continue

        # Check for --flag=value style
        eq_pos = token.find("=")
        if eq_pos > 0:
            flag_part = token[:eq_pos]
            if flag_part in _SECRET_FLAGS:
                result.append(flag_part + "=")
                if flag_part in _PATH_FLAGS:
                    result[-1] += "<path>"
                elif flag_part in _HOST_FLAGS:
                    result[-1] += "<host>"
                else:
                    result[-1] += "<redacted>"
                total_redactions += 1
                i += 1
                continue

        # Normal token: run through redact_text
        clean, n = redact_text(token, private=private)
        result.append(clean)
        total_redactions += n
        i += 1

    return result, total_redactions


def leak_check(obj, private=()):
    """Dump obj to JSON and report any remaining sensitive data.

    Returns a list of problem strings (empty means clean).
    """
    problems = []
    try:
        text = json.dumps(obj, ensure_ascii=True)
    except (TypeError, ValueError) as e:
        return [f"cannot serialize: {e}"]

    # Check for absolute paths
    for m in _RE_ABS_PATH.finditer(text):
        s = m.group(0)
        if not s.startswith("<"):
            problems.append(f"absolute path found: {s}")

    # Check for non-loopback IPv4
    for m in _RE_IPV4.finditer(text):
        ip = m.group(1)
        if not _is_ipv4_loopback(ip):
            problems.append(f"non-loopback IPv4 found: {ip}")

    # Check for MAC addresses
    for m in _RE_MAC.finditer(text):
        problems.append(f"MAC address found: {m.group(0)}")

    # Check for Bearer
    if re.search(r"Bearer\s+(?!<secret>)\S+", text, re.IGNORECASE):
        problems.append("Bearer token found")

    # Check for email
    for m in _RE_EMAIL.finditer(text):
        problems.append(f"email found: {m.group(1)}")

    # Check for private strings
    for priv in private:
        if not priv or not isinstance(priv, str):
            continue
        if priv.lower() in text.lower():
            problems.append(f"private string found: {priv}")

    return problems


def os_notes_block(sensor=None):
    """Per-feature OS explanations for this export as plain JSON-safe data.

    Covers which OS was detected, how Linux, Windows and macOS differ for the
    engine and GPU features this export can describe, and why a feature may not
    work on this machine. sensor is an oslayer.detect() dict; None detects the
    real machine. A missing or unknown sensor fails safe: every feature entry
    then carries the exact unknown-support phrase.
    """
    from . import oslayer
    if sensor is None:
        sensor = oslayer.detect()
    if not isinstance(sensor, dict):
        sensor = {"os": "unknown", "features": {}}
    features = {}
    for fid in oslayer.ENGINE_NOTE_IDS:
        entry = oslayer.EXPLAIN[fid]
        features[fid] = {
            "title": entry["title"],
            "status": oslayer.feature_status(sensor, fid),
            "linux": entry["linux"],
            "windows": entry["windows"],
            "macos": entry["macos"],
            "here": list(entry["explain"](fid, sensor)),
        }
    return {
        "detected_os": oslayer.detected_os_phrase(sensor),
        "simulation_notice": SIMULATED_NOTE,
        "features": features,
    }


def build_bundle(measurement, private=(), os_sensor=None):
    """Build a sanitized, reproducible benchmark bundle from a measurement dict.

    measurement is a plain dict. Uses an ALLOWLIST so unknown keys are dropped.
    os_sensor is an oslayer.detect() dict used for the OS notes; None detects
    the real machine.
    Returns a dict ready for serialization.
    Raises ValueError if leak_check finds problems or numbers are invalid.
    Never mutates the input.
    """
    if not isinstance(measurement, dict):
        raise ValueError("measurement must be a dict")

    ALLOWED_KEYS = frozenset({
        "hardware", "engine", "model", "flags", "results",
        "identical_to_reference", "output_changing", "notes",
    })

    # Track dropped keys
    dropped_keys = sorted(k for k in measurement if k not in ALLOWED_KEYS)

    total_redactions = 0

    # --- hardware ---
    hw_raw = measurement.get("hardware", {})
    if not isinstance(hw_raw, dict):
        hw_raw = {}
    hardware = {}
    for key in ("gpu", "vram_mib", "cpu_model", "cpu_threads", "ram_gib", "os_family"):
        if key in hw_raw:
            val = hw_raw[key]
            if isinstance(val, str):
                clean, n = redact_text(val, private=private)
                total_redactions += n
                hardware[key] = clean
            elif isinstance(val, (int, float)) and not isinstance(val, bool):
                hardware[key] = val
            else:
                hardware[key] = val

    # --- engine ---
    eng_raw = measurement.get("engine", {})
    if not isinstance(eng_raw, dict):
        eng_raw = {}
    engine = {}
    for key in ("name", "version", "commit"):
        if key in eng_raw:
            val = eng_raw[key]
            if isinstance(val, str):
                clean, n = redact_text(val, private=private)
                total_redactions += n
                engine[key] = clean
            else:
                engine[key] = val

    # --- model ---
    mod_raw = measurement.get("model", {})
    if not isinstance(mod_raw, dict):
        mod_raw = {}
    model = {}
    if "file_name" in mod_raw:
        fn = mod_raw["file_name"]
        if isinstance(fn, str):
            model["file_name"] = _basename(fn)
        else:
            model["file_name"] = str(fn) if fn is not None else None
    if "quant" in mod_raw:
        q = mod_raw["quant"]
        if isinstance(q, str):
            clean, n = redact_text(q, private=private)
            total_redactions += n
            model["quant"] = clean
        else:
            model["quant"] = q
    if "sha256" in mod_raw:
        model["sha256"] = _validate_hex(mod_raw["sha256"], 64, "model.sha256")
    else:
        model["sha256"] = None

    # --- flags ---
    flags_raw = measurement.get("flags", [])
    if not isinstance(flags_raw, list):
        flags_raw = []
    flags_clean, flags_redactions = sanitize_flags(flags_raw, private=private)
    total_redactions += flags_redactions

    # --- results ---
    results_raw = measurement.get("results", [])
    if not isinstance(results_raw, list):
        results_raw = []
    results = []
    for r in results_raw:
        if not isinstance(r, dict):
            continue
        entry = {}
        if "name" in r:
            nm = r["name"]
            if isinstance(nm, str):
                clean, n = redact_text(nm, private=private)
                total_redactions += n
                entry["name"] = clean
            else:
                entry["name"] = str(nm) if nm is not None else None
        for num_key in ("prompt_tokens", "decode_tps", "prompt_tps"):
            if num_key in r:
                entry[num_key] = _validate_number(r[num_key], f"results.{num_key}")
        if "output_md5" in r:
            entry["output_md5"] = _validate_hex(r["output_md5"], 32, "results.output_md5")
        else:
            entry["output_md5"] = None
        if "deterministic" in r:
            entry["deterministic"] = bool(r["deterministic"])
        results.append(entry)

    # --- identical_to_reference ---
    itr = measurement.get("identical_to_reference", None)
    if itr is not None:
        itr = bool(itr)

    # --- output_changing ---
    oc = measurement.get("output_changing", None)
    if oc is not None:
        oc = bool(oc)

    # --- notes ---
    notes_raw = measurement.get("notes", "")
    if isinstance(notes_raw, str):
        # Truncate to 300 chars
        if len(notes_raw) > 300:
            notes_raw = notes_raw[:300]
        clean_notes, n = redact_text(notes_raw, private=private)
        total_redactions += n
        notes = clean_notes
    else:
        notes = ""

    # --- determinism ---
    all_deterministic = (
        len(results) > 0 and all(r.get("deterministic", False) for r in results)
    )

    # --- Build the bundle ---
    bundle = {
        "schema_version": SCHEMA_VERSION,
        "kind": "saint-results-bundle",
        "hardware": hardware,
        "engine": engine,
        "model": model,
        "flags": flags_clean,
        "results": results,
        "determinism": {
            "all_deterministic": all_deterministic,
            "identical_to_reference": itr,
        },
        "labels": {
            "output_changing": oc,
        },
        "notes": notes,
        "lay": dict(RESULTS_EXPORT_LAY),
        "os_notes": os_notes_block(os_sensor),
        "privacy": {
            "opt_in": True,
            "auto_upload": False,
            "redactions": total_redactions,
            "dropped_keys": dropped_keys,
        },
    }

    # Final leak check
    problems = leak_check(bundle, private=private)
    if problems:
        raise ValueError(
            "leak_check found problems after sanitization: " + "; ".join(problems)
        )

    return bundle


def to_json(bundle):
    """Serialize a bundle to a JSON string with indent=2, sorted keys, trailing newline."""
    return json.dumps(bundle, indent=2, sort_keys=True) + "\n"


def os_notes_text(sensor=None):
    """Plain text OS notes for this export, using the same lines as Markdown."""
    from . import oslayer
    if sensor is None:
        sensor = oslayer.detect()
    return "\n".join(oslayer.engine_notes(sensor))


def to_markdown(bundle, os_sensor=None):
    """Render a bundle as a Markdown report string."""
    lines = []
    lines.append("# Saint Benchmark Results")
    lines.append("")

    from . import oslayer
    sensor = os_sensor if os_sensor is not None else oslayer.detect()
    lines.append("## OS notes")
    lines.append("")
    lines.extend(os_notes_text(sensor).splitlines())
    lines.append("")

    # Hardware table
    hw = bundle.get("hardware", {})
    if hw:
        lines.append("## Hardware")
        lines.append("")
        lines.append("| Component | Value |")
        lines.append("|-----------|-------|")
        for key in ("gpu", "vram_mib", "cpu_model", "cpu_threads", "ram_gib", "os_family"):
            if key in hw:
                lines.append(f"| {key} | {hw[key]} |")
        lines.append("")

    # Engine
    eng = bundle.get("engine", {})
    if eng:
        lines.append("## Engine")
        lines.append("")
        for key in ("name", "version", "commit"):
            if key in eng:
                lines.append(f"- **{key}**: {eng[key]}")
        lines.append("")

    # Model
    mod = bundle.get("model", {})
    if mod:
        lines.append("## Model")
        lines.append("")
        for key in ("file_name", "quant", "sha256"):
            if key in mod and mod[key] is not None:
                lines.append(f"- **{key}**: {mod[key]}")
        lines.append("")

    # Flags
    flags = bundle.get("flags", [])
    if flags:
        lines.append("## Flags")
        lines.append("")
        lines.append("```")
        for f in flags:
            lines.append(str(f))
        lines.append("```")
        lines.append("")

    # Results table
    results = bundle.get("results", [])
    if results:
        lines.append("## Results")
        lines.append("")
        lines.append("| Name | Prompt tok/s | Decode tok/s | Output MD5 | Deterministic |")
        lines.append("|------|-------------|-------------|-----------|---------------|")
        for r in results:
            name = r.get("name", "")
            prompt_tps = r.get("prompt_tps", "")
            decode_tps = r.get("decode_tps", "")
            md5 = r.get("output_md5", "") or ""
            det = "yes" if r.get("deterministic") else "no"
            lines.append(f"| {name} | {prompt_tps} | {decode_tps} | {md5} | {det} |")
        lines.append("")

    # Determinism
    det = bundle.get("determinism", {})
    lines.append("## Determinism")
    lines.append("")
    lines.append(f"- All deterministic: {det.get('all_deterministic', False)}")
    lines.append(f"- Identical to reference: {det.get('identical_to_reference')}")
    lines.append("")

    # Lay terms
    lay = bundle.get("lay", {})
    if lay:
        lines.append("## About this export")
        lines.append("")
        lines.append(f"- **What**: {lay.get('what', '')}")
        lines.append(f"- **Pros**: {lay.get('pros', '')}")
        lines.append(f"- **Cons**: {lay.get('cons', '')}")
        lines.append(f"- **Who**: {lay.get('who', '')}")
        lines.append("")

    # Notes
    notes = bundle.get("notes", "")
    if notes:
        lines.append("## Notes")
        lines.append("")
        lines.append(notes)
        lines.append("")

    # Closing
    lines.append("Nothing was uploaded. You choose whether to share this file.")
    lines.append("")

    return "\n".join(lines)


def write_new_file(path, text):
    """Write text to a new file, refusing to overwrite an existing one.

    Uses os.open with O_EXCL so an existing file is never overwritten.
    Never creates directories.
    Returns path on success.
    """
    if not isinstance(path, str):
        raise ValueError("path must be a string")
    if not isinstance(text, str):
        raise ValueError("text must be a string")

    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        raise ValueError(f"refusing to overwrite {path}")
    except OSError as e:
        raise ValueError(f"cannot create {path}: {e}")

    try:
        os.write(fd, text.encode("utf-8"))
    finally:
        os.close(fd)

    return path
