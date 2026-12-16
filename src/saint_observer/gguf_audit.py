"""Strictly read-only GGUF integrity audit (update 2, P17).

Computes the SHA-256 of a local model file (checked against an optional pin the
user supplies), scans the header, tensor bounds and tokenizer metadata, and
fingerprints the weight rows of control tokens such as the end-of-thinking tag,
so a silently patched row shows up as a mismatch against a trusted pin.

The file is only ever opened for reading. Saint never edits, repairs or
replaces a model file, and a mismatch means the file differs from the pin, not
necessarily that it is harmful.
"""
import hashlib
import json
import os
import struct

from saint_observer import gguf_bytes, hints, osport


THINK_TAGS = ("<think>", "</think>")

ADVICE_ONLY = "advice only: this audit only reads the file; it never changes, repairs or replaces a model file"
UNKNOWN_OS_NOTE = (
    "Saint could not confirm support on this machine, so it will not recommend this."
)


def _os_notes(os_name):
    """Explain how this read-only audit accesses files on each supported OS."""
    detected = {
        "linux": "Saint detected Linux.",
        "windows": "Saint detected Windows.",
        "macos": "Saint detected macOS.",
    }
    if os_name not in detected:
        detected_note = "OS detected: unknown. " + UNKNOWN_OS_NOTE
    else:
        detected_note = detected[os_name]

    return [
        detected_note,
        "This audit only reads the GGUF file. Linux uses the supplied path, ordinary "
        "file permissions and mount access. Windows uses drive-letter paths and ACL "
        "permissions. macOS uses POSIX paths and permissions, and privacy controls "
        "may also block access.",
        "Reading can fail if the path is wrong, the file is missing or unmounted, "
        "permissions deny access, or the file is not GGUF, is truncated or corrupted, "
        "or uses a GGUF version this audit does not support.",
    ]


def sha256_file(path, chunk=1 << 20):
    """Return lowercase hex SHA-256 digest of the file at *path*."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def normalize_pin(pin):
    """Return *pin* as a lowercase 64-char hex string.

    Raises ValueError for anything that is not exactly 64 hex characters.
    """
    if not isinstance(pin, str):
        raise ValueError("pin must be a string")
    low = pin.lower()
    if len(low) != 64:
        raise ValueError("pin must be exactly 64 hex characters")
    for ch in low:
        if ch not in "0123456789abcdef":
            raise ValueError("pin must be exactly 64 hex characters")
    return low


def _make_finding(fid, severity, title, detail=""):
    return {"id": fid, "severity": severity, "title": title, "detail": detail}


def _compute_verdict(findings):
    severities = {f["severity"] for f in findings}
    if "alert" in severities:
        return "alert"
    if "warn" in severities:
        return "warn"
    return "ok"


def _parse_tokens_and_types(metadata):
    """Extract token list and token-type list from metadata, if present."""
    tokens = metadata.get("tokenizer.ggml.tokens")
    types = metadata.get("tokenizer.ggml.token_type")
    return tokens, types


def _check_pin(findings, pin, actual_sha, hash_file):
    if pin is not None:
        if not hash_file:
            findings.append(
                _make_finding("pin-not-checked", "warn",
                              "Pin supplied but hash_file is False",
                              "Cannot verify pin without computing file hash")
            )
        elif actual_sha != pin:
            findings.append(
                _make_finding("pin-mismatch", "alert",
                              "SHA-256 does not match supplied pin",
                              "expected {} got {}".format(pin, actual_sha))
            )
    else:
        findings.append(
            _make_finding("no-pin", "info",
                          "No pin supplied",
                          "The digest printed can be saved as a pin for future audits")
        )


def _check_header(info, findings):
    file_size = info["file_size"]
    data_offset = info["data_offset"]
    alignment = info["alignment"]

    if data_offset > file_size:
        findings.append(
            _make_finding("header-bounds", "alert",
                          "data_offset exceeds file size",
                          "data_offset={} file_size={}".format(data_offset, file_size))
        )

    seen_names = set()
    for t in info["tensors"]:
        if t["name"] in seen_names:
            findings.append(
                _make_finding("duplicate-tensor", "alert",
                              "Duplicate tensor name",
                              "tensor '{}' appears more than once".format(t["name"]))
            )
        seen_names.add(t["name"])

        if alignment > 0 and t["offset"] % alignment != 0:
            findings.append(
                _make_finding("tensor-alignment", "warn",
                              "Tensor offset not aligned",
                              "tensor '{}' offset={} alignment={}".format(
                                  t["name"], t["offset"], alignment))
            )

    ranges = gguf_bytes.tensor_ranges(info)
    for name, kind, start, end in ranges:
        if end > file_size:
            findings.append(
                _make_finding("tensor-bounds", "alert",
                              "Tensor range extends beyond file size",
                              "tensor '{}' end={} file_size={}".format(name, end, file_size))
            )


def _check_tokenizer(metadata, findings):
    tokens, types = _parse_tokens_and_types(metadata)
    if tokens is None:
        return None, None

    if types is not None and len(tokens) != len(types):
        findings.append(
            _make_finding("token-type-length", "alert",
                          "Token and token-type arrays have different lengths",
                          "tokens={} types={}".format(len(tokens), len(types)))
        )

    special_keys = [
        "tokenizer.ggml.bos_token_id",
        "tokenizer.ggml.eos_token_id",
        "tokenizer.ggml.eot_token_id",
        "tokenizer.ggml.padding_token_id",
        "tokenizer.ggml.unknown_token_id",
    ]

    special_ids = {}
    for key in special_keys:
        if key in metadata:
            special_ids[key] = metadata[key]

    for key, tid in special_ids.items():
        if not isinstance(tid, int) or tid < 0 or tid >= len(tokens):
            findings.append(
                _make_finding("special-id-range", "alert",
                              "Special token id out of range",
                              "{}={} len(tokens)={}".format(key, tid, len(tokens)))
            )
        else:
            if types is not None and tid < len(types):
                if key in ("tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id"):
                    if types[tid] != 3:
                        findings.append(
                            _make_finding("special-not-control", "warn",
                                          "Special token is not control type",
                                          "{} id={} type={} expected 3".format(key, tid, types[tid]))
                        )

    if types is not None:
        control_texts = []
        for i, tok in enumerate(tokens):
            if i < len(types) and types[i] == 3:
                control_texts.append(tok)
        seen_ctrl = set()
        for tok in control_texts:
            if tok in seen_ctrl:
                findings.append(
                    _make_finding("duplicate-control-token", "warn",
                                  "Duplicate control token text",
                                  "token '{}' appears more than once among control tokens".format(tok))
                )
            seen_ctrl.add(tok)

    think_ids = {}
    for i, tok in enumerate(tokens):
        if tok in THINK_TAGS and tok not in think_ids:
            think_ids[tok] = i
    if think_ids:
        detail = "; ".join(
            "{} id={} type={}".format(tag, tid,
                                      types[tid] if types is not None and tid < len(types) else "unknown")
            for tag, tid in sorted(think_ids.items()))
        findings.append(_make_finding("think-tags", "info", "Thinking tags present", detail))

    return tokens, types


def _find_control_ids(tokens, types, special_ids):
    """Return sorted list of token ids to fingerprint."""
    ids = set()

    if types is not None:
        for i, t in enumerate(types):
            if t == 3:
                ids.add(i)

    # Think tag ids
    if tokens is not None:
        for i, tok in enumerate(tokens):
            if tok in THINK_TAGS:
                ids.add(i)

    for key, tid in special_ids.items():
        if isinstance(tid, int) and 0 <= tid < (len(tokens) if tokens else 0):
            ids.add(tid)

    return sorted(ids)


def _check_control_rows(path, info, tokens, types, special_ids, row_pins,
                        max_control_rows, findings):
    """Fingerprint control-token rows via read-only seeks."""
    # Find the target tensor
    target = None
    for t in info["tensors"]:
        if t["name"] == "output.weight":
            target = t
            break
    if target is None:
        for t in info["tensors"]:
            if t["name"] == "token_embd.weight":
                target = t
                break
    if target is None:
        findings.append(
            _make_finding("control-rows-skipped", "info",
                          "No output.weight or token_embd.weight tensor found",
                          "Cannot fingerprint control rows")
        )
        return

    dims = target["dims"]
    if len(dims) != 2:
        findings.append(
            _make_finding("control-rows-skipped", "info",
                          "Target tensor is not 2D",
                          "dims={}".format(dims))
        )
        return

    n_embd, n_vocab = dims[0], dims[1]
    ggml_type = target["ggml_type"]

    if ggml_type not in gguf_bytes.GGML_BLOCK:
        findings.append(
            _make_finding("control-rows-skipped", "info",
                          "Tensor ggml_type not in GGML_BLOCK",
                          "ggml_type={}".format(ggml_type))
        )
        return

    block_size, bytes_per_block = gguf_bytes.GGML_BLOCK[ggml_type]
    if n_embd % block_size != 0:
        findings.append(
            _make_finding("control-rows-skipped", "info",
                          "n_embd not divisible by block_size",
                          "n_embd={} block_size={}".format(n_embd, block_size))
        )
        return

    row_bytes = (n_embd // block_size) * bytes_per_block
    tensor_offset = target["offset"]
    data_offset = info["data_offset"]

    control_ids = _find_control_ids(tokens, types, special_ids)
    if not control_ids:
        findings.append(
            _make_finding("control-rows-skipped", "info",
                          "No control token ids found",
                          "Nothing to fingerprint")
        )
        return

    chosen = control_ids[:max_control_rows]
    rows = {}
    hash_list = []

    try:
        with open(path, "rb") as f:
            for tid in chosen:
                if tid >= n_vocab:
                    continue
                file_off = data_offset + tensor_offset + tid * row_bytes
                f.seek(file_off)
                data = f.read(row_bytes)
                if len(data) < row_bytes:
                    continue
                row_hash = hashlib.sha256(data).hexdigest()
                token_text = tokens[tid] if tokens and tid < len(tokens) else ""
                rows[str(tid)] = {"token": token_text, "sha256": row_hash}
                hash_list.append((tid, row_hash))
    except OSError:
        findings.append(
            _make_finding("control-rows-skipped", "info",
                          "Could not read tensor data",
                          "OSError during row fingerprinting")
        )
        return

    # Check for identical rows
    hash_to_ids = {}
    for tid, h in hash_list:
        hash_to_ids.setdefault(h, []).append(tid)
    # Unused control tokens often share one untrained row, so a shared row is
    # only a warning when it involves a token that matters (a special id or a
    # thinking tag); otherwise it is just noted.
    protected = set(v for v in special_ids.values() if isinstance(v, int))
    if tokens:
        protected.update(i for i, tok in enumerate(tokens) if tok in THINK_TAGS)
    for h, tids in hash_to_ids.items():
        if len(tids) > 1:
            sev = "warn" if any(t in protected for t in tids) else "info"
            findings.append(
                _make_finding("identical-control-rows", sev,
                              "Identical control rows detected",
                              "tokens {} share the same row hash {}".format(tids, h))
            )

    # Check for zero rows
    for tid, h in hash_list:
        file_off = data_offset + tensor_offset + tid * row_bytes
        try:
            with open(path, "rb") as f:
                f.seek(file_off)
                data = f.read(row_bytes)
            if data == b"\x00" * row_bytes:
                findings.append(
                    _make_finding("zero-control-row", "warn" if tid in protected else "info",
                                  "Control row is all zeros",
                                  "token id {} row is all zero bytes".format(tid))
                )
        except OSError:
            pass

    # Check against row_pins
    if row_pins:
        for tid_str, expected_hash in row_pins.items():
            if tid_str in rows:
                actual = rows[tid_str]["sha256"]
                if actual != expected_hash:
                    token_name = rows[tid_str]["token"]
                    findings.append(
                        _make_finding("control-row-mismatch", "alert",
                                      "Control row hash does not match trusted pin",
                                      "token '{}' (id {}) expected {} got {}".format(
                                          token_name, tid_str, expected_hash, actual))
                    )

    # Compute digest over sorted "id:hash" lines
    if hash_list:
        sorted_lines = sorted("{}:{}".format(tid, h) for tid, h in hash_list)
        digest_input = "\n".join(sorted_lines)
        digest = hashlib.sha256(digest_input.encode("ascii")).hexdigest()
    else:
        digest = None

    return rows, digest


def audit(path, pin=None, row_pins=None, hash_file=True, max_control_rows=64):
    """Audit a GGUF file. Returns a result dict."""
    findings = []
    platform = osport.platform_name()
    notes = _os_notes(platform)
    lay = hints.lay("hint:gguf_audit") if platform in ("linux", "windows", "macos") else None

    # Compute file hash
    actual_sha = None
    if hash_file:
        try:
            actual_sha = sha256_file(path)
        except OSError:
            actual_sha = None

    # Pin check
    pin_result = {"supplied": pin is not None, "expected": None, "match": None}
    if pin is not None:
        normalized = normalize_pin(pin)
        pin_result["expected"] = normalized
        if hash_file and actual_sha is not None:
            pin_result["match"] = actual_sha == normalized

    _check_pin(findings, pin, actual_sha, hash_file)

    # Parse header
    try:
        info = gguf_bytes.parse_gguf(path)
    except (ValueError, OSError, struct.error):
        findings.append(
            _make_finding("unreadable", "alert",
                          "File could not be parsed as GGUF",
                          "parse_gguf raised an exception")
        )
        return {
            "advice": ADVICE_ONLY,
            "os": platform,
            "notes": notes,
            "path": path,
            "file_size": None,
            "sha256": actual_sha,
            "pin": pin_result,
            "header": None,
            "control_rows": None,
            "findings": findings,
            "verdict": _compute_verdict(findings),
            "lay": lay,
        }

    file_size = info["file_size"]

    # Header checks
    _check_header(info, findings)

    # Tokenizer checks
    metadata = info.get("metadata", {})
    tokens, types = _check_tokenizer(metadata, findings)

    # Special ids extraction
    special_keys = [
        "tokenizer.ggml.bos_token_id",
        "tokenizer.ggml.eos_token_id",
        "tokenizer.ggml.eot_token_id",
        "tokenizer.ggml.padding_token_id",
        "tokenizer.ggml.unknown_token_id",
    ]
    special_ids = {}
    for key in special_keys:
        if key in metadata:
            special_ids[key] = metadata[key]

    # Control row fingerprints
    control_rows_result = None
    cr_result = _check_control_rows(
        path, info, tokens, types, special_ids, row_pins, max_control_rows, findings
    )
    if cr_result is not None:
        rows, digest = cr_result
        control_rows_result = {"tensor": None, "rows": rows, "digest": digest}
        # Determine which tensor was used
        for t in info["tensors"]:
            if t["name"] == "output.weight":
                control_rows_result["tensor"] = "output.weight"
                break
        if control_rows_result["tensor"] is None:
            for t in info["tensors"]:
                if t["name"] == "token_embd.weight":
                    control_rows_result["tensor"] = "token_embd.weight"
                    break
    else:
        control_rows_result = {"tensor": None, "rows": {}, "digest": None}

    return {
        "advice": ADVICE_ONLY,
        "os": platform,
        "notes": notes,
        "path": path,
        "file_size": file_size,
        "sha256": actual_sha,
        "pin": pin_result,
        "header": {
            "version": info["version"],
            "tensor_count": info["tensor_count"],
            "alignment": info["alignment"],
            "data_offset": info["data_offset"],
        },
        "control_rows": control_rows_result,
        "findings": findings,
        "verdict": _compute_verdict(findings),
        "lay": lay,
    }


def render_text(result):
    """Render audit result as ASCII text."""
    lines = []
    lines.append(result["advice"])
    lines.append("detected OS: {}".format(result["os"]))
    lines.extend(result["notes"])
    lines.append("verdict: {}".format(result["verdict"]))
    lines.append("sha256: {}".format(result["sha256"] or "not computed"))

    pin = result["pin"]
    if pin["supplied"]:
        match_str = {True: "match", False: "MISMATCH", None: "not checked"}
        lines.append("pin: {} (expected {})".format(
            match_str.get(pin["match"], "unknown"), pin["expected"]))
    else:
        lines.append("pin: not supplied")

    for f in result["findings"]:
        lines.append("[{}] {}: {} - {}".format(
            f["severity"], f["id"], f["title"], f["detail"]))

    lay_lines = hints.lay_lines("hint:gguf_audit") if result["os"] != "unknown" else []
    for ll in lay_lines:
        lines.append(ll)

    lines.append("Saint never edits weights; a mismatch means the file "
                 "differs from your pin, not necessarily that it is harmful.")

    return "\n".join(lines)


def render_json(result):
    """Render audit result as JSON string."""
    return json.dumps(result, indent=1, sort_keys=True)
