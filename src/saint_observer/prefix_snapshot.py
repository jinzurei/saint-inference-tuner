"""
saint_observer.prefix_snapshot

Bit-exact disk prefix snapshot manager for llama-server slot cache.

Provides utilities to save, restore, verify, and track prefix snapshots
stored in llama-server slot state. All network operations accept an
injectable callable so tests never touch the network.

Delete-nothing rule (verbatim): "nothing under the project directories
and nothing derived from measurements is ever deleted, and self-created
scratch is not deleted either. Leave it in place and let /tmp reap itself
on reboot. The rule stays absolute with zero cleanup actions."

Strictly forbidden: any removal of any kind. No file or folder removal commands,
unlink, os.remove, shutil.rmtree, remove-if-exists
guards, list .remove(), or moving files out to empty a folder.
Always create a fresh uniquely named directory instead.
"""

import hashlib
import json
import os
import struct
import tempfile
import urllib.request
import urllib.error
import uuid

from . import oslayer, osport

PREFIX_SNAPSHOT_LAY = {
    "what": "A manifest-tracked collection of prefix snapshots stored on disk, each captured from a llama-server slot at a point in time (llama-server slot files).",
    "pros": "Eliminates redundant prompt processing on warm restarts, reduces time-to-first-token for repeated system prompts, and provides a verifiable audit trail of cached state.",
    "cons": "Consumes disk space proportional to the number of snapshots, requires periodic verification to detect corruption, and does not automatically evict stale entries. This covers llama-server slot files, not a full KV plus recurrent-state workflow claim.",
    "who": "Local inference operators running llama-server with persistent slot caching who want deterministic warm-start behavior across sessions.",
}

SNAPSHOT_LAY = PREFIX_SNAPSHOT_LAY
SNAPSHOT_WHY = (
    "Reusing a saved slot can avoid processing a repeated prompt again and "
    "shorten warm-start time."
)
SNAPSHOT_TECHNICAL = (
    "The llama.cpp sequence-state header exposes token IDs, while its state "
    "body is opaque. A same-model restored-token comparison is evidence of "
    "restored output, not byte-level proof of recurrent-state contents."
)

_VALID_ACTIONS = ("save", "restore")
_CHUNK_SIZE = 65536

# llama.cpp sequence state file header: magic u32, version u32, n_tokens u32,
# then n_tokens little-endian u32 token ids, then the opaque state body.
# The magic value was confirmed against the stock b12977 libllama.so binary
# (llama_context::state_seq_save_file writes 0x67677371, version 4).
SEQ_STATE_MAGIC = 0x67677371
_STATE_HEADER_LEN = 12

RECURRENT_NOTE = (
    "The state body is an opaque blob written by the llama.cpp build that "
    "saved it. Whether it includes recurrent Gated-DeltaNet state is decided "
    "by that build at save time; Saint cannot confirm recurrent-state "
    "inclusion from the file bytes alone. The only proof is a same-model "
    "restore whose generated tokens match the original run."
)

SIMULATED_NOTE = "Runnable macOS and Windows commands are built and unit-tested; live Mac/Windows GPU benchmarks are post-release."


def slot_action_url(base_url: str, slot_id: int, action: str) -> str:
    """Build the URL for a slot action endpoint.

    Parameters
    ----------
    base_url : str
        Base URL of the llama-server instance (no trailing slash).
    slot_id : int
        Numeric slot identifier.
    action : str
        Must be "save" or "restore".

    Returns
    -------
    str
        Fully qualified URL string.

    Raises
    ------
    ValueError
        If action is not one of the valid actions or slot_id is negative.
    """
    if action not in _VALID_ACTIONS:
        raise ValueError(
            f"Invalid action {action!r}. Must be one of {_VALID_ACTIONS}"
        )
    if not isinstance(slot_id, int) or slot_id < 0:
        raise ValueError(f"slot_id must be a non-negative integer, got {slot_id!r}")
    return f"{base_url}/slots/{slot_id}?action={action}"


def build_payload(filename: str) -> dict:
    """Build the JSON payload for a snapshot request.

    Parameters
    ----------
    filename : str
        The snapshot filename.

    Returns
    -------
    dict
        A dict with key "filename".

    Raises
    ------
    ValueError
        If filename is empty, contains "/", or contains "..".
    """
    if not filename:
        raise ValueError("filename must not be empty")
    if "/" in filename:
        raise ValueError(f"filename must not contain '/': {filename!r}")
    if ".." in filename:
        raise ValueError(f"filename must not contain '..': {filename!r}")
    return {"filename": filename}


def sha256_file(path: str) -> str:
    """Compute the SHA-256 hex digest of a file using chunked reading.

    Parameters
    ----------
    path : str
        Path to the file.

    Returns
    -------
    str
        Hex digest string.
    """
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(_CHUNK_SIZE)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class SnapshotManifest:
    """Manages a JSON manifest file tracking prefix snapshot entries.

    The manifest is a JSON Lines file (one entry per line, append only), each with keys:
    name, prompt_sha256, file_sha256, n_tokens, bytes, created.

    New entries are appended; nothing is overwritten or deleted.
    """

    def __init__(self, path: str):
        """Initialize or load the manifest.

        Parameters
        ----------
        path : str
            Filesystem path to the manifest JSON file.
        """
        self._path = path
        self._entries: list[dict] = []
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                self._entries = [json.loads(line) for line in f if line.strip()]

    @property
    def entries(self) -> list[dict]:
        """Return the current list of entries."""
        return list(self._entries)

    def _append(self, entry: dict) -> None:
        """Append one entry as a JSON line; earlier lines are never rewritten."""
        with open(self._path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, sort_keys=True) + "\n")

    def add(self, entry: dict) -> None:
        """Add an entry to the manifest.

        Parameters
        ----------
        entry : dict
            Must contain keys: name, prompt_sha256, file_sha256,
            n_tokens, bytes, created.

        Raises
        ------
        ValueError
            If an entry with the same name already exists.
        KeyError
            If required keys are missing.
        """
        required_keys = {"name", "prompt_sha256", "file_sha256", "n_tokens", "bytes", "created"}
        missing = required_keys - set(entry.keys())
        if missing:
            raise KeyError(f"Entry missing required keys: {missing}")
        for existing in self._entries:
            if existing["name"] == entry["name"]:
                raise ValueError(
                    f"Duplicate snapshot name: {entry['name']!r}"
                )
        self._entries.append(dict(entry))
        self._append(entry)

    def find_by_prompt(self, prompt_sha256: str) -> list[dict]:
        """Find all entries matching a given prompt SHA-256.

        Parameters
        ----------
        prompt_sha256 : str
            The SHA-256 hex digest of the prompt.

        Returns
        -------
        list[dict]
            All matching entries.
        """
        return [e for e in self._entries if e["prompt_sha256"] == prompt_sha256]

    def verify(self, name: str, slot_dir: str) -> bool:
        """Verify that a named snapshot file matches its recorded hash.

        Parameters
        ----------
        name : str
            The snapshot name to look up.
        slot_dir : str
            Directory where snapshot files are stored.

        Returns
        -------
        bool
            True if the file exists and its SHA-256 matches.
        """
        for entry in self._entries:
            if entry["name"] == name:
                file_path = os.path.join(slot_dir, name)
                if not os.path.exists(file_path):
                    return False
                actual = sha256_file(file_path)
                return actual == entry["file_sha256"]
        return False


def save_snapshot(
    base_url: str,
    slot_id: int,
    filename: str,
    post: callable = None,
) -> dict:
    """Save a prefix snapshot via the llama-server slot API.

    Parameters
    ----------
    base_url : str
        Base URL of the server.
    slot_id : int
        Slot identifier.
    filename : str
        Name for the snapshot file.
    post : callable, optional
        A callable with signature (url: str, data: bytes, headers: dict) -> bytes.
        Defaults to urllib.request-based implementation.

    Returns
    -------
    dict
        Parsed JSON response from the server.
    """
    url = slot_action_url(base_url, slot_id, "save")
    payload = build_payload(filename)
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}

    if post is not None:
        raw = post(url, data, headers)
    else:
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        with urllib.request.urlopen(req) as resp:
            raw = resp.read()

    return json.loads(raw)


def restore_snapshot(
    base_url: str,
    slot_id: int,
    filename: str,
    post: callable = None,
) -> dict:
    """Restore a prefix snapshot via the llama-server slot API.

    Parameters
    ----------
    base_url : str
        Base URL of the server.
    slot_id : int
        Slot identifier.
    filename : str
        Name of the snapshot file to restore.
    post : callable, optional
        A callable with signature (url: str, data: bytes, headers: dict) -> bytes.
        Defaults to urllib.request-based implementation.

    Returns
    -------
    dict
        Parsed JSON response from the server.
    """
    url = slot_action_url(base_url, slot_id, "restore")
    payload = build_payload(filename)
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}

    if post is not None:
        raw = post(url, data, headers)
    else:
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        with urllib.request.urlopen(req) as resp:
            raw = resp.read()

    return json.loads(raw)


def ttft_speedup(cold_ms: float, warm_ms: float) -> float:
    """Compute the time-to-first-token speedup ratio.

    Parameters
    ----------
    cold_ms : float
        Time to first token in milliseconds for a cold start.
    warm_ms : float
        Time to first token in milliseconds for a warm start.

    Returns
    -------
    float
        The ratio cold_ms / warm_ms.

    Raises
    ------
    ValueError
        If either value is not positive.
    """
    if cold_ms <= 0:
        raise ValueError(f"cold_ms must be positive, got {cold_ms}")
    if warm_ms <= 0:
        raise ValueError(f"warm_ms must be positive, got {warm_ms}")
    return cold_ms / warm_ms


def render_text(result: dict) -> str:
    """Render a snapshot operation result as a plain English summary.

    Parameters
    ----------
    result : dict
        A dict that may contain keys like "status", "filename",
        "elapsed_ms", "speedup", "n_tokens", "bytes".

    Returns
    -------
    str
        A human-readable summary string.
    """
    parts: list[str] = []
    status = result.get("status", "unknown")
    parts.append(f"Status: {status}")

    if "filename" in result:
        parts.append(f"File: {result['filename']}")
    if "elapsed_ms" in result:
        parts.append(f"Elapsed: {result['elapsed_ms']} ms")
    if "speedup" in result:
        parts.append(f"Speedup ratio: {result['speedup']:.2f}x")
    if "n_tokens" in result:
        parts.append(f"Tokens: {result['n_tokens']}")
    if "bytes" in result:
        parts.append(f"Size: {result['bytes']} bytes")

    return " | ".join(parts)


def os_explanation(platform):
    """Explain file access differences for the detected platform."""
    details = {
        "linux": (
            "Linux reads the supplied path with ordinary file permissions and "
            "mount access. Windows uses drive-letter paths and ACL permissions. "
            "macOS uses POSIX permissions and may also block access through "
            "privacy controls. A missing, unmounted, or permission-protected "
            "file can prevent reading on any of them."
        ),
        "windows": (
            "Windows uses drive-letter paths and ACL permissions. Linux reads "
            "the supplied path with ordinary file permissions and mount access. "
            "macOS uses POSIX permissions and may also block access through "
            "privacy controls. A missing, unmounted, or permission-protected "
            "file can prevent reading on any of them."
        ),
        "macos": (
            "macOS uses POSIX permissions and may also block access through "
            "privacy controls. Linux reads the supplied path with ordinary "
            "file permissions and mount access. Windows uses drive-letter "
            "paths and ACL permissions. A missing, unmounted, or "
            "permission-protected file can prevent reading on any of them."
        ),
    }
    if platform not in details:
        return (
            "OS detected: unknown. " + oslayer.UNKNOWN_PHRASE + " Linux reads "
            "the path with ordinary file permissions and mount access, Windows "
            "uses drive-letter paths and ACL permissions, and macOS uses POSIX "
            "permissions and may apply privacy controls. A missing, unmounted, "
            "or permission-protected file can prevent reading."
        )
    detected = {"linux": "Linux", "windows": "Windows", "macos": "macOS"}[platform]
    return "Saint detected %s. %s" % (detected, details[platform])


def speedup_os_explanation(sensor=None):
    """Per-feature OS note for the speedup ratio, or the exact unknown sentence.

    The ratio is arithmetic on the supplied cold and warm timings, so it is the
    same on Linux, Windows and macOS; the OS differences are in where those
    timings come from and in restoring the snapshot file the warm timing relies
    on. sensor is an oslayer.detect() dict; None detects the real machine.
    """
    if sensor is None:
        sensor = oslayer.detect()
    if not isinstance(sensor, dict) or sensor.get("os", "unknown") == "unknown":
        return "OS notes: " + oslayer.UNKNOWN_PHRASE
    return (
        "OS notes: %s The speedup ratio is arithmetic on the supplied cold and "
        "warm timings, so it is the same on Linux, Windows and macOS. The OS "
        "difference is in where those timings come from and where the restored "
        "snapshot file lives: Linux reads the slot save path with ordinary file "
        "permissions and mount access, Windows uses drive-letter paths and ACL "
        "permissions, and macOS uses POSIX permissions that privacy controls can "
        "also block. Timings taken under different load, or a missing, "
        "unmounted, or permission-protected snapshot file, can keep the reported "
        "speedup from reproducing. " + SIMULATED_NOTE
    ) % oslayer.detected_os_phrase(sensor)


def verify_os_explanation(sensor=None):
    """Per-feature OS note for snapshot verify, or the exact unknown sentence.

    Verify hashes the named snapshot file against the manifest, and the hashing
    is the same computation on Linux, Windows and macOS; the OS differences are
    in reading the manifest and the snapshot file. sensor is an oslayer.detect()
    dict; None detects the real machine.
    """
    if sensor is None:
        sensor = oslayer.detect()
    if not isinstance(sensor, dict) or sensor.get("os", "unknown") == "unknown":
        return "OS notes: " + oslayer.UNKNOWN_PHRASE
    return (
        "OS notes: %s Verify hashes the named snapshot file against the "
        "manifest, and the hashing is the same computation on Linux, Windows "
        "and macOS. The OS difference is reading the manifest and the snapshot "
        "file: Linux reads the supplied paths with ordinary file permissions "
        "and mount access, Windows uses drive-letter paths and ACL permissions, "
        "and macOS uses POSIX permissions that privacy controls can also block. "
        "A missing, unmounted, or permission-protected file, or a manifest "
        "recorded on another machine, can make verification fail on any of "
        "them. " + SIMULATED_NOTE
    ) % oslayer.detected_os_phrase(sensor)


def save_os_explanation(sensor=None):
    """Per-feature OS note for snapshot save, or the exact unknown sentence.

    Save asks the llama-server to write the slot cache to the snapshot file
    inside its --slot-save-path, so the OS difference is who can create and
    write that file. sensor is an oslayer.detect() dict; None detects the
    real machine.
    """
    if sensor is None:
        sensor = oslayer.detect()
    if not isinstance(sensor, dict) or sensor.get("os", "unknown") == "unknown":
        return "OS notes: " + oslayer.UNKNOWN_PHRASE
    return (
        "OS notes: %s Save asks the llama-server to write the slot cache to "
        "the snapshot file inside its slot save path, so the OS difference is "
        "who can create and write that file: Linux writes it with ordinary "
        "file permissions and mount access, Windows uses drive-letter paths "
        "and ACL permissions, and macOS uses POSIX permissions that privacy "
        "controls can also block. A slot save path that is missing, on an "
        "unmounted volume, or protected by permissions can make the save fail "
        "on any of them. " + SIMULATED_NOTE
    ) % oslayer.detected_os_phrase(sensor)


def restore_os_explanation(sensor=None):
    """Per-feature OS note for snapshot restore, or the exact unknown sentence.

    Restore asks the llama-server to load the named snapshot file back into
    the slot cache, so the OS difference is who can read that file and whether
    the same build and model wrote it. sensor is an oslayer.detect() dict;
    None detects the real machine.
    """
    if sensor is None:
        sensor = oslayer.detect()
    if not isinstance(sensor, dict) or sensor.get("os", "unknown") == "unknown":
        return "OS notes: " + oslayer.UNKNOWN_PHRASE
    return (
        "OS notes: %s Restore asks the llama-server to load the named snapshot "
        "file back into the slot cache, so the OS difference is who can read "
        "that file and whether the same build and model wrote it: Linux reads "
        "it with ordinary file permissions and mount access, Windows uses "
        "drive-letter paths and ACL permissions, and macOS uses POSIX "
        "permissions that privacy controls can also block. A snapshot file "
        "that is missing, on an unmounted volume, or protected by permissions, "
        "or one saved by a different llama.cpp build or model, can keep the "
        "restore from reproducing on any of them. " + SIMULATED_NOTE
    ) % oslayer.detected_os_phrase(sensor)


def restore_proof_os_explanation(sensor=None):
    """Per-feature OS note for snapshot restore-proof, or the unknown sentence.

    Restore-proof compares two supplied token-id lists with pure arithmetic, so
    it is the same on Linux, Windows and macOS and never contacts a server or
    touches a snapshot file. The OS difference is in producing the two runs and
    reading any saved token records. sensor is an oslayer.detect() dict; None
    detects the real machine.
    """
    if sensor is None:
        sensor = oslayer.detect()
    if not isinstance(sensor, dict) or sensor.get("os", "unknown") == "unknown":
        return "OS notes: " + oslayer.UNKNOWN_PHRASE
    return (
        "OS notes: %s Restore-proof compares the two supplied token-id lists "
        "with pure arithmetic, so it is the same on Linux, Windows and macOS "
        "and never contacts a server or reads or writes a snapshot file. The "
        "OS difference is in producing the two runs and reading any saved "
        "token records: Linux reads local token logs with ordinary file "
        "permissions and mount access, Windows uses drive-letter paths and "
        "ACL permissions, and macOS uses POSIX permissions that privacy "
        "controls can also block. A missing or permission-protected token "
        "log, or comparing runs from different models, samplers, or "
        "llama.cpp builds, can keep the proof from reproducing on any of "
        "them. " + SIMULATED_NOTE
    ) % oslayer.detected_os_phrase(sensor)


def describe_snapshot(path, platform=None):
    """Describe a saved snapshot file. Report only; never contacts a server.

    Reads the llama.cpp sequence state header (magic, version, n_tokens) and
    hashes the file. The state body stays opaque: whether it holds KV plus
    recurrent Gated-DeltaNet state is decided by the saving engine build and
    cannot be confirmed from the bytes alone.

    Parameters
    ----------
    path : str
        Filesystem path to the saved snapshot file.
    platform : str, optional
        OS platform name for the per-feature OS explanation. Defaults to the
        detected platform.

    Returns
    -------
    dict
        Keys: report_only, path, status, container, bytes, sha256, version,
        n_tokens, body_bytes, recurrent_state, os, os_explanation,
        speedup_claimed, and error when something could not be read.
    """
    platform = platform or osport.platform_name()
    result = {
        "report_only": True,
        "path": path,
        "status": "missing",
        "container": "unknown",
        "bytes": None,
        "sha256": None,
        "version": None,
        "n_tokens": None,
        "body_bytes": None,
        "recurrent_state": "unknown",
        "os": platform,
        "os_explanation": os_explanation(platform),
        "speedup_claimed": False,
    }
    try:
        size = os.path.getsize(path)
    except OSError as e:
        result["error"] = str(e)
        return result
    result["status"] = "read"
    result["bytes"] = size
    if size < _STATE_HEADER_LEN:
        result["error"] = "file is smaller than a sequence state header"
        return result
    with open(path, "rb") as f:
        header = f.read(_STATE_HEADER_LEN)
    magic, version, n_tokens = struct.unpack("<III", header)
    if magic != SEQ_STATE_MAGIC:
        result["error"] = "not a llama.cpp sequence state file (magic mismatch)"
        return result
    result["container"] = "llama-seq-state"
    result["version"] = version
    result["n_tokens"] = n_tokens
    body_bytes = size - _STATE_HEADER_LEN - 4 * n_tokens
    if body_bytes < 0:
        result["error"] = "header n_tokens exceeds file size; file is truncated"
        return result
    result["body_bytes"] = body_bytes
    result["sha256"] = sha256_file(path)
    return result


def render_describe_text(result):
    """Render a describe_snapshot result as plain English. Report only."""
    lines = [
        "Snapshot contents report (read-only, no server contact).",
        "Why it helps: " + SNAPSHOT_WHY,
        "Pros: " + PREFIX_SNAPSHOT_LAY["pros"],
        "Cons: " + PREFIX_SNAPSHOT_LAY["cons"],
        "Technical details: " + SNAPSHOT_TECHNICAL,
    ]
    if result["status"] == "missing":
        lines.append("Could not read %s (%s)." % (result["path"], result.get("error")))
        lines.append(result["os_explanation"])
        return "\n".join(lines)
    lines.append("File: %s" % result["path"])
    lines.append("Size: %d bytes" % result["bytes"])
    if result["container"] == "llama-seq-state":
        lines.append("Container: llama.cpp sequence state file (header OK)")
        lines.append("State format version: %d" % result["version"])
        lines.append("Tokens captured: %d" % result["n_tokens"])
        if result["body_bytes"] is None:
            lines.append("State body: not readable (%s)." % result.get("error"))
        else:
            lines.append("State body: %d opaque bytes after the header and "
                         "token ids" % result["body_bytes"])
        if result.get("sha256"):
            lines.append("SHA-256: %s" % result["sha256"])
        lines.append("Recurrent Gated-DeltaNet state: not confirmable from the "
                     "file (reported as unknown).")
        lines.append(RECURRENT_NOTE)
    else:
        lines.append("Container: unrecognized (not a llama.cpp sequence state "
                     "header).")
        if result.get("error"):
            lines.append("Note: %s" % result["error"])
    lines.append("No speedup is claimed by this report.")
    lines.append(result["os_explanation"])
    return "\n".join(lines)


def parse_token_ids(text):
    """Parse comma- or whitespace-separated token ids into a list of ints.

    Read-only helper; rejects empty input, negative ids, and non-integers.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("token-id list must not be empty")
    tokens = []
    for part in text.replace(",", " ").split():
        try:
            value = int(part, 10)
        except ValueError:
            raise ValueError("invalid token id: %r" % part)
        if value < 0:
            raise ValueError("token id must be non-negative: %d" % value)
        tokens.append(value)
    if not tokens:
        raise ValueError("token-id list must contain at least one token")
    return tokens


def compare_restore_tokens(original, restored, sensor=None):
    """Compare original and restored generated token-id lists (read-only).

    This comparison is the proof path for recurrent-state restoration: a
    same-model restore whose generated tokens match the original run. It never
    contacts a server, never reads, writes, or deletes snapshot files, and
    never inspects snapshot bytes for recurrent Gated-DeltaNet state.

    Parameters
    ----------
    original : sequence of int
        Generated token ids from the original run.
    restored : sequence of int
        Generated token ids after restoring the snapshot in the same model.
    sensor : dict, optional
        oslayer.detect() dict for the OS explanation.

    Returns
    -------
    dict
        Keys: report_only, matched, original_count, restored_count,
        compared_tokens, first_diff_index, original_token, restored_token,
        recurrent_state, recurrent_state_confirmed_from_bytes, os,
        os_explanation, speedup_claimed, recurrent_note.
    """
    original = list(original)
    restored = list(restored)
    for label, seq in (("original", original), ("restored", restored)):
        if not seq:
            raise ValueError("%s token-id list must contain at least one token" % label)
        for tok in seq:
            if isinstance(tok, bool) or not isinstance(tok, int) or tok < 0:
                raise ValueError("%s token ids must be non-negative integers: %r" % (label, tok))

    n_orig = len(original)
    n_rest = len(restored)
    compared = min(n_orig, n_rest)
    first_diff = None
    orig_tok = None
    rest_tok = None
    for i in range(compared):
        if original[i] != restored[i]:
            first_diff = i
            orig_tok = original[i]
            rest_tok = restored[i]
            break
    if first_diff is None and n_orig != n_rest:
        first_diff = compared
        orig_tok = original[first_diff] if first_diff < n_orig else None
        rest_tok = restored[first_diff] if first_diff < n_rest else None

    matched = first_diff is None
    sensor = oslayer.detect() if sensor is None else sensor
    os_name = sensor.get("os", "unknown") if isinstance(sensor, dict) else "unknown"
    return {
        "report_only": True,
        "matched": matched,
        "original_count": n_orig,
        "restored_count": n_rest,
        "compared_tokens": compared,
        "first_diff_index": first_diff,
        "original_token": orig_tok,
        "restored_token": rest_tok,
        "recurrent_state": "unknown",
        "recurrent_state_confirmed_from_bytes": False,
        "os": os_name,
        "os_explanation": restore_proof_os_explanation(sensor),
        "speedup_claimed": False,
        "recurrent_note": RECURRENT_NOTE,
    }


def render_restore_proof_text(result):
    """Render a compare_restore_tokens result as plain English. Read-only."""
    lines = ["Snapshot restore proof report (read-only token comparison, no server contact)."]
    lines.append("Original run tokens: %d | Restored run tokens: %d | Compared tokens: %d"
                 % (result["original_count"], result["restored_count"], result["compared_tokens"]))
    if result["matched"]:
        lines.append("The restored output matched the original run for those tokens (%d compared tokens)."
                     % result["compared_tokens"])
        lines.append("What the match proves: the restored output, not that the bytes were "
                     "inspected for recurrent state. Recurrent Gated-DeltaNet state inclusion "
                     "in the snapshot file remains unconfirmed from the file bytes alone.")
    else:
        orig = result["original_token"]
        rest = result["restored_token"]
        orig_text = str(orig) if orig is not None else "none (original run ended)"
        rest_text = str(rest) if rest is not None else "none (restored run ended)"
        lines.append("The restored output did NOT match the original run. First differing "
                     "index: %d (original token id: %s, restored token id: %s)."
                     % (result["first_diff_index"], orig_text, rest_text))
        lines.append("Recurrent Gated-DeltaNet state inclusion is not established by this comparison.")
    lines.append("Proof path: this comparison is the proof path (a same-model restore whose "
                 "generated tokens match the original run). File bytes alone still cannot "
                 "confirm recurrent Gated-DeltaNet state.")
    lines.append(result["recurrent_note"])
    lines.append("Read-only: no server was contacted and no snapshot file was read, written, or deleted.")
    lines.append("No speedup is claimed by this comparison.")
    lines.append(result["os_explanation"])
    return "\n".join(lines)
