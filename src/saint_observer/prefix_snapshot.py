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

Strictly forbidden: any removal of any kind. No rm, rm -rf, rmdir,
unlink, os.remove, shutil.rmtree, git clean, git rm, remove-if-exists
guards, list .remove(), or moving files out to empty a folder.
Always create a fresh uniquely named directory instead.
"""

import hashlib
import json
import os
import tempfile
import urllib.request
import urllib.error
import uuid

PREFIX_SNAPSHOT_LAY = {
    "what": "A manifest-tracked collection of prefix snapshots stored on disk, each captured from a llama-server slot at a point in time.",
    "pros": "Eliminates redundant prompt processing on warm restarts, reduces time-to-first-token for repeated system prompts, and provides a verifiable audit trail of cached state.",
    "cons": "Consumes disk space proportional to the number of snapshots, requires periodic verification to detect corruption, and does not automatically evict stale entries.",
    "who": "Local inference operators running llama-server with persistent slot caching who want deterministic warm-start behavior across sessions.",
}

SNAPSHOT_LAY = PREFIX_SNAPSHOT_LAY

_VALID_ACTIONS = ("save", "restore")
_CHUNK_SIZE = 65536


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

    The manifest is a JSON array of entries, each with keys:
    name, prompt_sha256, file_sha256, n_tokens, bytes, created.

    Writes are atomic: a uniquely named temporary file is created in the
    same directory, then os.replace moves it into position. No files are
    ever deleted.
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
                self._entries = json.load(f)

    @property
    def entries(self) -> list[dict]:
        """Return the current list of entries."""
        return list(self._entries)

    def _save(self) -> None:
        """Atomically write the manifest to disk using a temp file."""
        dir_name = os.path.dirname(self._path) or "."
        tmp_fd, tmp_path = tempfile.mkstemp(
            dir=dir_name, prefix=".manifest_tmp_", suffix=".json"
        )
        try:
            with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
                json.dump(self._entries, f, indent=2)
            os.replace(tmp_path, self._path)
        except BaseException:
            # Leave the temp file in place per delete-nothing rule
            raise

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
        self._save()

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
