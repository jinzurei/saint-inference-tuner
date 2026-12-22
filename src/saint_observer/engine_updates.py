"""Explicit engine upstream update scanner (advice/report only).

Offline-first by construction: importing this module or running normal Saint
commands never contacts the network. Only an explicit update check (CLI
``saint check-updates`` / ``saint engines --check-updates`` or the confirmed
terminal menu entry) calls ``scan`` with network allowed. Uses stdlib urllib
only, never installs or edits the catalog, and never deletes files.
"""
import importlib.metadata
import json
import os
import re
import shutil
import socket
import sys
import textwrap
import time
import urllib.error
import urllib.request

from . import oslayer
from .engines import catalog as engine_catalog

CACHE_TTL_SECONDS = 6 * 60 * 60
DEFAULT_TIMEOUT = 5.0
MAX_TIMEOUT = 120.0

STATUS_UP_TO_DATE = "up to date"
STATUS_UPDATE_AVAILABLE = "update available"
STATUS_CATALOG_BEHIND = "catalog behind"
STATUS_UNAVAILABLE = "offline/unavailable"
STATUS_NO_CHECK = "no upstream check"

REPORT_ONLY_NOTE = (
    "Report only: Saint reports upstream releases and never edits the catalog, "
    "installs updates, or switches an engine. DoSA / DoSA++ is optimization "
    "advice on SGLang and vLLM, not a standalone engine."
)


class UpdateFetchError(Exception):
    """An upstream response could not be parsed into a release or tag."""


class RateLimitError(UpdateFetchError):
    """The upstream API reported rate limiting."""


def cache_path(env=None):
    env = os.environ if env is None else env
    root = env.get("XDG_CACHE_HOME")
    if root:
        base = root
    else:
        home = env.get("HOME") or os.path.expanduser("~")
        base = os.path.join(home, ".cache")
    return os.path.join(base, "saint", "engine_updates.json")


def _version_numbers(value):
    if value is None:
        return None
    text = str(value).strip().lower()
    if not text or text in ("unpinned", "unknown", "none"):
        return None
    parts = re.findall(r"\d+", text)
    if not parts:
        return None
    nums = [int(p) for p in parts]
    while len(nums) > 1 and nums[-1] == 0:
        nums.pop()
    return nums


def compare_versions(a, b):
    """Compare versions such as b12977, v0.2.38 or release-1.2.3 tags.

    Returns -1 when a < b, 0 when equal, 1 when a > b.
    """
    na, nb = _version_numbers(a), _version_numbers(b)
    if na is not None and nb is not None:
        width = max(len(na), len(nb))
        ta = tuple(na + [0] * (width - len(na)))
        tb = tuple(nb + [0] * (width - len(nb)))
        return (ta > tb) - (ta < tb)
    sa, sb = str(a or ""), str(b or "")
    return (sa > sb) - (sa < sb)


def _classify(baseline, installed, latest):
    if _version_numbers(baseline) is not None and compare_versions(baseline, latest) < 0:
        detail = ("catalog baseline %s is older than upstream latest %s"
                  % (baseline, latest))
        if (_version_numbers(installed) is not None
                and compare_versions(installed, latest) < 0):
            detail += ("; locally installed version %s is also behind"
                       % installed)
        return STATUS_CATALOG_BEHIND, detail
    if (_version_numbers(installed) is not None
            and compare_versions(installed, latest) < 0):
        return STATUS_UPDATE_AVAILABLE, (
            "installed version %s is older than upstream latest %s"
            % (installed, latest))
    return STATUS_UP_TO_DATE, (
        "no newer upstream version than the catalog baseline / local install")


def _local_installed_version(name, meta):
    pkg = meta.get("python_package") or meta.get("pypi_package")
    if not pkg and meta.get("kind") == "pypi":
        pkg = meta.get("package")
    if not pkg:
        pkg = {"vllm": "vllm", "sglang": "sglang",
               "ktransformers": "ktransformers"}.get(name)
    if pkg:
        try:
            return importlib.metadata.version(pkg)
        except Exception:
            pass
    return None


_ORIGINAL_URLOPEN = urllib.request.urlopen
urlopen = urllib.request.urlopen


def _default_opener():
    if urlopen is not _ORIGINAL_URLOPEN:
        return urlopen
    return urllib.request.urlopen


def _response_bytes(resp):
    reader = getattr(resp, "read", None)
    data = reader() if callable(reader) else None
    if isinstance(data, str):
        return data.encode("utf-8")
    if isinstance(data, (bytes, bytearray)):
        return bytes(data)
    if hasattr(resp, "__enter__"):
        with resp as inner:
            inner_data = inner.read()
            if isinstance(inner_data, str):
                return inner_data.encode("utf-8")
            return bytes(inner_data)
    raise UpdateFetchError("unexpected HTTP response body")


def _http_json(url, timeout, github=False, env=None, urlopen_fn=None):
    env = os.environ if env is None else env
    headers = {"User-Agent": "saint-engine-update-check"}
    if github:
        headers["Accept"] = "application/vnd.github+json"
    else:
        headers["Accept"] = "application/json"
    token = env.get("GITHUB_TOKEN") or env.get("GH_TOKEN")
    token = token if isinstance(token, str) and token else None
    if github and token:
        headers["Authorization"] = "Bearer " + token
    req = urllib.request.Request(url, headers=headers, method="GET")
    opener = urlopen_fn if urlopen_fn is not None else _default_opener()
    try:
        resp = opener(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        code = getattr(exc, "code", None)
        if github and code == 404:
            raise
        rate_limited = code == 429
        if code == 403:
            remaining = ""
            try:
                remaining = str(exc.headers.get("X-RateLimit-Remaining", ""))
            except Exception:
                remaining = ""
            err_body = b""
            try:
                err_body = exc.read() or b""
            except Exception:
                err_body = b""
            if remaining == "0" or b"rate limit" in err_body.lower():
                rate_limited = True
        if rate_limited:
            raise RateLimitError("HTTP %s rate limit" % code)
        raise UpdateFetchError("HTTP %s from upstream" % code)
    body = _response_bytes(resp)
    close = getattr(resp, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass
    try:
        return json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise UpdateFetchError("invalid JSON from upstream: %s" % exc)


def _github_owner_repo(meta):
    repo = meta.get("github") or meta.get("repo") or ""
    repo = str(repo)
    if repo.startswith("https://github.com/"):
        repo = repo[len("https://github.com/"):].strip("/")
    if "/" not in repo:
        owner = meta.get("owner")
        if owner and repo:
            repo = "%s/%s" % (owner, repo)
        elif meta.get("name") and meta.get("owner"):
            repo = "%s/%s" % (meta["owner"], meta["name"])
    parts = repo.split("/")
    if len(parts) < 2 or not parts[0] or not parts[1]:
        raise UpdateFetchError("missing GitHub owner/repo in metadata")
    return parts[0], parts[1]


def _meta_kind(meta):
    kind = meta.get("kind") or meta.get("type")
    if not kind and (meta.get("package") or meta.get("pypi")):
        kind = "pypi"
    if not kind and (meta.get("repo") or meta.get("github") or meta.get("owner")):
        kind = "github"
    return kind


def fetch_latest(meta, timeout=DEFAULT_TIMEOUT, env=None, urlopen_fn=None):
    """Fetch live upstream latest version via GitHub release, tags, or PyPI.

    Never prints or returns token values. Raises RateLimitError on rate limit,
    urllib.error.URLError / TimeoutError / OSError on network failures, and
    UpdateFetchError on unusable payloads.
    """
    kind = _meta_kind(meta)
    if kind == "none":
        raise UpdateFetchError("no upstream check configured")
    if kind == "pypi":
        pkg = meta.get("package") or meta.get("pypi")
        if not pkg:
            raise UpdateFetchError("missing PyPI package in metadata")
        url = "https://pypi.org/pypi/%s/json" % pkg
        data = _http_json(url, timeout, github=False, env=env, urlopen_fn=urlopen_fn)
        info = data.get("info") or {}
        version = info.get("version")
        if not version:
            raise UpdateFetchError("PyPI JSON had no info.version for %s" % pkg)
        release_url = (info.get("project_url") or info.get("package_url")
                       or meta.get("release_url")
                       or "https://pypi.org/project/%s/" % pkg)
        date = None
        urls = data.get("urls") or []
        if isinstance(urls, list) and urls and isinstance(urls[0], dict):
            date = urls[0].get("upload_time_iso_8601") or urls[0].get("upload_time")
        return {"latest_version": str(version), "latest_date": date,
                "latest_url": release_url, "via": "pypi"}

    if kind != "github":
        raise UpdateFetchError("unsupported upstream kind %r" % (kind,))

    owner, repo = _github_owner_repo(meta)
    base = "https://api.github.com/repos/%s/%s" % (owner, repo)
    try:
        rel = _http_json(base + "/releases/latest", timeout, github=True,
                         env=env, urlopen_fn=urlopen_fn)
        if isinstance(rel, dict) and (rel.get("tag_name") or rel.get("name")):
            version = str(rel.get("tag_name") or rel.get("name"))
            return {
                "latest_version": version,
                "latest_date": rel.get("published_at") or rel.get("created_at"),
                "latest_url": rel.get("html_url") or (
                    "https://github.com/%s/%s/releases/latest" % (owner, repo)),
                "via": "github-release",
            }
        raise UpdateFetchError("GitHub latest release JSON had no tag_name")
    except urllib.error.HTTPError as exc:
        if getattr(exc, "code", None) != 404:
            raise

    tags = _http_json(base + "/tags", timeout, github=True,
                      env=env, urlopen_fn=urlopen_fn)
    if not isinstance(tags, list) or not tags:
        raise UpdateFetchError("GitHub repo has neither a latest release nor tags")
    first = tags[0]
    if not isinstance(first, dict) or not first.get("name"):
        raise UpdateFetchError("GitHub /tags entry had no name")
    tag = str(first["name"])
    return {
        "latest_version": tag,
        "latest_date": None,
        "latest_url": "https://github.com/%s/%s/releases/tag/%s" % (owner, repo, tag),
        "via": "github-tag",
    }


def _load_cache(path):
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict) and isinstance(data.get("entries"), dict):
            return data
    except (OSError, ValueError):
        pass
    return {"schema_version": 1, "entries": {}}


def _write_cache(path, cache):
    try:
        parent = os.path.dirname(os.path.abspath(path))
        os.makedirs(parent, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(cache, fh, indent=1, sort_keys=True)
    except OSError:
        pass


def _error_status(exc, timeout, token_env):
    if isinstance(exc, RateLimitError):
        return ("rate limit",
                "rate limit reached on upstream API (HTTP 403/429); set "
                "GITHUB_TOKEN or GH_TOKEN or retry after the reset window")
    code = getattr(exc, "code", None)
    if code in (403, 429) and isinstance(exc, urllib.error.HTTPError):
        return ("rate limit" if code == 429 else "offline/unavailable",
                "rate limit or forbidden HTTP %s from upstream API" % code)
    reason = getattr(exc, "reason", None)
    if isinstance(exc, (socket.timeout, TimeoutError)) or isinstance(reason, (socket.timeout, TimeoutError)):
        return ("timeout", "timed out after %.1fs waiting for upstream API" % timeout)
    if isinstance(exc, UpdateFetchError) and not isinstance(exc, urllib.error.URLError):
        text = str(exc)
    else:
        text = str(reason or exc)
    for key in ("GITHUB_TOKEN", "GH_TOKEN"):
        val = (token_env or {}).get(key)
        if val:
            text = text.replace(val, "<redacted>")
    return ("offline/unavailable",
            "offline or unavailable: could not read upstream release info (%s)" % text[:160])


def scan(refresh=False, timeout=DEFAULT_TIMEOUT, cache_file=None,
         metadata=None, catalog_rows=None, env=None, now=None,
         urlopen_fn=None, installed_versions=None, os_sensor=None,
         offline_only=False):
    """Scan every cataloged engine for upstream updates.

    Reads cache at XDG_CACHE_HOME/saint/engine_updates.json (or ~/.cache) with
    a 6 hour TTL; --refresh (refresh=True) bypasses cache reads and refetches.
    Writes cache back in place with overwrites only and never deletes files.
    """
    env = os.environ if env is None else env
    metadata = engine_catalog.UPDATE_METADATA if metadata is None else metadata
    if catalog_rows is None:
        names = [row["name"] for row in engine_catalog.CATALOG]
        baselines = {r["name"]: r.get("version") for r in engine_catalog.CATALOG}
    else:
        names = [r["name"] if isinstance(r, dict) else str(r) for r in catalog_rows]
        baselines = {r["name"]: r.get("version") for r in catalog_rows if isinstance(r, dict)}
    path = os.path.abspath(cache_file or cache_path(env))
    now_epoch = float(time.time() if now is None else now)
    cache = _load_cache(path)
    entries = cache.setdefault("entries", {})
    changed_cache = False
    results = []

    for name in names:
        meta = dict(metadata.get(name) or {})
        kind = _meta_kind(meta) or "none"
        baseline = meta.get("baseline", meta.get("catalog_version", "unpinned"))
        if "catalog_version" not in meta:
            meta["catalog_version"] = baseline
        if installed_versions is not None and name in installed_versions:
            installed = installed_versions[name]
        else:
            installed = _local_installed_version(name, meta)
        base_row = {
            "engine": name,
            "name": name,
            "catalog_version": baseline,
            "baseline_version": baseline,
            "installed_version": installed,
            "latest_version": None,
            "latest_date": None,
            "latest_url": meta.get("release_url"),
            "release_url": meta.get("release_url"),
            "upstream_kind": kind,
            "notes": list(meta.get("notes") or ()),
            "from_cache": False,
            "checked_at_epoch": now_epoch,
        }

        if kind == "none":
            reason = meta.get("reason") or "no upstream check: no public upstream configured"
            row = dict(base_row, status=STATUS_NO_CHECK, reason=reason,
                       detail=reason, upstream_status=STATUS_NO_CHECK)
            results.append(row)
            continue

        cached = entries.get(name)
        cached_fresh = False
        if isinstance(cached, dict) and not refresh:
            ts = cached.get("checked_at_epoch")
            if isinstance(ts, (int, float)) and 0 <= now_epoch - float(ts) < CACHE_TTL_SECONDS:
                cached_fresh = True

        if cached_fresh and isinstance(cached.get("latest_version"), str):
            latest = cached["latest_version"]
            status, detail = _classify(baseline, installed, latest)
            row = dict(base_row)
            row.update({
                "status": status,
                "latest_version": latest,
                "latest_date": cached.get("latest_date"),
                "latest_url": cached.get("latest_url"),
                "via": cached.get("via"),
                "detail": detail + " (from local 6 hour cache)",
                "from_cache": True,
                "checked_at_epoch": cached.get("checked_at_epoch"),
            })
            results.append(row)
            continue

        if offline_only:
            row = dict(base_row, status=STATUS_UNAVAILABLE, reason="offline check not requested",
                       detail="offline/unavailable: no cached fresh entry and network not requested")
            results.append(row)
            continue

        try:
            fetched = fetch_latest(meta, timeout=timeout, env=env, urlopen_fn=urlopen_fn)
            latest = fetched["latest_version"]
            status, detail = _classify(baseline, installed, latest)
            row = dict(base_row)
            row.update({
                "status": status,
                "latest_version": latest,
                "latest_date": fetched.get("latest_date"),
                "latest_url": fetched.get("latest_url"),
                "via": fetched.get("via"),
                "detail": detail,
            })
            entries[name] = dict(row)
            changed_cache = True
        except Exception as exc:
            reason, detail = _error_status(exc, timeout, env)
            row = dict(base_row, status=STATUS_UNAVAILABLE, reason=reason,
                       detail=detail, error_kind=reason)
            if isinstance(cached, dict) and cached.get("latest_version"):
                row["stale_cached_version"] = cached.get("latest_version")
                row["detail"] += ("; a stale cached version %s exists locally"
                                  % cached.get("latest_version"))
        results.append(row)

    if changed_cache and not offline_only:
        _write_cache(path, cache)

    counts = {}
    for row in results:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    os_name = os_sensor.get("os", "unknown") if isinstance(os_sensor, dict) else None
    if os_sensor is None:
        try:
            sensor = oslayer.detect()
            os_sensor = sensor
            os_name = sensor.get("os", "unknown")
        except Exception:
            os_sensor = {"os": "unknown", "features": {}}
            os_name = "unknown"
    phrase = oslayer.detected_os_phrase(os_sensor)
    summary = [
        phrase,
        "OS framing: Linux live-verified; Windows and macOS are simulated. "
        "DoSA++ advice on SGLang and vLLM is scoped to CUDA/Linux.",
    ]
    try:
        full_os_notes = [phrase] + list(oslayer.engine_notes(os_sensor))
    except Exception:
        full_os_notes = list(summary)
    iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now_epoch))
    for row in results:
        row.setdefault("checked_at", iso)
    return {
        "advice": REPORT_ONLY_NOTE,
        "checked_at": iso,
        "checked_at_epoch": now_epoch,
        "cache_path": path,
        "cache_ttl_seconds": CACHE_TTL_SECONDS,
        "refresh": bool(refresh),
        "offline_only": bool(offline_only),
        "os": os_name,
        "os_summary": summary,
        "os_notes": full_os_notes,
        "count": len(results),
        "counts": counts,
        "engines": results,
        "results": {r["engine"]: r for r in results},
    }


def render_text(report, width=None):
    """Render a compact update report wrapped to the terminal width."""
    if width is None:
        try:
            cols = int(shutil.get_terminal_size((80, 24)).columns)
        except Exception:
            cols = 80
        width = max(40, min(cols, 100))
    else:
        width = max(40, int(width))
    lines = []

    def emit(text, indent=""):
        wrapped = textwrap.TextWrapper(
            width=width, initial_indent=indent,
            subsequent_indent=indent + "  ",
            break_long_words=True, break_on_hyphens=False,
            expand_tabs=False, replace_whitespace=False).wrap(text)
        lines.extend(wrapped or [indent.rstrip()])

    emit("Engine update check (report only, never installs or edits catalog)")
    for s in report.get("os_summary") or ():
        emit(s)
    emit("Cache: %s (TTL %d h)%s" % (
        report.get("cache_path", ""),
        int(report.get("cache_ttl_seconds", CACHE_TTL_SECONDS) / 3600),
        ", refresh bypassed cache" if report.get("refresh") else ""))
    for row in report.get("engines") or ():
        latest = row.get("latest_version") or "unknown"
        date = row.get("latest_date") or "date n/a"
        local = row.get("installed_version") or "not detected"
        line = "%s [%s]: catalog %s | latest %s (%s) %s | local %s" % (
            row["engine"], row["status"], row.get("catalog_version") or "unpinned",
            latest, date, row.get("latest_url") or "", local)
        emit(line)
        emit("detail: %s" % (row.get("detail") or ""), indent="    ")
        for note in row.get("notes") or ():
            emit("note: %s" % note, indent="    ")
    emit(REPORT_ONLY_NOTE)
    return "\n".join(lines)


def update_metadata():
    """Structured release-check metadata for every cataloged engine."""
    return engine_catalog.UPDATE_METADATA


def check_updates(**kwargs):
    """Alias for scan() for callers asking for a named update check function."""
    return scan(**kwargs)


def cmd(args, out=None, err=None, os_sensor=None):
    """CLI entry helper: exit 0 for all upstream/offline states, 2 for bad args."""
    out = sys.stdout if out is None else out
    err = sys.stderr if err is None else err
    timeout = getattr(args, "timeout", DEFAULT_TIMEOUT)
    try:
        timeout = float(timeout)
    except (TypeError, ValueError):
        err.write("error: --timeout must be a number in seconds\n")
        return 2
    if timeout <= 0 or timeout > MAX_TIMEOUT:
        err.write("error: --timeout must be greater than 0 and at most %g seconds\n"
                  % MAX_TIMEOUT)
        return 2
    cache_file = getattr(args, "cache_file", None) or getattr(args, "cache_path", None)
    report = scan(
        refresh=bool(getattr(args, "refresh", False)),
        timeout=timeout,
        cache_file=cache_file,
        os_sensor=os_sensor,
    )
    if getattr(args, "json", False):
        out.write(json.dumps(report, indent=2) + "\n")
    else:
        out.write(render_text(report) + "\n")
    return 0
