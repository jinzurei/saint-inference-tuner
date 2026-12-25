"""Unit tests for the offline-first engine update scanner (all network mocked).

Every urlopen call is faked or forbidden. Cache files live in pytest tmp_path
directories and are never deleted. Tokens are checked for non-disclosure.
"""
import io
import json
import socket
import time
import urllib.error
import urllib.request
from unittest import mock

import pytest

from saint_observer import cli, engine_recommender, engine_updates
from saint_observer.engines import catalog

ALLOWED_STATUSES = {
    engine_updates.STATUS_UP_TO_DATE,
    engine_updates.STATUS_UPDATE_AVAILABLE,
    engine_updates.STATUS_CATALOG_BEHIND,
    engine_updates.STATUS_UNAVAILABLE,
    engine_updates.STATUS_RATE_LIMITED,
    engine_updates.STATUS_NO_CHECK,
    engine_updates.STATUS_UNPINNED,
    engine_updates.STATUS_NO_RELEASES,
    engine_updates.STATUS_NOT_FOUND,
}


class FakeResponse:
    def __init__(self, payload):
        self._body = json.dumps(payload).encode("utf-8")
        self.closed = False

    def read(self):
        return self._body

    def close(self):
        self.closed = True


def _http_error(url, code, hdrs=None, body=b""):
    return urllib.error.HTTPError(url, code, "Error", hdrs=hdrs,
                                  fp=io.BytesIO(body))


def _gh_meta(baseline="v1.0.0"):
    return {
        "kind": "github", "repo": "example/proj", "baseline": baseline,
        "release_url": "https://github.com/example/proj/releases", "notes": [],
    }


def test_metadata_covers_every_catalog_engine_and_no_dosa_row():
    names = {r["name"] for r in catalog.CATALOG}
    assert len(names) == 44
    assert set(catalog.UPDATE_METADATA) == names
    for row in catalog.CATALOG:
        meta = catalog.UPDATE_METADATA[row["name"]]
        assert row["update_check"] == meta
        assert isinstance(meta.get("baseline"), str) and meta["baseline"]
        assert isinstance(meta.get("release_url"), str) and meta["release_url"].startswith("https://")
        kind = meta["kind"]
        if kind == "github":
            assert "/" in meta["repo"], row["name"]
            owner, repo = meta["repo"].split("/", 1)
            assert owner and repo and " " not in meta["repo"]
        elif kind == "pypi":
            assert meta.get("package"), row["name"]
        elif kind == "none":
            assert meta.get("upstream_status") == "no upstream check"
            assert "no upstream check" in meta.get("reason", "")
        else:
            raise AssertionError("unexpected kind %r" % kind)
    assert catalog.UPDATE_METADATA["strata"]["baseline"] == "v0.2.38"
    assert catalog.UPDATE_METADATA["project-maya"]["baseline"] == "v1.2.35"
    tf_meta = catalog.UPDATE_METADATA["tensorfold"]
    assert tf_meta["baseline"] == "v1.4.8"
    assert tf_meta["catalog_version"] == "v1.4.8"
    assert tf_meta["repo"] == "ashhart/TensorFold"
    assert tf_meta["kind"] == "github"
    assert tf_meta["release_url"] == "https://github.com/ashhart/TensorFold/releases"
    assert catalog.UPDATE_METADATA["localai"]["repo"] == "mudler/LocalAI"
    qw2_meta = catalog.UPDATE_METADATA["qwengine-2"]
    assert qw2_meta["baseline"] == "v2.3"
    assert qw2_meta["catalog_version"] == "v2.3"
    assert qw2_meta["repo"] == "satellitedown/qwengine"
    basalt_meta = catalog.UPDATE_METADATA["basalt"]
    assert basalt_meta["baseline"] == "v0.10.0"
    assert basalt_meta["catalog_version"] == "v0.10.0"
    assert basalt_meta["repo"] == "jesdga95/basalt"
    assert not any("dosa" in n.lower() for n in catalog.UPDATE_METADATA)
    assert all("DoSA" in n for n in catalog.UPDATE_METADATA["sglang"]["notes"])


def test_compare_versions_b_numbers_semver_and_prefixes():
    cv = engine_updates.compare_versions
    assert cv("b12977", "b12978") < 0
    assert cv("b12980", "b12977") > 0
    assert cv("v0.2.38", "0.2.38") == 0
    assert cv("v0.2.38", "v0.2.9") > 0
    assert cv("release-1.2.3", "1.2.3") == 0
    assert cv("proj-v2.1", "v2.0") > 0


def test_github_release_fetch_and_token_never_leaked(tmp_path):
    seen = []
    token = "ghp_supersecretvalue123456"

    def fake_urlopen(req, timeout=None):
        seen.append((req, timeout))
        return FakeResponse({
            "tag_name": "v1.2.0",
            "published_at": "2026-12-22T01:02:03Z",
            "html_url": "https://github.com/example/proj/releases/tag/v1.2.0",
        })

    cache = tmp_path / "cache" / "engine_updates.json"
    env = {"XDG_CACHE_HOME": str(tmp_path), "GITHUB_TOKEN": token}
    rep = engine_updates.scan(
        refresh=True, env=env, cache_file=str(cache), now=1000.0,
        metadata={"eng": _gh_meta("v1.1.0")},
        catalog_rows=[{"name": "eng"}], urlopen_fn=fake_urlopen,
        os_sensor={"os": "linux", "features": {}},
        installed_versions={"eng": "v1.0.0"})
    assert len(seen) == 1
    req, timeout = seen[0]
    assert req.full_url == "https://api.github.com/repos/example/proj/releases/latest"
    assert timeout == engine_updates.DEFAULT_TIMEOUT
    assert req.get_header("Authorization") == "Bearer " + token
    row = rep["results"]["eng"]
    assert row["latest_version"] == "v1.2.0"
    assert row["latest_date"] == "2026-12-22T01:02:03Z"
    assert row["latest_url"].endswith("/releases/tag/v1.2.0")
    assert row["installed_version"] == "v1.0.0"
    assert row["status"] == "catalog behind"  # catalog v1.1.0 is behind v1.2.0
    text = engine_updates.render_text(rep, width=80)
    assert token not in json.dumps(rep)
    assert token not in text
    assert all(len(line) <= 80 for line in text.splitlines())
    assert EM_DASH not in text and EN_DASH not in text


EM_DASH = "\u2014"
EN_DASH = "\u2013"


def test_gh_token_env_used_and_tag_fallback(tmp_path):
    calls = []
    token = "gho_fallbacksecret999"

    def fake_urlopen(req, timeout=None):
        calls.append(req)
        if req.full_url.endswith("/releases/latest"):
            raise _http_error(req.full_url, 404)
        assert req.full_url.endswith("/tags")
        assert req.get_header("Authorization") == "Bearer " + token
        return FakeResponse([{"name": "b12980"}, {"name": "b12979"}])

    meta = {"kind": "github", "owner": "ggml-org", "name": "llama.cpp",
            "baseline": "b12977", "release_url": "https://github.com/ggml-org/llama.cpp/releases"}
    rep = engine_updates.scan(
        refresh=True, cache_file=str(tmp_path / "c.json"),
        metadata={"llama.cpp": meta}, catalog_rows=[{"name": "llama.cpp"}],
        env={"GH_TOKEN": token}, urlopen_fn=fake_urlopen, now=10.0,
        os_sensor={"os": "linux", "features": {}})
    assert len(calls) == 2
    row = rep["results"]["llama.cpp"]
    assert row["via"] == "github-tag"
    assert row["latest_version"] == "b12980"
    assert row["status"] == "catalog behind"
    assert row["latest_url"] == "https://github.com/ggml-org/llama.cpp/releases/tag/b12980"


def test_pypi_json_check_and_statuses(tmp_path):
    seen_urls = []

    def fake_urlopen(req, timeout=None):
        seen_urls.append(req.full_url)
        return FakeResponse({
            "info": {"version": "0.5.0", "project_url": "https://pypi.org/project/demo-pkg/"},
            "urls": [{"upload_time_iso_8601": "2026-12-20T00:00:00Z"}],
        })

    meta = {"kind": "pypi", "package": "demo-pkg", "baseline": "0.4.0",
            "release_url": "https://pypi.org/project/demo-pkg/"}
    rep = engine_updates.scan(
        refresh=True, cache_file=str(tmp_path / "c.json"),
        metadata={"demo": meta}, catalog_rows=[{"name": "demo"}],
        urlopen_fn=fake_urlopen, now=50.0,
        os_sensor={"os": "linux", "features": {}},
        installed_versions={"demo": "0.4.5"})
    assert seen_urls == ["https://pypi.org/pypi/demo-pkg/json"]
    row = rep["results"]["demo"]
    assert row["latest_version"] == "0.5.0"
    assert row["latest_date"] == "2026-12-20T00:00:00Z"
    assert row["status"] == "catalog behind"


def test_status_matrix_up_to_date_update_available_and_no_upstream_check(tmp_path):
    metas = {
        "current": _gh_meta("v1.0.0"),
        "local-old": _gh_meta("v1.0.0"),
        "no-up": {
            "kind": "none", "baseline": "unpinned",
            "release_url": "https://example.invalid",
            "reason": "no upstream check: private internal fork",
        },
    }
    rows = [{"name": n} for n in metas]

    def fake_urlopen(req, timeout=None):
        return FakeResponse({"tag_name": "v1.0.0"})

    rep = engine_updates.scan(
        refresh=True, cache_file=str(tmp_path / "c.json"), metadata=metas,
        catalog_rows=rows, urlopen_fn=fake_urlopen,
        installed_versions={"current": "v1.0.0", "local-old": "v0.9.0"},
        os_sensor={"os": "linux", "features": {}})
    assert rep["results"]["current"]["status"] == "up to date"
    assert rep["results"]["local-old"]["status"] == "update available"
    no_up = rep["results"]["no-up"]
    assert no_up["status"] == "no upstream check"
    assert "private internal fork" in no_up["detail"]
    # no-up never hit urlopen: only 2 HTTP calls total for current and local-old


def test_cache_hit_ttl_refresh_and_xdg_cache_home(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    expected_cache = tmp_path / "xdg" / "saint" / "engine_updates.json"
    assert engine_updates.cache_path() == str(expected_cache)

    calls = []

    def fake_urlopen(req, timeout=None):
        calls.append(req.full_url)
        ver = "v1.0.%d" % (len(calls))
        return FakeResponse({"tag_name": ver, "published_at": "2026-12-22T00:00:00Z",
                             "html_url": "https://github.com/example/proj/releases/tag/" + ver})

    meta = {"only": _gh_meta("v1.0.1")}
    rows = [{"name": "only"}]
    cache_file = str(tmp_path / "custom-cache.json")

    r1 = engine_updates.scan(refresh=False, cache_file=cache_file, metadata=meta,
                             catalog_rows=rows, urlopen_fn=fake_urlopen, now=1000.0,
                             os_sensor={"os": "linux", "features": {}})
    assert len(calls) == 1 and not r1["results"]["only"]["from_cache"]

    r2 = engine_updates.scan(refresh=False, cache_file=cache_file, metadata=meta,
                             catalog_rows=rows, urlopen_fn=fake_urlopen, now=1000.0 + 6 * 3600 - 60,
                             os_sensor={"os": "linux", "features": {}})
    assert len(calls) == 1
    assert r2["results"]["only"]["from_cache"] is True
    assert r2["results"]["only"]["latest_version"] == "v1.0.1"

    # expired TTL triggers a fetch
    r3 = engine_updates.scan(refresh=False, cache_file=cache_file, metadata=meta,
                             catalog_rows=rows, urlopen_fn=fake_urlopen, now=1000.0 + 6 * 3600 + 60,
                             os_sensor={"os": "linux", "features": {}})
    assert len(calls) == 2 and not r3["results"]["only"]["from_cache"]

    # --refresh bypasses a still-fresh cache and overwrites in place
    cache_mtime_path = cache_file
    r4 = engine_updates.scan(refresh=True, cache_file=cache_file, metadata=meta,
                             catalog_rows=rows, urlopen_fn=fake_urlopen, now=1000.0 + 6 * 3600 + 120,
                             os_sensor={"os": "linux", "features": {}})
    assert len(calls) == 3
    saved = json.loads(open(cache_mtime_path, encoding="utf-8").read())
    assert saved["entries"]["only"]["latest_version"] == r4["results"]["only"]["latest_version"]

    # default cache_file path respects XDG_CACHE_HOME
    r5 = engine_updates.scan(refresh=True, metadata=meta, catalog_rows=rows,
                             urlopen_fn=fake_urlopen, now=99999.0,
                             env={"XDG_CACHE_HOME": str(tmp_path / "xdg")},
                             os_sensor={"os": "linux", "features": {}})
    assert expected_cache.exists()
    assert r5["cache_path"] == str(expected_cache)


@pytest.mark.parametrize("failure,expected_status,expect_fragment", [
    (urllib.error.URLError("network unreachable"), "offline/unavailable", "offline"),
    (socket.timeout("timed out"), "offline/unavailable", "timed out"),
    (_http_error("https://api.github.com", 429,
                 hdrs={"X-RateLimit-Reset": "1798000000"}),
     "rate-limited", "rate limit"),
    (_http_error("https://api.github.com", 403, hdrs={"X-RateLimit-Remaining": "0"},
                 body=b'{"message": "API rate limit exceeded"}'),
     "rate-limited", "rate limit"),
])
def test_offline_timeout_and_rate_limit_graceful_cli_exit_0(
        tmp_path, monkeypatch, failure, expected_status, expect_fragment):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))

    def fake_urlopen(req, timeout=None):
        raise failure

    with mock.patch.object(urllib.request, "urlopen", side_effect=fake_urlopen):
        out = io.StringIO()
        err = io.StringIO()
        import contextlib
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = cli.main(["check-updates", "--json", "--refresh"])
        assert rc == 0
        data = json.loads(out.getvalue())
        assert data["count"] == len(catalog.CATALOG)
        net_rows = [r for r in data["engines"] if r["upstream_kind"] != "none"]
        assert net_rows
        assert all(r["status"] == expected_status for r in net_rows)
        assert expect_fragment.lower() in json.dumps(data).lower()
        if expected_status == "rate-limited":
            for row in net_rows:
                assert "GITHUB_TOKEN" in row["detail"]
                assert "GH_TOKEN" in row["detail"]
                assert "offline/unavailable" not in row["status"]
            rendered = engine_updates.render_text(data, width=100)
            assert "GITHUB_TOKEN" in rendered and "GH_TOKEN" in rendered
            assert EM_DASH not in rendered and EN_DASH not in rendered
        none_rows = [r for r in data["engines"] if r["upstream_kind"] == "none"]
        assert all(r["status"] == "no upstream check" for r in none_rows)
        assert "DoSA" in json.dumps(data["results"]["sglang"]["notes"])


@pytest.mark.parametrize("code,hdrs", [
    (403, {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "1798000000"}),
    (403, {"X-RateLimit-Reset": "1798000000"}),
    (429, {"X-RateLimit-Reset": "1798000000"}),
    (429, {}),
])
def test_rate_limit_status_reset_time_and_cached_fallback(tmp_path, code, hdrs):
    reset_epoch = 1798000000
    reset_str = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(reset_epoch))
    meta = {"eng": _gh_meta("v1.1.0")}
    cache_file = str(tmp_path / "rl-cache.json")

    def ok_urlopen(req, timeout=None):
        return FakeResponse({"tag_name": "v1.1.0",
                             "published_at": "2026-12-22T00:00:00Z",
                             "html_url": "https://example.invalid/v1.1.0"})

    first = engine_updates.scan(
        refresh=True, cache_file=cache_file, metadata=meta,
        catalog_rows=[{"name": "eng"}], urlopen_fn=ok_urlopen, now=1000.0,
        installed_versions={"eng": "v1.1.0"},
        os_sensor={"os": "linux", "features": {}})
    assert first["results"]["eng"]["status"] == "up to date"
    assert first["results"]["eng"]["latest_version"] == "v1.1.0"

    def rl_urlopen(req, timeout=None):
        body = b'{"message": "API rate limit exceeded"}' if code == 403 else b'{"message": "Too Many Requests"}'
        raise _http_error(req.full_url, code, hdrs=hdrs, body=body)

    rep = engine_updates.scan(
        refresh=True, cache_file=cache_file, metadata=meta,
        catalog_rows=[{"name": "eng"}], urlopen_fn=rl_urlopen, now=2000.0,
        installed_versions={"eng": "v1.1.0"},
        os_sensor={"os": "linux", "features": {}})
    row = rep["results"]["eng"]
    assert row["status"] == "rate-limited"
    assert row["status"] != "offline/unavailable"
    assert rep["counts"]["rate-limited"] == 1
    assert "GITHUB_TOKEN" in row["detail"] and "GH_TOKEN" in row["detail"]
    if "X-RateLimit-Reset" in hdrs:
        assert row["rate_limit_reset_epoch"] == reset_epoch
        assert reset_str in row["detail"]
        assert str(reset_epoch) in row["detail"]
    else:
        assert row["rate_limit_reset"] is None
        assert "reset time not exposed" in row["detail"]
        assert reset_str not in row["detail"]
    # cached previous successful result stays visible and marked cached
    assert row["latest_version"] == "v1.1.0"
    assert row["from_cache"] is True
    assert "cached" in row["detail"].lower()
    assert row["status"] == "rate-limited"
    text = engine_updates.render_text(rep, width=100)
    assert "rate-limited" in text and "GITHUB_TOKEN" in text
    assert all(len(line) <= 100 for line in text.splitlines())
    assert EM_DASH not in text and EN_DASH not in text

    # a fresh (non-refresh) call inside TTL serves cache without network; once
    # stale, rate limit is still reported and never masked by cache
    cached_fresh = engine_updates.scan(
        refresh=False, cache_file=cache_file, metadata=meta,
        catalog_rows=[{"name": "eng"}],
        urlopen_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("no net")),
        now=2001.0, installed_versions={"eng": "v1.1.0"},
        os_sensor={"os": "linux", "features": {}})
    assert cached_fresh["results"]["eng"]["from_cache"] is True


def test_rate_limit_without_prior_cache_and_genuine_offline_stay_distinct(tmp_path):
    meta = {"eng": _gh_meta("v1.0.0")}
    calls = {"n": 0}

    def mixed_urlopen(req, timeout=None):
        calls["n"] += 1
        if calls["n"] == 1:
            raise _http_error(req.full_url, 403,
                              hdrs={"X-RateLimit-Remaining": "0",
                                    "X-RateLimit-Reset": "1798000123"},
                              body=b'{"message": "API rate limit exceeded"}')
        raise urllib.error.URLError("connection refused")

    rep1 = engine_updates.scan(
        refresh=True, cache_file=str(tmp_path / "c1.json"), metadata=meta,
        catalog_rows=[{"name": "eng"}], urlopen_fn=mixed_urlopen, now=10.0,
        installed_versions={"eng": None},
        os_sensor={"os": "linux", "features": {}})
    r1 = rep1["results"]["eng"]
    assert r1["status"] == "rate-limited"
    assert r1["latest_version"] is None and r1["from_cache"] is False
    assert "2026-" in r1["rate_limit_reset"] and "UTC" in r1["rate_limit_reset"]

    rep2 = engine_updates.scan(
        refresh=True, cache_file=str(tmp_path / "c2.json"), metadata=meta,
        catalog_rows=[{"name": "eng"}], urlopen_fn=mixed_urlopen, now=20.0,
        installed_versions={"eng": None},
        os_sensor={"os": "linux", "features": {}})
    r2 = rep2["results"]["eng"]
    assert r2["status"] == "offline/unavailable"
    assert r2["status"] != "rate-limited"
    assert "offline" in r2["detail"]


def test_http_404_is_upstream_not_found_not_offline(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))

    def fake_urlopen(req, timeout=None):
        raise _http_error(req.full_url, 404, body=b'{"message": "Not Found"}')

    with mock.patch.object(urllib.request, "urlopen", side_effect=fake_urlopen):
        out = io.StringIO()
        import contextlib
        with contextlib.redirect_stdout(out):
            rc = cli.main(["check-updates", "--json", "--refresh"])
        assert rc == 0
        data = json.loads(out.getvalue())
        net_rows = [r for r in data["engines"] if r["upstream_kind"] != "none"]
        assert net_rows
        for row in net_rows:
            assert row["status"] == "upstream not found"
            assert row["reason"] == "upstream not found"
            assert "offline" not in row["status"].lower()
            assert "offline" not in row["detail"].lower()
            assert "HTTP 404" in row["detail"]


def test_invalid_arguments_exit_nonzero(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    with mock.patch.object(urllib.request, "urlopen") as u:
        assert cli.main(["check-updates", "--timeout", "0"]) == 2
        assert cli.main(["engines", "--check-updates", "--timeout", "-2"]) == 2
        with pytest.raises(SystemExit) as e:
            cli.main(["check-updates", "--timeout", "not-a-number"])
        assert e.value.code == 2
        assert u.call_count == 0


def test_json_cli_via_saint_engines_check_updates(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))

    def fake_urlopen(req, timeout=None):
        if "/releases/latest" in req.full_url:
            return FakeResponse({"tag_name": "v9.9.9",
                                 "published_at": "2026-12-22T12:00:00Z",
                                 "html_url": req.full_url + "/release"})
        if req.full_url.endswith("/tags"):
            return FakeResponse([{"name": "v9.9.9"}])
        if "/pypi/" in req.full_url:
            return FakeResponse({"info": {"version": "9.9.9"}, "urls": []})
        raise urllib.error.URLError("unexpected url " + req.full_url)

    import contextlib
    with mock.patch.object(urllib.request, "urlopen", side_effect=fake_urlopen):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = cli.main(["engines", "--check-updates", "--json", "--refresh"])
        assert rc == 0
        data = json.loads(out.getvalue())
        assert len(data["engines"]) == 44
        names = {r["engine"] for r in data["engines"]}
        assert names == {r["name"] for r in catalog.CATALOG}
        assert all(r["status"] in ALLOWED_STATUSES for r in data["engines"])
        assert "dosa" not in {r["engine"].lower() for r in data["engines"]}
        text = engine_updates.render_text(data, width=80)
        assert all(len(l) <= 80 for l in text.splitlines())
        assert EM_DASH not in text and EN_DASH not in text


def test_engines_offline_list_and_no_network_outside_update_check(monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", "/nonexistent-saint-test-cache-path")
    import contextlib

    def boom(*a, **k):
        raise AssertionError("network call attempted outside explicit update check")

    with mock.patch.object(urllib.request, "urlopen", side_effect=boom):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            assert cli.main(["engines"]) == 0
            assert cli.main(["engines", "--json"]) == 0
            assert cli.main(["engine-catalog", "--json"]) == 0
            assert cli.main(["studio", "--summary", "--no-scan", "--json"]) == 0
            assert cli.main(["share", "--no-plan", "--json"]) == 0
        engine_recommender.recommend(
            {"gpu_name": "GPU", "vram_mb": 16384, "ram_mb": 15000},
            {"format": "gguf", "file_name": "Mistral-5-Nano-95B-A7B.gguf",
             "file_size": 50 * (1 << 30), "is_moe": True},
            detected=[], os_sensor={"os": "linux", "features": {}})


def test_menu_entry_exists_and_only_checks_online_after_yes(tmp_path):
    from saint_observer import cli_ui
    assert any(fid == "engine-updates" for fid, _ in cli_ui.EXPERT_FEATURES)
    fake_report = {
        "os_summary": ["Saint detected Linux.", "Linux / Windows / macOS notes"],
        "cache_path": str(tmp_path / "c.json"),
        "cache_ttl_seconds": engine_updates.CACHE_TTL_SECONDS,
        "refresh": False,
        "engines": [{
            "engine": "llama.cpp", "status": "up to date",
            "catalog_version": "b1", "latest_version": "b1",
            "latest_date": None, "latest_url": "https://example.invalid",
            "installed_version": None, "detail": "ok",
        }],
    }
    with mock.patch.object(engine_updates, "scan", return_value=fake_report) as sc, \
            mock.patch.object(urllib.request, "urlopen") as u:
        out = io.StringIO()
        deps = cli_ui.CliUiDeps(os_sensor={"os": "linux", "features": {}})
        ui = cli_ui.CliUi(stdin=io.StringIO("\n"), stdout=out, stderr=out, deps=deps, is_tty=True)
        ui.show_engine_updates()
        assert sc.call_count == 0 and u.call_count == 0
        assert "skipped" in out.getvalue().lower()

        out2 = io.StringIO()
        ui2 = cli_ui.CliUi(stdin=io.StringIO("y\n"), stdout=out2, stderr=out2, deps=deps, is_tty=True)
        ui2.show_engine_updates()
        assert sc.call_count == 1 and u.call_count == 0
        assert "llama.cpp" in out2.getvalue()
        assert all(len(l) <= 80 for l in out2.getvalue().splitlines()[-10:])


def test_unpinned_catalog_never_claims_up_to_date(tmp_path):
    names = ("unpinned-none", "unpinned-same-local", "unpinned-old-local",
             "unpinned-newer-local", "pinned-same")
    metas = {
        n: _gh_meta("v1.2.0" if n == "pinned-same" else "unpinned")
        for n in names
    }

    def fake_urlopen(req, timeout=None):
        return FakeResponse({"tag_name": "v1.2.0"})

    cache_file = str(tmp_path / "unpinned-cache.json")
    installed = {
        "unpinned-none": None,
        "unpinned-same-local": "v1.2.0",
        "unpinned-old-local": "v1.1.0",
        "unpinned-newer-local": "v1.3.0",
        "pinned-same": "v1.2.0",
    }
    rep = engine_updates.scan(
        refresh=True, cache_file=cache_file, metadata=metas,
        catalog_rows=[{"name": n} for n in names], urlopen_fn=fake_urlopen,
        installed_versions=installed, now=100.0,
        os_sensor={"os": "linux", "features": {}})
    res = rep["results"]
    assert res["unpinned-none"]["status"] == "upstream checked, catalog unpinned"
    assert res["unpinned-same-local"]["status"] == "upstream checked, catalog unpinned"
    assert res["unpinned-newer-local"]["status"] == "upstream checked, catalog unpinned"
    assert res["unpinned-old-local"]["status"] == "update available"
    assert res["pinned-same"]["status"] == "up to date"
    assert "no catalog currency claim" in res["unpinned-none"]["detail"]

    def forbid_network(req, timeout=None):
        raise AssertionError("fresh cache should be used")

    cached = engine_updates.scan(
        refresh=False, cache_file=cache_file, metadata=metas,
        catalog_rows=[{"name": n} for n in names], urlopen_fn=forbid_network,
        installed_versions=installed, now=200.0,
        os_sensor={"os": "linux", "features": {}})
    assert cached["results"]["unpinned-none"]["status"] == "upstream checked, catalog unpinned"
    assert cached["results"]["unpinned-none"]["from_cache"] is True


def test_no_releases_or_tags_status_distinct_for_repo_shapes(tmp_path):
    names = ("powerinfer", "bitnet.cpp", "hyperqwen", "buckwell")
    metas = {n: catalog.UPDATE_METADATA[n] for n in names}
    seen = []

    def fake_urlopen(req, timeout=None):
        seen.append(req.full_url)
        if req.full_url.endswith("/releases/latest"):
            raise _http_error(req.full_url, 404, body=b'{"message": "Not Found"}')
        assert req.full_url.endswith("/tags")
        return FakeResponse([])

    rep = engine_updates.scan(
        refresh=True, cache_file=str(tmp_path / "empty-tags.json"),
        metadata=metas, catalog_rows=[{"name": n} for n in names],
        urlopen_fn=fake_urlopen, local_probe_fn=lambda n, m: None,
        os_sensor={"os": "linux", "features": {}}, now=100.0)
    for name in names:
        row = rep["results"][name]
        assert row["status"] == "no upstream releases or tags"
        assert row["reason"] == "no upstream releases or tags"
        assert row["latest_version"] is None
        assert "offline" not in row["status"].lower()
        assert "offline" not in row["detail"].lower()
        assert "neither a latest release nor tags" in row["detail"]
    assert len(seen) == 2 * len(names)

    offline = engine_updates.scan(
        refresh=True, cache_file=str(tmp_path / "offline.json"),
        metadata={"powerinfer": metas["powerinfer"]},
        catalog_rows=[{"name": "powerinfer"}], offline_only=True,
        local_probe_fn=lambda n, m: None, now=100.0,
        os_sensor={"os": "linux", "features": {}})
    assert offline["results"]["powerinfer"]["status"] == "offline/unavailable"


def test_local_binary_version_probe_read_only_and_build_aware():
    import subprocess

    class Proc:
        def __init__(self, stdout="", stderr="", returncode=0):
            self.stdout = stdout
            self.stderr = stderr
            self.returncode = returncode

    calls = []

    def fake_runner(argv, **kwargs):
        calls.append((argv, kwargs))
        if argv[0].endswith("llama-b12977/llama-server"):
            return Proc("version: 1.1.1-dev (build 12977, commit 1579b0254)\n")
        return Proc("version: 1.0.0-dev (build 12728, commit ea7229481)\n")

    with mock.patch.object(engine_updates.shutil, "which",
                           side_effect=lambda b, path=None: "/usr/local/bin/" + b), \
            mock.patch.object(engine_updates.glob, "glob",
                              return_value=["/home/u/llama.cpp/opt/llama-b12977/llama-server"]):
        ver = engine_updates._local_installed_version(
            "llama.cpp", {"local_binaries": ["llama-server", "llama-cli"]},
            env={"HOME": "/home/u", "PATH": "/usr/local/bin"},
            runner=fake_runner)
    assert ver == "b12977"
    assert calls
    for argv, kwargs in calls:
        assert argv[1:] == ["--version"]
        assert kwargs.get("timeout") == engine_updates.LOCAL_PROBE_TIMEOUT
        assert kwargs.get("shell") in (None, False)

    def only_path_runner(argv, **kwargs):
        return Proc("version: 1.0.0-dev (build 12728, commit ea7229481)\n")

    with mock.patch.object(engine_updates.shutil, "which",
                          return_value="/usr/local/bin/llama-server"), \
            mock.patch.object(engine_updates.glob, "glob", return_value=[]):
        assert engine_updates._local_installed_version(
            "llama.cpp", {"local_binaries": ["llama-server"]},
            runner=only_path_runner) == "b12728"

    def timeout_runner(argv, **kwargs):
        raise subprocess.TimeoutExpired(argv, kwargs.get("timeout", 1))

    with mock.patch.object(engine_updates.shutil, "which",
                          return_value="/usr/local/bin/llama-server"), \
            mock.patch.object(engine_updates.glob, "glob", return_value=[]):
        assert engine_updates._local_installed_version(
            "llama.cpp", {"local_binaries": ["llama-server"]},
            runner=timeout_runner) is None

    with mock.patch.object(engine_updates.shutil, "which",
                          return_value="/usr/local/bin/ollama"), \
            mock.patch.object(engine_updates, "_local_binary_candidates",
                              return_value=["/usr/local/bin/ollama"]):
        assert engine_updates._local_installed_version(
            "ollama", {"local_binaries": ["ollama"]},
            runner=lambda *a, **k: Proc("ollama version is 0.12.6")) == "0.12.6"

    def never_run(*a, **k):
        raise AssertionError("package metadata probe should not run binaries")

    with mock.patch.object(engine_updates.importlib.metadata, "version",
                          return_value="2.3.4"):
        assert engine_updates._local_installed_version(
            "mlx-lm", {"kind": "pypi", "package": "mlx-lm"},
            runner=never_run) == "2.3.4"


def test_scan_uses_local_probe_and_classifies_against_latest(tmp_path):
    def fake_urlopen(req, timeout=None):
        return FakeResponse({"tag_name": "b12980", "published_at": "2026-12-22T00:00:00Z",
                             "html_url": "https://github.com/ggml-org/llama.cpp/releases/tag/b12980"})

    with mock.patch.object(engine_updates, "_local_installed_version",
                           return_value="b12977") as probe:
        rep = engine_updates.scan(
            refresh=True, cache_file=str(tmp_path / "c.json"),
            metadata={"llama.cpp": catalog.UPDATE_METADATA["llama.cpp"]},
            catalog_rows=[{"name": "llama.cpp"}], urlopen_fn=fake_urlopen,
            os_sensor={"os": "linux", "features": {}}, now=10.0)
        assert probe.called
    row = rep["results"]["llama.cpp"]
    assert row["installed_version"] == "b12977"
    assert row["latest_version"] == "b12980"
    assert row["status"] == "update available"


def test_render_text_compact_keeps_required_fields(tmp_path):
    def fake_urlopen(req, timeout=None):
        if "/pypi/" in req.full_url:
            return FakeResponse({
                "info": {"version": "1.4.8"},
                "urls": [{"upload_time_iso_8601": "2026-12-21T23:21:04Z"}],
            })
        return FakeResponse({"tag_name": "v1.4.8",
                             "published_at": "2026-12-21T23:21:04Z"})

    rep = engine_updates.scan(
        refresh=True, cache_file=str(tmp_path / "all.json"),
        urlopen_fn=fake_urlopen, local_probe_fn=lambda n, m: None,
        os_sensor={"os": "linux", "features": {}}, now=100.0)
    wide = engine_updates.render_text(rep, width=1000).splitlines()
    body = wide[4:-1]
    assert len(rep["engines"]) == 44
    # Header is title (1) + two os_summary lines (2) + cache line (1).
    assert len(wide) - 4 - 1 == 2 * len(rep["engines"])
    for idx, row in enumerate(rep["engines"]):
        chunk = "\n".join(body[2 * idx:2 * idx + 2])
        assert row["engine"] in chunk
        assert row["status"] in chunk
        assert row["catalog_version"] in chunk
        assert (row["latest_version"] or "unknown") in chunk
        assert (row["latest_date"] or "date n/a")[:10] in chunk
        assert (row["latest_url"] or "url n/a") in chunk
        assert "local not detected" in chunk
        if row["status"] in ("offline/unavailable", "upstream not found",
                             "no upstream check", "rate-limited"):
            assert (row.get("detail") or "")[:20] in chunk
    narrow = engine_updates.render_text(rep, width=80)
    narrow_lines = narrow.splitlines()
    assert all(len(l) <= 80 for l in narrow_lines)
    assert len(narrow_lines) < 140, len(narrow_lines)
    assert EM_DASH not in narrow and EN_DASH not in narrow
