"""Zero-dependency local web UI for Saint (Phase 22).

A single-page Angel / Saint themed UI served by the Python standard
library only (http.server). It binds 127.0.0.1 by default and refuses
any non-local host unless the caller passes allow_non_local=True (the
--allow-non-local flag), in which case a warning is printed by the CLI.
It is never enabled on boot: the UI is manual-start only.

Routes (all read-only; JSON APIs under /api/):
  GET  /                          the single-page app
  GET  /api/hardware-and-models   the find-models scan as JSON
  GET  /api/plan                  the guided-start plan (advice only)
  GET  /api/benchmarks            the measured Base vs U1 vs U2 table
  GET  /api/gpu-unlock            the gpu-unlock advisory data, with the
                                  red warning; the page reveals commands
                                  only after a checkbox is ticked
  POST /api/export-results        sanitize one measurement JSON and
                                  return the bundle; writes no file

Unknown paths get 404, a wrong method gets 405, a body over 1 MiB gets
413. No path is ever served from disk, no file is written or deleted,
and the page loads zero external resources: no CDN, no web fonts, no
remote script, style or image. All CSS and JS is inline.

Delete-nothing rule (verbatim): "nothing under the project directories
and nothing derived from measurements is ever deleted, and self-created
scratch is not deleted either. Leave it in place and let /tmp reap itself
on reboot. The rule stays absolute with zero cleanup actions."
"""
import http.server
import json
import sys

MAX_BODY = 1024 * 1024          # POST body cap: 1 MiB
LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1")
DEFAULT_PORT = 8765

# Measured numbers, copied by hand from the named source files. Nothing
# here is invented; an unknown figure is null. Machine: Laplace (RTX
# 5060 Ti 16 GB), Qwen4-35B-A3B Q4_K_M, graph-v1 prompts.
BENCHMARKS = {
    "machine": "Laplace, RTX 5060 Ti 16 GB, Qwen4-35B-A3B Q4_K_M, "
               "graph-v1 prompts, greedy",
    "sources": [
        "UPDATE-2-NOTES.md (measured tables, Dec 10 and Dec 11)",
        "bench/graph-update2-20261211-p14/RESULT.md",
        "bench/speedup-p21-20261211 (P21 GPU window 21)",
    ],
    "rows": [
        {"bar": "base", "build": "stock b12977, -ngl 99 --n-cpu-moe 22",
         "decode_tps": 33.7, "long_prefill_tps": 331.0,
         "identical_output": True,
         "source": "UPDATE-2-NOTES.md measured table (Dec 10)"},
        {"bar": "update1",
         "build": "crossover build + 3 GiB expert cache, direct I/O off",
         "decode_tps": 39.1, "long_prefill_tps": 481.9,
         "identical_output": True,
         "source": "UPDATE-2-NOTES.md phase 3 table (Dec 10)"},
        {"bar": "update1-control-p21",
         "build": "crossover cache 3072, direct I/O off, same window",
         "decode_tps": 37.22, "long_prefill_tps": 472.0,
         "identical_output": True,
         "source": "UPDATE-2-NOTES.md P21 window table (Dec 11)"},
        {"bar": "update2",
         "build": "graph-v1, no-draft crossover cache (P14 window)",
         "decode_tps": 39.74, "long_prefill_tps": 469.6,
         "identical_output": True,
         "source": "bench/graph-update2-20261211-p14/RESULT.md"},
        {"bar": "update2-candidate-dflash2-n8",
         "build": "crossover cache 2560 + DFlash2 Q8_0 draft, n-max 8",
         "decode_tps": 17.22, "long_prefill_tps": 457.6,
         "identical_output": False,
         "source": "UPDATE-2-NOTES.md P21 window table (Dec 11)",
         "note": "disqualified from the lossless bar: output mismatch "
                 "(0 of 6 prompts)"},
        {"bar": "update2-candidate-ik-llama",
         "build": "ik_llama.cpp 40d4ad0, -ncmoe 14, KV q8_0 (P23 window)",
         "decode_tps": 63.47, "long_prefill_tps": 1014.2,
         "identical_output": False,
         "source": "bench/speedup-p23-20261211/ikd-ncm14-kvq8/summary.json",
         "note": "changes output: a different engine plus KV q8_0, so "
                 "tokens can differ from stock llama.cpp; opt-in, 2 reps"},
        {"bar": "engine-swap-nvfp4-llamacpp",
         "build": "llama.cpp b12977, stock NVFP4, --n-cpu-moe 12 (P25)",
         "decode_tps": 55.99, "long_prefill_tps": 1233.5,
         "identical_output": False,
         "source": "bench/speedup-p25-20261211/sb-nvfp4-ncm12/summary.json",
         "note": "changes output: NVFP4 is a different quant file; 2 reps"},
        {"bar": "engine-swap-nvfp4-ik-defer-ple",
         "build": "ik_llama.cpp, stock NVFP4, --defer-ple -ncmoe 14 (P26)",
         "decode_tps": 59.03, "long_prefill_tps": 1008.7,
         "identical_output": False,
         "source": "bench/speedup-p26-20261211/ik-nvfp4-dple-ncm14/summary.json",
         "note": "changes output; fits a 10 GiB memory cap with "
                 "--defer-ple (peak 8.93 GiB); 2 reps"},
    ],
    "note": "Only bars marked identical_output are candidates for the "
            "lossless Update 2 bar. Numbers from different windows are "
            "not strictly comparable.",
}

GPU_WARNING_TEXT = (
    "WARNING: Changing GPU power limits and clock speeds can crash your "
    "system, cause overheating, void your warranty, and may result in "
    "hardware damage. You must be able to undo changes with the rollback "
    "commands listed. Proceed only if you fully understand the risks."
)

GPU_OWNERSHIP = {
    "saint_code": (
        "Apache 2.0 Saint code: the saint-tuner gpu-unlock advisor and "
        "this page. They only PRINT commands; they never run them."
    ),
    "external": (
        "External Linux kernel or driver patches are NOT Saint code and "
        "are NOT covered by Saint's Apache 2.0 license or its tests. You "
        "must find, review, trust and install any such kernel or driver "
        "patch on your own; Saint never downloads, installs or applies "
        "them."
    ),
}


def default_deps(dirs=None):
    """The real (read-only) data providers. Tests inject fakes."""
    def find_models_json():
        from . import find_models
        return find_models.scan(dirs=dirs).to_dict()

    def plan_json():
        from . import guided_start
        return guided_start.build_plan(dirs=dirs).to_dict()

    def gpu_unlock_json():
        from . import gpu_unlock
        info = gpu_unlock.preflight()
        cmds = {"apply": [], "rollback": []}
        if info.get("ok"):
            p = gpu_unlock.plan(info)
            if p.get("ok"):
                cmds = {"apply": p["apply"], "rollback": p["rollback"]}
        return {"ok": True, "warning": GPU_WARNING_TEXT,
                "lay": dict(gpu_unlock.GPU_UNLOCK_LAY),
                "preflight": info, "commands": cmds,
                "ownership": dict(GPU_OWNERSHIP),
                "prints_only": True}

    def export_bundle(measurement):
        from . import results_export
        return results_export.build_bundle(measurement)

    return {"find_models": find_models_json, "plan": plan_json,
            "gpu_unlock": gpu_unlock_json, "export": export_bundle}


PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Saint</title>
<style>
:root {
  --gold: #d4af37;
  --gold-soft: #e8d591;
  --bg: #fbfaf5;
  --card: #f7f3e8;
  --ink: #26231a;
  --muted: #6b6350;
  --line: #ddd2ae;
  --danger-bg: #fbe9e7;
  --danger-ink: #8f1d1d;
  --danger-line: #c0392b;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #0e0e12;
    --card: #17171d;
    --ink: #e9e5d8;
    --muted: #a79f8a;
    --line: #3b3524;
    --danger-bg: #2b1114;
    --danger-ink: #ff9d9d;
    --danger-line: #c0392b;
  }
}
html[data-theme="light"] {
  --bg: #fbfaf5; --card: #f7f3e8; --ink: #26231a; --muted: #6b6350;
  --line: #ddd2ae; --danger-bg: #fbe9e7; --danger-ink: #8f1d1d;
  --danger-line: #c0392b;
}
html[data-theme="dark"] {
  --bg: #0e0e12; --card: #17171d; --ink: #e9e5d8; --muted: #a79f8a;
  --line: #3b3524; --danger-bg: #2b1114; --danger-ink: #ff9d9d;
  --danger-line: #c0392b;
}
* { box-sizing: border-box; }
body {
  margin: 0; padding: 1.5rem; background: var(--bg); color: var(--ink);
  font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  line-height: 1.5;
}
header { display: flex; align-items: center; gap: 1rem; margin-bottom: 1.5rem; }
.halo {
  width: 52px; height: 52px; border-radius: 50%;
  border: 3px solid var(--gold);
  box-shadow: 0 0 16px var(--gold-soft), inset 0 0 8px var(--gold-soft);
  flex: none;
}
h1 { font-size: 1.6rem; margin: 0; color: var(--gold); letter-spacing: 0.04em; }
.subtitle { color: var(--muted); margin: 0; font-size: 0.95rem; }
button {
  background: var(--card); color: var(--ink); border: 1px solid var(--gold);
  border-radius: 8px; padding: 0.45rem 0.9rem; cursor: pointer;
  font: inherit;
}
button:hover { border-color: var(--gold); box-shadow: 0 0 8px var(--gold-soft); }
.card {
  background: var(--card); border: 1px solid var(--line);
  border-radius: 12px; padding: 1rem 1.25rem; margin-bottom: 1.25rem;
}
.card h2 { margin-top: 0; color: var(--gold); font-size: 1.15rem; }
table { border-collapse: collapse; width: 100%; font-size: 0.92rem; }
th, td { border-bottom: 1px solid var(--line); padding: 0.35rem 0.5rem; text-align: left; }
th { color: var(--gold); }
.muted { color: var(--muted); }
.danger {
  background: var(--danger-bg); color: var(--danger-ink);
  border: 2px solid var(--danger-line); border-radius: 10px;
  padding: 0.9rem 1rem; font-weight: 700;
}
.hidden { display: none; }
code, pre {
  font-family: ui-monospace, "Cascadia Mono", Menlo, Consolas, monospace;
  background: var(--bg); border-radius: 6px; padding: 0.1rem 0.35rem;
}
pre { padding: 0.75rem; overflow-x: auto; }
ul { padding-left: 1.2rem; }
.pill {
  display: inline-block; border: 1px solid var(--gold); border-radius: 999px;
  padding: 0.05rem 0.6rem; font-size: 0.8rem; color: var(--gold);
}
textarea {
  width: 100%; min-height: 7rem; background: var(--bg); color: var(--ink);
  border: 1px solid var(--line); border-radius: 8px; font: inherit;
}
</style>
</head>
<body>
<header>
  <div class="halo" aria-hidden="true"></div>
  <div>
    <h1>Saint</h1>
    <p class="subtitle">guided local inference tuning, advice first, nothing changed without your approval</p>
  </div>
  <div style="margin-left:auto">
    <button id="theme-toggle" type="button">toggle light / dark</button>
  </div>
</header>

<section class="card" id="hardware-card">
  <h2>Your hardware and models</h2>
  <div id="hardware">loading...</div>
</section>

<section class="card" id="plan-card">
  <h2>The guided plan</h2>
  <p class="muted">Advice only. Saint never installs, starts or stops anything; every change needs your explicit approval each time.</p>
  <div id="plan">loading...</div>
</section>

<section class="card" id="bench-card">
  <h2>Benchmarks: base vs update 1 vs update 2</h2>
  <div id="bench">loading...</div>
</section>

<section class="card" id="gpu-card">
  <h2>GPU unlock (opt-in, at your own risk)</h2>
  <div class="danger" id="gpu-warning">WARNING: changing GPU power limits and clock speeds can crash your system, cause overheating, void your warranty, and may damage hardware.</div>
  <div id="gpu-ownership">
    <p><b>Apache 2.0 Saint code: the saint-tuner gpu-unlock advisor and this page. They only PRINT commands; they never run them.</b></p>
    <p>External Linux kernel or driver patches are NOT Saint code and are NOT covered by Saint's Apache 2.0 license or its tests. You must find, review, trust and install any such kernel or driver patch on your own; Saint never downloads, installs or applies them.</p>
  </div>
  <p>
    <label><input type="checkbox" id="gpu-confirm">
    I understand the risk and I know Saint only prints these commands and never runs them.</label>
  </p>
  <div id="gpu-commands" class="hidden"></div>
</section>

<section class="card" id="export-card">
  <h2>Export a result</h2>
  <p class="muted">Paste one measurement JSON. It is sanitized here (paths, hosts and secrets redacted) and shown back to you. Nothing is uploaded and no file is written.</p>
  <textarea id="export-input" placeholder='{"hardware": {...}, "engine": {...}, "model": {...}, "results": [...]}'></textarea>
  <p><button id="export-go" type="button">sanitize and preview</button></p>
  <pre id="export-out" class="hidden"></pre>
</section>

<footer class="muted">
  <p>Saint web UI, served locally only. Manual start; nothing is enabled on boot.</p>
</footer>

<script>
(function () {
  var root = document.documentElement;
  document.getElementById("theme-toggle").addEventListener("click", function () {
    root.dataset.theme = (root.dataset.theme === "dark") ? "light" : "dark";
  });

  function esc(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  function getJSON(url, target, draw) {
    fetch(url).then(function (r) { return r.json(); }).then(function (d) {
      document.getElementById(target).innerHTML = draw(d);
    }).catch(function (e) {
      document.getElementById(target).textContent = "could not load: " + e;
    });
  }

  function layHtml(lay) {
    if (!lay) { return ""; }
    return "<ul class=\"muted\"><li><b>what:</b> " + esc(lay.what) + "</li>" +
      "<li><b>pros:</b> " + esc(lay.pros) + "</li>" +
      "<li><b>cons:</b> " + esc(lay.cons) + "</li>" +
      "<li><b>who:</b> " + esc(lay.who) + "</li></ul>";
  }

  getJSON("/api/hardware-and-models", "hardware", function (d) {
    var hw = d.hardware || {};
    var out = "<p>GPU: <b>" + esc(hw.gpu_name || "no NVIDIA GPU data") + "</b>" +
      (hw.vram_total_mib ? " (" + (hw.vram_total_mib / 1024).toFixed(1) + " GiB VRAM)" : "") +
      " &middot; RAM: " + (hw.ram_total_mib ? (hw.ram_total_mib / 1024).toFixed(1) + " GiB" : "unknown") + "</p>";
    if (!d.models || !d.models.length) {
      return out + "<p class=\"muted\">No model files found in the searched folders.</p>";
    }
    out += "<table><tr><th>model</th><th>size</th><th>format</th><th>source</th><th>fit</th></tr>";
    d.models.forEach(function (m) {
      out += "<tr><td>" + esc(m.label) + "</td><td>" + esc(m.size_human) + "</td><td>" +
        esc(m.format) + "</td><td>" + esc(m.source) + "</td><td><span class=\"pill\">" +
        esc(m.fit.verdict) + "</span></td></tr>";
    });
    return out + "</table>";
  });

  getJSON("/api/plan", "plan", function (d) {
    if (!d.actions || !d.actions.length) { return "<p class=\"muted\">No plan steps.</p>"; }
    var out = "<ol>";
    d.actions.forEach(function (a) {
      out += "<li><b>" + esc(a.title) + "</b>" +
        (a.command ? "<br><code>" + esc(a.command) + "</code>" : "") +
        layHtml(a) + "</li>";
    });
    return out + "</ol>";
  });

  getJSON("/api/benchmarks", "bench", function (d) {
    var out = "<p class=\"muted\">" + esc(d.machine) + "</p>" +
      "<table><tr><th>bar</th><th>decode tok/s</th><th>long prefill tok/s</th><th>same output</th></tr>";
    (d.rows || []).forEach(function (r) {
      out += "<tr><td>" + esc(r.bar) + "</td><td>" +
        (r.decode_tps === null ? "unknown" : esc(r.decode_tps)) + "</td><td>" +
        (r.long_prefill_tps === null ? "unknown" : esc(r.long_prefill_tps)) + "</td><td>" +
        (r.identical_output === null ? "n/a" : (r.identical_output ? "yes" : "no")) + "</td></tr>";
    });
    out += "</table><p class=\"muted\">" + esc(d.note || "") + " Sources: " +
      esc((d.sources || []).join("; ")) + "</p>";
    return out;
  });

  getJSON("/api/gpu-unlock", "gpu-warning", function (d) {
    document.getElementById("gpu-ownership").innerHTML =
      "<p><b>" + esc(d.ownership.saint_code) + "</b></p><p>" + esc(d.ownership.external) + "</p>";
    var box = document.getElementById("gpu-commands");
    document.getElementById("gpu-confirm").addEventListener("change", function (ev) {
      if (!ev.target.checked) { box.classList.add("hidden"); return; }
      var cmds = d.commands || {apply: [], rollback: []};
      var html = "";
      if (cmds.apply.length) {
        html += "<p><b>apply (you run these, Saint never does):</b></p><pre>" +
          esc(cmds.apply.join("\n")) + "</pre>";
      }
      if (cmds.rollback.length) {
        html += "<p><b>undo:</b></p><pre>" + esc(cmds.rollback.join("\n")) + "</pre>";
      }
      if (!html) { html = "<p class=\"muted\">No commands for this GPU state.</p>"; }
      box.innerHTML = html;
      box.classList.remove("hidden");
    });
    return "<span>" + esc(d.warning) + "</span>";
  });

  document.getElementById("export-go").addEventListener("click", function () {
    var out = document.getElementById("export-out");
    var text = document.getElementById("export-input").value;
    fetch("/api/export-results", {method: "POST", body: text,
      headers: {"Content-Type": "application/json"}}).then(function (r) {
      return r.json();
    }).then(function (d) {
      out.classList.remove("hidden");
      out.textContent = d.ok ? JSON.stringify(d.bundle, null, 2) : ("error: " + d.error);
    }).catch(function (e) {
      out.classList.remove("hidden");
      out.textContent = "request failed: " + e;
    });
  });
})();
</script>
</body>
</html>
"""


def is_local_host(host):
    """True for the loopback names Saint binds without an extra flag."""
    return host in LOCAL_HOSTS


def open_browser(url):
    """Open the UI in the user's browser (only when --open was given)."""
    import webbrowser
    webbrowser.open_new_tab(url)


def _make_handler(deps):
    class Handler(http.server.BaseHTTPRequestHandler):
        server_version = "SaintUI/0.1"
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def _send(self, code, body, content_type):
            if isinstance(body, str):
                body = body.encode("utf-8")
            try:
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

        def _json(self, code, obj):
            self._send(code, json.dumps(obj, indent=2, sort_keys=True),
                       "application/json")

        def _error(self, code, message):
            self._json(code, {"ok": False, "error": message})

        def _call(self, name):
            try:
                data = deps[name]()
            except Exception as e:
                self._error(500, "%s failed: %s" % (name, e))
                return
            out = {"ok": True}
            out.update(data if isinstance(data, dict)
                       else {"data": data})
            self._json(200, out)

        def do_GET(self):
            path = self.path.split("?", 1)[0].split("#", 1)[0]
            if path == "/":
                self._send(200, PAGE, "text/html; charset=utf-8")
            elif path == "/api/hardware-and-models":
                self._call("find_models")
            elif path == "/api/plan":
                self._call("plan")
            elif path == "/api/benchmarks":
                self._json(200, dict({"ok": True}, **BENCHMARKS))
            elif path == "/api/gpu-unlock":
                self._call("gpu_unlock")
            elif path == "/api/export-results":
                self._error(405, "export-results takes a POST")
            else:
                self._error(404, "unknown path")

        def do_POST(self):
            path = self.path.split("?", 1)[0].split("#", 1)[0]
            if path in ("/", "/api/hardware-and-models", "/api/plan",
                        "/api/benchmarks", "/api/gpu-unlock"):
                self._error(405, "this route is read-only (GET)")
                return
            if path != "/api/export-results":
                self._error(404, "unknown path")
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._error(400, "bad Content-Length")
                return
            if length > MAX_BODY:
                remaining = length
                while remaining > 0:            # drain, never stored
                    chunk = self.rfile.read(min(65536, remaining))
                    if not chunk:
                        break
                    remaining -= len(chunk)
                self._error(413, "body too large (cap: 1 MiB)")
                return
            body = self.rfile.read(length)
            try:
                measurement = json.loads(body.decode("utf-8", "replace"))
            except ValueError as e:
                self._error(400, "body is not valid JSON: %s" % e)
                return
            try:
                bundle = deps["export"](measurement)
            except ValueError as e:
                self._error(400, str(e))
                return
            except Exception as e:
                self._error(500, "export failed: %s" % e)
                return
            self._json(200, {"ok": True, "bundle": bundle,
                             "written": False,
                             "note": "nothing was uploaded and no file "
                                     "was written"})

        def _method_not_allowed(self):
            self._error(405, "method not allowed")

        do_PUT = do_DELETE = do_PATCH = do_HEAD = do_OPTIONS = \
            _method_not_allowed

    return Handler


def make_server(host="127.0.0.1", port=DEFAULT_PORT, deps=None,
                allow_non_local=False):
    """Create (but do not start) the UI server.

    Binds loopback only unless allow_non_local is set; anything else is a
    ValueError before a socket is opened. deps is the dict from
    default_deps(), or a test's fakes with the same keys.
    """
    if not is_local_host(host) and not allow_non_local:
        raise ValueError(
            "refusing to bind %r: the Saint UI binds 127.0.0.1 (or "
            "localhost / ::1) unless you pass --allow-non-local" % (host,))
    if deps is None:
        deps = default_deps()
    server = http.server.ThreadingHTTPServer((host, port),
                                             _make_handler(deps))
    server.daemon_threads = True
    return server


def serve(args, out=None, err=None):
    """The ui command: create the server, print the URL, serve until
    Ctrl-C. Returns the exit code."""
    out = out if out is not None else sys.stdout
    err = err if err is not None else sys.stderr
    host = getattr(args, "host", "127.0.0.1")
    port = getattr(args, "port", DEFAULT_PORT)
    dirs = getattr(args, "dirs", None)
    try:
        server = make_server(host, port, deps=default_deps(dirs),
                             allow_non_local=getattr(args,
                                                     "allow_non_local",
                                                     False))
    except ValueError as e:
        print("error: %s" % e, file=err)
        return 2
    except OSError as e:
        print("error: could not bind %s:%s (%s)" % (host, port, e),
              file=err)
        return 2
    if not is_local_host(host):
        print("WARNING: the UI is listening on a non-local address (%s). "
              "Anyone who can reach it can read the pages it serves."
              % host, file=err)
    url = "http://%s:%d/" % (host if ":" not in host else "[%s]" % host,
                             server.server_address[1])
    print("Saint UI listening on %s (Ctrl-C to stop). Manual start; "
          "nothing is enabled on boot." % url, file=out)
    print("Read-only: the UI never writes or deletes a file, never runs "
          "a printed command, and serves no file from disk.", file=out)
    if getattr(args, "launch_browser", False) and \
            not getattr(args, "no_browser", False):
        open_browser(url)
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        print("stopping (Ctrl-C); nothing was written", file=out)
    finally:
        server.server_close()
    return 0
