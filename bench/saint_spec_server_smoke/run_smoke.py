#!/usr/bin/env python3
"""Smoke driver for saint-spec-server (engine/saint-spec/saint-spec-server.cpp).

Starts the given server binary on 127.0.0.1:18195 with the same model and flags as
run_check.py's run_saint() (including -md MTP_FILE --spec-type draft-mtp
--spec-draft-n-max 7 and -b 4096), waits for /health, then runs four checks:

  1. greedy POST /v1/completions ("Write a haiku about snow.", max_tokens 32,
     temperature 0)
  2. greedy POST /v1/chat/completions with one user message
  3. POST /v1/completions with temperature 0.8, which the server must reject
     (400 with a "v1 is greedy only" error)
  4. GET /metrics

It stops only the process it started (terminate, then wait), writes into a NEW
--out directory (exit 5 if it exists), refuses when GPU memory is held (exit 3)
or a game runs (exit 4), logs the server to a NEW file in --out, writes
result.json, and deletes nothing. Model files are only read. The server is
started by hand from this script only, never on boot.

The pure helpers below do no I/O and spawn no processes: build_completions_body,
build_chat_body, parse_completion, parse_chat, tok_s, parse_metrics, judge_ok,
judge_reject, judge_metrics. They are unit-tested with fake responses in
tests/test_saint_spec_server_smoke.py.

Standard library only, Python 3.9 syntax.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

MODEL = "/home/jin/models/qwen4/Qwen4-35B-A3B-Q4_K_M.gguf"
MTP_FILE = "/home/jin/models/qwen4/mtp-Qwen4-35B-A3B-Q4_K_M.gguf"
REF_ENV = dict(os.environ, LD_LIBRARY_PATH="/home/jin/saint-update2-20261210-1905/llama-loop-src/bld/bin:/opt/cuda/targets/x86_64-linux/lib")
HOST = "127.0.0.1"
PORT = 18195
HAIKU_PROMPT = "Write a haiku about snow."

# ---------------------------------------------------------------- pure helpers


def build_completions_body(prompt, max_tokens=32, temperature=0.0):
    """JSON body for POST /v1/completions. temperature 0 is greedy; anything
    above 0 must be rejected by the server."""
    return {"prompt": prompt, "max_tokens": max_tokens,
            "temperature": temperature, "stream": False}


def build_chat_body(content, max_tokens=32):
    """JSON body for POST /v1/chat/completions with one user message, greedy."""
    return {"messages": [{"role": "user", "content": content}],
            "max_tokens": max_tokens, "temperature": 0, "stream": False}


def parse_completion(text):
    """Parse a /v1/completions response body into {"text", "finish_reason",
    "usage"}; missing pieces become None or {}."""
    j = json.loads(text)
    choices = j.get("choices") or []
    first = choices[0] if choices else {}
    return {"text": first.get("text"), "finish_reason": first.get("finish_reason"),
            "usage": j.get("usage") or {}}


def parse_chat(text):
    """Parse a /v1/chat/completions response body into {"text",
    "finish_reason", "usage"}; missing pieces become None or {}."""
    j = json.loads(text)
    choices = j.get("choices") or []
    first = choices[0] if choices else {}
    msg = first.get("message") or {}
    return {"text": msg.get("content"), "finish_reason": first.get("finish_reason"),
            "usage": j.get("usage") or {}}


def tok_s(usage):
    """Tokens per second from a usage dict, or None when the server does not
    report one. Only numeric values are returned."""
    for key in ("predicted_per_second", "decode_tps", "tps"):
        v = usage.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return v
    return None


def parse_metrics(text):
    """Parse the /metrics response body (a JSON document) into a flat dict."""
    j = json.loads(text)
    hist = j.get("k_hist") or {}
    return {"drafted": j.get("drafted"), "accepted": j.get("accepted"),
            "requests": j.get("requests"), "switch_state": j.get("switch_state"),
            "k_hist": {str(k): v for k, v in hist.items()},
            "acceptance": j.get("acceptance"),
            "switch_events": j.get("switch_events") or [],
            "mode": j.get("mode"), "fixed_k": j.get("fixed_k"),
            "changes_output": j.get("changes_output"),
            "chosen_k": j.get("chosen_k"), "best_k": j.get("best_k"),
            "last_utility": j.get("last_utility"),
            "step_time_seconds": j.get("step_time_seconds") or {}}


def judge_ok(status, expect=200):
    return status == expect


def judge_reject(status, text, expect=400):
    """True only for the expected error status whose JSON error message says
    the server is greedy only."""
    if status != expect:
        return False
    try:
        j = json.loads(text)
    except ValueError:
        return False
    err = j.get("error") or {}
    msg = err.get("message") if isinstance(err, dict) else None
    return isinstance(msg, str) and "v1 is greedy only" in msg


def judge_metrics(d):
    return (isinstance(d, dict) and isinstance(d.get("requests"), int)
            and isinstance(d.get("drafted"), int) and isinstance(d.get("accepted"), int))


# -------------------------------------------------------------- process plumbing


def gpu_busy_mib():
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=used_memory",
                          "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=10, check=True).stdout
    return sum(int(x) for x in out.split())


def game_running():
    return subprocess.run(["pgrep", "-f", "-i", "steam|minecraft|gamescope|proton|java"],
                          capture_output=True).returncode == 0


def wait_health(url, proc, tries=180, delay=2.0):
    for _ in range(tries):
        try:
            with urllib.request.urlopen(url.rstrip("/") + "/health", timeout=5) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        if proc.poll() is not None:
            return False
        time.sleep(delay)
    return False


def http_post(url, body, timeout=900):
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")


def http_get(url, timeout=30):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.status, r.read().decode("utf-8", "replace")


def server_argv(binary):
    """Same model and flags as run_check.py run_saint(), plus --saint-port for
    the HTTP front end. No prompt or output flag: the server reads requests."""
    return [binary, "-m", MODEL, "-c", "8192", "-ngl", "99", "--n-cpu-moe", "22",
            "-fa", "on", "-md", MTP_FILE, "--spec-type", "draft-mtp",
            "--spec-draft-n-max", "7", "--temp", "0", "--top-k", "1", "--seed", "1",
            "-n", "256", "-b", "4096", "--saint-mode", "adaptive",
            "--saint-port", str(PORT)]


def main():
    ap = argparse.ArgumentParser(description="Smoke driver for saint-spec-server: greedy and rejection checks over HTTP")
    ap.add_argument("--server", required=True, help="path to the built saint-spec-server binary")
    ap.add_argument("--out", required=True, help="NEW directory to create; must not exist")
    a = ap.parse_args()

    try:
        busy = gpu_busy_mib()
    except Exception as e:
        print("cannot check GPU state (%s); not starting GPU work" % e)
        return 3
    if busy > 512:
        print("GPU busy (%d MiB); nothing started." % busy)
        return 3
    if game_running():
        print("game running; not starting GPU work")
        return 4
    for f in (a.server, MODEL, MTP_FILE):
        if not os.path.exists(f):
            print("missing %s; nothing started." % f)
            return 6
    try:
        os.mkdir(a.out)
    except FileExistsError:
        print("output dir %s exists; refusing to reuse it" % a.out)
        return 5

    url = "http://%s:%d" % (HOST, PORT)
    log_path = os.path.join(a.out, "server.log")
    steps = {}
    with open(log_path, "x") as log:
        proc = subprocess.Popen(server_argv(a.server), stdout=log,
                                stderr=subprocess.STDOUT, env=REF_ENV)
    try:
        if not wait_health(url, proc):
            raise RuntimeError("server did not come up; see %s" % log_path)

        # 1. greedy completions
        status, text = http_post(url + "/v1/completions",
                                 build_completions_body(HAIKU_PROMPT, 32, 0))
        ok = judge_ok(status)
        parsed = parse_completion(text) if ok else None
        steps["completions-greedy"] = {
            "status": status,
            "text": parsed["text"] if parsed else None,
            "tok_s": tok_s(parsed["usage"]) if parsed else None,
            "pass": ok and bool(parsed and parsed["text"].strip()),
            "reason": ("HTTP %d, %s" % (status, "text returned" if parsed and parsed["text"].strip()
                                        else "no usable text"))}
        print("completions-greedy: %s" % steps["completions-greedy"]["reason"], flush=True)

        # 2. greedy chat completions, one user message
        status, text = http_post(url + "/v1/chat/completions",
                                 build_chat_body(HAIKU_PROMPT, 32))
        ok = judge_ok(status)
        parsed = parse_chat(text) if ok else None
        steps["chat-greedy"] = {
            "status": status,
            "text": parsed["text"] if parsed else None,
            "tok_s": tok_s(parsed["usage"]) if parsed else None,
            "pass": ok and bool(parsed and parsed["text"].strip()),
            "reason": ("HTTP %d, %s" % (status, "text returned" if parsed and parsed["text"].strip()
                                        else "no usable text"))}
        print("chat-greedy: %s" % steps["chat-greedy"]["reason"], flush=True)

        # 3. temperature 0.8 must be rejected
        status, text = http_post(url + "/v1/completions",
                                 build_completions_body(HAIKU_PROMPT, 32, 0.8))
        ok = judge_reject(status, text)
        steps["completions-reject"] = {
            "status": status,
            "text": text if not ok else None,
            "tok_s": None,
            "pass": ok,
            "reason": ("rejected as expected (400, greedy only)" if ok
                       else "NOT rejected; body: %s" % text[:200])}
        print("completions-reject: %s" % steps["completions-reject"]["reason"], flush=True)

        # 4. metrics
        status, text = http_get(url + "/metrics")
        ok = judge_ok(status)
        metrics = None
        if ok:
            try:
                metrics = parse_metrics(text)
            except ValueError:
                metrics = None
        steps["metrics"] = {
            "status": status,
            "text": None,
            "tok_s": None,
            "metrics": metrics,
            "pass": judge_metrics(metrics) if metrics else False,
            "reason": ("HTTP %d, metrics parsed" % status if metrics
                       else "HTTP %d, no usable metrics body" % status)}
        print("metrics: %s" % steps["metrics"]["reason"], flush=True)
    finally:
        proc.terminate()
        proc.wait()

    result = {"server": a.server, "model": MODEL, "draft": MTP_FILE,
              "host": HOST, "port": PORT, "steps": steps,
              "all_pass": all(s["pass"] for s in steps.values())}
    with open(os.path.join(a.out, "result.json"), "x") as f:
        json.dump(result, f, indent=1)
    print("all_pass=%s -> %s" % (result["all_pass"],
                                 os.path.join(a.out, "result.json")))
    return 0 if result["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())