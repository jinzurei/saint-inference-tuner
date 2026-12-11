#!/usr/bin/env python3
"""Step 33 A/B runner: mmap vs direct I/O on a looped model (Inkling-2-Mini).

See PLAN.md in this directory for the arms, prompts, reps and the pass rule.
Run by hand in a GPU window: python3 bench/ab_step33/run_ab.py
The runner refuses to start when the GPU is busy or a game is running, creates
a NEW output directory bench/ab_step33/out-YYYYMMDD-HHMMSS, and writes only
into it. It deletes nothing and changes no boot, service or engine setting.

Standard library only, Python 3.9.
"""
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "src"))
from saint_observer import speedcheck  # noqa: E402  (step-5 paired A/B)

SERVER = "/home/jin/llama.cpp/opt/llama-b12977/llama-server"
SERVER_LIB = "/home/jin/llama.cpp/opt/llama-b12977"
CUDART_LIB = "/home/jin/llama.cpp/opt/cudart-llama-b12977-bin-ubuntu-cuda-12.8-x64"
MODEL = "/home/jin/models/inkling2-mini-20261210-1905/Inkling-2-Mini-IQ4_NL.gguf"
RUN_BENCH = os.path.join(REPO, "bench", "graph_protocol", "run_bench.py")
PORT = 18191
MAX_PAIRS = 12
GPU_BUSY_MIB = 512
GAME_NAMES = ("steam", "minecraft", "gamescope", "proton", "java")

COMMON = ["-m", MODEL, "-c", "8192", "-np", "1", "-ngl", "99",
          "--n-cpu-moe", "22", "-fa", "on", "--cache-ram", "0",
          "--host", "127.0.0.1", "--port", str(PORT), "--metrics"]


def fail(code, msg):
    print(msg)
    sys.exit(code)


def gpu_busy_mib():
    """MiB of GPU memory held by compute apps; None when it cannot be read
    (fail-safe: unknown means treat the GPU as busy)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=used_memory",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    total = 0
    for line in out.splitlines():
        line = line.strip()
        if line.isdigit():
            total += int(line)
    return total


def game_running():
    """Running game processes, found by scanning /proc cmdlines (read only)."""
    hits = []
    try:
        pids = os.listdir("/proc")
    except OSError:
        return ["(cannot scan /proc)"]
    for pid in pids:
        if not pid.isdigit():
            continue
        try:
            with open(os.path.join("/proc", pid, "cmdline"), "rb") as f:
                cmd = f.read().decode("utf-8", "replace").lower()
        except OSError:
            continue
        for name in GAME_NAMES:
            if name in cmd:
                hits.append("%s (pid %s)" % (name, pid))
                break
    return hits


def check_gates():
    used = gpu_busy_mib()
    if used is None:
        fail(3, "GPU state unknown (nvidia-smi did not answer); nothing started.")
    if used > GPU_BUSY_MIB:
        fail(3, "GPU busy (%d MiB held by compute apps); nothing started." % used)
    games = game_running()
    if games:
        fail(4, "game running (%s); not starting GPU work." % ", ".join(games))
    for path in (SERVER, MODEL, RUN_BENCH):
        if not os.path.exists(path):
            fail(6, "missing %s; nothing started." % path)


def server_env():
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = SERVER_LIB + os.pathsep + CUDART_LIB
    return env


def wait_health(proc, seconds=360):
    url = "http://127.0.0.1:%d/health" % PORT
    deadline = time.time() + seconds
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                if r.status == 200:
                    return True
        except (urllib.error.URLError, OSError):
            pass
        if proc.poll() is not None:
            return False
        time.sleep(2)
    return False


def stop_server(proc):
    """Stop only the server this runner started."""
    proc.terminate()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def measure_factory(arm, extra_flags, out_dir, log, md5_log, counters):
    """One measure function for speedcheck.run_ab: start a fresh server for
    this arm, run one run_bench pass (6 prompts x 1 rep), return the medians
    and record the per-prompt token md5s for the identity check."""

    def measure():
        counters[arm] += 1
        run_id = "run-%03d-%s" % (counters[arm], arm)
        run_dir = os.path.join(out_dir, run_id)
        os.makedirs(run_dir)  # new dir per arm run; must not exist
        cmd = [SERVER] + COMMON + list(extra_flags)
        log.write("%s: %s\n" % (run_id, " ".join(cmd)))
        log.flush()
        with open(os.path.join(run_dir, "server.log"), "x") as sf:
            proc = subprocess.Popen(cmd, stdout=sf,
                                    stderr=subprocess.STDOUT, env=server_env())
        try:
            if not wait_health(proc):
                log.write("%s: server exited during load\n" % run_id)
                log.flush()
                fail(7, "%s server failed to come up; see %s"
                     % (run_id, os.path.join(run_dir, "server.log")))
            bench_out = os.path.join(run_dir, "bench")
            bench = subprocess.run(
                [sys.executable, RUN_BENCH,
                 "--url", "http://127.0.0.1:%d" % PORT,
                 "--label", run_id, "--out", bench_out,
                 "--server-cmd", " ".join(cmd),
                 "--server-env", "LD_LIBRARY_PATH=" + server_env()["LD_LIBRARY_PATH"],
                 "--reps", "1"],
                capture_output=True, text=True, timeout=7200)
            with open(os.path.join(run_dir, "bench.log"), "x") as bf:
                bf.write(bench.stdout)
                bf.write(bench.stderr)
            with open(os.path.join(bench_out, "summary.json"),
                      encoding="utf-8") as f:
                summary = json.load(f)
            for pid, pp in summary["per_prompt"].items():
                md5_log.setdefault(pid, set()).update(pp["tokens_md5"])
            got = {"prompt_tps": summary["prompt_tps_median_long"],
                   "decode_tps": summary["decode_tps_median_all"]}
            log.write("%s: decode %.2f tok/s, long-prefill %.1f tok/s\n"
                      % (run_id, got["decode_tps"] or -1,
                         got["prompt_tps"] or -1))
            log.flush()
            return got
        finally:
            stop_server(proc)
            time.sleep(10)

    return measure


def decide(ab, identity_ok):
    """The step-8 keep-or-revert rule (dio_check.keep_or_revert), applied to
    the already-run A/B. A = mmap (current), B = dio (candidate)."""
    pr = ab["intervals"]["prompt_tps"]
    dc = ab["intervals"]["decode_tps"]
    prompt_worse = pr["n"] > 0 and pr["upper"] < 0
    if not identity_ok:
        return "revert", "output differs between mmap and dio arms"
    if ab["verdict"] == "B faster" and not prompt_worse:
        return "keep", "decode faster, prompt not worse"
    if ab["verdict"] == "B faster":
        return "ask", "decode faster but prompt slower; your call"
    return "revert", "no clear decode win (%s); stay on mmap" % ab["verdict"]


def main():
    check_gates()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_dir = os.path.join(HERE, "out-" + stamp)
    try:
        os.makedirs(out_dir)  # NEW dir only; never an existing path
    except OSError:
        fail(5, "output dir %s already exists; nothing started." % out_dir)

    md5_log = {}
    counters = {"A": 0, "B": 0}
    with open(os.path.join(out_dir, "launch.log"), "x") as log:
        log.write("step 33 A/B: A=mmap (current), B=dio, started %s\n" % stamp)
        measure_a = measure_factory("A", ["-lm", "mmap"], out_dir, log,
                                    md5_log, counters)
        measure_b = measure_factory("B", ["-lm", "dio"], out_dir, log,
                                    md5_log, counters)
        ab = speedcheck.run_ab(measure_a, measure_b, max_pairs=MAX_PAIRS,
                               warmup=0, alpha=0.05, metric="decode_tps",
                               min_pairs=3)
        identity_ok = all(len(v) == 1 for v in md5_log.values()) and bool(md5_log)
        decision, reason = decide(ab, identity_ok)
        result = {"arms": {"A": "-lm mmap (current default)",
                           "B": "-lm dio (candidate)"},
                  "identity_ok": identity_ok,
                  "decision": decision, "reason": reason, "ab": ab}
        with open(os.path.join(out_dir, "ab_result.json"), "x") as f:
            json.dump(result, f, indent=1)
        med = ab.get("median_rel_diff", {})
        pr = ab["intervals"]["prompt_tps"]
        dc = ab["intervals"]["decode_tps"]
        lines = ["# Step 33 A/B result: mmap (A) vs direct I/O (B)",
                 "",
                 "decision: %s (%s)" % (decision, reason),
                 "verdict (decode): %s" % ab["verdict"],
                 "pairs run: %d" % len(ab["pairs"]),
                 "token identity across arms (all 6 prompts): %s"
                 % ("identical" if identity_ok else "DIFFERS"),
                 "",
                 "median relative diff of B vs A:",
                 "  decode tok/s: %s" % _pct(med.get("decode_tps")),
                 "  prompt tok/s (long prefill): %s" % _pct(med.get("prompt_tps")),
                 "",
                 "95% anytime-valid intervals (lower to upper):",
                 "  decode: %s to %s (n=%d)"
                 % (_pct(dc["lower"]), _pct(dc["upper"]), dc["n"]),
                 "  prompt: %s to %s (n=%d)"
                 % (_pct(pr["lower"]), _pct(pr["upper"]), pr["n"]),
                 "",
                 "Prompt tok/s and decode tok/s are kept separate; the pass rule",
                 "is in PLAN.md. Default stays mmap unless decision is keep."]
        with open(os.path.join(out_dir, "report.md"), "x") as f:
            f.write("\n".join(lines) + "\n")
        log.write("decision %s: %s\n" % (decision, reason))
    print("ALL DONE %s (decision: %s)" % (out_dir, decision))
    return 0


def _pct(x):
    return "n/a" if x is None else "%+.1f%%" % (100 * x)


if __name__ == "__main__":
    sys.exit(main())
