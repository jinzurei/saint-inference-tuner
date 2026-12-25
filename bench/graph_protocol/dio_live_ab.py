#!/usr/bin/env python3
"""Step 8 live trial: direct I/O keep-or-revert A/B on Saint-started servers (A = direct I/O off, B = on).

Same crossover build, same flags as the fair update1 bar. One server at a time on port 18193, restarted when the arm
changes. Each measurement is one greedy request (long prefill prompt, 128 tokens, cache_prompt off), so prompt and
decode speed come from the same request and are reported separately. Writes only into a NEW directory. Deletes nothing.
"""
import argparse, json, os, subprocess, sys, time, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "src")); sys.path.insert(0, HERE)
from saint_observer import dio_check
import run_bench

ap = argparse.ArgumentParser()
ap.add_argument("--cache-mib", type=int, required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--max-pairs", type=int, default=12)
a = ap.parse_args()
os.mkdir(a.out)
BIN = "/home/jin/models/qwen4/direct-io-crossover/llama.cpp-src/bld/bin/llama-server"
MODEL = "/home/jin/models/qwen4/Qwen4-35B-A3B-Q4_K_M.gguf"
PORT = 18193
ARGS = ["-m", MODEL, "-c", "8192", "-np", "1", "-ngl", "99", "--n-cpu-moe", "22", "-fa", "on", "--cache-ram", "0",
        "--host", "127.0.0.1", "--port", str(PORT), "--metrics", "--moe-cache-mib", str(a.cache_mib),
        "--moe-cache-cpu-share", "0"]
PROMPT = [p for p in run_bench.load_prompts()["prompts"] if p["id"] == "long"][0] if isinstance(run_bench.load_prompts(), dict) else [p for p in run_bench.load_prompts() if p["id"] == "long"][0]
state = {"arm": None, "proc": None, "n": 0, "log_lines": {}}
records = []

def start(arm):
    if state["arm"] == arm:
        return
    if state["proc"] is not None:
        state["proc"].terminate(); state["proc"].wait(); time.sleep(3)
    state["n"] += 1
    log = os.path.join(a.out, "server-%02d-%s.log" % (state["n"], arm))
    env = dict(os.environ, LLAMA_MOE_CACHE_DIRECT_IO="1" if arm == "B" else "0")
    p = subprocess.Popen([BIN] + ARGS, env=env, stdout=open(log, "x"), stderr=subprocess.STDOUT)
    for _ in range(360):
        try:
            urllib.request.urlopen("http://127.0.0.1:%d/health" % PORT, timeout=2); break
        except Exception:
            if p.poll() is not None:
                raise SystemExit("server exited during load, see " + log)
            time.sleep(1)
    with open(log) as f:
        state["log_lines"][arm] = [l.strip() for l in f if "direct I/O" in l][:2]
    state["arm"], state["proc"] = arm, p

def measure(arm):
    start(arm)
    r = run_bench.one("http://127.0.0.1:%d" % PORT, PROMPT, 128)
    r["arm"] = arm; records.append(r)
    print(arm, "prompt %.1f decode %.2f md5 %s" % (r["prompt_tps"], r["decode_tps"], r["tokens_md5"][:8]), flush=True)
    return {"prompt_tps": r["prompt_tps"], "decode_tps": r["decode_tps"]}

try:
    measure("A"); measure("B")  # identity runs, also the warm-up
    ident = records[0]["tokens_md5"] == records[1]["tokens_md5"]
    res = dio_check.keep_or_revert(lambda: measure("A"), lambda: measure("B"), ident, max_pairs=a.max_pairs, warmup=0)
    ident_all = len({r["tokens_md5"] for r in records}) == 1
    out = {"decision": res["decision"], "reason": res["reason"], "summary": res["summary"],
           "identity_first_pair": ident, "identity_all_runs": ident_all, "engine_log": state["log_lines"],
           "cache_mib": a.cache_mib, "server_args": ARGS, "records": records, "ab": res["ab"]}
    with open(os.path.join(a.out, "result.json"), "x") as f:
        json.dump(out, f, indent=1)
    print("RESULT", res["summary"], "| identity all runs:", ident_all, flush=True)
finally:
    if state["proc"] is not None:
        state["proc"].terminate(); state["proc"].wait()
