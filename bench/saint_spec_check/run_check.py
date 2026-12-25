#!/usr/bin/env python3
"""saint-spec identity check driver: does drafting keep the target's greedy output?

Compares the saint-spec engine (engine/saint-spec, draft-mtp drafting) against the
reference llama-server from the same source tree, on the graph-protocol prompts code,
prose and long, greedy decoding, 256 tokens.

Flow: (1) for each prompt start a FRESH reference llama-server (its OWN instance, port
18194), record its greedy token ids, stop it; (2) run the saint-spec binary given by --saint-spec in three
modes (fixed K=0, fixed K=3, adaptive) with -md MTP --spec-type draft-mtp
--spec-draft-n-max 7 and the same sampling (--temp 0 --top-k 1 --seed 1), each run writing
a NEW --saint-out JSON; (3) compare token prefixes with compare_prefix() and write
result.json with per-mode decode/prompt tok/s and the identity verdicts.

Run it only in a GPU window. It refuses when GPU memory is held (exit 3) or a game runs
(exit 4), writes only into a NEW directory given by --out (exit 5 if it exists), stops only
the server it started, and deletes nothing. Model files are only read.

Standard library only.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "graph_protocol"))
import run_bench  # noqa: E402  (path set up above)

REF_SERVER = "/home/jin/saint-update2-20261210-1905/llama-loop-src/bld/bin/llama-server"
MODEL = "/home/jin/models/qwen4/Qwen4-35B-A3B-Q4_K_M.gguf"
MTP_FILE = "/home/jin/models/qwen4/mtp-Qwen4-35B-A3B-Q4_K_M.gguf"
PORT = 18194
PROMPT_IDS = ("code", "prose", "long")
N_PREDICT = 256
MIN_PREFIX = 200
MODES = (("fixed-k0", ["--saint-mode", "fixed", "--saint-k", "0"]),
         ("fixed-k3", ["--saint-mode", "fixed", "--saint-k", "3"]),
         ("adaptive", ["--saint-mode", "adaptive"]))


def compare_prefix(ref_tokens, cand_tokens, cand_eos=False, min_len=MIN_PREFIX):
    """Identity between a reference and a candidate token stream.

    Identical means: equal over the shorter length, and that length is at
    least min_len, unless the candidate stopped at eos (a shorter stream that
    ended naturally still counts). Returns a dict with identical, compared,
    first_diff and a plain reason.
    """
    n = min(len(ref_tokens), len(cand_tokens))
    for i in range(n):
        if ref_tokens[i] != cand_tokens[i]:
            return {"identical": False, "compared": i, "first_diff": i,
                    "reason": "streams diverge at token %d" % i}
    if n < min_len and not cand_eos:
        return {"identical": False, "compared": n, "first_diff": None,
                "reason": ("only %d tokens to compare (need %d) and the "
                           "candidate did not stop at eos" % (n, min_len))}
    note = " (candidate stopped at eos)" if n < min_len else ""
    return {"identical": True, "compared": n, "first_diff": None,
            "reason": "identical over %d tokens%s" % (n, note)}


def median(xs):
    xs = sorted(x for x in xs if isinstance(x, (int, float)))
    if not xs:
        return None
    n = len(xs)
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2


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


def greedy_one(url, p, n_predict):
    """One greedy completion against the reference server, keeping the raw token ids.

    Same request body as run_bench.one (greedy: temperature 0, top_k 1, seed 1)."""
    body = {"prompt": p["prompt"], "n_predict": n_predict, "temperature": 0.0, "top_k": 1,
            "top_p": 1.0, "min_p": 0.0, "repeat_penalty": 1.0, "seed": 1,
            "cache_prompt": False, "return_tokens": True, "stream": False,
            "ignore_eos": True}
    r = run_bench.http(url.rstrip("/") + "/completion", body)
    toks = r.get("tokens") or []
    tim = r.get("timings", {})
    return {"id": p["id"], "class": p["class"], "tokens": toks,
            "n_tokens": len(toks),
            "tokens_md5": hashlib.md5(json.dumps(toks).encode()).hexdigest(),
            "prompt_tps": tim.get("prompt_per_second"),
            "decode_tps": tim.get("predicted_per_second")}


# CUDA/ggml libraries of the same tree the reference server and saint-spec were built from
REF_ENV = dict(os.environ, LD_LIBRARY_PATH="/home/jin/saint-update2-20261210-1905/llama-loop-src/bld/bin:/opt/cuda/targets/x86_64-linux/lib")


def _start_reference(log_path):
    log = open(log_path, "x")
    proc = subprocess.Popen([REF_SERVER, "-m", MODEL, "-c", "8192", "-np", "1",
                             "-ngl", "99", "--n-cpu-moe", "22", "-fa", "on",
                             "--cache-ram", "0", "--host", "127.0.0.1",
                             "--port", str(PORT), "--metrics", "-b", "4096"],  # same -b as saint-spec
                            stdout=log, stderr=subprocess.STDOUT, env=REF_ENV)
    return proc, log


def reference_tokens(url, prompts, n_predict, log_path):
    """Record greedy tokens per prompt from the reference server.

    The reference server is started FRESH for each prompt (its own log file,
    <log_path stem>-<prompt id>.log) and stopped after it, so every prompt runs
    as the server's first task on a fresh slot 0, the same state saint-spec
    starts from. A reused slot made prose and long diverge (IDENTITY-NOTES-3.md).
    Stops only the server it started."""
    stem = log_path[:-4] if log_path.endswith(".log") else log_path
    out = {}
    for p in prompts:
        plog = "%s-%s.log" % (stem, p["id"])
        proc, log = _start_reference(plog)
        try:
            if not wait_health(url, proc):
                raise RuntimeError("reference server did not come up; see %s" % plog)
            r = greedy_one(url, p, n_predict)
            out[p["id"]] = r
            print("reference %-6s %d tokens md5 %s decode %s t/s (fresh server)" % (
                p["id"], r["n_tokens"], r["tokens_md5"][:8], r["decode_tps"]), flush=True)
        finally:
            proc.terminate()
            proc.wait()
            log.close()
    return out


def run_saint(saint_spec, mode_args, prompt_file, saint_out, n_predict, log_path):
    argv = [saint_spec, "-m", MODEL, "-c", "8192", "-ngl", "99", "--n-cpu-moe", "22",
            "-fa", "on", "-md", MTP_FILE, "--spec-type", "draft-mtp",
            "--spec-draft-n-max", "7", "--temp", "0", "--top-k", "1", "--seed", "1",
            "-n", str(n_predict), "-b", "4096",
            # -p with the exact text: llama.cpp -f drops the trailing newline, which shifted every output by one token
            "-p", open(prompt_file, encoding="utf-8").read(), "--saint-out", saint_out] + mode_args
    with open(log_path, "x") as log:
        rc = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, env=REF_ENV,
                            timeout=7200).returncode
    if rc != 0:
        raise RuntimeError("saint-spec exited %d; see %s" % (rc, log_path))
    with open(saint_out) as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--saint-spec", required=True, help="path to the built saint-spec binary")
    ap.add_argument("--out", required=True, help="NEW directory to create; must not exist")
    ap.add_argument("--n-predict", type=int, default=N_PREDICT)
    ap.add_argument("--min-prefix", type=int, default=MIN_PREFIX)
    ap.add_argument("--ignore-eos", action="store_true",
                    help="pass --ignore-eos to saint-spec, matching the reference server's ignore_eos: true, so it never stops early on EOS")
    ap.add_argument("--modes", default="fixed-k0,fixed-k3,adaptive",
                    help="comma list of modes to run (default all three)")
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
    for f in (REF_SERVER, MODEL, MTP_FILE, a.saint_spec):
        if not os.path.exists(f):
            print("missing %s; nothing started." % f)
            return 6
    try:
        os.makedirs(a.out, exist_ok=False)
    except FileExistsError:
        print("output dir %s exists; refusing to reuse it" % a.out)
        return 5

    prompts = [p for p in run_bench.load_prompts() if p["id"] in PROMPT_IDS]
    prompt_files = {}
    for p in prompts:
        pf = os.path.join(a.out, "prompt-%s.txt" % p["id"])
        with open(pf, "x") as f:
            f.write(p["prompt"])
        prompt_files[p["id"]] = pf

    url = "http://127.0.0.1:%d" % PORT
    ref = reference_tokens(url, prompts, a.n_predict,
                           os.path.join(a.out, "reference-server.log"))
    with open(os.path.join(a.out, "reference.json"), "x") as f:
        json.dump(ref, f, indent=1)

    modes = {}
    wanted = a.modes.split(",")
    for mode, mode_args in [m for m in MODES if m[0] in wanted]:
        per_prompt = {}
        for p in prompts:
            pid = p["id"]
            saint_out = os.path.join(a.out, "saint-%s-%s.json" % (mode, pid))
            j = run_saint(a.saint_spec, mode_args + (["--ignore-eos"] if a.ignore_eos else []),
                          prompt_files[pid], saint_out,
                          a.n_predict,
                          os.path.join(a.out, "saint-%s-%s.log" % (mode, pid)))
            cmp = compare_prefix(ref[pid]["tokens"], j.get("tokens") or [],
                                 bool(j.get("eos")), a.min_prefix)
            per_prompt[pid] = {"decode_tps": j.get("decode_tps"),
                               "prompt_tps": j.get("prompt_tps"),
                               "n_drafted": j.get("n_drafted"),
                               "n_accept": j.get("n_accept"),
                               "eos": bool(j.get("eos")), "compare": cmp}
            print("%s %-6s decode %s t/s %s" % (mode, pid, j.get("decode_tps"),
                                                cmp["reason"]), flush=True)
        modes[mode] = {"per_prompt": per_prompt,
                       "decode_tps_median": median([v["decode_tps"] for v in per_prompt.values()]),
                       "prompt_tps_median": median([v["prompt_tps"] for v in per_prompt.values()]),
                       "identical_all": all(v["compare"]["identical"] for v in per_prompt.values())}

    result = {"reference_server": REF_SERVER, "saint_spec": a.saint_spec,
              "model": MODEL, "draft": MTP_FILE, "port": PORT,
              "n_predict": a.n_predict, "min_prefix": a.min_prefix,
              "reference": {pid: {k: v for k, v in r.items() if k != "tokens"}
                            for pid, r in ref.items()},
              "modes": modes,
              "identical_all": all(m["identical_all"] for m in modes.values())}
    with open(os.path.join(a.out, "result.json"), "x") as f:
        json.dump(result, f, indent=1)
    print("identical_all=%s -> %s" % (result["identical_all"],
                                      os.path.join(a.out, "result.json")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
