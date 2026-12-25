#!/usr/bin/env python3
"""Item 24 live early-stop check driver (saint-spec adaptive SessionSwitch).

Runs the built saint-spec binary on the graph-protocol prompts code and prose
in three modes, greedy, seed 1, --ignore-eos, 256 tokens, one fresh process
per run, all inside the caller's GPU window and systemd scope:

- fixed-k0   no-draft reference (lossless default; no drafter loaded)
- fixed-k3   drafting always on, no early stop (the no-early-stop control)
- adaptive   per-step K policy WITH the session switch: drafting early-stops
             (switch_events gains "off") after three consecutive losing
             16-step windows (saint_policy.h SessionSwitch)

Checks per prompt: (1) did the switch fire in adaptive mode, (2) do the
adaptive tokens match the fixed-k3 (no-early-stop) tokens and the fixed-k0
(no-draft) tokens, first divergence index if not, (3) decode tok/s of each
mode for the measured time difference. Writes result.json and the per-run
--saint-out JSONs and logs into a NEW --out directory. Deletes nothing.

Gates: refuses when compute apps hold more than 512 MiB of GPU memory (exit 3)
or a game process is found in /proc cmdlines (exit 4). Standard library only.
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "graph_protocol"))
import run_bench  # noqa: E402  (prompts.json loader)

MODEL = "/home/jin/models/qwen4/Qwen4-35B-A3B-Q4_K_M.gguf"
MTP_FILE = "/home/jin/models/qwen4/mtp-Qwen4-35B-A3B-Q4_K_M.gguf"
LLAMA_BIN = "/home/jin/saint-update2-20261210-1905/llama-loop-src/bld/bin"
PROMPT_IDS = ("code", "prose")
N_PREDICT = 256
GPU_BUSY_MIB = 512
GAME_NAMES = ("steam", "minecraft", "gamescope", "proton", "java")

MODES = (("fixed-k0", ["--saint-mode", "fixed", "--saint-k", "0"]),
         ("fixed-k3", ["--saint-mode", "fixed", "--saint-k", "3"]),
         ("adaptive", ["--saint-mode", "adaptive"]))


def gpu_busy_mib():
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
                argv = [part.decode("utf-8", "replace").lower()
                        for part in f.read().split(b"\0") if part]
            exe = os.path.basename(os.readlink(os.path.join("/proc", pid, "exe"))).lower()
        except OSError:
            continue
        names = {exe}
        if argv:
            names.add(os.path.basename(argv[0]))
        for name in GAME_NAMES:
            if any(name in n for n in names):
                hits.append("%s (pid %s)" % (name, pid))
                break
    return hits


def run_saint(saint_spec, mode_args, prompt_text, saint_out, n_predict, log_path):
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = LLAMA_BIN + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    argv = [saint_spec, "-m", MODEL, "-c", "8192", "-ngl", "99", "--n-cpu-moe", "22",
            "-fa", "on", "-md", MTP_FILE, "--spec-type", "draft-mtp",
            "--spec-draft-n-max", "7", "--temp", "0", "--top-k", "1", "--seed", "1",
            "-n", str(n_predict), "-b", "4096", "--ignore-eos",
            "-p", prompt_text, "--saint-out", saint_out] + mode_args
    with open(log_path, "x") as log:
        rc = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT,
                            env=env, timeout=1800).returncode
    if rc != 0:
        raise RuntimeError("saint-spec exited %d; see %s" % (rc, log_path))
    with open(saint_out) as f:
        return json.load(f)


def first_diff(a, b):
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return None if len(a) == len(b) else n


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--saint-spec", required=True)
    ap.add_argument("--out", required=True, help="NEW directory; must not exist")
    ap.add_argument("--n-predict", type=int, default=N_PREDICT)
    a = ap.parse_args()

    busy = gpu_busy_mib()
    if busy is None:
        print("GPU state unknown; nothing started.")
        return 3
    if busy > GPU_BUSY_MIB:
        print("GPU busy (%d MiB); nothing started." % busy)
        return 3
    games = game_running()
    if games:
        print("game running (%s); nothing started." % ", ".join(games))
        return 4
    for f in (MODEL, MTP_FILE, a.saint_spec):
        if not os.path.exists(f):
            print("missing %s; nothing started." % f)
            return 6
    try:
        os.makedirs(a.out, exist_ok=False)
    except FileExistsError:
        print("output dir %s exists; refusing to reuse it" % a.out)
        return 5

    prompts = [p for p in run_bench.load_prompts() if p["id"] in PROMPT_IDS]
    runs = {}
    for mode, mode_args in MODES:
        for p in prompts:
            pid = p["id"]
            used = gpu_busy_mib()
            if used is None or used > GPU_BUSY_MIB:
                print("GPU became busy before %s/%s; stopping." % (mode, pid))
                return 3
            saint_out = os.path.join(a.out, "saint-%s-%s.json" % (mode, pid))
            log_path = os.path.join(a.out, "saint-%s-%s.log" % (mode, pid))
            t0 = time.time()
            j = run_saint(a.saint_spec, mode_args, p["prompt"], saint_out,
                          a.n_predict, log_path)
            runs.setdefault(mode, {})[pid] = {
                "decode_tps": j.get("decode_tps"),
                "prompt_tps": j.get("prompt_tps"),
                "n_drafted": j.get("n_drafted"),
                "n_accept": j.get("n_accept"),
                "k_hist": j.get("k_hist"),
                "switch_events": j.get("switch_events"),
                "best_k": j.get("best_k"),
                "last_utility": j.get("last_utility"),
                "wall_s": round(time.time() - t0, 1),
                "n_tokens": len(j.get("tokens") or []),
            }
            runs[mode][pid]["_tokens"] = j.get("tokens") or []
            print("%s %-6s decode %s t/s switch=%s"
                  % (mode, pid, j.get("decode_tps"),
                     j.get("switch_events")), flush=True)

    result = {"model": MODEL, "draft": MTP_FILE, "saint_spec": a.saint_spec,
              "n_predict": a.n_predict, "prompts": PROMPT_IDS, "prompts_detail": {},
              "early_stop": {}, "token_compare": {}, "speed": {}}
    for pid in PROMPT_IDS:
        tok = {mode: runs[mode][pid].pop("_tokens") for mode in runs}
        result["prompts_detail"][pid] = {mode: runs[mode][pid] for mode in runs}
        result["early_stop"][pid] = {
            "adaptive_switch_events": runs["adaptive"][pid]["switch_events"],
            "triggered": bool(runs["adaptive"][pid]["switch_events"]),
        }
        result["token_compare"][pid] = {
            "adaptive_vs_fixed_k3_first_diff": first_diff(tok["adaptive"], tok["fixed-k3"]),
            "adaptive_vs_fixed_k0_first_diff": first_diff(tok["adaptive"], tok["fixed-k0"]),
            "fixed_k3_vs_fixed_k0_first_diff": first_diff(tok["fixed-k3"], tok["fixed-k0"]),
            "lengths": {mode: len(tok[mode]) for mode in tok},
        }
        result["speed"][pid] = {mode: runs[mode][pid]["decode_tps"] for mode in runs}
    with open(os.path.join(a.out, "result.json"), "x") as f:
        json.dump(result, f, indent=1)
    print("wrote %s" % os.path.join(a.out, "result.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
