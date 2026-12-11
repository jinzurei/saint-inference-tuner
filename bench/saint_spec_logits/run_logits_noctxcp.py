#!/usr/bin/env python3
"""Logits-level diagnostic: saint-spec fixed K=0 vs a fresh stock llama-server on the prose and long prompts.

Dumps the top logits at generated position 15 (prose) and 25 (long), where saint-spec K=0 first diverges
from the reference. Reference side: /completion with n_probs=10 (log-probabilities, same ordering and
same gaps as raw logits). saint-spec side: --saint-dump-logits N (raw top-5 logits, stderr).
Run only in a GPU window. Writes only into a NEW --out directory and deletes nothing.
"""
import argparse, json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "saint_spec_check"))
import run_check as rc  # noqa: E402

CASES = (("prose", 15), ("long", 25))
N_PREDICT = 32


def ref_dump(url, p, pos, out):
    import subprocess
    log = open(os.path.join(out, "reference-server-%s.log" % p["id"]), "x")
    proc = subprocess.Popen([rc.REF_SERVER, "-m", rc.MODEL, "-c", "8192", "-np", "1", "-ngl", "99", "--n-cpu-moe", "22", "-fa", "on",
                             "--cache-ram", "0", "--host", "127.0.0.1", "--port", str(rc.PORT), "--metrics", "-b", "4096",
                             "--ctx-checkpoints", "0"], stdout=log, stderr=subprocess.STDOUT, env=rc.REF_ENV)
    try:
        if not rc.wait_health(url, proc):
            raise RuntimeError("reference server did not come up")
        body = {"prompt": p["prompt"], "n_predict": N_PREDICT, "temperature": 0.0, "top_k": 1,
                "top_p": 1.0, "min_p": 0.0, "repeat_penalty": 1.0, "seed": 1, "cache_prompt": False,
                "return_tokens": True, "stream": False, "ignore_eos": True, "n_probs": 10}
        r = rc.run_bench.http(url.rstrip("/") + "/completion", body)
    finally:
        proc.terminate(); proc.wait(); log.close()
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saint-spec", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=False)
    prompts = {p["id"]: p for p in rc.run_bench.load_prompts()}
    url = "http://127.0.0.1:%d" % rc.PORT
    result = {}
    for pid, pos in CASES:
        p = prompts[pid]
        pf = os.path.join(a.out, "prompt-%s.txt" % pid)
        with open(pf, "x") as f:
            f.write(p["prompt"])
        r = ref_dump(url, p, pos, a.out)
        with open(os.path.join(a.out, "reference-%s.json" % pid), "x") as f:
            json.dump(r, f, indent=1)
        cp = r.get("completion_probabilities") or []
        entry = cp[pos] if len(cp) > pos else None
        ref_top = None
        if entry:
            tl = entry.get("top_logprobs") or entry.get("top_probs") or []
            ref_top = [(t.get("id"), t.get("logprob", t.get("prob"))) for t in tl]
        ref_tokens = r.get("tokens") or []
        j = rc.run_saint(a.saint_spec, ["--saint-mode", "fixed", "--saint-k", "0", "--saint-dump-logits", str(pos)],
                         pf, os.path.join(a.out, "saint-k0-%s.json" % pid), N_PREDICT,
                         os.path.join(a.out, "saint-k0-%s.log" % pid))
        txt = open(os.path.join(a.out, "saint-k0-%s.log" % pid), errors="replace").read()
        m = re.search(r"saint-dump-logits pos %d top-\d+:(.*)" % pos, txt)
        saint_top = None
        if m:
            nums = m.group(1).split()
            saint_top = [(int(nums[i]), float(nums[i + 1])) for i in range(0, len(nums) - 1, 2)]
        st = j.get("tokens") or []
        n = min(len(ref_tokens), len(st))
        fd = next((i for i in range(n) if ref_tokens[i] != st[i]), None)
        result[pid] = {"pos": pos, "first_diff": fd, "ref_tokens_head": ref_tokens[:pos + 2], "saint_tokens_head": st[:pos + 2],
                       "ref_top_logprobs": ref_top, "saint_top_logits": saint_top}
        print(pid, "first_diff", fd, "ref top", ref_top and ref_top[:4], "saint top", saint_top and saint_top[:4], flush=True)
    with open(os.path.join(a.out, "result.json"), "x") as f:
        json.dump(result, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
