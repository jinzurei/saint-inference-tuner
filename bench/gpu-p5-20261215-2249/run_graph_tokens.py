#!/usr/bin/env python3
"""graph-v1 runner that also records full token ID lists per prompt per repetition.

Reuses bench/graph_protocol/run_bench.py for HTTP, prompts, GPU snapshots, and medians.
Writes only into a NEW directory (refuses an existing path). Never deletes anything.
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "bench", "graph_protocol"))
import run_bench


def one_with_tokens(url, p, n_predict):
    body = {
        "prompt": p["prompt"], "n_predict": n_predict, "temperature": 0.0, "top_k": 1,
        "top_p": 1.0, "min_p": 0.0, "repeat_penalty": 1.0, "seed": 1,
        "cache_prompt": False, "return_tokens": True, "stream": False, "ignore_eos": True,
    }
    t0 = time.time()
    r = run_bench.http(url.rstrip("/") + "/completion", body)
    wall = time.time() - t0
    tim = r.get("timings", {})
    toks = r.get("tokens") or []
    text = r.get("content", "")
    rec = {
        "id": p["id"], "class": p["class"], "wall_s": round(wall, 4),
        "prompt_n": tim.get("prompt_n"), "prompt_tps": tim.get("prompt_per_second"),
        "decode_n": tim.get("predicted_n"), "decode_tps": tim.get("predicted_per_second"),
        "draft_n": tim.get("draft_n"), "draft_accepted": tim.get("draft_n_accepted"),
        "text_md5": hashlib.md5(text.encode()).hexdigest(),
        "tokens_md5": hashlib.md5(json.dumps(toks).encode()).hexdigest(),
        "n_tokens": len(toks),
    }
    tok_rec = {"id": p["id"], "class": p["class"], "n_tokens": len(toks), "tokens": toks}
    return rec, tok_rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--server-cmd", default="")
    ap.add_argument("--server-env", default="")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--n-predict", type=int, default=256)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=False)
    prompts = run_bench.load_prompts()
    meta = {
        "protocol": run_bench.PROTOCOL_VERSION, "label": a.label, "url": a.url,
        "server_cmd": a.server_cmd, "server_env": a.server_env, "reps": a.reps,
        "n_predict": a.n_predict, "host": platform.node(),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "gpu_before": run_bench.gpu_snapshot(),
    }
    try:
        meta["props"] = {
            k: v for k, v in run_bench.http(a.url.rstrip("/") + "/props", timeout=30).items()
            if k in ("build_info", "model_path", "default_generation_settings", "total_slots", "n_ctx")
        }
    except Exception as e:
        meta["props_error"] = str(e)
    runs = []
    with open(os.path.join(a.out, "runs.jsonl"), "x") as f, open(os.path.join(a.out, "tokens.jsonl"), "x") as tf:
        w, wt = one_with_tokens(a.url, prompts[0], 32)
        w["warmup"] = True
        wt["warmup"] = True
        f.write(json.dumps(w) + "\n")
        tf.write(json.dumps(wt) + "\n")
        tf.flush()
        for rep in range(a.reps):
            for p in prompts:
                r, rt = one_with_tokens(a.url, p, a.n_predict)
                r["rep"] = rep
                rt["rep"] = rep
                runs.append(r)
                f.write(json.dumps(r) + "\n")
                tf.write(json.dumps(rt) + "\n")
                f.flush()
                tf.flush()
                print("%s rep%d %-10s prompt %7.1f t/s  decode %6.2f t/s  md5 %s" % (
                    a.label, rep, p["id"], r["prompt_tps"] or -1, r["decode_tps"] or -1, r["tokens_md5"][:8]), flush=True)
    meta["gpu_after"] = run_bench.gpu_snapshot()
    meta["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    summary = {"label": a.label, "per_prompt": {}, "identity_across_reps": True}
    for p in prompts:
        rs = [r for r in runs if r["id"] == p["id"]]
        md5s = sorted(set(r["tokens_md5"] for r in rs))
        if len(md5s) != 1:
            summary["identity_across_reps"] = False
        summary["per_prompt"][p["id"]] = {
            "class": p["class"],
            "prompt_tps_median": run_bench.median([r["prompt_tps"] for r in rs]),
            "decode_tps_median": run_bench.median([r["decode_tps"] for r in rs]),
            "tokens_md5": md5s,
        }
    summary["decode_tps_median_all"] = run_bench.median([r["decode_tps"] for r in runs])
    summary["prompt_tps_median_long"] = run_bench.median([r["prompt_tps"] for r in runs if r["class"] == "long-prefill"])
    with open(os.path.join(a.out, "meta.json"), "x") as f:
        json.dump(meta, f, indent=1)
    with open(os.path.join(a.out, "summary.json"), "x") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({
        "decode_tps_median_all": summary["decode_tps_median_all"],
        "prompt_tps_median_long": summary["prompt_tps_median_long"],
        "identity_across_reps": summary["identity_across_reps"],
    }))


if __name__ == "__main__":
    sys.exit(main())
