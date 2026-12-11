#!/usr/bin/env python3
"""Saint graph benchmark: one fixed protocol for base / update 1 / update 2 (see PROTOCOL.md).

Standard library only. Talks to a running llama-server over HTTP (/completion, /props, /health).
Writes only into a NEW directory it creates (refuses an existing path). Never deletes anything.
"""
import argparse, hashlib, json, os, platform, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
PROTOCOL_VERSION = "graph-v1"


def http(url, body=None, timeout=900):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def gpu_snapshot():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw,power.limit,clocks.sm",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=10).stdout.strip()
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=10).stdout.strip()
        return {"gpu": out, "apps": apps}
    except Exception as e:  # nvidia-smi missing is fine
        return {"error": str(e)}


def load_prompts():
    with open(os.path.join(HERE, "prompts.json")) as f:
        return json.load(f)


def one(url, p, n_predict):
    body = {"prompt": p["prompt"], "n_predict": n_predict, "temperature": 0.0, "top_k": 1, "top_p": 1.0, "min_p": 0.0,
            "repeat_penalty": 1.0, "seed": 1, "cache_prompt": False, "return_tokens": True, "stream": False,
            "ignore_eos": True}
    t0 = time.time()
    r = http(url.rstrip("/") + "/completion", body)
    wall = time.time() - t0
    tim = r.get("timings", {})
    toks = r.get("tokens") or []
    text = r.get("content", "")
    return {"id": p["id"], "class": p["class"], "wall_s": round(wall, 4),
            "prompt_n": tim.get("prompt_n"), "prompt_tps": tim.get("prompt_per_second"),
            "decode_n": tim.get("predicted_n"), "decode_tps": tim.get("predicted_per_second"),
            "draft_n": tim.get("draft_n"), "draft_accepted": tim.get("draft_n_accepted"),
            "text_md5": hashlib.md5(text.encode()).hexdigest(),
            "tokens_md5": hashlib.md5(json.dumps(toks).encode()).hexdigest(), "n_tokens": len(toks)}


def median(xs):
    xs = sorted(x for x in xs if isinstance(x, (int, float)))
    if not xs:
        return None
    n = len(xs)
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--label", required=True, help="base | update1 | update1-control | update2 | other")
    ap.add_argument("--out", required=True, help="new directory to create; must not exist")
    ap.add_argument("--server-cmd", default="", help="exact server command line, recorded verbatim")
    ap.add_argument("--server-env", default="", help="env vars that matter, recorded verbatim")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--n-predict", type=int, default=256)
    ap.add_argument("--only", default="", help="comma list of prompt ids (smoke runs only)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=False)
    prompts = load_prompts()
    if a.only:
        keep = set(a.only.split(","))
        prompts = [p for p in prompts if p["id"] in keep]
    meta = {"protocol": PROTOCOL_VERSION, "label": a.label, "url": a.url, "server_cmd": a.server_cmd,
            "server_env": a.server_env, "reps": a.reps, "n_predict": a.n_predict, "host": platform.node(),
            "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "gpu_before": gpu_snapshot()}
    try:
        meta["props"] = {k: v for k, v in http(a.url.rstrip("/") + "/props", timeout=30).items()
                         if k in ("build_info", "model_path", "default_generation_settings", "total_slots", "n_ctx")}
    except Exception as e:
        meta["props_error"] = str(e)
    runs = []
    with open(os.path.join(a.out, "runs.jsonl"), "x") as f:
        # one discarded warm-up on the first prompt
        w = one(a.url, prompts[0], 32)
        w["warmup"] = True
        f.write(json.dumps(w) + "\n")
        for rep in range(a.reps):
            for p in prompts:
                r = one(a.url, p, a.n_predict)
                r["rep"] = rep
                runs.append(r)
                f.write(json.dumps(r) + "\n")
                f.flush()
                print("%s rep%d %-10s prompt %7.1f t/s  decode %6.2f t/s  md5 %s" % (
                    a.label, rep, p["id"], r["prompt_tps"] or -1, r["decode_tps"] or -1, r["tokens_md5"][:8]), flush=True)
    meta["gpu_after"] = gpu_snapshot()
    meta["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    summary = {"label": a.label, "per_prompt": {}, "identity_across_reps": True}
    for p in prompts:
        rs = [r for r in runs if r["id"] == p["id"]]
        md5s = sorted(set(r["tokens_md5"] for r in rs))
        if len(md5s) != 1:
            summary["identity_across_reps"] = False
        summary["per_prompt"][p["id"]] = {"class": p["class"], "prompt_tps_median": median([r["prompt_tps"] for r in rs]),
                                          "decode_tps_median": median([r["decode_tps"] for r in rs]),
                                          "tokens_md5": md5s}
    summary["decode_tps_median_all"] = median([r["decode_tps"] for r in runs])
    summary["prompt_tps_median_long"] = median([r["prompt_tps"] for r in runs if r["class"] == "long-prefill"])
    with open(os.path.join(a.out, "meta.json"), "x") as f:
        json.dump(meta, f, indent=1)
    with open(os.path.join(a.out, "summary.json"), "x") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({"decode_tps_median_all": summary["decode_tps_median_all"],
                      "prompt_tps_median_long": summary["prompt_tps_median_long"],
                      "identity_across_reps": summary["identity_across_reps"]}))


if __name__ == "__main__":
    sys.exit(main())
