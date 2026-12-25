#!/usr/bin/env python3
"""P25 SVG + JS generation bench (apples-to-apples style check against a public SVG+JS decode claim).

Standard library only. Sends one fixed code-generation prompt to a running llama-server /completion,
greedy, ignore_eos, n_predict 1024, N reps. Writes only into a NEW directory it creates. Deletes nothing.
"""
import argparse, hashlib, json, os, sys, time, urllib.request

PROMPT = ("You are an expert front-end developer. Write one complete, self-contained HTML file with an inline SVG "
          "and plain JavaScript (no libraries) that draws an animated solar system: a glowing sun in the center, "
          "eight planets on elliptical orbits with different speeds, a starfield background, hover tooltips with each "
          "planet name, and a pause/resume button. Use requestAnimationFrame. Output only the code.\n\n" + chr(96)*3 + "html\n")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=2); ap.add_argument("--n-predict", type=int, default=1024)
    a = ap.parse_args()
    os.makedirs(a.out)
    runs = []
    for rep in range(a.reps):
        body = {"prompt": PROMPT, "n_predict": a.n_predict, "temperature": 0.0, "top_k": 1, "top_p": 1.0, "min_p": 0.0,
                "repeat_penalty": 1.0, "seed": 1, "cache_prompt": False, "return_tokens": True, "stream": False, "ignore_eos": True}
        req = urllib.request.Request(a.url.rstrip("/") + "/completion", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=900) as r:
            j = json.loads(r.read().decode())
        tim = j.get("timings", {})
        text = j.get("content", "")
        runs.append({"rep": rep, "wall_s": round(time.time() - t0, 3), "prompt_n": tim.get("prompt_n"),
                     "prompt_tps": tim.get("prompt_per_second"), "decode_n": tim.get("predicted_n"),
                     "decode_tps": tim.get("predicted_per_second"), "draft_n": tim.get("draft_n"),
                     "draft_accepted": tim.get("draft_n_accepted"),
                     "text_md5": hashlib.md5(text.encode()).hexdigest()})
        with open(os.path.join(a.out, "sample-rep%d.txt" % rep), "x") as f:
            f.write(text)
    tps = sorted(r["decode_tps"] for r in runs if isinstance(r["decode_tps"], (int, float)))
    dn = sum(r["draft_n"] or 0 for r in runs); da = sum(r["draft_accepted"] or 0 for r in runs)
    summary = {"decode_tps_median": tps[len(tps) // 2] if tps else None, "reps": runs,
               "acceptance": (da / dn) if dn else None, "identical_across_reps": len({r["text_md5"] for r in runs}) == 1}
    with open(os.path.join(a.out, "summary.json"), "x") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: summary[k] for k in ("decode_tps_median", "acceptance", "identical_across_reps")}))

if __name__ == "__main__":
    main()

