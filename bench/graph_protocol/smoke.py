import json, sys, time, hashlib, urllib.request, os
url, label, out = sys.argv[1], sys.argv[2], sys.argv[3]
p = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts.json")))[0]
res = []
for i in range(3):
    body = {"prompt": p["prompt"], "n_predict": 64, "temperature": 0, "top_k": 1, "seed": 1, "cache_prompt": False,
            "return_tokens": True, "ignore_eos": True}
    req = urllib.request.Request(url + "/completion", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    j = json.loads(urllib.request.urlopen(req, timeout=900).read().decode())
    t = j.get("timings", {})
    res.append({"run": i, "decode_tps": t.get("predicted_per_second"), "prompt_tps": t.get("prompt_per_second"),
                "tokens_md5": hashlib.md5(json.dumps(j.get("tokens") or []).encode()).hexdigest(), "text": j.get("content", "")[:300]})
s = {"label": label, "runs": res, "deterministic": len(set(r["tokens_md5"] for r in res)) == 1}
with open(out, "x") as f:
    json.dump(s, f, indent=1)
print(label, "decode", [round(r["decode_tps"] or 0, 2) for r in res], "deterministic", s["deterministic"])
