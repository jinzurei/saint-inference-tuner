"""Output-identity check (build step 6).

Greedy token compare between a baseline run (same engine build, same model file, speculation off, greedy,
physical batch 1) and a candidate run, over a fixed prompt set. Pass = identical token ids on every prompt.
On a mismatch it reports the first divergent position and, if per-token top-2 log-probabilities were captured,
the margin there (near-tie flips from batched verify rounding show up as tiny margins).

A change with any mismatch is never described as "output unchanged"; it can only be offered with the label
"changes output".
"""
import hashlib
import json
import urllib.request

GREEDY = {"temperature": 0.0, "top_k": 1, "top_p": 1.0, "min_p": 0.0, "repeat_penalty": 1.0, "seed": 1,
          "cache_prompt": False, "return_tokens": True, "stream": False}


def tokens_md5(tokens):
    return hashlib.md5(json.dumps(list(tokens)).encode()).hexdigest()


def first_divergence(a, b):
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return None if len(a) == len(b) else n


def compare_one(base, cand):
    """base/cand: {"tokens": [...], "text": str, optional "top2": [[logp1, logp2], ...]}."""
    # collect() maps absent token IDs to []. Two missing traces cannot
    # establish output identity, even if the decoded text also matches.
    for side, run in (("baseline", base), ("candidate", cand)):
        if not run.get("tokens"):
            raise ValueError(f"cannot verify identity: {side} has no token IDs")
    i = first_divergence(base["tokens"], cand["tokens"])
    rec = {"identical": i is None, "tokens_md5_base": tokens_md5(base["tokens"]),
           "tokens_md5_cand": tokens_md5(cand["tokens"]),
           "text_md5_base": hashlib.md5(base.get("text", "").encode()).hexdigest(),
           "text_md5_cand": hashlib.md5(cand.get("text", "").encode()).hexdigest()}
    if i is not None:
        rec["first_divergence"] = i
        top2 = base.get("top2")
        if top2 and i < len(top2) and len(top2[i]) >= 2:
            rec["base_top2_margin"] = top2[i][0] - top2[i][1]
    return rec


def compare(baseline, candidate):
    """baseline/candidate: {prompt_id: run}. Returns the report with an overall verdict and label."""
    per = {}
    for pid in sorted(baseline):
        if pid not in candidate:
            per[pid] = {"identical": False, "missing": True}
            continue
        per[pid] = compare_one(baseline[pid], candidate[pid])
    ok = bool(per) and all(r["identical"] for r in per.values())
    return {"identical": ok, "label": "output unchanged" if ok else "changes output",
            "passed": sum(1 for r in per.values() if r["identical"]), "total": len(per), "per_prompt": per}


def collect(url, prompts, n_predict=128, extra=None, timeout=900):
    """Run each prompt greedily against a llama-server and capture tokens and top-2 log-probs."""
    out = {}
    for p in prompts:
        body = dict(GREEDY, prompt=p["prompt"], n_predict=n_predict, n_probs=2)
        if extra:
            body.update(extra)
        req = urllib.request.Request(url.rstrip("/") + "/completion", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            j = json.loads(r.read().decode())
        top2 = []
        for step in j.get("completion_probabilities") or []:
            probs = step.get("top_logprobs") or step.get("probs") or []
            vals = [x.get("logprob", x.get("prob")) for x in probs[:2]]
            if len(vals) == 2 and None not in vals:
                top2.append(vals)
        out[p["id"]] = {"tokens": j.get("tokens") or [], "text": j.get("content", ""), "top2": top2}
    return out
