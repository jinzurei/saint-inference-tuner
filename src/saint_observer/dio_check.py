"""Direct I/O keep-or-revert (build step 8, public commitment 2).

Before keeping direct I/O, run a short local A/B with the step-5 speed check: A = current (mmap), B = direct I/O,
paired and interleaved, prompt speed and decode speed shown separately. Direct I/O is kept only when decode is
faster with an anytime-valid interval above zero, prompt speed is not clearly worse, and the output-identity check
passed. Otherwise the recommendation is to revert (keep the current setting). This module only decides; the
restart manager applies, behind approval.
"""
from . import speedcheck


def keep_or_revert(measure_current, measure_dio, identity_ok, max_pairs=12, warmup=1, alpha=0.05):
    r = speedcheck.run_ab(measure_current, measure_dio, max_pairs=max_pairs, warmup=warmup, alpha=alpha,
                          metric="decode_tps")
    pr, dc = r["intervals"]["prompt_tps"], r["intervals"]["decode_tps"]
    prompt_worse = pr["n"] > 0 and pr["upper"] < 0
    med = r["median_rel_diff"]
    if not identity_ok:
        decision, why = "revert", "output changed with direct I/O"
    elif r["verdict"] == "B faster" and not prompt_worse:
        decision, why = "keep", "decode faster, prompt not worse"
    elif r["verdict"] == "B faster":
        decision, why = "ask", "decode faster but prompt slower; your call"
    else:
        decision, why = "revert", "no clear decode win (%s)" % r["verdict"]
    def pct(x):
        return "n/a" if x is None else "%+.1f%%" % (100 * x)
    summary = ("direct I/O vs current: decode %s (95%% interval %s to %s), prompt %s (interval %s to %s), "
               "%d pairs; %s: %s" % (pct(med.get("decode_tps")), pct(dc["lower"]), pct(dc["upper"]),
                                    pct(med.get("prompt_tps")), pct(pr["lower"]), pct(pr["upper"]),
                                    len(r["pairs"]), decision, why))
    return {"decision": decision, "reason": why, "summary": summary, "ab": r}
