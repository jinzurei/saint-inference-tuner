#!/usr/bin/env python3
"""Step 33 looped-model storage A/B runner (Inkling-2-Mini).

See PLAN.md in this directory for the arms, prompts, reps and the pass rule.
Run in a guarded user scope:
systemd-run --user --scope --property=MemoryMax=12G --property=RuntimeMaxSec=10800 python3 bench/ab_step33/run_ab.py
The runner refuses to start when the GPU is busy or a game is running, creates
a NEW output directory bench/ab_step33/out-YYYYMMDD-HHMMSS, and writes only
into it. The launcher supplies the 12 GiB scope limit and outer timeout; the
runner separately checks system RAM and swap. It deletes nothing and changes
no boot, service or engine setting.

Standard library only, Python 3.9.
"""
import argparse
import json
import math
import os
import random
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "src"))
from saint_observer import speedcheck  # noqa: E402  (step-5 paired A/B)

SERVER = "/home/jin/llama.cpp/opt/llama-b12977/llama-server"
SERVER_LIB = "/home/jin/llama.cpp/opt/llama-b12977"
CUDART_LIB = "/home/jin/llama.cpp/opt/cudart-llama-b12977-bin-ubuntu-cuda-12.8-x64"
MODEL = "/home/jin/models/inkling2-mini-20261210-1905/Inkling-2-Mini-IQ4_NL.gguf"
RUN_BENCH = os.path.join(REPO, "bench", "graph_protocol", "run_bench.py")
PORT = 18191
MAX_PAIRS = 4
INITIAL_PAIRS = 2
MIN_AVAILABLE_KB = 3 * 1024 * 1024
MAX_SWAP_GROWTH_KB = 2 * 1024 * 1024
MEMORY_SAMPLE_SECONDS = 5
GPU_BUSY_MIB = 512
GAME_NAMES = ("steam", "minecraft", "gamescope", "proton", "java")

COMMON = ["-m", MODEL, "-c", "8192", "-np", "1", "-ngl", "99",
          "--n-cpu-moe", "6", "-fa", "on", "--cache-ram", "0",
          "--host", "127.0.0.1", "--port", str(PORT), "--metrics"]


def fail(code, msg):
    print(msg)
    sys.exit(code)


def gpu_busy_mib():
    """MiB of GPU memory held by compute apps; None when it cannot be read
    (fail-safe: unknown means treat the GPU as busy)."""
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
    """Running game processes, found by scanning /proc cmdlines (read only)."""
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
        process_names = {exe}
        if argv:
            process_names.add(os.path.basename(argv[0]))
        for name in GAME_NAMES:
            if any(name in process_name for process_name in process_names):
                hits.append("%s (pid %s)" % (name, pid))
                break
    return hits


def memory_snapshot():
    """Return system-wide available RAM and used swap in KiB."""
    values = {}
    with open("/proc/meminfo", encoding="ascii") as f:
        for line in f:
            match = re.match(r"(MemAvailable|SwapTotal|SwapFree):\s+(\d+)", line)
            if match:
                values[match.group(1)] = int(match.group(2))
    available = values.get("MemAvailable")
    swap_total = values.get("SwapTotal")
    swap_free = values.get("SwapFree")
    if available is None or swap_total is None or swap_free is None:
        raise RuntimeError("/proc/meminfo is missing required memory counters")
    return {"available_kb": available, "swap_used_kb": swap_total - swap_free}


def memory_abort_reason(snapshot, initial_swap_used_kb):
    if snapshot["available_kb"] < MIN_AVAILABLE_KB:
        return "available RAM below 3 GiB (%d KiB)" % snapshot["available_kb"]
    swap_growth = snapshot["swap_used_kb"] - initial_swap_used_kb
    if swap_growth > MAX_SWAP_GROWTH_KB:
        return "swap grew by more than 2 GiB (%d KiB)" % swap_growth
    return None


class ArmAborted(Exception):
    """A measurement arm was safely stopped before a usable result."""


def check_gates():
    used = gpu_busy_mib()
    if used is None:
        fail(3, "GPU state unknown (nvidia-smi did not answer); nothing started.")
    if used > GPU_BUSY_MIB:
        fail(3, "GPU busy (%d MiB held by compute apps); nothing started." % used)
    games = game_running()
    if games:
        fail(4, "game running (%s); not starting GPU work." % ", ".join(games))
    for path in (SERVER, MODEL, RUN_BENCH):
        if not os.path.exists(path):
            fail(6, "missing %s; nothing started." % path)


def server_env():
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = SERVER_LIB + os.pathsep + CUDART_LIB
    return env


def wait_health(proc, seconds=360, check_memory=None):
    url = "http://127.0.0.1:%d/health" % PORT
    deadline = time.time() + seconds
    while time.time() < deadline:
        if check_memory:
            check_memory()
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                if r.status == 200:
                    return True
        except (urllib.error.URLError, OSError):
            pass
        if proc.poll() is not None:
            return False
        time.sleep(2)
    return False


def stop_server(proc):
    """Stop only the server this runner started."""
    proc.terminate()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def measure_factory(arm, extra_flags, out_dir, log, counters, run_records):
    """One measure function for speedcheck.run_ab: start a fresh server for
    this arm, run one run_bench pass (6 prompts x 1 rep), return the medians
    and record the per-prompt token md5s for the identity check."""

    def measure():
        counters[arm] += 1
        run_id = "run-%03d-%s" % (counters[arm], arm)
        run_dir = os.path.join(out_dir, run_id)
        os.makedirs(run_dir)  # new dir per arm run; must not exist
        cmd = [SERVER] + COMMON + list(extra_flags)
        log.write("%s: %s\n" % (run_id, " ".join(cmd)))
        log.flush()
        record = {"run_id": run_id, "arm": arm, "samples": []}
        run_records.append(record)
        before = memory_snapshot()
        record["before"] = before
        initial_swap = before["swap_used_kb"]
        last_sample = [0.0]

        def check_memory(force_sample=False):
            now = time.monotonic()
            if force_sample or now - last_sample[0] >= MEMORY_SAMPLE_SECONDS:
                current = memory_snapshot()
                record["samples"].append({
                    "elapsed_s": round(now - started_mono, 1),
                    **current,
                })
                last_sample[0] = now
            else:
                current = memory_snapshot()
            reason = memory_abort_reason(current, initial_swap)
            if reason:
                raise ArmAborted(reason)

        started_mono = time.monotonic()
        record["started"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        log.write("%s: before arm memory %s\n" % (run_id, json.dumps(before)))
        proc = None
        bench_proc = None
        try:
            used = gpu_busy_mib()
            if used is None:
                raise ArmAborted("GPU state unknown before arm")
            if used > GPU_BUSY_MIB:
                raise ArmAborted("GPU busy before arm (%d MiB held)" % used)
            games = game_running()
            if games:
                raise ArmAborted("game running before arm: %s" % ", ".join(games))
            reason = memory_abort_reason(before, initial_swap)
            if reason:
                raise ArmAborted(reason)
            check_memory(force_sample=True)
            with open(os.path.join(run_dir, "server.log"), "x") as sf:
                proc = subprocess.Popen(cmd, stdout=sf,
                                        stderr=subprocess.STDOUT, env=server_env())
            if not wait_health(proc, check_memory=check_memory):
                raise ArmAborted("server exited during load")
            bench_out = os.path.join(run_dir, "bench")
            bench_cmd = [
                sys.executable, RUN_BENCH,
                "--url", "http://127.0.0.1:%d" % PORT,
                "--label", run_id, "--out", bench_out,
                "--server-cmd", " ".join(cmd),
                "--server-env", "LD_LIBRARY_PATH=" + server_env()["LD_LIBRARY_PATH"],
                "--reps", "1",
            ]
            deadline = time.monotonic() + 1800
            with open(os.path.join(run_dir, "bench.log"), "x") as bf:
                bench_proc = subprocess.Popen(
                    bench_cmd,
                    stdout=bf,
                    stderr=subprocess.STDOUT,
                    env=os.environ.copy(),
                )
                while bench_proc.poll() is None:
                    check_memory()
                    if time.monotonic() >= deadline:
                        raise ArmAborted("benchmark exceeded 1800 seconds")
                    time.sleep(2)
            if bench_proc.returncode != 0:
                raise ArmAborted("benchmark exited with status %d" % bench_proc.returncode)
            check_memory(force_sample=True)
            with open(os.path.join(bench_out, "summary.json"),
                      encoding="utf-8") as f:
                summary = json.load(f)
            got = {"prompt_tps": summary["prompt_tps_median_long"],
                   "decode_tps": summary["decode_tps_median_all"]}
            record["result"] = got
            record["prompt_token_md5"] = {
                pid: pp["tokens_md5"] for pid, pp in summary["per_prompt"].items()
            }
            record["status"] = "complete"
            log.write("%s: decode %.2f tok/s, long-prefill %.1f tok/s\n"
                      % (run_id, got["decode_tps"] or -1,
                         got["prompt_tps"] or -1))
            log.flush()
            return got
        except ArmAborted as exc:
            record["status"] = "aborted"
            record["abort_reason"] = str(exc)
            log.write("%s: aborted: %s\n" % (run_id, exc))
            log.flush()
            raise
        finally:
            if bench_proc is not None and bench_proc.poll() is None:
                bench_proc.terminate()
                try:
                    bench_proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    bench_proc.kill()
                    bench_proc.wait()
            if proc is not None:
                stop_server(proc)
            time.sleep(10)
            record["after"] = memory_snapshot()
            record["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            log.write("%s: after arm memory %s\n"
                      % (run_id, json.dumps(record["after"])))
            log.flush()

    return measure


def decide(ab, identity_ok):
    """Apply the step-8 decision rule to the completed measurement.

    PLAN.md pass rule: keep the candidate only on a clean decode win with
    output identity; anything else, including any output difference, stays
    on the mmap default, so an identity mismatch is a "no change" decision,
    not an open question."""
    pr = ab["intervals"]["prompt_tps"]
    if identity_ok is None:
        return "inconclusive", "output identity could not be assessed"
    prompt_worse = pr["n"] > 0 and pr["upper"] < 0
    if not identity_ok:
        return "no change", "output identity differs between arms; stay on mmap"
    if ab["verdict"] == "B faster" and not prompt_worse:
        return "keep", "decode faster, prompt not worse"
    if ab["verdict"] == "B faster":
        return "inconclusive", "decode faster but prompt speed is clearly worse"
    if ab["verdict"] == "A faster":
        return "revert", "A is faster with output identity"
    if ab["verdict"] == "no meaningful difference":
        return "no change", "no meaningful speed difference"
    return "inconclusive", "decode interval does not support a verdict"


def compare_output_identity(run_records):
    with open(os.path.join(os.path.dirname(RUN_BENCH), "prompts.json"),
              encoding="utf-8") as f:
        expected_prompts = {prompt["id"] for prompt in json.load(f)}
    hashes = {"A": {}, "B": {}}
    complete_arms = {"A": 0, "B": 0}
    for run in run_records:
        if run.get("status") != "complete":
            continue
        arm = run.get("arm")
        if arm not in hashes:
            return None, {}
        prompt_hashes = run.get("prompt_token_md5", {})
        if (not isinstance(prompt_hashes, dict)
                or set(prompt_hashes) != expected_prompts):
            return None, {}
        normalized = {}
        for prompt_id, digests in prompt_hashes.items():
            if isinstance(digests, str):
                digests = [digests]
            if (not isinstance(digests, (list, tuple))
                    or len(digests) != 1
                    or not isinstance(digests[0], str)
                    or not digests[0]):
                return None, {}
            normalized[prompt_id] = digests
        complete_arms[arm] += 1
        for prompt_id, digests in normalized.items():
            hashes[run["arm"]].setdefault(prompt_id, set()).update(digests)
    if not complete_arms["A"] or not complete_arms["B"]:
        return None, {}
    if set(hashes["A"]) != expected_prompts or set(hashes["B"]) != expected_prompts:
        return None, {}
    by_prompt = {
        prompt_id: {
            "A": sorted(hashes["A"][prompt_id]),
            "B": sorted(hashes["B"][prompt_id]),
        }
        for prompt_id in sorted(hashes["A"])
    }
    identical = all(
        len(digests["A"]) == 1
        and len(digests["B"]) == 1
        and digests["A"] == digests["B"]
        for digests in by_prompt.values()
    )
    return identical, by_prompt


def analyze_recorded_result(recorded):
    """Recompute comparison results from an existing ab_result.json payload."""
    if not isinstance(recorded, dict) or not isinstance(recorded.get("runs"), list):
        raise ValueError("recorded result must be an object with a runs list")

    runs = recorded["runs"]
    for run in runs:
        if (not isinstance(run, dict) or run.get("arm") not in ("A", "B")
                or run.get("status") not in ("complete", "aborted")):
            raise ValueError("each run must have arm A/B and complete/aborted status")
        if run["status"] == "complete":
            result = run.get("result")
            if (not isinstance(result, dict)
                    or any(not isinstance(result.get(metric), (int, float))
                           or not math.isfinite(result[metric])
                           for metric in ("decode_tps", "prompt_tps"))):
                raise ValueError("each completed run must include finite speed metrics")

    completed_pairs = []
    incomplete_reason = None
    for index in range(len(runs) // 2):
        pair = runs[index * 2:index * 2 + 2]
        if ({run["arm"] for run in pair} != {"A", "B"}
                or any(run["status"] != "complete" for run in pair)):
            incomplete_reason = "pair %d is incomplete" % (index + 1)
            break
        completed_pairs.extend(pair)
    if incomplete_reason is None and len(runs) % 2:
        incomplete_reason = "a trailing A/B run is incomplete"

    identity_ok, identity_by_prompt = compare_output_identity(runs)
    ab = analyze_runs(completed_pairs) if completed_pairs else None
    aborted = [run for run in runs if run["status"] == "aborted"]
    if aborted or incomplete_reason:
        decision = "inconclusive"
        reasons = [
            "%s: %s" % (run.get("run_id", run["arm"]),
                        run.get("abort_reason", "unknown reason"))
            for run in aborted
        ]
        if incomplete_reason:
            reasons.append(incomplete_reason)
        reason = "; ".join(reasons)
    elif ab is None:
        decision = "inconclusive"
        reason = "no complete A/B pair was recorded"
    else:
        decision, reason = decide(ab, identity_ok)

    result = {
        "verdict": decision,
        "decision": decision,
        "storage_decision": decision,
        "measurement_verdict": ab["verdict"] if ab else "not assessed",
        "reason": reason,
        "completed_pairs": len(completed_pairs) // 2,
        "identity_ok": identity_ok,
        "identity_by_prompt": identity_by_prompt,
        "runs": runs,
        "ab": ab,
    }
    return result


def sample_sd(values):
    """Unbiased sd of a list of numbers; None when fewer than two values."""
    if len(values) < 2:
        return None
    mean = sum(values) / len(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))


def pairs_needed(sd, effect_sizes=None, reps=60, cap=1500, seed=33):
    """Median pairs until the real confidence sequence + verdict rule would
    reach a decision when the true effect is `effect` and per-pair noise has
    sd `sd`.

    This answers "inconclusive, but what would it take?": synthetic paired
    differences are drawn from N(effect, sd^2) and fed through the same
    ConfidenceSequence and verdict() used for the real data, so the estimate
    is calibrated to the actual test instead of a normal approximation.
    Effects at or above the practical-significance threshold
    (speedcheck.MIN_EFFECT) normally end as a directional verdict; smaller
    effects usually end as "no meaningful difference" (the whole interval
    inside +-MIN_EFFECT), but a persistently positive small effect can also
    cross into "B faster" because the directional check (lower > 0) runs
    first. The recorded verdict is whatever the real pass rule would report.
    The result is a planning estimate (small simulation, fixed seed), not a
    guarantee; "pairs" None means no decision within cap pairs.
    Returns {effect: {"pairs": n-or-None, "verdict": name-or-None}}."""
    if effect_sizes is None:
        effect_sizes = [0.05, 0.02, 0.01]
    if not sd or sd <= 0:
        return {e: {"pairs": None, "verdict": None} for e in effect_sizes}
    rng = random.Random(seed)
    out = {}
    for effect in effect_sizes:
        stops = []
        for _ in range(reps):
            cs = speedcheck.ConfidenceSequence(0.05)
            stop, verdict_name = None, None
            for n in range(1, cap + 1):
                cs.update(rng.gauss(effect, sd))
                verdict_name = speedcheck.verdict(cs.lower, cs.upper)
                if verdict_name:
                    stop = n
                    break
            stops.append((stop if stop is not None else cap,
                          verdict_name))
        stops.sort()
        median_pairs, median_verdict = stops[len(stops) // 2]
        out[effect] = {
            "pairs": None if median_pairs >= cap else median_pairs,
            "verdict": median_verdict if median_pairs < cap else None,
        }
    return out


def analyze_runs(run_records):
    seqs = {"prompt_tps": speedcheck.ConfidenceSequence(0.05),
            "decode_tps": speedcheck.ConfidenceSequence(0.05)}
    pairs = []
    for i in range(len(run_records) // 2):
        order = ("A", "B") if i % 2 == 0 else ("B", "A")
        records = run_records[2 * i:2 * i + 2]
        got = {record["arm"]: record["result"] for record in records}
        pair = {"pair": i, "order": "".join(order), "A": got["A"], "B": got["B"]}
        for metric, sequence in seqs.items():
            a, b = got["A"].get(metric), got["B"].get(metric)
            if a and b and a > 0:
                difference = (b - a) / a
                pair["d_" + metric] = difference
                sequence.update(difference)
        pairs.append(pair)
    decode = seqs["decode_tps"]
    verdict = speedcheck.verdict(decode.lower, decode.upper) if decode.t else None
    result = {"pairs": pairs, "metric": "decode_tps", "alpha": 0.05,
              "verdict": verdict or "inconclusive",
              "intervals": {
                  metric: {"lower": sequence.lower, "upper": sequence.upper,
                           "n": sequence.t}
                  for metric, sequence in seqs.items()
              }}
    result["median_rel_diff"] = {}
    pair_sd = {}
    for metric in seqs:
        differences = sorted(pair["d_" + metric] for pair in pairs
                             if "d_" + metric in pair)
        result["median_rel_diff"][metric] = (
            differences[len(differences) // 2] if differences else None
        )
        pair_sd[metric] = sample_sd(differences)
    result["pair_sd"] = pair_sd
    result["pairs_needed"] = {
        metric: pairs_needed(pair_sd[metric]) for metric in seqs
    }
    return result


def render_report(result, run_records):
    lines = ["# Step 33 A/B result", "",
             "storage decision: %s" % result.get(
                 "storage_decision", result.get("decision", result["verdict"])),
             "speed measurement verdict: %s"
             % result.get("measurement_verdict", "not assessed"),
             "reason: %s" % result["reason"],
             "pairs completed: %d" % result["completed_pairs"],
             "output identity across arms: %s"
             % ("identical" if result["identity_ok"] is True else
                "different" if result["identity_ok"] is False else "not assessed"),
             "", "Per-run results (decode tok/s, long-prefill prompt tok/s):"]
    for run in run_records:
        if run.get("status") == "complete":
            got = run["result"]
            lines.append("- %s: %.2f decode, %.1f prompt" %
                         (run.get("run_id", "arm " + run["arm"]),
                          got["decode_tps"], got["prompt_tps"]))
        else:
            lines.append("- %s: aborted: %s" %
                         (run.get("run_id", "arm " + run["arm"]),
                          run.get("abort_reason", "unknown reason")))
    if result.get("identity_by_prompt"):
        lines.extend(["", "Output identity by prompt:"])
        for prompt_id, hashes in sorted(result["identity_by_prompt"].items()):
            a, b = hashes["A"], hashes["B"]
            status = "identical" if len(a) == len(b) == 1 and a == b else "different"
            lines.append("- %s: %s (A: %s; B: %s)" %
                         (prompt_id, status, ", ".join(a), ", ".join(b)))
    if result.get("ab"):
        ab = result["ab"]
        med = ab["median_rel_diff"]
        prompt = ab["intervals"]["prompt_tps"]
        decode = ab["intervals"]["decode_tps"]
        lines.extend([
            "", ("Completed-pair analysis (not a final decision because the "
                 "run was inconclusive):" if result["verdict"] == "inconclusive"
                 else "Median relative difference of B vs A:"),
        ])
        lines.extend([
            "- decode tok/s: %s" % _pct(med.get("decode_tps")),
            "- prompt tok/s (long prefill): %s" % _pct(med.get("prompt_tps")),
            "", "95% anytime-valid intervals:",
            "- decode: %s to %s (n=%d)"
            % (_pct(decode["lower"]), _pct(decode["upper"]), decode["n"]),
            "- prompt: %s to %s (n=%d)"
            % (_pct(prompt["lower"]), _pct(prompt["upper"]), prompt["n"]),
        ])
        lines.append("")
        lines.append("Paired per-pair relative differences of B vs A:")
        for pair in ab["pairs"]:
            lines.append("- pair %d (%s): decode %s, prompt %s"
                         % (pair["pair"], pair["order"],
                            _pct(pair.get("d_decode_tps")),
                            _pct(pair.get("d_prompt_tps"))))
        lines.append("")
        lines.append("Power context (planning estimate from the observed "
                     "per-pair noise;")
        lines.append("median pairs until this confidence sequence reaches the "
                     "labeled")
        lines.append("decision when the true effect is that size; not a "
                     "guarantee):")
        lines.append("- completed paired measurements: %d"
                     % len(ab.get("pairs", [])))
        for metric in ("decode_tps", "prompt_tps"):
            sd = ab.get("pair_sd", {}).get(metric)
            sd_txt = ("not estimable (fewer than two valid pairs)" if sd is None
                      else "%.1f%%" % (100 * sd))
            needed = ab.get("pairs_needed", {}).get(metric, {})
            lines.append("- %s: per-pair sd %s; pairs until a decision for a "
                         "true effect of"
                         % (metric, sd_txt))
            for effect, info in sorted(needed.items(), reverse=True):
                if info["pairs"] is None:
                    if sd is None:
                        estimate = "not estimated (too few valid pairs for sd)"
                    elif sd <= 0:
                        estimate = "not estimated (observed sd is zero)"
                    else:
                        estimate = "no decision within 1500 pairs in simulation"
                    lines.append("  %s: %s" % (_pct(effect), estimate))
                else:
                    lines.append("  %s: ~%d pairs (decision: %s)"
                                 % (_pct(effect), info["pairs"],
                                    info["verdict"]))
    else:
        lines.extend([
            "", "Power context:",
            "- no complete A/B pair was available, so per-pair noise and "
            "pairs-to-decision cannot be estimated.",
            "- the inconclusive reason above explains why no speed verdict "
            "was reached.",
        ])
    return "\n".join(lines) + "\n"


def write_result(out_dir, result, run_records, log):
    with open(os.path.join(out_dir, "ab_result.json"), "x") as f:
        json.dump(result, f, indent=1)
    with open(os.path.join(out_dir, "report.md"), "x") as f:
        f.write(render_report(result, run_records))
    log.write("storage decision %s: %s\n" %
              (result.get("storage_decision", result["verdict"]), result["reason"]))
    log.flush()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--analyze-recorded", metavar="AB_RESULT_JSON",
        help="recompute and report a saved ab_result.json without starting a benchmark",
    )
    args = parser.parse_args(argv)
    if args.analyze_recorded:
        try:
            with open(args.analyze_recorded, encoding="utf-8") as f:
                recorded = json.load(f)
            result = analyze_recorded_result(recorded)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            fail(2, "cannot analyze recorded result: %s" % exc)
        print(render_report(result, result["runs"]), end="")
        return 0

    check_gates()
    stamp = "%s-%09d" % (time.strftime("%Y%m%d-%H%M%S"),
                          time.time_ns() % 1000000000)
    out_dir = os.path.join(HERE, "out-" + stamp)
    try:
        os.makedirs(out_dir)  # NEW dir only; never an existing path
    except OSError:
        fail(5, "output dir %s already exists; nothing started." % out_dir)

    counters = {"A": 0, "B": 0}
    run_records = []
    with open(os.path.join(out_dir, "launch.log"), "x") as log:
        log.write("step 33 A/B: A=current, B=candidate, started %s\n" % stamp)
        measure_a = measure_factory("A", ["-lm", "mmap"], out_dir, log,
                                    counters, run_records)
        measure_b = measure_factory("B", ["-lm", "dio"], out_dir, log,
                                    counters, run_records)
        failure = None
        for pair_index in range(MAX_PAIRS):
            if pair_index == INITIAL_PAIRS:
                first_pairs_clean = all(
                    run.get("status") == "complete" for run in run_records
                )
                if not first_pairs_clean:
                    break
                log.write("first two pairs clean; extending to four pairs\n")
            order = ("A", "B") if pair_index % 2 == 0 else ("B", "A")
            try:
                for arm in order:
                    (measure_a if arm == "A" else measure_b)()
            except ArmAborted as exc:
                failure = str(exc)
                break

        identity_ok, identity_by_prompt = compare_output_identity(run_records)
        completed_pairs = sum(
            1 for i in range(len(run_records) // 2)
            if all(run.get("status") == "complete"
                   for run in run_records[2 * i:2 * i + 2])
        )
        if failure:
            reason = failure
            verdict = "inconclusive"
            ab = analyze_runs(run_records[:completed_pairs * 2]) if completed_pairs else None
            decision = "inconclusive"
        else:
            ab = analyze_runs(run_records)
            decision, reason = decide(ab, identity_ok)
            verdict = decision
        result = {
            "arms": {"A": "-lm mmap (current default)",
                     "B": "-lm dio (candidate)"},
            "identity_ok": identity_ok,
            "identity_by_prompt": identity_by_prompt,
            "decision": decision if not failure else "inconclusive",
            "storage_decision": decision if not failure else "inconclusive",
            "verdict": verdict,
            "measurement_verdict": ab["verdict"] if ab else "not assessed",
            "reason": reason,
            "completed_pairs": completed_pairs,
            "runs": run_records,
            "ab": ab,
        }
        write_result(out_dir, result, run_records, log)
    if failure:
        print("INCONCLUSIVE %s (arm stopped: %s)" % (out_dir, failure))
        return _failure_exit_code(failure)
    print("DONE %s (verdict: %s)" % (out_dir, verdict))
    return 0


def _pct(x):
    return "n/a" if x is None else "%+.1f%%" % (100 * x)


def _failure_exit_code(reason):
    if reason is None:
        return 0
    return 7 if reason == "server exited during load" else 8


if __name__ == "__main__":
    sys.exit(main())
