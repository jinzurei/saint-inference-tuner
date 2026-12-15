"""Read-only review of existing llama.cpp slow-spot measurement summaries."""
import json
import math
from pathlib import Path


NVFP4_ADVICE = (
    "These are end-to-end decode rates, not kernel timings. They do not identify "
    "whether expert dispatch, dequantization, or another stage is the bottleneck. "
    "A local follow-up would need a stock-weights-only profiler trace before proposing "
    "an upstream fix."
)
SPECULATIVE_ADVICE = (
    "These are end-to-end decode rates, not a breakdown of proposal, verification, "
    "or replay cost. A profiler trace is needed to localize a possible upstream fix."
)


def default_bench_dir():
    return Path(__file__).resolve().parents[2] / "bench"


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _record(path, bench_dir, metric, value):
    return {
        "source": "bench/" + path.relative_to(bench_dir).as_posix(),
        "metric": metric,
        "value": value,
        "unit": "tokens/s",
    }


def _summary_decode_records(data, path, bench_dir):
    if not isinstance(data, dict):
        return []
    for metric in ("decode_tps_median_all", "decode_tps_median"):
        value = data.get(metric)
        if _is_number(value):
            return [_record(path, bench_dir, metric, value)]

    records = []
    per_prompt = data.get("per_prompt")
    if isinstance(per_prompt, dict):
        for prompt, result in sorted(per_prompt.items()):
            if isinstance(result, dict):
                value = result.get("decode_tps_median")
                if _is_number(value):
                    records.append(_record(path, bench_dir,
                                           "per_prompt.%s.decode_tps_median" % prompt,
                                           value))
    return records


def _spec_result_records(data, path, bench_dir):
    if not isinstance(data, dict):
        return []
    modes = data.get("modes")
    if not isinstance(modes, dict):
        return []
    records = []
    for mode, result in sorted(modes.items()):
        if not isinstance(result, dict):
            continue
        value = result.get("decode_tps_median")
        if _is_number(value):
            records.append(_record(path, bench_dir,
                                   "modes.%s.decode_tps_median" % mode, value))
    return records


def build_report(bench_dir=None):
    """Read relevant existing JSON summaries under bench_dir and return measured values."""
    bench_dir = Path(bench_dir) if bench_dir is not None else default_bench_dir()
    if not bench_dir.is_dir():
        raise OSError("bench directory does not exist: %s" % bench_dir)

    nvfp4 = []
    speculative = []
    for path in sorted(bench_dir.rglob("*.json")):
        relative = path.relative_to(bench_dir).as_posix().lower()
        is_nvfp4_summary = path.name == "summary.json" and "nvfp4" in relative
        is_spec_sweep_summary = path.name == "summary.json" and "spec-sweep-" in relative
        is_spec_check_result = path.name == "result.json" and "saint-spec-check-" in relative
        if not (is_nvfp4_summary or is_spec_sweep_summary or is_spec_check_result):
            continue
        try:
            with path.open("r", encoding="utf-8") as measurement_file:
                data = json.load(measurement_file)
        except (OSError, ValueError) as error:
            raise ValueError("cannot read measurement file %s: %s" %
                             ("bench/" + path.relative_to(bench_dir).as_posix(), error))

        if is_nvfp4_summary:
            nvfp4.extend(_summary_decode_records(data, path, bench_dir))
        if is_spec_sweep_summary:
            speculative.extend(_summary_decode_records(data, path, bench_dir))
        if is_spec_check_result:
            speculative.extend(_spec_result_records(data, path, bench_dir))

    return {
        "report_only": True,
        "new_profile_run": False,
        "nvfp4_moe_decode": {
            "status": "measured" if nvfp4 else "not measured",
            "measurements": nvfp4,
            "advice": NVFP4_ADVICE,
        },
        "speculative_path": {
            "status": "measured" if speculative else "not measured",
            "measurements": speculative,
            "advice": SPECULATIVE_ADVICE,
        },
    }


def render_text(report):
    lines = [
        "llama.cpp slow-spot review (local only, advice only)",
        "Reads existing JSON measurement files under bench. Starts no GPU, server, or model.",
        "Writes no files and does not change engine settings.",
    ]
    for key, title in (("nvfp4_moe_decode", "NVFP4 MoE decode"),
                       ("speculative_path", "Speculative path")):
        section = report[key]
        lines.append("")
        lines.append(title + ":")
        if section["measurements"]:
            for item in section["measurements"]:
                lines.append("  %s = %s %s (%s)" %
                             (item["metric"], item["value"], item["unit"], item["source"]))
        else:
            lines.append("  Not measured in the existing bench files.")
        lines.append("  " + section["advice"])
    lines.extend((
        "",
        "Analysis only: existing files were reviewed; no new profile was run.",
        "Nothing was opened upstream.",
    ))
    return "\n".join(lines)


def cmd_profile_slow(args):
    try:
        report = build_report()
    except (OSError, ValueError) as error:
        import sys
        print("profile-slow: %s" % error, file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2) if args.json else render_text(report))
    return 0
