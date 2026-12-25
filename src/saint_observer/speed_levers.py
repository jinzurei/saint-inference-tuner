"""Advice-only speed levers for getting past about 350 tokens per second.

This module lists four practical levers in plain language: smaller packs,
accepting more tokens per check with drafting, fitting more of the model in
VRAM, and serving several requests at once. It reads existing bench files and
recorded repo findings, never starts a GPU, server or model, and changes no
engine setting. Every output-changing option stays labeled "changes output"
and opt-in, and only stock model weights are proposed.
"""
import json
import math
from pathlib import Path
import re
import sys

from . import oslayer
from . import update2_findings as uf

ADVICE_ONLY = True
LABEL_CHANGES = "changes output"
LABEL_SAME = "keeps the same weights; output not assumed unchanged"
NOT_MEASURED = "not measured"
SIMULATED_OS_NOTE = ("Windows and macOS notes come from simulated platforms only, "
                     "not from real Windows or macOS hardware.")
SAFETY = ("Changes no engine setting without your explicit approval each time; "
          "every change is logged and reversible.")

LEVER_ORDER = ("smaller_packs", "more_tokens_per_check",
               "fit_more_vram", "serve_several_requests")

SPEED_LEVERS_OS_FEATURES = ("basalt", "llama_cpp_cuda", "llama_cpp_metal",
                            "hard_memory_cap")


def os_notes(sensor):
    """Per-feature OS lines for the levers in speed-levers."""
    return oslayer.engine_notes(sensor, SPEED_LEVERS_OS_FEATURES)


LEVER_META = {
    "smaller_packs": {
        "title": "Smaller packs",
        "what_it_does": (
            "Use a smaller quantized pack of the same stock model, for example a "
            "Basalt STQ or NVFP4 pack, so each generated token reads fewer bytes and "
            "more experts fit in VRAM. It is not a fine-tuned model. It changes output "
            "because the weights are compressed differently, so keep it opt-in."
        ),
        "changes_output": True,
        "opt_in": True,
        "os_features": ("basalt",),
        "extra_note": (
            "Smaller packs can be faster because more experts fit in VRAM, but they "
            "agree with the full model's top token less often."
        ),
    },
    "more_tokens_per_check": {
        "title": "Accept more tokens per check with better drafts or deeper drafting",
        "what_it_does": (
            "Let a small draft model or draft head propose several tokens ahead, then "
            "have the main model check them together in one pass. High acceptance "
            "yields more than one token per check. Better drafts or deeper drafting, "
            "such as DFlash, can help when acceptance stays high and can lose speed "
            "when it falls. Existing draft rows are mixed on output identity, so this "
            "stays labeled changes output and opt-in."
        ),
        "changes_output": True,
        "opt_in": True,
        "os_features": ("llama_cpp_cuda", "llama_cpp_metal"),
        "extra_note": (
            "The numbers below are end-to-end decode rates from saved measurements, "
            "not a promise that drafting beats no drafting for every prompt."
        ),
    },
    "fit_more_vram": {
        "title": "Fit more of the model in VRAM",
        "what_it_does": (
            "Move more expert layers or weights onto the GPU, for example by lowering "
            "--n-cpu-moe or raising GPU layers, and keep the context and KV cache small "
            "enough for those extra layers to fit. Moving the same stock weights to the "
            "GPU keeps the weights identical either way, but moving expert layers between "
            "CPU and GPU can change greedy output because CPU and GPU kernels accumulate "
            "floating point in a different order, so identity must be measured with the "
            "output md5 check, never assumed. Shrinking the KV cache, for example with "
            "q8_0, frees VRAM but changes output."
        ),
        "changes_output": True,
        "opt_in": True,
        "os_features": ("llama_cpp_cuda", "llama_cpp_metal"),
        "extra_note": (
            "Layer placement keeps the same weights either way, but moving expert "
            "layers between CPU and GPU can change greedy output because CPU and GPU "
            "kernels accumulate floating point in a different order; identity must be "
            "measured with the output md5 check, never assumed. A KV cache type other "
            "than f16 is a separate option, labeled changes output and opt-in."
        ),
        "options": [
            {
                "name": "Move more layers to the GPU with the same weights",
                "changes_output": True,
                "label": LABEL_CHANGES,
                "opt_in": True,
                "note": (
                    "Output identity is not assumed: the weights are identical "
                    "either way, but CPU and GPU kernels accumulate floating point "
                    "in a different order, so identity must be measured with the "
                    "output md5 check."
                ),
            },
            {
                "name": "Shrink the KV cache (for example q8_0) to make room for more layers",
                "changes_output": True,
                "label": LABEL_CHANGES,
                "opt_in": True,
            },
        ],
    },
    "serve_several_requests": {
        "title": "Serve several requests at once",
        "what_it_does": (
            "Give the server more parallel request slots so several chats decode "
            "together, for example max-running 4. Total tokens per second across all "
            "requests can rise even though each single chat gets slower. The recorded "
            "concurrent run did not check output identity, and unknown counts as "
            "changes output, so this stays labeled changes output and opt-in."
        ),
        "changes_output": True,
        "opt_in": True,
        "os_features": ("hard_memory_cap",),
        "extra_note": (
            "Concurrent requests need memory headroom, so the memory cap behavior of "
            "the OS matters."
        ),
    },
}


def default_bench_dir():
    return Path(__file__).resolve().parents[2] / "bench"


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _fmt(value):
    if isinstance(value, int):
        return str(value)
    text = ("%.2f" % value).rstrip("0").rstrip(".")
    return text or "0"


def _read_json(path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _source(path, bench_dir):
    return "bench/" + path.relative_to(bench_dir).as_posix()


def _summary_metric(data):
    for metric in ("decode_tps_median_all", "decode_tps_median", "svgjs_tps", "decode_tps"):
        value = data.get(metric)
        if _is_number(value):
            return metric, value
    return None, None


def _summary_record(data, path, bench_dir, config=None, metric=None, value=None):
    if metric is None or value is None:
        metric, value = _summary_metric(data)
    if metric is None:
        return None
    record = {
        "source": _source(path, bench_dir),
        "config": config or str(data.get("label") or path.parent.name),
        "metric": metric,
        "value": value,
        "unit": "tokens/s",
    }
    long_prefill = data.get("prompt_tps_median_long")
    if _is_number(long_prefill):
        record["long_prefill_tps"] = long_prefill
    if "identity_across_reps" in data:
        record["identity_across_reps"] = data.get("identity_across_reps")
    if "identical_across_reps" in data:
        record["identical_across_reps"] = data.get("identical_across_reps")
    acceptance = data.get("acceptance")
    if _is_number(acceptance):
        record["acceptance"] = acceptance
    reps = data.get("reps")
    if isinstance(reps, int) and not isinstance(reps, bool):
        record["reps"] = reps
    for key in ("vram_peak_mib", "ram_peak_gib", "cap_gib", "top1_pct",
                "svgjs_best_tps", "cgroup_peak_gib", "experts_ram_gib",
                "experts_ssd_gib"):
        if _is_number(data.get(key)):
            record[key] = data[key]
    return record


def _is_draft_text(text):
    return any(token in text for token in ("spec-sweep", "dflash", "df2", "df-", "mtp"))


def _is_vram_text(text):
    return any(token in text for token in ("ncm", "ncmoe", "n-cpu-moe", "vram", "offload", "moe"))


def _is_pack_text(text):
    return any(token in text for token in ("basalt", "stq", "pack", "swift"))


def _record_concurrency_dict(data, source, config, path_label=""):
    records = []
    if isinstance(data, dict) and isinstance(data.get("conc"), dict):
        conc = data["conc"]
        streams = conc.get("streams")
        aggregate = conc.get("aggregate_tps_best")
        if _is_number(aggregate):
            records.append({
                "source": source,
                "config": config,
                "metric": "conc.aggregate_tps_best",
                "value": aggregate,
                "unit": "tokens/s",
                "streams": streams if isinstance(streams, list) else [],
                "per_stream_tps": conc.get("per_stream_tps") if isinstance(conc.get("per_stream_tps"), dict) else None,
            })
    if not isinstance(data, dict):
        return records
    streams = data.get("streams", data.get("n_streams", data.get("concurrency")))
    if isinstance(streams, list):
        for stream in streams:
            m = re.search(r"%s\s*streams?[^0-9]*([0-9]+(?:\.[0-9]+)?)" % re.escape(str(stream)), path_label)
            if m:
                records.append({
                    "source": source,
                    "config": config,
                    "metric": "aggregate_tps",
                    "streams": stream,
                    "value": float(m.group(1)),
                    "unit": "tokens/s",
                })
    for metric in ("aggregate_tps_best", "aggregate_tps", "total_tps", "tokens_per_second", "tps"):
        value = data.get(metric)
        if _is_number(value):
            rec = {
                "source": source,
                "config": config,
                "metric": metric,
                "value": value,
                "unit": "tokens/s",
            }
            if streams is not None:
                rec["streams"] = streams
            per_stream = data.get("per_stream_tps")
            if isinstance(per_stream, dict):
                rec["per_stream_tps"] = per_stream
            records.append(rec)
    return records


def _conc_jsonl_records(path, bench_dir):
    records = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise ValueError("cannot read measurement file %s: %s" % (_source(path, bench_dir), error))
    for line_no, line in enumerate(lines, 1):
        line = line.strip()
        if not line:
            continue
        try:
            data = json.loads(line)
        except ValueError as error:
            raise ValueError("cannot read measurement file %s:%d: %s" %
                             (_source(path, bench_dir), line_no, error))
        if not isinstance(data, dict):
            continue
        streams = data.get("streams", data.get("n_streams", data.get("concurrency")))
        if streams is None:
            continue
        found = False
        for metric in ("aggregate_tps_best", "aggregate_tps", "total_tps", "tokens_per_second", "tps"):
            value = data.get(metric)
            if _is_number(value):
                records.append({
                    "source": _source(path, bench_dir),
                    "config": data.get("config") or path.parent.parent.name,
                    "metric": metric,
                    "streams": streams,
                    "value": value,
                    "unit": "tokens/s",
                })
                found = True
        if not found:
            values = data.get("per_stream_tps")
            if isinstance(values, dict):
                for key, value in sorted(values.items()):
                    if _is_number(value):
                        records.append({
                            "source": _source(path, bench_dir),
                            "config": data.get("config") or path.parent.parent.name,
                            "metric": "per_stream_tps",
                            "streams": key,
                            "value": value,
                            "unit": "tokens/s",
                        })
    return records


def _scan_bench(bench_dir):
    found = {key: [] for key in LEVER_ORDER}
    for path in sorted(bench_dir.rglob("summary.json")):
        relative = path.relative_to(bench_dir).as_posix()
        lower = relative.lower()
        try:
            data = _read_json(path)
        except (OSError, ValueError) as error:
            raise ValueError("cannot read measurement file %s: %s" % (_source(path, bench_dir), error))
        if not isinstance(data, dict):
            continue
        label = str(data.get("label") or path.parent.name)
        hay = (relative + " " + label + " " + str(data.get("model_file") or "")).lower()
        found["serve_several_requests"].extend(
            _record_concurrency_dict(data, _source(path, bench_dir),
                                     str(data.get("config") or path.parent.name), hay))
        if _is_pack_text(hay) and "swift" not in hay and not data.get("different_model"):
            metric, value = _summary_metric(data)
            record = _summary_record(data, path, bench_dir, metric=metric, value=value)
            if record is not None:
                record["changes_output"] = True
                record["label"] = LABEL_CHANGES
                found["smaller_packs"].append(record)
            continue
        if _is_draft_text(hay):
            metric, value = _summary_metric(data)
            if metric is not None:
                record = _summary_record(data, path, bench_dir, metric=metric, value=value)
                found["more_tokens_per_check"].append(record)
            continue
        if _is_vram_text(hay) or lower.startswith("speedup-p2") or "/speedup-p2" in lower:
            metric, value = _summary_metric(data)
            if metric is not None:
                record = _summary_record(data, path, bench_dir, metric=metric, value=value)
                found["fit_more_vram"].append(record)
            continue

    for path in sorted(bench_dir.rglob("*.json")):
        if path.name == "summary.json":
            continue
        lower = path.relative_to(bench_dir).as_posix().lower()
        if not any(token in lower for token in ("conc", "parallel", "stream")):
            continue
        try:
            data = _read_json(path)
        except (OSError, ValueError) as error:
            raise ValueError("cannot read measurement file %s: %s" % (_source(path, bench_dir), error))
        found["serve_several_requests"].extend(
            _record_concurrency_dict(data, _source(path, bench_dir), str(data.get("config") or path.parent.name)))

    for path in sorted(bench_dir.rglob("*.jsonl")):
        lower = path.relative_to(bench_dir).as_posix().lower()
        if not any(token in lower for token in ("conc", "parallel", "stream")):
            continue
        found["serve_several_requests"].extend(_conc_jsonl_records(path, bench_dir))

    for key in LEVER_ORDER:
        found[key] = sorted(found[key], key=lambda item: (item["source"], str(item.get("config")), str(item.get("metric")), str(item.get("streams"))))
    return found


def _recorded_pack_findings():
    records = []
    for row in uf.BASALT_ROWS:
        if row.get("different_model") or "swift" in str(row.get("id", "")).lower():
            continue
        if not _is_number(row.get("svgjs_tps")):
            continue
        records.append({
            "source": "update2_findings.BASALT_ROWS:%s" % row["id"],
            "recorded_source": row.get("source"),
            "config": row.get("title") or row["id"],
            "model_file": row.get("model_file"),
            "metric": "svgjs_tps",
            "value": row.get("svgjs_tps"),
            "unit": "tokens/s",
            "best_tps": row.get("svgjs_best_tps"),
            "cap_gib": row.get("cap_gib"),
            "top1_pct": row.get("top1_pct"),
            "changes_output": True,
            "label": LABEL_CHANGES,
            "stock_weights": True,
            "matching_bench_file": False,
        })
    return records


def _parse_streams_basis(text):
    per_stream = {}
    for match in re.finditer(r"([0-9]+(?:\.[0-9]+)?)\s*streams?\s+([0-9]+(?:\.[0-9]+)?)", text):
        per_stream[match.group(1)] = float(match.group(2))
    return per_stream


def _recorded_concurrency_findings():
    records = []
    for row in uf.BASALT_KNOB_SWEEP_ROWS:
        conc = row.get("conc")
        if not isinstance(conc, dict) or not _is_number(conc.get("aggregate_tps_best")):
            continue
        if conc.get("aggregate_tps_best") <= 0:
            continue
        basis = str(row.get("label_basis") or "")
        per_stream = _parse_streams_basis(basis)
        single = None
        match = re.search(r"each single chat gets slower,\s*([0-9]+(?:\.[0-9]+)?)\s*tok/s", basis)
        if match:
            single = float(match.group(1))
        records.append({
            "source": "update2_findings.BASALT_KNOB_SWEEP_ROWS:%s" % row.get("config"),
            "recorded_source": uf.BASALT_KNOB_SWEEP_SOURCE,
            "config": row.get("config"),
            "metric": "conc.aggregate_tps_best",
            "value": conc.get("aggregate_tps_best"),
            "unit": "tokens/s",
            "streams": conc.get("streams") or [],
            "per_stream_tps": per_stream,
            "single_chat_tps_at_4_streams": single,
            "label": LABEL_CHANGES,
            "changes_output": True,
            "label_basis": basis,
            "matching_bench_file": False,
        })
    return records


def _recorded_draft_findings():
    records = []
    for row in uf.VERIFIED_LAPLACE_ROWS:
        if "dflash" not in str(row.get("id", "")).lower():
            continue
        if not _is_number(row.get("decode_tps")):
            continue
        records.append({
            "source": "update2_findings.VERIFIED_LAPLACE_ROWS:%s" % row["id"],
            "recorded_source": row.get("source"),
            "config": row.get("title") or row["id"],
            "metric": "decode_tps",
            "value": row.get("decode_tps"),
            "svgjs_tps": row.get("svgjs_tps"),
            "long_prefill_tps": row.get("long_prefill_tps"),
            "unit": "tokens/s",
            "changes_output": bool(row.get("changes_output")),
            "label": LABEL_CHANGES if row.get("changes_output") else LABEL_SAME,
            "note": row.get("note"),
            "matching_bench_file": False,
        })
    return records


def _recorded_findings(lever_id):
    if lever_id == "smaller_packs":
        return _recorded_pack_findings()
    if lever_id == "serve_several_requests":
        return _recorded_concurrency_findings()
    if lever_id == "more_tokens_per_check":
        return _recorded_draft_findings()
    return []


def _os_status(sensor, feature_ids):
    if not isinstance(sensor, dict):
        return "could not confirm"
    os_name = sensor.get("os", "unknown")
    if os_name not in ("linux", "windows", "macos"):
        return "could not confirm"
    features = sensor.get("features") or {}
    values = [(fid, features.get(fid, "unknown")) for fid in feature_ids]
    if any(value is True for _, value in values):
        return "available"
    for fid, value in values:
        if value is False:
            entry = oslayer.EXPLAIN.get(fid, {})
            if os_name in entry.get("warn_on_os", ()):
                return "warn only"
    if any(value is False for _, value in values):
        return "not available"
    return "could not confirm"


def _os_note(sensor, feature_ids):
    lines = oslayer.engine_notes(sensor, feature_ids)
    return "\n".join(lines)


def _lever_os_recommended(sensor, feature_ids):
    if not isinstance(sensor, dict):
        return False
    if sensor.get("os") not in ("linux", "windows", "macos"):
        return False
    features = sensor.get("features") or {}
    return any(features.get(fid) is True for fid in feature_ids)


def build_report(bench_dir=None, os_sensor=None, include_recorded=None):
    """Read existing bench files and return the advice-only speed lever report."""
    if bench_dir is None:
        bench_dir = default_bench_dir()
        if include_recorded is None:
            include_recorded = True
    else:
        bench_dir = Path(bench_dir)
        if include_recorded is None:
            include_recorded = False
    if not bench_dir.is_dir():
        raise OSError("bench directory does not exist: %s" % bench_dir)
    if os_sensor is None:
        os_sensor = oslayer.detect()
    found = _scan_bench(bench_dir)

    levers = []
    used_features = []
    for lever_id in LEVER_ORDER:
        meta = LEVER_META[lever_id]
        measurements = found.get(lever_id, [])
        recorded = _recorded_findings(lever_id) if (include_recorded and not measurements) else []
        features = meta["os_features"]
        for fid in features:
            if fid not in used_features:
                used_features.append(fid)
        changes_output = bool(meta["changes_output"])
        lever = {
            "id": lever_id,
            "title": meta["title"],
            "what_it_does": meta["what_it_does"],
            "what": meta["what_it_does"],
            "changes_output": changes_output,
            "label": LABEL_CHANGES if changes_output else LABEL_SAME,
            "opt_in": bool(meta["opt_in"]),
            "stock_weights_only": True,
            "status": "measured" if measurements else NOT_MEASURED,
            "has_matching_bench_file": bool(measurements),
            "measurements": measurements,
            "recorded_findings": recorded,
            "note": meta.get("extra_note", ""),
            "os_features": list(features),
            "os_status": _os_status(os_sensor, features),
            "os_note": _os_note(os_sensor, features),
            "recommended_here": _lever_os_recommended(os_sensor, features),
        }
        if meta.get("options"):
            lever["options"] = [dict(option) for option in meta["options"]]
        levers.append(lever)

    os_notes = oslayer.engine_notes(os_sensor, used_features)
    return {
        "advice_only": True,
        "starts_nothing": True,
        "changes_no_engine_setting": True,
        "stock_weights_only": True,
        "simulated_os_only": True,
        "safety": SAFETY,
        "os": (os_sensor or {}).get("os", "unknown"),
        "os_notes": os_notes,
        "simulated_os_note": SIMULATED_OS_NOTE,
        "levers": levers,
        "notes": [
            "Existing measurements come from matching bench files when present, or from recorded repo findings clearly marked as such.",
            "No number is invented or estimated. A lever with no matching measurement says it was not measured.",
            SIMULATED_OS_NOTE,
            SAFETY,
        ],
    }


def _render_measurement(item):
    bits = ["%s %s" % (_fmt(item["value"]), item.get("unit", "tokens/s"))]
    if item.get("metric"):
        bits.append("[%s]" % item["metric"])
    if item.get("config"):
        bits.append("config %s" % item["config"])
    extras = []
    if _is_number(item.get("long_prefill_tps")):
        extras.append("long prefill %s tokens/s" % _fmt(item["long_prefill_tps"]))
    if _is_number(item.get("best_tps")):
        extras.append("best %s tokens/s" % _fmt(item["best_tps"]))
    if item.get("svgjs_tps") is not None and _is_number(item.get("svgjs_tps")):
        extras.append("SVG+JS %s tokens/s" % _fmt(item["svgjs_tps"]))
    if item.get("streams"):
        extras.append("streams %s" % item["streams"])
    if isinstance(item.get("per_stream_tps"), dict) and item["per_stream_tps"]:
        extras.append("per stream " + ", ".join("%s: %s" % (k, _fmt(v)) for k, v in sorted(item["per_stream_tps"].items())))
    if _is_number(item.get("single_chat_tps_at_4_streams")):
        extras.append("single chat at 4 streams %s tokens/s" % _fmt(item["single_chat_tps_at_4_streams"]))
    if item.get("identity_across_reps") is not None:
        extras.append("identity across reps: %s" % item["identity_across_reps"])
    if item.get("identical_across_reps") is not None:
        extras.append("identical across reps: %s" % item["identical_across_reps"])
    if _is_number(item.get("top1_pct")):
        extras.append("top-1 %s%%" % _fmt(item["top1_pct"]))
    if _is_number(item.get("cap_gib")):
        extras.append("%s GiB cap" % _fmt(item["cap_gib"]))
    if item.get("source"):
        extras.append("source %s" % item["source"])
    if item.get("recorded_source") and item.get("recorded_source") != item.get("source"):
        extras.append("recorded source %s" % item["recorded_source"])
    line = "; ".join(bits)
    if extras:
        line += " (" + "; ".join(extras) + ")"
    return line


def render_text(report):
    lines = [
        "Speed levers to get past about 350 tokens per second (advice only)",
        "Four options in plain language, with existing repo measurements and their sources.",
        "Starts no GPU, server or model. Changes no engine setting.",
        report["simulated_os_note"],
    ]
    if report.get("os_notes"):
        lines.append(report["os_notes"][0])
    for index, lever in enumerate(report.get("levers", []), 1):
        lines.append("")
        lines.append("%d. %s" % (index, lever["title"]))
        lines.append("   What it does: " + lever["what_it_does"])
        if lever["changes_output"]:
            lines.append("   Changes output: yes. Labeled \"%s\"; opt-in." % LABEL_CHANGES)
        else:
            lines.append("   Changes output: not assumed; the same weights move either way, but moving expert layers can change greedy output, so identity must be measured with the output md5 check.")
            lines.append("   Output-changing sub-option: shrinking the KV cache changes output, labeled \"%s\", and is opt-in." % LABEL_CHANGES)
        if lever.get("options"):
            for option in lever["options"]:
                label = option.get("label", LABEL_SAME)
                opt_in = "opt-in" if option.get("opt_in") else "not opt-in for this option"
                lines.append("   Option: %s. Label: %s; %s." % (option["name"], label, opt_in))
        if lever["measurements"]:
            lines.append("   Measurements in matching bench files:")
            for item in lever["measurements"]:
                lines.append("     - " + _render_measurement(item))
        else:
            lines.append("   Matching bench files: not measured in the existing bench files.")
        if lever.get("recorded_findings"):
            lines.append("   Recorded repo findings (matching bench file not present; shown as recorded, not a new measurement):")
            for item in lever["recorded_findings"]:
                lines.append("     - " + _render_measurement(item))
        if lever.get("note"):
            lines.append("   Note: " + lever["note"])
        lines.append("   OS status here: " + lever["os_status"] + ("; recommended here." if lever["recommended_here"] else "; not recommended here."))
        for note_line in lever["os_note"].splitlines():
            lines.append("   " + note_line)
        if lever["os_status"] == "could not confirm":
            lines.append("   Not recommended on this machine because support could not be confirmed.")
    lines.extend(("", "Advice only. " + SAFETY))
    return "\n".join(lines)


def cmd_speed_levers(args):
    sensor = oslayer.detect()
    try:
        report = build_report(os_sensor=sensor)
    except (OSError, ValueError) as error:
        print("speed-levers: %s" % error, file=sys.stderr)
        print("\n".join(os_notes(sensor)), file=sys.stderr)
        return 2
    if getattr(args, "json", False):
        print(json.dumps(report, indent=2))
    else:
        print(render_text(report))
    return 0
