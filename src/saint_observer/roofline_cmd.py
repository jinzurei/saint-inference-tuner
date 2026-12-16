"""Logic behind the CLI subcommand "saint-tuner roofline".

Pure arithmetic advice -- no I/O, no GPU queries, no network.
"""

import json
import math

from saint_observer import speed_ladder, draft_policy, gpu_bandwidth, oslayer

ROOFLINE_LAY = {
    "what": (
        "It works out the fastest decode speed your memory bandwidth could ever allow "
        "(bandwidth divided by the bytes read per token), how much of that your measured "
        "speed reaches, and whether drafting is worth leaving on."
    ),
    "pros": (
        "Shows how much headroom is left before tuning, never invents a number, "
        "and catches drafting that costs more than it gains."
    ),
    "cons": (
        "It is a ceiling and real runs reach only a fraction. Saint has no way to "
        "measure your bandwidth so you must supply it or pick a card from the "
        "spec-sheet table. The active bytes per token figure must also come from you."
    ),
    "who": (
        "People tuning a local model who want to know whether more speed is even possible."
    ),
}

DEFAULT_DRAFT_K = 3

ROOFLINE_OS_FEATURES = ("llama_cpp_cuda", "llama_cpp_metal")


def os_notes(sensor):
    """Per-feature OS lines for the engine paths behind the roofline ceiling."""
    return oslayer.engine_notes(sensor, ROOFLINE_OS_FEATURES)


def _validate_positive(value, name):
    """Raise ValueError if *value* is not a positive finite number."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive number, not a bool")
    if not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive number, got {type(value).__name__}")
    if math.isnan(value) or math.isinf(value):
        raise ValueError(f"{name} must be a finite positive number")
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")


def analyze(
    model=None,
    active_gib=None,
    bandwidth_gbs=None,
    gpu=None,
    measured_tps=None,
    acceptance=None,
    draft_cost=None,
    draft_k=DEFAULT_DRAFT_K,
    measured_hardware=None,
    os_sensor=None,
):
    """Return a dict with roofline ceiling, fraction reached, and draft guard.

    measured_hardware: a dict from gpu_bandwidth.read_measured_hardware
    (validated measured GB/s figures); its bandwidth_gbs is used when
    --bandwidth-gbs was not given, and is labeled measured."""

    # --- validate numeric inputs ---
    if active_gib is not None:
        _validate_positive(active_gib, "active_gib")
    if bandwidth_gbs is not None:
        _validate_positive(bandwidth_gbs, "bandwidth_gbs")
    if measured_tps is not None:
        _validate_positive(measured_tps, "measured_tps")

    # --- draft guard ---
    guard = None
    if acceptance is not None and draft_cost is not None:
        guard = draft_policy.break_even_guard(acceptance, draft_cost, draft_k)
    elif acceptance is not None or draft_cost is not None:
        raise ValueError(
            "--acceptance and --draft-cost must be given together"
        )

    # --- resolve bandwidth ---
    notes = []
    known_gpus = []
    bw_bytes = None
    bw_basis = None

    if bandwidth_gbs is not None:
        bw_bytes = bandwidth_gbs * 1e9
        bw_basis = "supplied by you"
    elif measured_hardware is not None and \
            measured_hardware.get("bandwidth_gbs") is not None:
        bw_bytes = float(measured_hardware["bandwidth_gbs"]) * 1e9
        bw_basis = gpu_bandwidth.MEASURED_SUPPLIED
    elif gpu is not None:
        info = gpu_bandwidth.bandwidth_for(gpu)
        if info is None:
            notes.append(
                f"GPU '{gpu}' is not in the spec-sheet table, so bandwidth is unknown."
            )
            known_gpus = gpu_bandwidth.known_gpus()
        else:
            bw_bytes = info["bandwidth_bytes_per_s"]
            bw_basis = "spec-sheet ceiling"
    else:
        notes.append(
            "Saint has no measured bandwidth source. Pass --bandwidth-gbs (GB/s, "
            "decimal) or --gpu NAME to pick from the spec-sheet table."
        )
        known_gpus = gpu_bandwidth.known_gpus()

    if active_gib is None:
        notes.append(
            "--active-gib (GiB of weights read per generated token) must be passed "
            "so the bytes-per-token figure is known."
        )

    # --- ceiling ---
    ceiling = None
    fraction_reached = None

    if bw_bytes is not None and active_gib is not None:
        bytes_per_token = active_gib * 2 ** 30
        ceiling = speed_ladder.roofline_ceiling(
            bw_bytes, bytes_per_token, bandwidth_basis=bw_basis
        )
        ceiling["bandwidth_basis"] = bw_basis

        if measured_tps is not None:
            fraction_reached = measured_tps / ceiling["ceiling_tps"]
            if fraction_reached > 1.0:
                notes.append(
                    "Fraction reached exceeds 100%: the active bytes per token figure "
                    "is probably too high or the speed includes drafting, so the "
                    "ceiling does not apply as given."
                )

    # --- inputs echo ---
    inputs = {
        "active_gib": active_gib,
        "bandwidth_gbs": bandwidth_gbs,
        "gpu": gpu,
        "measured_tps": measured_tps,
        "acceptance": acceptance,
        "draft_cost": draft_cost,
        "draft_k": draft_k,
        "measured_hardware": dict(measured_hardware)
        if measured_hardware else None,
    }

    notes_os = os_notes(os_sensor) if os_sensor is not None else None

    return {
        "advice_only": True,
        "os_notes": notes_os,
        "model": model,
        "inputs": inputs,
        "ceiling": ceiling,
        "fraction_reached": fraction_reached,
        "guard": guard,
        "notes": notes,
        "known_gpus": known_gpus,
        "lay": dict(ROOFLINE_LAY),
    }


def render_text(result):
    """Return a multi-line plain-English string with the Saint/Angel flavor."""
    lines = []
    lines.append("Saint Roofline: how high the angels say you can fly")
    lines.append("")

    ceiling = result["ceiling"]
    if ceiling is not None:
        bw_gbs = ceiling["bandwidth_bytes_per_s"] / 1e9
        active_gib = ceiling["bytes_per_token"] / 2 ** 30
        lines.append(
            f"ceiling: {ceiling['ceiling_tps']:.2f} tok/s "
            f"(bandwidth {bw_gbs:.1f} GB/s, basis {ceiling['bandwidth_basis']}, "
            f"active {active_gib:.2f} GiB per token)"
        )
    else:
        lines.append("ceiling: unknown (missing bandwidth or active bytes per token)")

    fraction = result["fraction_reached"]
    if fraction is not None:
        lines.append(f"fraction reached: {fraction * 100:.1f}% of the ceiling")

    guard = result["guard"]
    if guard is not None:
        lines.append(
            f"drafting: {guard['drafting']} ({guard['reason']})"
        )

    for note in result["notes"]:
        lines.append(f"note: {note}")

    known = result["known_gpus"]
    if known:
        lines.append("")
        lines.append("spec-sheet table:")
        for entry in known:
            lines.append(
                f"  {entry['gpu']}: {entry['bandwidth_gbs']:.1f} GB/s ({entry['basis']})"
            )

    if result.get("os_notes"):
        lines.append("")
        lines.extend(result["os_notes"])

    lines.append("")
    lay = result["lay"]
    lines.append(f"what: {lay['what']}")
    lines.append(f"pros: {lay['pros']}")
    lines.append(f"cons: {lay['cons']}")
    lines.append(f"who it suits: {lay['who']}")
    lines.append("")
    lines.append(
        "advice only: this never changes an engine setting or touches the GPU"
    )

    return "\n".join(lines)


def render_json(result):
    """Return a JSON string of the result dict."""
    return json.dumps(result, indent=2, sort_keys=True)
