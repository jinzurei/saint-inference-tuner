"""Read-only CLI presentation for caller-supplied speculation headroom values."""
import sys

from . import headroom, oslayer


def os_explanation(sensor):
    """Explain this feature's cross-platform behavior without probing hardware."""
    sensor = sensor if isinstance(sensor, dict) else {"os": "unknown"}
    os_name = sensor.get("os", "unknown")
    os_label = {"linux": "Linux", "windows": "Windows",
                "macos": "macOS"}.get(os_name, "unknown")
    lines = ["Memory headroom check for speculative decoding:",
             "OS detected: " + os_label + "."]
    if os_name in ("linux", "windows", "macos"):
        lines.append(oslayer.detected_os_phrase(sensor))
    else:
        lines.append(oslayer.UNKNOWN_PHRASE)
    lines.extend((
        "  Linux: caller-supplied byte arithmetic only; no GPU or memory probe.",
        "  Windows: the same arithmetic; no GPU or memory probe, and no Linux-specific I/O assumption.",
        "  macOS: the same arithmetic; no GPU or memory probe, and no Linux-specific I/O assumption.",
    ))
    return "\n".join(lines)


def missing_numbers_message():
    return ("headroom needs caller-supplied byte counts for --free-vram, "
            "--draft-weights, --draft-kv, and --verify-buffer. "
            "--free-vram is measured after target model weights and KV; "
            "--draft-kv includes its compute buffer. --safety-margin is "
            "optional and defaults to 512 MiB. "
            "Supply values from your own records; Saint does not measure "
            "the GPU or invent measurements.")


def cmd_headroom(args, os_sensor=None, out=None, err=None):
    """Check caller-supplied byte counts only; errors exit with code 2."""
    sensor = (os_sensor if os_sensor is not None else
              oslayer.detect(which=lambda _name: None,
                             read_text=lambda _path: None,
                             run=lambda _argv: None))
    stream = out if out is not None else sys.stdout
    error_stream = err if err is not None else sys.stderr
    required = (("free_vram", "free VRAM", "--free-vram"),
                ("draft_weights", "draft weights", "--draft-weights"),
                ("draft_kv", "draft KV", "--draft-kv"),
                ("verify_buffer", "verify buffer", "--verify-buffer"))
    missing = [flag for attr, _label, flag in required
               if getattr(args, attr, None) is None]
    if missing:
        print("headroom: " + missing_numbers_message(), file=error_stream)
        print(os_explanation(sensor), file=error_stream)
        return 2
    try:
        result = headroom.check(
            free_vram_bytes=args.free_vram,
            draft_weights_bytes=args.draft_weights,
            draft_kv_bytes=args.draft_kv,
            verify_buffer_bytes=args.verify_buffer,
            safety_margin_bytes=(args.safety_margin
                                 if args.safety_margin is not None
                                 else headroom.DEFAULT_SAFETY_MARGIN_BYTES),
            direct_io=args.direct_io,
            page_cache_churn=args.page_cache_churn)
    except ValueError as error:
        print("headroom: %s" % error, file=error_stream)
        print(os_explanation(sensor), file=error_stream)
        return 2
    if (not isinstance(sensor, dict)
            or sensor.get("os") not in ("linux", "windows", "macos")):
        result["offered"] = False
        result["decision"] = "not offered"
        result["reason"] = ("OS support could not be confirmed, so speculation "
                            "is not recommended. " + result["reason"])

    print("Memory headroom check (caller-supplied byte counts)", file=stream)
    print("Decision: %s" % result["decision"], file=stream)
    print("Reason: %s" % result["reason"], file=stream)
    for attr, label, _flag in required:
        print("%s: %d bytes" % (label, result["numbers"][attr]), file=stream)
    print("Safety margin: %d bytes" % result["numbers"]["safety_margin"],
          file=stream)
    print("Total needed: %d bytes" % result["numbers"]["needed"], file=stream)
    print("Surplus: %d bytes" % result["numbers"]["surplus"], file=stream)
    print("No GPU was measured, no server was started, no setting was changed, "
          "and no speedup was measured.", file=stream)
    print("Stock weights only; no weights were read or changed.", file=stream)
    print(os_explanation(sensor), file=stream)
    return 0
