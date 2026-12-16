"""CPU topology detection and thread pinning advice (build step 18).

Read-only sysfs parsing; every reader takes a root path so tests run
against a fake tree. Detected:

  NUMA nodes     sys/devices/system/node/node*/cpulist
  Intel hybrid   sys/devices/cpu_core/cpus (P) and sys/devices/cpu_atom/cpus
                 (E; low-power E cores land here too)
  ARM-style      sys/devices/system/cpu/cpu*/cpu_capacity (max capacity is
                 a P core, min is an E core)
  SMT siblings   sys/devices/system/cpu/cpu*/topology/thread_siblings_list,
                 used to count physical cores instead of logical CPUs

Advice uses only llama-server's own flags, all present in both ref help
files in bench/kimi-prompts/ref/ (the two files are byte-identical, so no
flag is single-build): -t/--threads, -tb/--threads-batch, -Cr/--cpu-range,
-C/--cpu-mask, --cpu-strict, --prio, and --numa (distribute, isolate,
numactl) only when there are 2 or more NUMA nodes. Saint only suggests;
the restart manager applies behind approval. Everything here is
"output-neutral".
"""

import os
import re

LABEL = "output-neutral"
UNKNOWN_PHRASE = (
    "Saint could not confirm support on this machine, so it will not recommend this."
)

_NODE_RE = re.compile(r"^node[0-9]+$")
_CPU_RE = re.compile(r"^cpu[0-9]+$")


def parse_cpulist(text):
    """"0-5,12-17" -> [0,1,2,3,4,5,12,...,17]. Ranges are inclusive."""
    cpus = []
    for part in text.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            cpus.extend(range(int(lo), int(hi) + 1))
        else:
            cpus.append(int(part))
    return cpus


def format_cpulist(cpus):
    """Compact ranges, the inverse of parse_cpulist."""
    cpus = sorted(set(cpus))
    if not cpus:
        return ""
    out, start, prev = [], cpus[0], cpus[0]
    for c in cpus[1:]:
        if c == prev + 1:
            prev = c
            continue
        out.append(str(start) if start == prev else "%d-%d" % (start, prev))
        start = prev = c
    out.append(str(start) if start == prev else "%d-%d" % (start, prev))
    return ",".join(out)


def cpu_mask_hex(cpus):
    """A --cpu-mask hex string with one bit per CPU."""
    bits = 0
    for c in cpus:
        if c < 0:
            raise ValueError("cpu ids must be >= 0, got %r" % (c,))
        bits |= 1 << c
    return "0x%x" % bits


def _read(root, *parts):
    path = os.path.join(root, *parts)
    try:
        with open(path, encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return None


def _listdir(root, *parts):
    try:
        return sorted(os.listdir(os.path.join(root, *parts)))
    except OSError:
        return []


def _cpu_ids(root):
    ids = []
    for name in _listdir(root, "sys", "devices", "system", "cpu"):
        if _CPU_RE.match(name):
            ids.append(int(name[3:]))
    return sorted(ids)


def _sibling_groups(root, cpu_ids):
    """Physical cores: one per unique thread_siblings_list. A cpu without
    topology info counts as its own core."""
    groups = {}
    for c in cpu_ids:
        text = _read(root, "sys", "devices", "system", "cpu",
                     "cpu%d" % c, "topology", "thread_siblings_list")
        members = tuple(sorted(parse_cpulist(text))) if text else (c,)
        groups.setdefault(members, None)
    return list(groups)


def _classify(root, cpu_ids):
    """(p_cpus, e_cpus, source). Intel hybrid files win, then cpu_capacity,
    then everything counts as P."""
    core = _read(root, "sys", "devices", "cpu_core", "cpus")
    atom = _read(root, "sys", "devices", "cpu_atom", "cpus")
    if core is not None:
        p = parse_cpulist(core)
        e = parse_cpulist(atom) if atom else []
        return p, e, "intel_hybrid"
    caps = {}
    for c in cpu_ids:
        text = _read(root, "sys", "devices", "system", "cpu",
                     "cpu%d" % c, "cpu_capacity")
        if text is not None:
            try:
                caps[c] = int(text)
            except ValueError:
                pass
    if caps and len(set(caps.values())) > 1:
        hi = max(caps.values())
        p = sorted(c for c in cpu_ids if caps.get(c) == hi)
        e = sorted(c for c in cpu_ids if caps.get(c, hi) != hi)
        return p, e, "cpu_capacity"
    return list(cpu_ids), [], "uniform"


def _physical_in(root, cpus):
    return len(_sibling_groups(root, cpus))


def parse_cpuinfo_details(text):
    """CPU model name and SIMD flags from /proc/cpuinfo text.

    Returns {"model_name", "avx512", "avx512_vnni", "avx2"}; the flags are
    None when the text is missing so callers can tell "unknown" from "no".
    """
    if not text:
        return {"model_name": None, "avx512": None, "avx512_vnni": None,
                "avx2": None}
    model = None
    flags = set()
    for line in text.splitlines():
        low = line.lower()
        if model is None and low.startswith("model name") and ":" in line:
            model = line.split(":", 1)[1].strip()
        elif low.startswith("flags") and ":" in line:
            flags.update(line.split(":", 1)[1].split())
    return {
        "model_name": model,
        "avx512": "avx512f" in flags,
        "avx512_vnni": "avx512_vnni" in flags or "avx512vnni" in flags,
        "avx2": "avx2" in flags,
    }


def detect(root="/"):
    """Topology under root (sysfs is expected at <root>/sys/...).

    Returns a dict with logical and physical counts, P/E splits (physical
    cores), the NUMA node cpulists, and which source classified the cores.
    A machine with no readable sysfs yields zeros, and suggest() then
    declines."""
    cpu_ids = _cpu_ids(root)
    nodes = []
    for name in _listdir(root, "sys", "devices", "system", "node"):
        if _NODE_RE.match(name):
            text = _read(root, "sys", "devices", "system", "node", name,
                         "cpulist")
            if text:
                nodes.append(text)
    p_cpus, e_cpus, source = _classify(root, cpu_ids)
    details = parse_cpuinfo_details(_read(root, "proc", "cpuinfo"))
    return {
        "logical_cpus": len(cpu_ids),
        "physical_cores": len(_sibling_groups(root, cpu_ids)),
        "model_name": details["model_name"],
        "avx512": details["avx512"],
        "avx512_vnni": details["avx512_vnni"],
        "avx2": details["avx2"],
        "p_cores": _physical_in(root, p_cpus),
        "e_cores": _physical_in(root, e_cpus),
        "is_hybrid": bool(e_cpus),
        "p_cpus": p_cpus,
        "e_cpus": e_cpus,
        "numa_nodes": nodes,
        "source": source,
    }


def suggest(topo, prio=None):
    """Thread counts pinned to P-cores, as llama-server flags only.

    Threads and batch threads are the physical P-core count (hyperthread
    siblings do not help llama.cpp's compute loops). On a hybrid the work
    is pinned to the P-core CPUs with --cpu-range when they are contiguous,
    else --cpu-mask, plus --cpu-strict 1. --numa is suggested only with 2
    or more nodes. prio (0..3) adds --prio when the caller asks for it.
    """
    if prio is not None and (not isinstance(prio, int) or isinstance(prio, bool)
                             or prio < 0 or prio > 3):
        raise ValueError("prio must be an int in 0..3, got %r" % (prio,))
    if not topo.get("physical_cores"):
        return {"offered": False, "label": LABEL,
                "reason": "no CPU topology could be read, so no thread "
                          "suggestion is made", "argv": []}

    p = topo["p_cores"] or topo["physical_cores"]
    argv = ["--threads", str(p), "--threads-batch", str(p)]
    parts = ["threads and batch threads set to the %d physical P-core(s)" % p]

    pin = None
    if topo.get("is_hybrid") and topo.get("p_cpus"):
        cpus = topo["p_cpus"]
        if cpus == list(range(cpus[0], cpus[-1] + 1)):
            pin = ["--cpu-range", "%d-%d" % (cpus[0], cpus[-1])]
            parts.append("pinned to the contiguous P-core range %d-%d"
                         % (cpus[0], cpus[-1]))
        else:
            pin = ["--cpu-mask", cpu_mask_hex(cpus)]
            parts.append("pinned to the P-core CPUs with a mask")
        pin += ["--cpu-strict", "1"]
        argv += pin

    numa = None
    if len(topo.get("numa_nodes", ())) >= 2:
        numa = "distribute"
        argv += ["--numa", numa]
        parts.append("%d NUMA nodes seen, so --numa distribute" %
                     len(topo["numa_nodes"]))

    if prio is not None:
        argv += ["--prio", str(prio)]

    return {
        "offered": True,
        "label": LABEL,
        "threads": p,
        "threads_batch": p,
        "cpu_range": (topo["p_cpus"][0], topo["p_cpus"][-1])
        if topo.get("is_hybrid") and topo.get("p_cpus") else None,
        "numa": numa,
        "argv": argv,
        "reason": "; ".join(parts),
    }


def os_explanation(sensor):
    """Explain Linux sysfs support and the unsupported platform differences."""
    from . import oslayer

    os_name = sensor.get("os", "unknown") if isinstance(sensor, dict) else "unknown"
    lines = [oslayer.detected_os_phrase(sensor)]
    lines.extend((
        "  Linux: when support is confirmed, reads live CPU, P-core and NUMA "
        "topology from sysfs read-only; otherwise it makes no placement recommendation.",
        "  Windows: Linux sysfs is not assumed and Windows topology APIs are not "
        "queried, so placement cannot be confirmed.",
        "  macOS: Linux sysfs is not assumed and macOS topology APIs are not "
        "queried, so placement cannot be confirmed.",
    ))
    if os_name != "linux" and UNKNOWN_PHRASE not in lines:
        lines.append(UNKNOWN_PHRASE)
    return "\n".join(lines)


def usage_error_os_explanation(sensor):
    """Include the unsupported notice if Linux topology cannot be confirmed."""
    explanation = os_explanation(sensor)
    if not isinstance(sensor, dict) or sensor.get("os") != "linux":
        return explanation
    try:
        if detect().get("physical_cores"):
            return explanation
    except (OSError, ValueError):
        pass
    if UNKNOWN_PHRASE not in explanation:
        return UNKNOWN_PHRASE + "\n" + explanation
    return explanation


def build_report(sensor=None, prio=None, root="/"):
    """Build read-only topology advice only when the detected OS is Linux."""
    from . import oslayer

    if not isinstance(sensor, dict):
        sensor = oslayer.detect(which=lambda _name: None,
                                run=lambda _argv: None)
    os_name = sensor.get("os", "unknown")
    topology = None
    suggestion = None
    if os_name == "linux":
        topology = detect(root=root)
        suggestion = suggest(topology, prio=prio)
    supported = bool(suggestion and suggestion["offered"])
    return {
        "os": os_name,
        "supported": supported,
        "topology": topology,
        "suggestion": suggestion if supported else None,
        "os_explanation": os_explanation(sensor),
    }


def render_text(report):
    """Render a read-only topology report without claiming measured gains."""
    lines = [
        "CPU topology and NUMA placement advice (read-only; stock weights only)",
        report["os_explanation"],
    ]
    if not report["supported"]:
        if UNKNOWN_PHRASE not in report["os_explanation"]:
            lines.append(UNKNOWN_PHRASE)
        lines.append("No placement is recommended. No setting or process affinity was changed.")
    else:
        topology = report["topology"]
        suggestion = report["suggestion"]
        lines.append(
            "Detected %d logical CPUs, %d physical cores, %d P-cores and %d E-cores."
            % (topology["logical_cpus"], topology["physical_cores"],
               topology["p_cores"], topology["e_cores"])
        )
        lines.append("Suggestion only: " + suggestion["reason"] + ".")
        lines.append("Suggested llama-server arguments: " + " ".join(
            suggestion["argv"]))
        lines.append("No setting or process affinity was changed.")
    lines.append("No speedup was measured or is claimed.")
    return "\n".join(lines)
