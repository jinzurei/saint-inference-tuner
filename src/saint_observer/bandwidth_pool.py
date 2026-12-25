"""Heterogeneous bandwidth-pooling planner (advice only).

Plans how to pool the bandwidth of the PCIe link, the GPU's VRAM, the
CPU's DDR5 and the NVMe drive when a Mixture-of-Experts model's expert
weights are split between GPU and CPU. For each candidate split (how
many expert layers live on the CPU) it computes the decode tokens-per-
second upper bound of two schemes and keeps the better one:

1. stream the offloaded expert weights over PCIe every token, or
2. compute the offloaded experts on the CPU from DDR5 and send only the
   activations and partial sums over PCIe (hidden_size * dtype bytes *
   layers * a small factor).

The bound for a split is the minimum over the GPU-side and CPU-side
links; the planner reports the split that maximizes that minimum and
names the bottleneck link. It also includes a ternary/low-bit SIMD
advisor: it reads /proc/cpuinfo (or a caller-supplied flag string) for
AVX-512, AVX-512 VNNI and AVX2, and estimates bytes per weight for
ternary (1.58-bit, 2-bit pack) versus Q4.

Advice only: this module prints a plan and never changes any engine
setting, never touches the GPU and never starts or stops anything.
It is a planner. The separate saint-tuner bandwidth-runtime command
runs an in-process two-scheme self-check. The separate saint-tuner
ternary-kernel command runs a packed ternary self-check.

Delete-nothing rule (verbatim): "nothing under the project directories
and nothing derived from measurements is ever deleted, and self-created
scratch is not deleted either. Leave it in place and let /tmp reap itself
on reboot. The rule stays absolute with zero cleanup actions."
"""
import json
import os
from dataclasses import dataclass, field

MIB = 1024.0 * 1024.0

BANDWIDTH_POOL_OS_FEATURES = ("optane_numa", "idle_hardware_probe")


def os_notes(sensor):
    """Per-feature OS lines for the hardware topology behind bandwidth pooling."""
    from . import oslayer
    notes = oslayer.engine_notes(sensor, BANDWIDTH_POOL_OS_FEATURES)
    notes.append(
        "The bandwidth-pooling arithmetic itself works on Linux, Windows and macOS "
        "from your supplied or default link speeds; automatic silicon detection "
        "(Optane, NVMe, iGPU and second GPU) uses Linux probes, so on Windows, "
        "macOS or unknown systems Saint plans from the numbers alone and does "
        "not recommend a hardware tier."
    )
    return notes


# PCIe payload bandwidth per lane in GB/s (decimal, after encoding
# overhead): gen 3 x16 is ~15.75 GB/s, so gen 4 x8 is also ~15.75.
PCIE_PER_LANE_GBS = {3: 0.985, 4: 1.969, 5: 3.938}
PCIE_LANES_VALID = (1, 2, 4, 8, 16)

DEFAULT_PCIE_GEN = 4
DEFAULT_PCIE_LANES = 8
# GDDR7 on an RTX 5060 Ti: 448 GB/s spec sheet.
DEFAULT_VRAM_GBS = 448.0
# 2-channel DDR5-6000: 96 GB/s peak; real streams reach a fraction.
DDR5_6000_DUAL_PEAK_GBS = 96.0
RAM_EFFICIENCY = 0.75
DEFAULT_NVME_GBS = 7.0

# Qwen4-35B-A3B-shaped defaults: 48 MoE layers, hidden 2048, about
# 1.2 GB of active expert weights read per token (Q4_K_M), about
# 150 MiB of expert weights per layer across all experts.
DEFAULT_EXPERT_BYTES_PER_TOKEN = 1_200_000_000
DEFAULT_EXPERT_LAYER_MIB = 150.0
DEFAULT_N_MOE_LAYERS = 48
DEFAULT_HIDDEN_SIZE = 2048
DEFAULT_DTYPE_BYTES = 2
# Per CPU-computed layer: the activation goes GPU->CPU and the partial
# sum comes back, so the PCIe traffic is twice one activation vector.
ACTIVATION_FACTOR = 2

BANDWIDTH_POOL_LAY = {
    "what": (
        "A planner that treats your PCIe link, GPU memory, CPU memory "
        "and SSD as one pooled bandwidth budget and works out how many "
        "expert layers should live on the CPU versus the GPU, plus a "
        "check of which low-bit SIMD instructions your CPU has. This is "
        "advice/planning only. Runtime pooling is the separate bandwidth-runtime self-check."
    ),
    "pros": (
        "Shows the decode speed ceiling of streaming expert weights over "
        "PCIe versus computing them on the CPU, names the bottleneck "
        "link for each split, and tells you whether your CPU can run "
        "ternary or 2-bit kernels fast before you try them."
    ),
    "cons": (
        "All figures are roofline upper bounds, real decode is slower, "
        "and the planner does not model CPU compute time, only memory "
        "traffic. Each link is labeled spec sheet or measured; pass your "
        "own measured bandwidths to replace the spec-sheet defaults. "
        "The separate ternary-kernel command runs a packed ternary self-check."
    ),
    "who": (
        "Operators splitting a MoE model across GPU and CPU on consumer "
        "hardware who want a principled layer split and a sanity check "
        "on low-bit CPU kernels before benchmarking."
    ),
}

BANDWIDTH_POOL_TECHNICAL = (
    "For each CPU/GPU layer split, the planner compares weight bytes over "
    "PCIe with CPU DDR5 plus activation traffic, then selects the split with "
    "the highest minimum link-bound decode ceiling."
    "Technical: for each candidate split of MoE layers between GPU and CPU, the "
    "planner scores two roofline paths: streaming offloaded expert weights over "
    "PCIe every token (PCIe GB/s divided by active expert bytes per token), or "
    "computing those experts on the CPU from DDR5 and sending only activation "
    "vectors and partial sums across PCIe (min of DDR5 bandwidth and the much "
    "smaller activation traffic bound). The GPU-resident layers are bounded by "
    "VRAM bandwidth, and the best split maximizes the minimum of the two sides."
)


def pcie_bandwidth_gbs(gen=DEFAULT_PCIE_GEN, lanes=DEFAULT_PCIE_LANES):
    """Effective PCIe payload bandwidth in GB/s for a generation/lane pair."""
    if gen not in PCIE_PER_LANE_GBS:
        raise ValueError("pcie gen must be one of %s, got %r"
                         % (sorted(PCIE_PER_LANE_GBS), gen))
    if lanes not in PCIE_LANES_VALID:
        raise ValueError("pcie lanes must be one of %s, got %r"
                         % (PCIE_LANES_VALID, lanes))
    return PCIE_PER_LANE_GBS[gen] * lanes


def _check_positive(name, value):
    if not isinstance(value, (int, float)) or isinstance(value, bool) \
            or value != value or value <= 0:
        raise ValueError("%s must be a positive number, got %r" % (name, value))
    return float(value)


def _check_layers(n_layers):
    if not isinstance(n_layers, int) or isinstance(n_layers, bool) \
            or n_layers < 1:
        raise ValueError("n_moe_layers must be a positive integer, got %r"
                         % (n_layers,))
    return n_layers


def decode_bounds(pcie_gbs, vram_gbs, ram_gbs, expert_bytes_per_token,
                  hidden_size, dtype_bytes=DEFAULT_DTYPE_BYTES,
                  activation_factor=ACTIVATION_FACTOR, cpu_layers=1):
    """Decode tok/s upper bounds for the two offloaded-expert schemes.

    Returns a dict with the per-scheme bounds: "stream" (weights over
    PCIe each token) and "cpu_compute" (DDR5 feeds the CPU, only
    activations and partial sums cross PCIe). expert_bytes_per_token is
    the active expert bytes read per token for the cpu_layers offloaded
    layers; cpu_layers only scales the activation traffic.
    """
    pcie = _check_positive("pcie_gbs", pcie_gbs) * 1e9
    vram = _check_positive("vram_gbs", vram_gbs) * 1e9
    ram = _check_positive("ram_gbs", ram_gbs) * 1e9
    bpt = _check_positive("expert_bytes_per_token", expert_bytes_per_token)
    hidden = _check_positive("hidden_size", hidden_size)
    dtype = _check_positive("dtype_bytes", dtype_bytes)
    if activation_factor < 1:
        raise ValueError("activation_factor must be >= 1")
    if cpu_layers < 0:
        raise ValueError("cpu_layers must be >= 0")

    activation_bytes = hidden * dtype * cpu_layers * activation_factor
    stream_tps = pcie / bpt
    cpu_ram_tps = ram / bpt
    cpu_pcie_tps = pcie / activation_bytes if activation_bytes else float("inf")
    cpu_compute_tps = min(cpu_ram_tps, cpu_pcie_tps)
    return {
        "stream": {
            "tok_per_s": stream_tps,
            "bottleneck": "pcie",
            "bytes_over_pcie_per_token": bpt,
        },
        "cpu_compute": {
            "tok_per_s": cpu_compute_tps,
            "bottleneck": "ddr5" if cpu_ram_tps <= cpu_pcie_tps else "pcie",
            "bytes_over_pcie_per_token": activation_bytes,
        },
        "best_scheme": "cpu_compute" if cpu_compute_tps >= stream_tps else "stream",
        "best_tok_per_s": max(stream_tps, cpu_compute_tps),
        "vram_tok_per_s_if_resident": vram / bpt,
    }


def plan_split(pcie_gbs, vram_gbs, ram_gbs, expert_bytes_per_token,
               expert_layer_mib, n_moe_layers, vram_budget_mib,
               hidden_size, dtype_bytes=DEFAULT_DTYPE_BYTES):
    """Find the expert-layer CPU/GPU split maximizing the min-bottleneck.

    expert_bytes_per_token is the active expert bytes per token across
    ALL MoE layers (split evenly per layer); expert_layer_mib is the
    full expert weight bytes of one layer, which decides how many layers
    fit in the VRAM budget. Every split from 0 to the VRAM-limited
    maximum GPU layers is scored; the winner maximizes the minimum of
    the GPU-side and CPU-side bounds. Returns a dict with the winning
    split, every candidate, and the bottleneck link.
    """
    n_layers = _check_layers(n_moe_layers)
    bpt_total = _check_positive("expert_bytes_per_token", expert_bytes_per_token)
    layer_bytes = _check_positive("expert_layer_mib", expert_layer_mib) * MIB
    if not isinstance(vram_budget_mib, (int, float)) \
            or isinstance(vram_budget_mib, bool) or vram_budget_mib < 0:
        raise ValueError("vram_budget_mib must be a non-negative number, "
                         "got %r" % (vram_budget_mib,))
    budget = float(vram_budget_mib) * MIB
    vram = _check_positive("vram_gbs", vram_gbs) * 1e9

    max_gpu_layers = min(n_layers, int(budget // layer_bytes))
    bpt_per_layer = bpt_total / n_layers

    candidates = []
    for gpu_layers in range(0, max_gpu_layers + 1):
        cpu_layers = n_layers - gpu_layers
        gpu_tps = vram / (bpt_per_layer * gpu_layers) if gpu_layers \
            else float("inf")
        if cpu_layers:
            bounds = decode_bounds(pcie_gbs, vram_gbs, ram_gbs,
                                   bpt_per_layer * cpu_layers, hidden_size,
                                   dtype_bytes=dtype_bytes,
                                   cpu_layers=cpu_layers)
            cpu_tps = bounds["best_tok_per_s"]
            scheme = bounds["best_scheme"]
            link = bounds[bounds["best_scheme"]]["bottleneck"]
        else:
            cpu_tps, scheme, link = float("inf"), "none", "none"
        tps = min(gpu_tps, cpu_tps)
        bottleneck = "vram" if gpu_tps <= cpu_tps else link
        candidates.append({
            "gpu_layers": gpu_layers,
            "cpu_layers": cpu_layers,
            "gpu_tok_per_s": gpu_tps,
            "cpu_tok_per_s": cpu_tps,
            "cpu_scheme": scheme,
            "tok_per_s": tps,
            "bottleneck": bottleneck,
        })
    best = max(candidates, key=lambda c: c["tok_per_s"])
    return {
        "max_gpu_layers_in_budget": max_gpu_layers,
        "expert_bytes_per_token_per_layer": bpt_per_layer,
        "best": best,
        "candidates": candidates,
        "assumption": "roofline bounds: decode is limited only by memory "
                      "traffic on the slowest link; compute time ignored",
    }


def cpu_flags(cpuinfo_text=None):
    """The CPU flag set from /proc/cpuinfo text, or None when unknown."""
    if cpuinfo_text is None:
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8",
                      errors="replace") as f:
                cpuinfo_text = f.read()
        except OSError:
            return None
    flags = set()
    for line in cpuinfo_text.splitlines():
        if line.lower().startswith("flags"):
            flags.update(line.split(":", 1)[1].split())
    return flags


def simd_advisor(flags=None):
    """Low-bit SIMD advice: what the CPU has and what each encoding costs.

    flags is an iterable of cpuinfo flags; when None the local
    /proc/cpuinfo is read (returns "unknown" entries when unreadable).
    Bytes per weight: ternary 1.58-bit (log2(3) bits), 2-bit pack and
    Q4 (4 bits nominal, before per-block scales).
    """
    if flags is None:
        flags = cpu_flags()
    known = flags is not None
    flags = flags or set()
    has = lambda *names: (any(n in flags for n in names)) if known else None
    avx512f = has("avx512f")
    avx512_vnni = has("avx512_vnni", "avx512vnni")
    avx2 = has("avx2")
    if avx512_vnni:
        best = "avx512_vnni"
        note = ("AVX-512 VNNI is present: 512-bit integer dot-product "
                "instructions suit ternary and 2-bit packed kernels best.")
    elif avx512f:
        best = "avx512"
        note = ("AVX-512 is present without VNNI: wide vectors help, but "
                "low-bit dot products need extra instructions.")
    elif avx2:
        best = "avx2"
        note = ("AVX2 only: 256-bit integer paths still beat scalar for "
                "ternary and 2-bit kernels, just at half the width.")
    elif known:
        best = "scalar"
        note = ("No AVX2 or AVX-512 flags found: low-bit CPU kernels fall "
                "back to scalar code and will be slow.")
    else:
        best = "unknown"
        note = ("CPU flags could not be read; pass them explicitly to get "
                "a SIMD recommendation.")
    return {
        "avx512": avx512f,
        "avx512_vnni": avx512_vnni,
        "avx2": avx2,
        "best_path": best,
        "bytes_per_weight": {
            "ternary_1_58bit": round(1.58 / 8, 4),
            "two_bit_pack": 0.25,
            "q4": 0.5,
        },
        "note": note,
        "advice": "advice only: no engine setting was changed",
    }


@dataclass
class BandwidthPoolPlan:
    """The pooled-bandwidth plan (advice only)."""
    links: dict = field(default_factory=dict)
    bounds: dict = field(default_factory=dict)
    split: dict = field(default_factory=dict)
    simd: dict = field(default_factory=dict)
    lay: dict = field(default_factory=lambda: dict(BANDWIDTH_POOL_LAY))
    silicon: dict = field(default_factory=dict)
    technical: str = BANDWIDTH_POOL_TECHNICAL
    advice_only: bool = True

    def to_dict(self):
        return {
            "links": dict(self.links),
            "bounds": dict(self.bounds),
            "split": dict(self.split),
            "simd": dict(self.simd),
            "lay": dict(self.lay),
            "silicon": dict(self.silicon),
            "technical": self.technical,
            "advice_only": self.advice_only,
        }


def plan(pcie_gen=DEFAULT_PCIE_GEN, pcie_lanes=DEFAULT_PCIE_LANES,
         pcie_gbs=None, vram_gbs=DEFAULT_VRAM_GBS, ram_gbs=None,
         nvme_gbs=DEFAULT_NVME_GBS,
         expert_bytes_per_token=DEFAULT_EXPERT_BYTES_PER_TOKEN,
         expert_layer_mib=DEFAULT_EXPERT_LAYER_MIB,
         n_moe_layers=DEFAULT_N_MOE_LAYERS,
         vram_budget_mib=4000, hidden_size=DEFAULT_HIDDEN_SIZE,
         dtype_bytes=DEFAULT_DTYPE_BYTES, flags=None, silicon=None):
    """Build the full bandwidth-pooling plan (advice only).

    pcie_gbs / ram_gbs / vram_gbs / nvme_gbs: pass a measured number and it
    wins over the spec-sheet figure, labeled "measured (supplied by you)";
    defaults stay labeled "spec sheet". silicon is an optional result of
    silicon_section(); plan() never probes hardware itself, so it stays
    pure arithmetic.
    """
    if pcie_gbs is not None:
        pcie = _check_positive("pcie_gbs", pcie_gbs)
        pcie_basis = "measured (supplied by you)"
    else:
        pcie = pcie_bandwidth_gbs(pcie_gen, pcie_lanes)
        pcie_basis = "spec sheet"
    if ram_gbs is None:
        ram_gbs = DDR5_6000_DUAL_PEAK_GBS * RAM_EFFICIENCY
        ram_basis = "spec sheet"
    else:
        ram_basis = "measured (supplied by you)"
    vram_basis = "spec sheet" if vram_gbs == DEFAULT_VRAM_GBS \
        else "measured (supplied by you)"
    nvme_basis = "spec sheet" if nvme_gbs == DEFAULT_NVME_GBS \
        else "measured (supplied by you)"
    links = {
        "pcie_gbs": pcie, "pcie_gen": pcie_gen, "pcie_lanes": pcie_lanes,
        "pcie_basis": pcie_basis,
        "vram_gbs": vram_gbs, "vram_basis": vram_basis,
        "ram_gbs": ram_gbs, "ram_basis": ram_basis,
        "nvme_gbs": nvme_gbs, "nvme_basis": nvme_basis,
    }
    bounds = decode_bounds(pcie, vram_gbs, ram_gbs, expert_bytes_per_token,
                           hidden_size, dtype_bytes=dtype_bytes,
                           cpu_layers=n_moe_layers)
    split = plan_split(pcie, vram_gbs, ram_gbs, expert_bytes_per_token,
                       expert_layer_mib, n_moe_layers, vram_budget_mib,
                       hidden_size, dtype_bytes=dtype_bytes)
    return BandwidthPoolPlan(links=links, bounds=bounds, split=split,
                             simd=simd_advisor(flags),
                             silicon=dict(silicon) if silicon else {})


def silicon_section(probe_result=None, cpu_offload_experts=True, sensor=None):
    """Heterogeneous silicon tiers for the plan (advice only).

    Pass a probe result from silicon_probe.probe(); with None this runs the
    read-only Linux probe (lsblk, /sys/class/drm, nvidia-smi, /proc/swaps)
    only when the detected OS is Linux. On other or unknown systems no probe
    runs and no hardware tier is recommended.
    """
    from . import oslayer, silicon_probe
    if sensor is None:
        sensor = oslayer.detect()
    features = sensor.get("features") if isinstance(sensor, dict) else None
    if (not isinstance(sensor, dict) or sensor.get("os") != "linux"
            or not oslayer.available(features, "idle_hardware_probe")
            or not oslayer.available(features, "optane_numa")):
        return _unconfirmed_silicon(sensor)
    if probe_result is None:
        probe_result = silicon_probe.probe()
    if not str(probe_result.get("platform", "linux")).lower().startswith("linux"):
        return _unconfirmed_silicon(sensor or {"os": "unknown"})
    recs = silicon_probe.recommend(probe_result,
                                   cpu_offload_experts=cpu_offload_experts)
    return {
        "summary": silicon_probe.summarize(probe_result),
        "gpus": list(probe_result.get("gpus", [])),
        "disks": list(probe_result.get("disks", [])),
        "notes": list(probe_result.get("notes", [])),
        "recommendations": recs,
        "lines": silicon_probe.render_lines(probe_result, recs),
    }


def _unconfirmed_silicon(sensor):
    from . import oslayer
    notes = oslayer.engine_notes(sensor or {"os": "unknown"},
                                 BANDWIDTH_POOL_OS_FEATURES)
    return {
        "status": "unknown",
        "summary": {},
        "gpus": [],
        "disks": [],
        "notes": notes,
        "recommendations": [],
        "lines": ["silicon: hardware support could not be confirmed on this OS; "
                  "no hardware tier is recommended.", *notes],
    }


def render_text(plan):
    """Plain multi-line text version of a bandwidth-pool plan."""
    d = plan.to_dict() if hasattr(plan, "to_dict") else plan
    lay = d["lay"]
    links = d["links"]
    b = d["bounds"]
    s = d["split"]["best"]
    pcie_txt = "PCIe gen%d x%d ~%.2f GB/s" % (links["pcie_gen"],
                                              links["pcie_lanes"],
                                              links["pcie_gbs"])
    if links.get("pcie_basis") == "measured (supplied by you)":
        pcie_txt = "PCIe %.2f GB/s" % links["pcie_gbs"]
    lines = [
        "links: %s (%s), VRAM %.0f GB/s (%s), DDR5 %.0f GB/s effective "
        "(%s), NVMe %.1f GB/s (%s)" % (
            pcie_txt, links.get("pcie_basis", "spec sheet"),
            links["vram_gbs"], links.get("vram_basis", "spec sheet"),
            links["ram_gbs"], links.get("ram_basis", "spec sheet"),
            links["nvme_gbs"], links.get("nvme_basis", "spec sheet")),
        "all-CPU decode ceiling: stream experts over PCIe %.2f tok/s; "
        "compute on CPU from DDR5 %.2f tok/s (%s bottleneck); best scheme: "
        "%s" % (b["stream"]["tok_per_s"], b["cpu_compute"]["tok_per_s"],
                b["cpu_compute"]["bottleneck"], b["best_scheme"]),
        "best split: %d expert layers on GPU, %d on CPU -> %.2f tok/s "
        "ceiling, bottleneck: %s (VRAM budget fits %d layers)" % (
            s["gpu_layers"], s["cpu_layers"], s["tok_per_s"],
            s["bottleneck"], d["split"]["max_gpu_layers_in_budget"]),
    ]
    simd = d["simd"]
    fmt = lambda v: "yes" if v else ("no" if v is False else "unknown")
    lines += [
        "SIMD: AVX-512 %s, AVX-512 VNNI %s, AVX2 %s; best low-bit path: "
        "%s" % (fmt(simd["avx512"]), fmt(simd["avx512_vnni"]),
                fmt(simd["avx2"]), simd["best_path"]),
        "bytes per weight: ternary 1.58-bit %.4f, 2-bit pack %.2f, "
        "Q4 %.2f" % (simd["bytes_per_weight"]["ternary_1_58bit"],
                     simd["bytes_per_weight"]["two_bit_pack"],
                     simd["bytes_per_weight"]["q4"]),
        "what: %s" % lay["what"],
        "Why it helps: the split and bottleneck estimate help compare "
        "candidate data placements before changing an engine.",
        d["technical"],
        "pros: %s" % lay["pros"],
        "cons: %s" % lay["cons"],
        "Technical details: %s" % BANDWIDTH_POOL_TECHNICAL,
        "who: %s" % lay["who"],
    ]
    if d.get("silicon"):
        lines += list(d["silicon"].get("lines", []))
    lines.append("advice only: this never changes an engine setting or touches the GPU")
    return "\n".join(lines)


def render_json(plan):
    """Stable JSON text version of a bandwidth-pool plan."""
    d = plan.to_dict() if hasattr(plan, "to_dict") else plan
    return json.dumps(d, indent=2, sort_keys=True)
