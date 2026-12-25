"""Read-only model locator for non-technical users (Phase 22).

Scans the places a local model usually lives on a PC and reports what it
finds in plain English: the Ollama library (~/.ollama/models, resolving
each manifest to the model blob it points at), LM Studio
(~/.cache/lm-studio, ~/.lmstudio and their models subfolders), the Hugging Face cache
(~/.cache/huggingface), /mnt/models and /mnt/models/models, ~/models, ~/Downloads,
~/strata* folders and /mnt/models/strata-data when present, plus any folders
the user adds with --dirs or SAINT_MODEL_DIRS.

Matched files: .gguf, .safetensors, .mlx, .exl2, .onnx, .ggml, .basalt and .strata
anywhere in the searched trees; .bin only inside a known model cache
layout (Ollama, LM Studio, Hugging Face); .pt and .pth only in known
model folders (the caches, ~/models, or a folder the user named), never
inside Python virtualenvs, site-packages or dist-packages. Zero-byte
.gguf and tiny *projection*.gguf stubs are skipped, and default scans
skip sub-10-MiB .gguf stubs in auto-discovered folders.
Multi-part GGUF shards (name-00001-of-0000N.gguf) are grouped as one
model with the sizes summed.

For each model it estimates the fit against the detected hardware: VRAM
from an nvidia-smi query when nvidia-smi exists (a read-only query in a
try/except with a timeout), RAM from /proc/meminfo. Every reader is
injectable, so tests never touch the real machine. The verdict is one of
fits-gpu, fits-with-cpu-offload, fits-ram-only, too-big or unknown, with
a one-line reason.

This module never opens a file for writing, never modifies anything and
never deletes anything. Missing or unreadable folders are skipped and
listed in the notes; nothing here raises for a bad folder.

Delete-nothing rule (verbatim): "nothing under the project directories
and nothing derived from measurements is ever deleted, and self-created
scratch is not deleted either. Leave it in place and let /tmp reap itself
on reboot. The rule stays absolute with zero cleanup actions."
"""
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field

from . import theme

MIB = 1024.0 * 1024.0
GIB = 1024.0 * MIB

DEFAULT_MAX_DEPTH = 6

# Auto-discovered .gguf files smaller than this are stubs unless a caller
# opts in (or passes the folder explicitly). Fake home= trees and explicit
# dirs= folders keep tiny synthetic files by default.
STUB_GGUF_MIN_BYTES = 10 * 1024 * 1024

# Directory names never walked: Python package trees and build folders.
SKIP_DIR_NAMES = {"site-packages", "dist-packages", "__pycache__",
                  "node_modules"}

# The OS features the model fit verdicts talk about, each explained per feature.
FIND_MODELS_OS_FEATURES = ("hard_memory_cap", "job_object_memory_cap", "basalt",
                           "llama_cpp_cuda", "llama_cpp_metal", "mlx")

# Fraction of VRAM a model may take while leaving room for the KV cache
# and the desktop, and the share of RAM Saint is willing to count on.
GPU_HEADROOM = 0.90
RAM_SHARE = 0.50

# Extensions that always mean "model file", wherever they are found.
MODEL_EXTENSIONS = {
    ".gguf": "gguf",
    ".safetensors": "safetensors",
    ".mlx": "mlx",
    ".exl2": "exl2",
    ".onnx": "onnx",
    ".ggml": "ggml",
    ".basalt": "basalt",
    ".strata": "strata",
}
# .bin is a model file only inside a known model cache layout.
CACHE_SOURCES = ("ollama", "lm-studio", "huggingface")
# .pt / .pth count in the caches and in folders meant for models.
MODELDIR_SOURCES = CACHE_SOURCES + ("models-dir", "custom")

FIND_MODELS_LAY = {
    "what": (
        "A read-only search of the usual places on this PC for local "
        "model files, with a plain-English report of what each file is "
        "and whether it fits your GPU and memory."
    ),
    "pros": (
        "You do not need to know where Ollama, LM Studio or Hugging Face "
        "keep their files: Saint looks in all of them, groups split "
        "model parts into one entry, and says in one line whether each "
        "model fits your hardware."
    ),
    "cons": (
        "It only looks at file names, sizes and places, so it cannot say "
        "whether a file is complete or uncorrupted, and the fit verdict "
        "is an estimate from file size, not a measured load."
    ),
    "who": (
        "Anyone who has downloaded models with different tools and lost "
        "track of where they are, or who wants to know which of their "
        "models their PC can actually run."
    ),
}

FORMAT_LAY = {
    "gguf": {
        "what": "A GGUF file, the usual format for llama.cpp and most "
                "local runners, with the weights and tokenizer in one file.",
        "pros": "Runs out of the box with llama.cpp, LM Studio and "
                "Ollama, needs no conversion, and quantized sizes keep "
                "even large models within reach of a home PC.",
        "cons": "It is tied to the GGUF ecosystem, so tools that expect "
                "the original research format cannot read it directly.",
        "who": "Almost everyone running a local model today; the safe "
               "default choice.",
    },
    "safetensors": {
        "what": "A SafeTensors file, the Hugging Face standard format "
                "for model weights, often the original full-precision "
                "download.",
        "pros": "This is the canonical research format, so every "
                "framework can load it and it is the best starting point "
                "for conversions.",
        "cons": "Files are usually large because they are often not "
                "quantized, and llama.cpp cannot run them directly; you "
                "convert them to GGUF first.",
        "who": "People who convert or fine-tune models, or who keep the "
               "original download next to a quantized copy.",
    },
    "mlx": {
        "what": "An MLX model directory or file for Apple's MLX "
                "framework on Apple silicon.",
        "pros": "The fastest way to run a model on a Mac, with the "
                "unified memory of Apple silicon used well.",
        "cons": "It only runs on Apple silicon Macs, so it is useless "
                "on a Linux or Windows PC.",
        "who": "Mac users running models through MLX-based tools.",
    },
    "exl2": {
        "what": "An EXL2 quantized model for the ExLlamaV2 runner, "
                "common in the TabbyAPI and text-generation scene.",
        "pros": "Very good quality per bit on NVIDIA GPUs, with a wide "
                "choice of bit rates.",
        "cons": "Needs an ExLlama-based runner and an NVIDIA GPU; "
                "llama.cpp cannot read it.",
        "who": "NVIDIA GPU users who run models through ExLlamaV2 or "
               "TabbyAPI.",
    },
    "onnx": {
        "what": "An ONNX model file for the ONNX Runtime, a portable "
                "exchange format between frameworks.",
        "pros": "Runs on many platforms and accelerators through ONNX "
                "Runtime, and moves easily between frameworks.",
        "cons": "Less common for chat-style local language models, and "
                "the tooling is aimed more at deployments than at "
                "hobbyist chat.",
        "who": "Developers deploying models through ONNX Runtime.",
    },
    "ggml": {
        "what": "A GGML file, the older predecessor of GGUF from early "
                "llama.cpp days.",
        "pros": "Old but simple; some very old setups still carry "
                "models in this format.",
        "cons": "Obsolete: current llama.cpp versions no longer load "
                "GGML files, so you would re-download or convert the "
                "model as GGUF.",
        "who": "Mostly nobody today; keep it only if you know an old "
               "setup needs it.",
    },
    "bin": {
        "what": "A .bin weights file inside a model cache, usually "
                "PyTorch's original save format.",
        "pros": "Often the original download a tool cached for you, so "
                "the model is already on your disk.",
        "cons": "The bare extension says nothing about the contents, "
                "and llama.cpp cannot run it directly; it may need "
                "conversion, and it can be large.",
        "who": "People who know which tool cached the file and what "
               "they want to do with it.",
    },
    "pytorch": {
        "what": "A PyTorch checkpoint file (.pt or .pth), the training "
                "framework's native save format.",
        "pros": "Loads straight into PyTorch for training or analysis.",
        "cons": "Not an inference format for local chat runners and "
                "often full precision, so it is large.",
        "who": "People training or inspecting models with PyTorch.",
    },
    "strata": {
        "what": "A Strata model file, the packed format Saint uses "
                "for multi-engine weights packs.",
        "pros": "One file per packed model, with engine metadata in "
                "the header, ready for the engine runner.",
        "cons": "Only Saint's engine paths read it; no other runner "
                "loads it directly.",
        "who": "People who use Saint's packed Strata engine packs.",
    },
    "basalt": {
        "what": "A Basalt weight pack (.basalt), the packed model format "
                "of the Basalt engine for NVIDIA Blackwell cards.",
        "pros": "Runs with the Basalt engine on a Blackwell GPU with no "
                "conversion step, and the pack registry in Saint knows "
                "the published checksum for the known packs.",
        "cons": "Only the Basalt engine reads it, only on Blackwell "
                "(compute capability 12.x) on Linux, and its numerics "
                "differ from the GGUF of the same model, so output "
                "changes.",
        "who": "People with a Blackwell card who chose a Basalt pack of "
               "their model on purpose and accept the output change.",
    },
}

VERDICTS = ("fits-gpu", "fits-with-cpu-offload", "fits-ram-only",
            "too-big", "streams-from-disk", "fits-with-autofit",
            "unknown")


def gguf_is_moe(path, parse=None):
    """True when the GGUF header marks the model as Mixture-of-Experts.

    Read-only: only the header and tensor-info block are read (via
    gguf_bytes.parse_gguf, injectable). Any read problem means "cannot
    tell", reported as False by default; callers treat False as unknown.
    """
    try:
        if parse is None:
            from . import gguf_bytes
            parse = gguf_bytes.parse_gguf
        info = parse(path)
    except (OSError, ValueError, KeyError, TypeError):
        return False
    meta = info.get("metadata") or {}
    for key, value in meta.items():
        if str(key).endswith(".expert_count"):
            try:
                if int(value) > 0:
                    return True
            except (TypeError, ValueError):
                pass
    for tensor in info.get("tensors") or ():
        if "_exps" in str(tensor.get("name", "")):
            return True
    return False

_SHARD_RE = re.compile(r"^(?P<prefix>.+)-(?P<index>\d{5})-of-"
                       r"(?P<total>\d{5})(?P<ext>\.gguf)$")


def _lay(fmt):
    return dict(FORMAT_LAY.get(fmt, FORMAT_LAY["bin"]))


def format_lay(fmt):
    """The lay-terms dict (what, pros, cons, who) for a model format."""
    return _lay(fmt)


def size_human(size_bytes):
    """A size as plain text: GiB with one decimal, else whole MiB."""
    if size_bytes >= GIB:
        return "%.1f GiB" % (size_bytes / GIB)
    return "%.0f MiB" % (size_bytes / MIB)


def default_search_dirs(home=None):
    """The usual model places as (source, path) pairs. home defaults to
    the current user's home directory; tests pass a fake one.

    Linux additions: /mnt/models, /mnt/models/models, ~/.lmstudio/models,
    ~/.cache/lm-studio/models, and ~/strata* model folders (a glob of home
    directories starting with "strata", plus /mnt/models/strata-data if it
    exists). SAINT_MODEL_DIRS (os.pathsep separated) is also honored. Only
    folders that exist are added; missing ones are skipped during the
    scan, as today."""
    user_home = os.path.expanduser("~")
    is_default_home = home is None or home == user_home
    home = home if home is not None else user_home
    out = [
        ("ollama", os.path.join(home, ".ollama", "models")),
        ("lm-studio", os.path.join(home, ".cache", "lm-studio")),
        ("lm-studio", os.path.join(home, ".lmstudio")),
        ("huggingface", os.path.join(home, ".cache", "huggingface")),
        ("models-dir", os.path.join(home, "models")),
        ("downloads", os.path.join(home, "Downloads")),
    ]
    def _add(source, path):
        path = os.path.expanduser(path)
        if os.path.isdir(path):
            out.append((source, path))
    if is_default_home:
        _add("mnt-models", "/mnt/models")
        _add("mnt-models", "/mnt/models/models")
        _add("lm-studio", os.path.join(home, ".lmstudio", "models"))
        _add("lm-studio", os.path.join(home, ".cache", "lm-studio", "models"))
        if os.path.isdir("/mnt/models/strata-data"):
            out.append(("strata-data", "/mnt/models/strata-data"))
    else:
        _add("lm-studio", os.path.join(home, ".lmstudio", "models"))
        _add("lm-studio", os.path.join(home, ".cache", "lm-studio", "models"))
    for entry in sorted(os.listdir(home)) if os.path.isdir(home) else []:
        if entry.startswith("strata"):
            path = os.path.join(home, entry)
            if os.path.isdir(path):
                out.append(("strata-home", path))
    for env_path in os.environ.get("SAINT_MODEL_DIRS", "").split(os.pathsep):
        env_path = env_path.strip()
        if env_path:
            path = os.path.expanduser(env_path)
            if os.path.isdir(path):
                out.append(("env", path))
    # De-duplicate on the real folder, keeping the first source.
    seen = set()
    roots = []
    for source, path in out:
        real = os.path.realpath(path)
        if real in seen:
            continue
        seen.add(real)
        roots.append((source, path))
    return roots


def _default_nvidia_smi(argv):
    """Run nvidia-smi read-only and return its stdout, or None. Never
    raises: a missing tool, a timeout and an error all mean no GPU data."""
    try:
        p = subprocess.run(argv, capture_output=True, text=True,
                           timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    if p.returncode != 0:
        return None
    return p.stdout


def _meminfo(path):
    """MemTotal and MemAvailable from /proc/meminfo, in MiB."""
    out = {}
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
    except (OSError, ValueError):
        return out
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] in ("MemTotal:", "MemAvailable:"):
            try:
                out[parts[0].rstrip(":")] = int(parts[1]) / 1024.0
            except ValueError:
                pass
    return out


def non_nvidia_vram_mib(hw=None, sensor=None, drm_cards=None, sys_root="/sys"):
    """Read VRAM from AMD/Intel DRM cards, sensor GPU rows, or Apple unified RAM.

    Returns (vram_mib, gpu_name, note) or (None, None, reason). Read-only."""
    for row in (sensor or {}).get("gpus") or ():
        if not isinstance(row, dict):
            continue
        vb = row.get("vram_total_bytes")
        vm = row.get("vram_total_mib") or row.get("memory_total_mib") or row.get("vram_mib")
        val = float(vm) if isinstance(vm, (int, float)) and vm > 0 else (
            float(vb) / float(1 << 20) if isinstance(vb, (int, float)) and vb > 0 else None)
        if val and val > 0:
            return val, row.get("name") or row.get("driver") or None, (
                "non-NVIDIA VRAM from sensor (%s)" % (row.get("vendor") or "gpu"))
    cards = drm_cards
    if cards is None and sys.platform.startswith("linux"):
        try:
            from . import silicon_probe
            cards = silicon_probe.read_drm_cards(sys_root=sys_root)
        except Exception:
            cards = []
    vram_sum = 0.0
    names = []
    for card in cards or ():
        vb = card.get("vram_total_bytes")
        if isinstance(vb, (int, float)) and vb > 0:
            vram_sum += float(vb) / float(1 << 20)
            names.append(card.get("driver") or card.get("name") or "gpu")
    if vram_sum > 0:
        return vram_sum, (", ".join(sorted(set(names))) if names else None), (
            "non-NVIDIA VRAM from DRM mem_info_vram_total")
    if sys.platform == "darwin":
        ram = (hw or {}).get("ram_total_mib")
        if isinstance(ram, (int, float)) and ram > 0:
            return float(ram), "Apple Silicon unified memory", (
                "Apple unified memory: using system RAM as shared GPU memory budget")
    return None, None, "no non-NVIDIA VRAM found"


def detect_hardware(nvidia_smi=None, meminfo_path="/proc/meminfo",
                    tmpfs_fn=None, drm_cards=None):
    """GPU and RAM facts for the fit verdicts and the hardware header.

    nvidia_smi is a callable taking the query argv and returning stdout
    text or None (the default runs nvidia-smi read-only with a timeout);
    tests inject a fake. RAM comes from /proc/meminfo (path injectable).
    tmpfs_fn returns the bytes held by tmpfs/ramfs mounts (the default is
    the read-only silicon_probe probe); None or an error means "unknown".
    Nothing here raises for a missing GPU or an unreadable meminfo.
    """
    hw = {"gpu_name": None, "vram_total_mib": None, "vram_free_mib": None,
          "compute_cap": None, "gpu_arch": None,
          "power_limit_w": None, "power_default_limit_w": None,
          "pcie_gen": None, "pcie_width": None,
          "ram_total_mib": None, "ram_free_mib": None,
          "tmpfs_ram_bytes": None, "notes": []}
    run = nvidia_smi if nvidia_smi is not None else _default_nvidia_smi
    argv = ["nvidia-smi",
            "--query-gpu=name,memory.total,memory.free,compute_cap,"
            "power.limit,power.default_limit,pcie.link.gen.current,"
            "pcie.link.width.current",
            "--format=csv,noheader,nounits"]
    try:
        out = run(argv)
    except Exception as e:      # an injected probe must never break a scan
        out = None
        hw["notes"].append("the GPU query failed (%s)" % type(e).__name__)
    if out:
        first = out.strip().splitlines()[0] if out.strip() else ""
        fields = [x.strip() for x in first.split(",")]
        if len(fields) >= 3:
            hw["gpu_name"] = fields[0]
            try:
                hw["vram_total_mib"] = float(fields[1])
                hw["vram_free_mib"] = float(fields[2])
            except ValueError:
                hw["notes"].append("nvidia-smi answered but its numbers "
                                   "could not be read")
            if len(fields) >= 4 and fields[3]:
                hw["compute_cap"] = fields[3]
                try:
                    from . import silicon_probe
                    hw["gpu_arch"] = silicon_probe.arch_name(fields[3])
                except ImportError:
                    hw["gpu_arch"] = None
            def _fnum(idx):
                if len(fields) > idx and fields[idx]:
                    try:
                        return float(fields[idx])
                    except ValueError:
                        return None
                return None
            hw["power_limit_w"] = _fnum(4)
            hw["power_default_limit_w"] = _fnum(5)
            gen = _fnum(6)
            width = _fnum(7)
            hw["pcie_gen"] = int(gen) if gen is not None else None
            hw["pcie_width"] = int(width) if width is not None else None
        else:
            hw["notes"].append("nvidia-smi answered in a format Saint "
                               "did not understand")
    else:
        hw["notes"].append("no NVIDIA GPU data (nvidia-smi missing or "
                           "not answering); the fit verdicts use RAM only")
    from . import osport
    if meminfo_path == "/proc/meminfo" and osport.platform_name() != "linux":
        mi = osport.memory_info()
        total_b, avail_b = mi.get("total"), mi.get("available")
        hw["ram_total_mib"] = (total_b / float(1 << 20)
                               if total_b is not None else None)
        hw["ram_free_mib"] = (avail_b / float(1 << 20)
                              if avail_b is not None else None)
        if hw["ram_total_mib"] is None:
            hw["notes"].append("RAM size could not be read from %s"
                               % (mi.get("source") or "the OS memory API"))
    else:
        mem = _meminfo(meminfo_path)
        hw["ram_total_mib"] = mem.get("MemTotal")
        hw["ram_free_mib"] = mem.get("MemAvailable")
        if hw["ram_total_mib"] is None:
            hw["notes"].append("RAM size could not be read from %s"
                               % meminfo_path)
    if not hw.get("vram_total_mib") and (drm_cards is not None or nvidia_smi is None):
        v_mib, v_name, v_note = non_nvidia_vram_mib(
            hw=hw, drm_cards=drm_cards)
        if v_mib:
            hw["vram_total_mib"] = v_mib
            if v_name and not hw.get("gpu_name"):
                hw["gpu_name"] = v_name
            hw["vram_source"] = "non_nvidia"
            hw["notes"].append(v_note)
            if v_mib and v_name and "unified" in str(v_name).lower():
                hw["unified_memory"] = True
    if tmpfs_fn is None:
        def tmpfs_fn():
            from . import silicon_probe
            info = silicon_probe.tmpfs_probe()
            return None if info is None else info["used_bytes"]
    try:
        hw["tmpfs_ram_bytes"] = tmpfs_fn()
    except Exception:           # a probe must never break a scan
        hw["tmpfs_ram_bytes"] = None
    return hw


def _first_number(d, *keys):
    for k in keys:
        v = d.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
    return None


def fit_verdict(size_bytes, hardware):
    """(verdict, reason) for a model of size_bytes against the hardware.

    hardware may carry vram_total_mib (or vram_mib) and ram_total_mib
    (or ram_mib); a missing value simply narrows the verdicts available.
    """
    size_mib = size_bytes / MIB
    hw = hardware or {}
    vram = _first_number(hw, "vram_total_mib", "vram_mib")
    ram = _first_number(hw, "ram_total_mib", "ram_mib")
    size_txt = size_human(size_bytes)
    if vram is None and ram is None:
        return ("unknown",
                "no GPU or RAM size is known, so the fit cannot be "
                "estimated")
    if vram is not None and size_mib <= vram * GPU_HEADROOM:
        return ("fits-gpu",
                "about %s, and your GPU has %.1f GiB of VRAM, so it "
                "fits with room to spare" % (size_txt, vram / 1024.0))
    if vram is not None and ram is not None and \
            size_mib <= vram * GPU_HEADROOM + ram * RAM_SHARE:
        return ("fits-with-cpu-offload",
                "about %s, bigger than your %.1f GiB of VRAM, so part of "
                "it would run on the CPU from RAM" % (size_txt, vram / 1024.0))
    if ram is not None and size_mib <= ram * RAM_SHARE:
        return ("fits-ram-only",
                "about %s, so it fits in your %.1f GiB of RAM and would "
                "run on the CPU only" % (size_txt, ram / 1024.0))
    return ("too-big",
            "about %s, which is more than this PC can hold in VRAM and "
            "RAM combined (at a safe share)" % size_txt)


@dataclass
class FoundModel:
    """One local model (a multi-part file counts once, sizes summed)."""
    path: str
    size_bytes: int
    format: str
    source: str
    label: str = ""
    parts: list = field(default_factory=list)
    fit: dict = field(default_factory=dict)
    lay: dict = field(default_factory=dict)
    pack: dict = field(default_factory=dict)
    quant: str = None

    def to_dict(self):
        return {
            "path": self.path,
            "label": self.label,
            "size_bytes": self.size_bytes,
            "size_human": size_human(self.size_bytes),
            "format": self.format,
            "source": self.source,
            "parts": list(self.parts),
            "fit": dict(self.fit),
            "lay": dict(self.lay),
            "pack": dict(self.pack),
            "quant": self.quant,
        }


@dataclass
class ScanResult:
    """Everything a scan found: models, notes, the hardware used."""
    models: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    searched: list = field(default_factory=list)
    hardware: dict = field(default_factory=dict)
    lay: dict = field(default_factory=lambda: dict(FIND_MODELS_LAY))
    read_only: bool = True

    def to_dict(self):
        return {
            "models": [m.to_dict() for m in self.models],
            "notes": list(self.notes),
            "searched": list(self.searched),
            "hardware": {k: v for k, v in self.hardware.items()},
            "lay": dict(self.lay),
            "read_only": self.read_only,
        }


def _extension_for(name, source):
    """The model format for a file name in a tree of this source, or
    None when the file does not count as a model there."""
    low = name.lower()
    _shard = _SHARD_RE.match(low)
    ext = os.path.splitext(low)[1]
    if _shard:
        return "gguf"
    if ext in MODEL_EXTENSIONS:
        return MODEL_EXTENSIONS[ext]
    if ext == ".bin" and source in CACHE_SOURCES:
        return "bin"
    if ext == ".pth" and low == "distutils-precedence.pth":
        return None
    if ext in (".pt", ".pth") and source in MODELDIR_SOURCES:
        return "pytorch"
    return None


def _is_vocab_fixture(path, size):
    """True for tiny tokenizer/vocab fixture .gguf files that are not real models.

    A name matching ggml-vocab-*.gguf is always a fixture; a .gguf under 10
    MiB that sits inside a "models/ggml-vocab" path or a llama.cpp fixture
    "models" folder is also a fixture."""
    name = os.path.basename(path).lower()
    if name.startswith("ggml-vocab-") and name.endswith(".gguf"):
        return True
    if name.endswith(".gguf") and size < 10 * MIB:
        low = path.lower()
        if "models/ggml-vocab" in low:
            return True
        parts = low.split(os.sep)
        if "llama.cpp" in parts and "models" in parts:
            return True
    return False


def _is_venv_dir(path):
    """True for a Python virtualenv folder (pyvenv.cfg or venv/venv- name)."""
    base = os.path.basename(path).lower()
    if base == "venv" or base.startswith("venv-"):
        return True
    return os.path.isfile(os.path.join(path, "pyvenv.cfg"))


def _is_stub_gguf(name, size, min_size_bytes):
    """True when a .gguf file is an empty file, a tiny speed-projection
    file, or below min_size_bytes."""
    if not name.lower().endswith(".gguf"):
        return False
    if size == 0:
        return True
    stem = os.path.splitext(name.lower())[0]
    if size < STUB_GGUF_MIN_BYTES and "projection" in stem:
        return True
    if min_size_bytes is not None and size < min_size_bytes:
        return True
    return False


def _walk_tree(root, source, max_depth, notes, seen_dirs, found,
               min_size_bytes=None):
    """Collect (path, size, format, source) under root, read-only."""
    root = os.path.abspath(root)
    if not os.path.isdir(root):
        notes.append("not found, skipped: %s" % root)
        return
    if os.path.basename(root) in SKIP_DIR_NAMES or _is_venv_dir(root):
        notes.append("skipped Python environment folder: %s" % root)
        return
    real = os.path.realpath(root)
    if real in seen_dirs:
        notes.append("skipped %s: it is the same folder as one already "
                     "searched" % root)
        return
    seen_dirs.add(real)

    def onerror(err):
        notes.append("could not read %s (%s), skipped"
                     % (getattr(err, "filename", None) or root,
                        getattr(err, "strerror", None) or "error"))

    for dirpath, dirnames, filenames in os.walk(root, onerror=onerror,
                                                followlinks=False):
        rel = os.path.relpath(dirpath, root)
        depth = 0 if rel == "." else rel.count(os.sep) + 1
        keep = []
        for d in dirnames:
            if depth + 1 > max_depth:
                continue
            if d in SKIP_DIR_NAMES or (d.startswith(".") and d != ".ollama"):
                continue
            full = os.path.join(dirpath, d)
            if _is_venv_dir(full):
                notes.append("skipped Python virtualenv folder: %s" % full)
                continue
            rpath = os.path.realpath(full)
            if rpath in seen_dirs:          # a link loop or a repeat
                continue
            seen_dirs.add(rpath)
            keep.append(d)
        dirnames[:] = keep
        for name in filenames:
            fmt = _extension_for(name, source)
            if fmt is None:
                continue
            path = os.path.join(dirpath, name)
            try:
                size = os.stat(path).st_size
            except OSError:
                notes.append("could not stat %s, skipped" % path)
                continue
            if _is_vocab_fixture(path, size):
                notes.append("filtered tokenizer fixture: %s (%s)"
                             % (path, size_human(size)))
                continue
            if _is_stub_gguf(name, size, min_size_bytes):
                notes.append("filtered stub GGUF: %s (%s)"
                             % (path, size_human(size)))
                continue
            found.append({"path": path, "size": size, "format": fmt,
                          "source": source})


def _ollama_label(manifest_path, manifests_root):
    rel = os.path.relpath(manifest_path, manifests_root)
    parts = rel.split(os.sep)
    if len(parts) >= 2:
        return "/".join(parts[:-1]) + ":" + parts[-1]
    return parts[0]


def _scan_ollama(root, notes, found):
    """Resolve each Ollama manifest to the model blob it points at.

    Manifests are extensionless JSON files under <root>/manifests; the
    layer whose media type names the model points at a blob
    <root>/blobs/sha256-<hex>. Read-only: only the manifest is opened.
    """
    manifests = os.path.join(root, "manifests")
    blobs = os.path.join(root, "blobs")
    if not os.path.isdir(manifests):
        return

    def onerror(err):
        notes.append("could not read %s (%s), skipped"
                     % (getattr(err, "filename", None) or manifests,
                        getattr(err, "strerror", None) or "error"))

    for dirpath, _dirnames, filenames in os.walk(manifests,
                                                 onerror=onerror,
                                                 followlinks=False):
        for name in filenames:
            mpath = os.path.join(dirpath, name)
            try:
                with open(mpath, "r", encoding="utf-8",
                          errors="replace") as f:
                    doc = json.load(f)
            except (OSError, ValueError):
                continue
            if not isinstance(doc, dict):
                continue
            label = _ollama_label(mpath, manifests)
            layers = doc.get("layers")
            if not isinstance(layers, list):
                layers = []
            picked = None
            for layer in layers:
                if not isinstance(layer, dict):
                    continue
                media = str(layer.get("mediaType") or "")
                digest = str(layer.get("digest") or "")
                if "model" in media and digest.startswith("sha256:"):
                    picked = digest
                    break
            if picked is None:
                notes.append("ollama manifest %s has no model layer, "
                             "skipped" % label)
                continue
            blob = os.path.join(blobs, picked.replace(":", "-"))
            if not os.path.isfile(blob):
                notes.append("ollama manifest %s points at a blob that "
                             "is not on disk: %s" % (label, blob))
                continue
            try:
                size = os.stat(blob).st_size
            except OSError:
                notes.append("could not stat %s, skipped" % blob)
                continue
            found.append({"path": blob, "size": size, "format": "gguf",
                          "source": "ollama", "label": label})


def _group_shards(found):
    """Group name-0000i-of-0000N.gguf parts into one entry each."""
    groups = {}
    plain = []
    for item in found:
        m = _SHARD_RE.match(os.path.basename(item["path"]))
        if not m or int(m.group("total")) < 2:
            plain.append(item)
            continue
        key = (os.path.dirname(item["path"]), m.group("prefix"),
               m.group("total"), item["source"])
        groups.setdefault(key, []).append((int(m.group("index")), item))
    out = list(plain)
    for (_dir, prefix, total, _source), items in sorted(groups.items()):
        items.sort(key=lambda x: x[0])
        first = items[0][1]
        merged = dict(first)
        merged["size"] = sum(i[1]["size"] for i in items)
        merged["parts"] = [i[1]["path"] for i in items]
        merged["label"] = "%s-(%s parts)" % (os.path.basename(prefix),
                                             total)
        out.append(merged)
    return out


def scan(dirs=None, home=None, max_depth=DEFAULT_MAX_DEPTH, hardware=None,
         moe_check=None, autofit_fn=None, min_size_bytes=None):
    """Find the local models on this PC. Read-only; never raises for a
    missing or unreadable folder.

    dirs: extra folders to search (source "custom"). home: the home
    directory the default locations are derived from (defaults to the
    current user's). hardware: a detect_hardware() dict; None detects
    the hardware now. moe_check: a callable (path) -> bool saying whether
    a GGUF is a MoE model (default reads the header via gguf_is_moe);
    only consulted for GGUF files that would otherwise be "too-big".
    autofit_fn: (path, hardware) -> reason text or None for a too-big
    GGUF; the default builds MoE fit plans or dense advice from the GGUF
    header. min_size_bytes: optional minimum size for .gguf files in
    auto-discovered folders. When None, real default scans (home=None)
    drop .gguf files under 10 MiB there, while explicit dirs= folders and
    fake home= trees keep small files; pass 0 to disable that floor.
    Zero-byte .gguf and sub-10-MiB *projection*.gguf files are always
    dropped. Python virtualenvs, site-packages, dist-packages,
    __pycache__ and node_modules are never walked.
    """
    if not isinstance(max_depth, int) or isinstance(max_depth, bool) \
            or max_depth < 1:
        raise ValueError("max_depth must be a positive integer, got %r"
                         % (max_depth,))
    if hardware is None:
        hardware = detect_hardware()
    if moe_check is None:
        moe_check = gguf_is_moe
    if autofit_fn is None:
        autofit_fn = _autofit_verdict
    notes = []
    found = []
    seen_dirs = set()
    searched = []

    roots = default_search_dirs(home)
    for extra in dirs or ():
        roots.append(("custom", os.path.expanduser(str(extra))))

    for source, path in roots:
        searched.append({"source": source, "path": path,
                         "exists": os.path.isdir(os.path.abspath(
                             os.path.expanduser(path)))})
        if source == "ollama":
            _scan_ollama(path, notes, found)
        floor = min_size_bytes
        if floor is None and source != "custom" and home is None:
            floor = STUB_GGUF_MIN_BYTES
        _walk_tree(path, source, max_depth, notes, seen_dirs, found,
                   min_size_bytes=floor)

    merged = _group_shards(found)
    # Dedupe on the real path: the same file reachable from two roots
    # (for example ~/models linked into a cache) is reported once.
    seen_paths = set()
    models = []
    for item in merged:
        real = os.path.realpath(item["path"])
        if real in seen_paths:
            continue
        seen_paths.add(real)
        verdict, reason = fit_verdict(item["size"], hardware)
        if item["format"] == "basalt":
            # A Basalt pack is not held whole in memory: the engine
            # streams experts from RAM and SSD by design, so the file
            # size alone says nothing about fit.
            verdict = "unknown"
            reason = ("about %s; Basalt streams experts from RAM and "
                      "SSD by design on a Blackwell card (compute "
                      "capability 12.x), so the file size is not the "
                      "fit limit" % size_human(item["size"]))
        if verdict == "too-big" and item["format"] == "gguf":
            try:
                is_moe = bool(moe_check(item["path"]))
            except Exception:           # a header read must never break a scan
                is_moe = False
            if is_moe:
                verdict = "streams-from-disk"
                reason = ("about %s, more than this PC can hold in VRAM "
                          "and RAM combined, but it is a MoE model: "
                          "engines like llama.cpp can stream the expert "
                          "weights from disk (slow) while the rest stays "
                          "in memory" % size_human(item["size"]))
        if verdict == "too-big" and item["format"] == "gguf" and not is_moe:
            # Keep dense models out of the MoE streaming and placement
            # planner. A returned string is advice, not a fit verdict.
            try:
                af_reason = autofit_fn(item["path"], hardware)
            except Exception:           # a plan must never break a scan
                af_reason = None
            if af_reason:
                reason = af_reason
        if verdict == "streams-from-disk" and item["format"] == "gguf":
            try:
                af_reason = autofit_fn(item["path"], hardware)
            except Exception:           # a plan must never break a scan
                af_reason = None
            if af_reason:
                verdict = "fits-with-autofit"
                reason = af_reason
        pack = {}
        if item["format"] == "basalt":
            pack = _basalt_pack_info(item["path"])
        quant_label = None
        if item["format"] == "gguf":
            try:
                from . import gguf_bytes
                quant_label = gguf_bytes.quant_for_file(item["path"])
            except Exception:
                quant_label = None
        models.append(FoundModel(
            path=item["path"],
            size_bytes=item["size"],
            format=item["format"],
            source=item["source"],
            label=item.get("label") or os.path.basename(item["path"]),
            parts=item.get("parts") or [item["path"]],
            fit={"verdict": verdict, "reason": reason},
            lay=_lay(item["format"]),
            pack=pack,
            quant=quant_label,
        ))
    models.sort(key=lambda m: -m.size_bytes)
    return ScanResult(models=models, notes=notes, searched=searched,
                      hardware=hardware)


def _basalt_pack_info(path):
    """What Saint's pack registry knows about a .basalt file by name.

    The checksum is never computed here (hashing a large pack is slow and
    only happens on explicit request), so the status is "not checked".
    """
    try:
        from .engines import basalt as _basalt
        pack = _basalt.pack_for_file(path)
    except ImportError:
        pack = None
    if pack is None:
        return {"known": False, "sha256_status": "not checked",
                "note": "not one of the packs in Saint's registry"}
    return {"known": True, "id": pack["id"], "hf_repo": pack["hf_repo"],
            "top1_pct": pack["top1_pct"],
            "sha256_status": "not checked",
            "note": "known pack from %s; checksum not checked "
                    "(run a verify on purpose to check it)" % pack["hf_repo"]}


_VERDICT_TEXT = {
    "fits-gpu": "fits on your GPU",
    "fits-with-cpu-offload": "fits with some work on the CPU",
    "fits-ram-only": "fits in RAM (CPU only)",
    "too-big": "too big for this PC",
    "streams-from-disk": "too big to hold, but its experts can stream "
                         "from disk (slow)",
    "fits-with-autofit": "fits with auto-fit",
    "unknown": "fit unknown",
}


def _autofit_verdict(path, hardware):
    """A MoE auto-fit plan or dense advice for a too-big GGUF, or None.

    Reads only the GGUF header (autofit.model_facts_from_gguf) and plans
    against the detected VRAM and the saved-or-recommended memory size.
    Any read or planning problem means None: the caller keeps the
    streams-from-disk verdict. Never raises."""
    try:
        from . import autofit, memory_cap
        facts = autofit.model_facts_from_gguf(path)
        vram = _first_number(hardware, "vram_total_mib", "vram_mib")
        ram = _first_number(hardware, "ram_total_mib", "ram_mib")
        if vram is None or ram is None:
            return None
        saved = memory_cap.saved_setting_gib()
        cap, _ = memory_cap.memory_cap_gib(ram, saved=saved)
        plan = autofit.plan(facts, vram, cap, total_ram_mib=ram)
    except Exception:
        return None
    if plan.get("dense_advice") is not None:
        return "\n".join(autofit.render_plan(plan))
    if not plan.get("fits"):
        return None
    top = plan["top"]
    kv_note = ("; the %s KV cache option changes output"
               % top["kv"]) if top.get("kv_label") else ""
    return ("fits with auto-fit at %s GiB, split %s%s (estimated, "
            "calibrated from the verified p31d run; measured before any "
            "launch)"
            % (_fmt_gib(plan.get("needed_cap_gib") or plan["cap_gib"]),
               plan["split"], kv_note))


def _fmt_gib(gib):
    return "%g" % round(float(gib), 2)


def hardware_lines(hw):
    """The shared hardware header lines (GPU, RAM, tmpfs) from a
    detect_hardware dict. Only facts that were actually read appear."""
    lines = []
    gpu = hw.get("gpu_name") or "no NVIDIA GPU data"
    gpu_bits = []
    vram = hw.get("vram_total_mib")
    if vram:
        gpu_bits.append("%.1f GiB VRAM" % (vram / 1024.0))
    arch = hw.get("gpu_arch")
    cc = hw.get("compute_cap")
    if arch and cc:
        gpu_bits.append("%s (compute capability %s, sm_%s)"
                        % (arch, cc, str(cc).replace(".", "")))
    elif cc:
        gpu_bits.append("compute capability %s" % cc)
    limit = hw.get("power_limit_w")
    default = hw.get("power_default_limit_w")
    if limit is not None and default is not None:
        gpu_bits.append("power limit %.0f W (default %.0f W)"
                        % (limit, default))
    elif limit is not None:
        gpu_bits.append("power limit %.0f W" % limit)
    if hw.get("pcie_gen") and hw.get("pcie_width"):
        gpu_bits.append("PCIe gen %d x%d" % (hw["pcie_gen"],
                                             hw["pcie_width"]))
    lines.append("GPU: %s%s" % (gpu, ", " + ", ".join(gpu_bits)
                                if gpu_bits else ""))
    ram = hw.get("ram_total_mib")
    avail = hw.get("ram_free_mib")
    if ram and avail is not None:
        lines.append("RAM: %.1f GiB total, %.1f GiB available"
                     % (ram / 1024.0, avail / 1024.0))
    elif ram:
        lines.append("RAM: %.1f GiB" % (ram / 1024.0))
    else:
        lines.append("RAM: unknown")
    tmpfs = hw.get("tmpfs_ram_bytes")
    try:
        from . import silicon_probe
        threshold = silicon_probe.TMPFS_NOTE_MIN_BYTES
        if tmpfs is not None and tmpfs >= threshold:
            lines.append("RAM disk: " +
                         silicon_probe.TMPFS_EXPLANATION.format(
                             gib=tmpfs / float(1 << 30)))
    except ImportError:
        pass
    return lines


def render_text(result, color=None, os_sensor=None):
    """The scan as plain multi-line text, with the Saint halo headings.

    os_sensor: an oslayer.detect() dict, or None to skip the OS notes. When
    given, the text explains per feature how Linux, Windows and macOS differ
    and why a feature may not work or may only warn."""
    d = result.to_dict() if hasattr(result, "to_dict") else result
    hw = d["hardware"]
    lines = [theme.halo("Saint found your models", color=color), ""]
    lines.append(theme.section("Your hardware", color=color))
    lines.extend(hardware_lines(hw))
    lines.append("")
    lines.append(theme.section("Models found: %d" % len(d["models"]),
                               color=color))
    if not d["models"]:
        lines.append("No model files found in the searched folders.")
    for m in d["models"]:
        lines.append("%s  (%s, %s, from %s)" % (
            m["label"], m["size_human"], m["format"], m["source"]))
        lines.append("  path: %s" % m["path"])
        if len(m["parts"]) > 1:
            lines.append("  parts: %d files counted as one model"
                         % len(m["parts"]))
        lines.append("  fit: %s - %s" % (_VERDICT_TEXT.get(m["fit"]["verdict"],
                                                           m["fit"]["verdict"]),
                                         m["fit"]["reason"]))
        if m.get("pack"):
            pack = m["pack"]
            lines.append("  pack: %s (sha256 %s)"
                         % (pack.get("note", ""), pack.get("sha256_status",
                                                           "not checked")))
        lines.extend(theme.lay_lines(m["lay"]))
        lines.append("")
    if d["notes"]:
        lines.append(theme.section("Notes", color=color))
        lines.extend("- " + n for n in d["notes"])
        lines.append("")
    if os_sensor is not None:
        from . import oslayer
        lines.append("")
        lines.extend(oslayer.engine_notes(os_sensor,
                                          FIND_MODELS_OS_FEATURES))
        lines.append("")
    lay = d["lay"]
    lines.extend(theme.lay_lines(lay, indent=""))
    lines.append("read only: nothing was opened for writing and nothing "
                 "was changed")
    return "\n".join(lines)


def render_json(result, os_sensor=None):
    """Stable JSON text version of a scan result.

    os_sensor: an oslayer.detect() dict, or None to skip the OS notes."""
    d = result.to_dict() if hasattr(result, "to_dict") else result
    if os_sensor is not None:
        from . import oslayer
        d = dict(d)
        d["os_notes"] = oslayer.engine_notes(os_sensor,
                                             FIND_MODELS_OS_FEATURES)
    return json.dumps(d, indent=2, sort_keys=True)
