"""Read-only model locator for non-technical users (Phase 22).

Scans the places a local model usually lives on a PC and reports what it
finds in plain English: the Ollama library (~/.ollama/models, resolving
each manifest to the model blob it points at), LM Studio
(~/.cache/lm-studio and ~/.lmstudio), the Hugging Face cache
(~/.cache/huggingface), ~/models, ~/Downloads, plus any folders the user
adds with --dirs.

Matched files: .gguf, .safetensors, .mlx, .exl2, .onnx and .ggml
anywhere in the searched trees; .bin only inside a known model cache
layout (Ollama, LM Studio, Hugging Face); .pt and .pth only in known
model folders (the caches, ~/models, or a folder the user named).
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
from dataclasses import dataclass, field

from . import theme

MIB = 1024.0 * 1024.0
GIB = 1024.0 * MIB

DEFAULT_MAX_DEPTH = 6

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
}

VERDICTS = ("fits-gpu", "fits-with-cpu-offload", "fits-ram-only",
            "too-big", "unknown")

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
    the current user's home directory; tests pass a fake one."""
    home = home if home is not None else os.path.expanduser("~")
    return [
        ("ollama", os.path.join(home, ".ollama", "models")),
        ("lm-studio", os.path.join(home, ".cache", "lm-studio")),
        ("lm-studio", os.path.join(home, ".lmstudio")),
        ("huggingface", os.path.join(home, ".cache", "huggingface")),
        ("models-dir", os.path.join(home, "models")),
        ("downloads", os.path.join(home, "Downloads")),
    ]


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


def detect_hardware(nvidia_smi=None, meminfo_path="/proc/meminfo"):
    """GPU and RAM facts for the fit verdicts.

    nvidia_smi is a callable taking the query argv and returning stdout
    text or None (the default runs nvidia-smi read-only with a timeout);
    tests inject a fake. RAM comes from /proc/meminfo (path injectable).
    Nothing here raises for a missing GPU or an unreadable meminfo.
    """
    hw = {"gpu_name": None, "vram_total_mib": None, "vram_free_mib": None,
          "ram_total_mib": None, "ram_free_mib": None, "notes": []}
    run = nvidia_smi if nvidia_smi is not None else _default_nvidia_smi
    argv = ["nvidia-smi", "--query-gpu=name,memory.total,memory.free",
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
        else:
            hw["notes"].append("nvidia-smi answered in a format Saint "
                               "did not understand")
    else:
        hw["notes"].append("no NVIDIA GPU data (nvidia-smi missing or "
                           "not answering); the fit verdicts use RAM only")
    mem = _meminfo(meminfo_path)
    hw["ram_total_mib"] = mem.get("MemTotal")
    hw["ram_free_mib"] = mem.get("MemAvailable")
    if hw["ram_total_mib"] is None:
        hw["notes"].append("RAM size could not be read from %s"
                           % meminfo_path)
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
    if ext in (".pt", ".pth") and source in MODELDIR_SOURCES:
        return "pytorch"
    return None


def _walk_tree(root, source, max_depth, notes, seen_dirs, found):
    """Collect (path, size, format, source) under root, read-only."""
    root = os.path.abspath(root)
    if not os.path.isdir(root):
        notes.append("not found, skipped: %s" % root)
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
            if d.startswith(".") and d not in (".ollama",):
                continue
            full = os.path.join(dirpath, d)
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


def scan(dirs=None, home=None, max_depth=DEFAULT_MAX_DEPTH, hardware=None):
    """Find the local models on this PC. Read-only; never raises for a
    missing or unreadable folder.

    dirs: extra folders to search (source "custom"). home: the home
    directory the default locations are derived from (defaults to the
    current user's). hardware: a detect_hardware() dict; None detects
    the hardware now.
    """
    if not isinstance(max_depth, int) or isinstance(max_depth, bool) \
            or max_depth < 1:
        raise ValueError("max_depth must be a positive integer, got %r"
                         % (max_depth,))
    if hardware is None:
        hardware = detect_hardware()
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
        _walk_tree(path, source, max_depth, notes, seen_dirs, found)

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
        models.append(FoundModel(
            path=item["path"],
            size_bytes=item["size"],
            format=item["format"],
            source=item["source"],
            label=item.get("label") or os.path.basename(item["path"]),
            parts=item.get("parts") or [item["path"]],
            fit={"verdict": verdict, "reason": reason},
            lay=_lay(item["format"]),
        ))
    models.sort(key=lambda m: -m.size_bytes)
    return ScanResult(models=models, notes=notes, searched=searched,
                      hardware=hardware)


_VERDICT_TEXT = {
    "fits-gpu": "fits on your GPU",
    "fits-with-cpu-offload": "fits with some work on the CPU",
    "fits-ram-only": "fits in RAM (CPU only)",
    "too-big": "too big for this PC",
    "unknown": "fit unknown",
}


def render_text(result, color=None):
    """The scan as plain multi-line text, with the Saint halo headings."""
    d = result.to_dict() if hasattr(result, "to_dict") else result
    hw = d["hardware"]
    lines = [theme.halo("Saint found your models", color=color), ""]
    gpu = hw.get("gpu_name") or "no NVIDIA GPU data"
    vram = hw.get("vram_total_mib")
    ram = hw.get("ram_total_mib")
    lines.append(theme.section("Your hardware", color=color))
    lines.append("GPU: %s%s" % (gpu, ", %.1f GiB VRAM" % (vram / 1024.0)
                                if vram else ""))
    lines.append("RAM: %s" % ("%.1f GiB" % (ram / 1024.0)
                              if ram else "unknown"))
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
        lines.extend(theme.lay_lines(m["lay"]))
        lines.append("")
    if d["notes"]:
        lines.append(theme.section("Notes", color=color))
        lines.extend("- " + n for n in d["notes"])
        lines.append("")
    lay = d["lay"]
    lines.extend(theme.lay_lines(lay, indent=""))
    lines.append("read only: nothing was opened for writing and nothing "
                 "was changed")
    return "\n".join(lines)


def render_json(result):
    """Stable JSON text version of a scan result."""
    d = result.to_dict() if hasattr(result, "to_dict") else result
    return json.dumps(d, indent=2, sort_keys=True)
