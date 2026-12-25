"""Multi-engine runnable launch adapters and native command builders.

Every adapter builds print-only launch commands as data plus shell-quoted strings
(zsh/POSIX, PowerShell and Windows CMD). Detection is read-only PATH or Python
module lookup, never an engine run, never a download and never an install. The
Windows Job Object wrapper is opt-in text only. execute_with_approval is the only
execution hook in this module and refuses unless explicitly approved on a TTY.
"""
import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import sys

from . import osport, oslayer

UNKNOWN_PHRASE = oslayer.UNKNOWN_PHRASE

STOCK_KV = "f16"
CANONICAL_ENGINES = ("llama.cpp", "mlx_lm", "vllm", "sglang", "strata", "ik_llama.cpp")

MOE_PLACEMENT_NOTE = (
    "Stock weights and f16 KV stay unchanged, but placing MoE expert layers "
    "on CPU (--n-cpu-moe) can change greedy output versus stock llama.cpp "
    "defaults because CPU and GPU floating-point accumulation order differs."
)

MAC_WIN_BUILT_NOTE = (
    "Runnable macOS and Windows commands are built and unit-tested; "
    "live Mac/Windows GPU benchmarks are post-release."
)

_PS_BARE_RE = re.compile(r"^[A-Za-z0-9_\-\.\\/:=+@,]+$")


def quote_zsh(arg):
    return shlex.quote(str(arg))


def format_zsh(argv):
    return " ".join(quote_zsh(a) for a in argv)


def quote_powershell(arg):
    s = str(arg)
    if _PS_BARE_RE.match(s):
        return s
    return "'" + s.replace("'", "''") + "'"


def format_powershell(argv):
    argv = [str(a) for a in argv]
    if not argv:
        return ""
    return "& " + " ".join(quote_powershell(a) for a in argv)


def format_cmd(argv):
    return subprocess.list2cmdline([str(a) for a in argv])


def canonical_engine_name(name):
    """Map catalog or user engine names to a runnable adapter name, or None."""
    if not name:
        return None
    key = str(name).strip().lower()
    for canon in CANONICAL_ENGINES:
        if key == canon.lower():
            return canon
    aliases = {}
    for canon, extra in _ALIASES.items():
        for a in extra:
            aliases[a.lower()] = canon
    return aliases.get(key)


def canonical_engine_name_strict(name):
    canon = canonical_engine_name(name)
    if canon is None:
        raise ValueError("unknown runnable engine %r (runnable: %s)" % (
            name, ", ".join(CANONICAL_ENGINES)))
    return canon


def normalize_model_format(fmt):
    if not fmt:
        return None
    s = str(fmt).strip().lower()
    if s in ("hf", "hf/safetensors", "safetensor", "safetensors", "huggingface", "bin", "pytorch"):
        return "safetensors"
    if s in ("gguf", "ggml"):
        return "gguf"
    if s in ("mlx", "mlx-lm", "mlx_lm"):
        return "mlx"
    if s in ("strata", "strata_pack", "strata-pack"):
        return "strata"
    if s in ("strata_profile", "strata-profile", "profile_json"):
        return "strata_profile"
    return s


def detect_model_format(model, explicit=None, default=None):
    """Best-effort read-only model format: gguf, safetensors, mlx, strata or strata_profile."""
    fmt = normalize_model_format(explicit)
    if fmt:
        return fmt
    if model is None:
        return default or "unknown"
    s = str(model)
    low = s.lower()
    if low.endswith(".gguf"):
        return "gguf"
    if low.endswith(".strata"):
        return "strata"
    if low.endswith(".json"):
        return "strata_profile"
    if os.path.isdir(s):
        base = os.path.basename(os.path.normpath(s)).lower()
        try:
            names = os.listdir(s)
        except OSError:
            names = []
        has_safetensors = any(n.lower().endswith(".safetensors") for n in names)
        has_gguf = any(n.lower().endswith(".gguf") for n in names)
        if "mlx" in base and (has_safetensors or not has_gguf):
            return "mlx"
        if has_gguf and not has_safetensors:
            return "gguf"
        if has_safetensors:
            return "safetensors"
        return "safetensors"
    if not os.path.exists(s) and "/" in s:
        tail = s.rsplit("/", 1)[-1].lower()
        if s.lower().startswith("mlx-community/") or "mlx" in tail:
            return "mlx"
        return "safetensors"
    return default or "unknown"


def _default_which(name):
    try:
        return shutil.which(name)
    except Exception:
        return None


def _default_find_spec(module):
    try:
        return importlib.util.find_spec(module)
    except (ImportError, ValueError, Exception):
        return None


def _run_readonly(argv, timeout=5.0):
    try:
        p = subprocess.run(list(argv), capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout or ""
    except (OSError, subprocess.SubprocessError):
        return None, ""


def _norm_probe(res):
    if res is None:
        return None, ""
    if isinstance(res, tuple) and len(res) == 2:
        return res[0], str(res[1] or "")
    if isinstance(res, str):
        return 0, res
    rc = getattr(res, "returncode", None)
    out = getattr(res, "stdout", "") or ""
    return rc, out


def detect_windows_backend(which=None, run=None):
    """Read-only Windows GPU backend detection: NVIDIA CUDA, AMD ROCm, Vulkan, CPU.

    Safe when nvidia-smi, rocm-smi or vulkaninfo are absent. Never installs or
    starts anything; probes are read-only queries with a short timeout.
    """
    which_fn = which or _default_which
    if run is None:
        rn = _run_readonly
    else:
        rn = lambda argv: _norm_probe(run(argv))

    probed = []
    cuda_path = None
    rocm_path = None
    vulkan_path = None
    for name in ("nvidia-smi", "rocm-smi", "vulkaninfo"):
        try:
            found = which_fn(name)
        except Exception:
            found = None
        if name == "nvidia-smi":
            cuda_path = found
        elif name == "rocm-smi":
            rocm_path = found
        else:
            vulkan_path = found

    if cuda_path:
        probed.append("nvidia-smi --query-gpu=name")
        rc, out = rn(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"])
        first = (out.strip().splitlines() or [""])[0].strip()
        if rc == 0 and first:
            return {"backend": "cuda", "vendor": "nvidia", "gpu_name": first,
                    "tool": "nvidia-smi", "probed": probed,
                    "note": "NVIDIA CUDA GPU confirmed by read-only nvidia-smi query."}
    if rocm_path:
        probed.append("rocm-smi --showproductname")
        rc, out = rn(["rocm-smi", "--showproductname"])
        if rc == 0 and (out or "").strip():
            line = next((ln.strip() for ln in out.splitlines() if ln.strip()), "AMD GPU")
            return {"backend": "rocm", "vendor": "amd", "gpu_name": line[:120],
                    "tool": "rocm-smi", "probed": probed,
                    "note": "AMD ROCm GPU reported by rocm-smi; llama.cpp Vulkan build is also common on Windows."}
    if vulkan_path:
        probed.append("vulkaninfo --summary")
        rc, out = rn(["vulkaninfo", "--summary"])
        if rc == 0 and out:
            low = out.lower()
            vendor = ("amd" if ("amd" in low or "radeon" in low)
                      else "nvidia" if "nvidia" in low
                      else "intel" if "intel" in low else "unknown")
            return {"backend": "vulkan", "vendor": vendor, "gpu_name": None,
                    "tool": "vulkaninfo", "probed": probed,
                    "note": "Vulkan device reported by vulkaninfo --summary; use a Vulkan build of llama.cpp."}
    return {"backend": "cpu", "vendor": None, "gpu_name": None,
            "tool": None, "probed": probed,
            "note": "No CUDA, ROCm or Vulkan probe succeeded; planning CPU fallback (-ngl 0)."}


class EngineLaunchAdapter:
    """Extensible base adapter: platform/backend rules, format rules and argv builder."""

    name = ""
    title = ""
    aliases = ()
    oses = ("linux", "windows", "macos")
    model_formats = ("gguf",)
    backends = ("cuda", "cpu")
    kind = "binary"
    binaries = ()
    detect_binaries = ()
    packages = ()
    default_port = 18080
    default_context = 8192
    model_hint = "/path/to/model.gguf"
    default_format_hint = "gguf"
    why = ""
    pros = ""
    cons = ""
    technical = ""
    install_hint = ""
    output_changing_options = ()
    uncertain_notes = ()

    def launch_exe(self, os_name, binary=None):
        if binary:
            return binary
        if self.kind == "python" and self.binaries:
            return self.binaries[0]
        b = self.binaries[0] if self.binaries else self.name
        if os_name == "windows" and not b.lower().endswith((".exe", ".cmd", ".bat")) and self.kind == "binary":
            return b + ".exe"
        return b

    def detect(self, which=None, find_spec=None):
        which_fn = which or _default_which
        fs_fn = find_spec or _default_find_spec
        bins = []
        names = list(self.detect_binaries or self.binaries)
        for b in names:
            hit = None
            try:
                hit = which_fn(b)
            except Exception:
                hit = None
            if not hit and b and not b.lower().endswith((".exe", ".cmd", ".bat")):
                try:
                    hit = which_fn(b + ".exe")
                except Exception:
                    hit = None
            if hit:
                bins.append({"name": b, "path": hit})
        mods = []
        for m in self.packages:
            if fs_fn(m) is not None:
                mods.append(m)
        installed = bool(bins or mods)
        src = "binary" if bins else ("python_module" if mods else None)
        first_path = bins[0]["path"] if bins else None
        return {
            "engine": self.name,
            "installed": installed,
            "source": src,
            "binaries": bins,
            "modules": mods,
            "binary_path": first_path,
            "note": ("detection only: read-only PATH / find_spec lookup, nothing installed or started"
                     + ("" if installed else "; binary or module not found on this machine")),
        }

    def supports(self, sensor, model_format=None, backend=None):
        sensor = sensor if isinstance(sensor, dict) else {"os": "unknown"}
        os_name = sensor.get("os", "unknown")
        reasons = []
        if os_name == "unknown":
            return "unknown", [UNKNOWN_PHRASE]
        if os_name not in self.oses:
            return "no", ["%s runs on %s; not supported on %s by this adapter." % (
                self.name, ", ".join(self.oses), os_name)]
        fmt = normalize_model_format(model_format) or self.default_format_hint
        fmt_verdict, fmt_reasons = self._format_rule(fmt, model_format)
        reasons.extend(fmt_reasons)
        if fmt_verdict == "no":
            return "no", reasons
        b_verdict, b_reasons = self._backend_rule(sensor, backend, fmt)
        reasons.extend(b_reasons)
        if b_verdict == "no":
            return "no", reasons
        if "unknown" in (fmt_verdict, b_verdict):
            return "unknown", reasons
        if fmt not in self.model_formats:
            return "no", reasons + ["Model format %s is outside adapter formats %s." % (fmt, ", ".join(self.model_formats))]
        return "yes", reasons or ["OS, model format and backend match this adapter."]

    def _format_rule(self, fmt, raw_fmt=None):
        if fmt in self.model_formats:
            return "yes", ["Model format %s is natively supported by %s." % (fmt, self.name)]
        if self.name == "vllm" and fmt == "gguf":
            return "unknown", ["vLLM's tested path is HF/safetensors; GGUF support is experimental and not recommended as stock here."]
        return "no", ["%s does not load %s models (expects %s)." % (
            self.name, fmt, " or ".join(self.model_formats))]

    def _backend_rule(self, sensor, backend, fmt):
        os_name = sensor.get("os", "unknown")
        b = (backend or "").lower() or None
        if b and b not in self.backends and b != "unknown":
            return "no", ["Backend %s is outside supported backends (%s)." % (b, ", ".join(self.backends))]
        return "yes", ["Backend %s fits %s on %s." % (b or "auto", self.name, os_name)]

    def build_argv(self, model, os_name=None, backend=None, port=None, context=None,
                   n_cpu_moe=None, n_gpu_layers=None, kv_type=STOCK_KV, binary=None, **kw):
        raise NotImplementedError

    def stock_and_output(self, kv_type=STOCK_KV, extra_output_change=False):
        changes = bool(extra_output_change) or (kv_type != STOCK_KV)
        if changes:
            out_note = ("OPT-IN changes output: non-default KV cache or model option selected; "
                        "stock default stays f16 KV and stock weights.")
        else:
            out_note = "Stock weights by default and f16 KV default; no output-changing flag enabled."
        return not changes, changes, out_note


class LlamaCppLaunchAdapter(EngineLaunchAdapter):
    name = "llama.cpp"
    title = "llama.cpp (llama-server / llama-server.exe)"
    oses = ("linux", "windows", "macos")
    model_formats = ("gguf",)
    backends = ("cuda", "rocm", "hip", "vulkan", "metal", "cpu")
    kind = "binary"
    binaries = ("llama-server",)
    default_port = 18080
    model_hint = "/path/to/model.gguf"
    default_format_hint = "gguf"
    why = ("Runs GGUF weights natively on Metal on Apple Silicon, CUDA/Vulkan on Windows "
           "and CUDA/ROCm/Vulkan on Linux, with explicit layer offload (-ngl) and f16 KV cache.")
    pros = ("Mature GGUF support and stock quant formats; runs on CPU, integrated GPUs and GPUs; "
            "same flags family across macOS, Windows and Linux.")
    cons = ("Needs a local .gguf file; on macOS/Windows large context plus full offload can "
            "hit unified-memory limits or WDDM paging without headroom.")
    technical = ("Binary llama-server (llama-server.exe on Windows). Flags: -m, --host, --port, -c, "
                 "-ngl (99 includes output layer for dense; MoE non-expert offload), --n-cpu-moe N "
                 "(CPU expert layers), -ctk f16 -ctv f16 (stock KV), -fa on, --metrics. All flags "
                 "checked against the local llama-server help reference. Metal uses -ngl 99 on Apple Silicon.")
    install_hint = ("Use an existing llama.cpp release binary or build: brew install llama.cpp on macOS "
                    "(text hint only); on Windows download the CUDA or Vulkan release zip and put its folder on PATH.")
    output_changing_options = (
        "-ctk q8_0 -ctv q8_0 (quantized KV cache): changes output relative to stock f16 KV.",
        "Choosing a different weight quantization file than your stock file changes output.",
    )

    def _backend_rule(self, sensor, backend, fmt):
        b = (backend or "").lower() or None
        if b and b not in self.backends:
            return "no", ["Backend %s not supported by llama.cpp adapter." % b]
        if b == "metal" and sensor.get("os") != "macos":
            return "no", ["Metal backend is only valid on macOS."]
        return "yes", ["Backend %s is handled by llama.cpp on %s." % (b or "auto", sensor.get("os"))]

    def build_argv(self, model, os_name=None, backend=None, port=None, context=None,
                   n_cpu_moe=None, n_gpu_layers=None, kv_type=STOCK_KV, binary=None, **kw):
        port = self.default_port if port is None else int(port)
        context = int(context or self.default_context)
        ngl = 99 if n_gpu_layers is None else int(n_gpu_layers)
        kv = kv_type or STOCK_KV
        argv = [self.launch_exe(os_name, binary), "-m", str(model),
                "--host", "127.0.0.1", "--port", str(port),
                "-c", str(context), "-ngl", str(ngl)]
        if n_cpu_moe is not None and int(n_cpu_moe) > 0:
            argv += ["--n-cpu-moe", str(int(n_cpu_moe))]
        argv += ["-ctk", kv, "-ctv", kv, "-fa", "on", "--metrics"]
        return argv


class MlxLmLaunchAdapter(EngineLaunchAdapter):
    name = "mlx_lm"
    title = "MLX LM (mlx_lm.server)"
    aliases = ("mlx", "mlx-lm")
    oses = ("macos",)
    model_formats = ("mlx", "safetensors")
    backends = ("metal",)
    kind = "binary"
    binaries = ("mlx_lm.server",)
    packages = ("mlx_lm",)
    default_port = 8080
    model_hint = "/path/to/mlx-model"
    default_format_hint = "mlx"
    why = ("Apple's MLX framework runs natively on Metal with unified memory, avoiding a "
           "separate VRAM copy and serving MLX safetensors over an OpenAI-compatible API.")
    pros = ("Native Apple Silicon Metal kernels; accepts a local MLX model folder or an "
            "mlx-community Hugging Face repo id via --model.")
    cons = ("Apple Silicon macOS only; needs an MLX model folder/repo (or a supported HF "
            "safetensors checkpoint that mlx_lm converts on load), not GGUF files.")
    technical = ("Executable mlx_lm.server (Python package mlx_lm). Flags used: --model MODEL_OR_REPO "
                 "(local MLX model directory or Hugging Face repo id), --host 127.0.0.1, --port. "
                 "Stock bf16/precision weights as published in the chosen stock repo are used unless "
                 "you deliberately pick a quantized pack. Model format rule: native mlx yes; supported "
                 "HF safetensors yes with conversion note; gguf no. OS rule: macOS on Apple Silicon "
                 "(arm64) yes, Intel Mac no.")
    install_hint = ("Text hint only: python3 -m venv ~/.venvs/mlx && ~/.venvs/mlx/bin/pip install mlx-lm "
                    "on an Apple Silicon Mac; run its bin/mlx_lm.server or activate the venv. Saint never installs.")
    output_changing_options = (
        "Picking a quantized MLX checkpoint (such as a 4-bit pack) instead of the stock bf16 checkpoint: changes output.",
        "Passing a model repo with different weight precision than your baseline: changes output relative to that baseline.",
    )
    uncertain_notes = ()

    def _backend_rule(self, sensor, backend, fmt):
        chip = sensor.get("chip")
        arch = (sensor.get("arch") or "").lower()
        if chip == "intel_mac" or (not chip and arch in ("x86_64", "amd64")):
            return "no", ["MLX requires Apple Silicon (arm64), not an Intel Mac."]
        if backend and backend not in ("metal", "auto"):
            return "no", ["mlx_lm uses the Metal GPU backend on Apple Silicon, not %s." % backend]
        return "yes", ["Apple Silicon unified memory and Metal backend match mlx_lm."]

    def _format_rule(self, fmt, raw_fmt=None):
        if fmt == "mlx":
            return "yes", ["MLX model folder or repo id is the native mlx_lm input."]
        if fmt == "safetensors":
            return "yes", ["HF safetensors checkpoint: mlx_lm loads supported architectures and converts weights on load; a pre-converted MLX repo is native."]
        return "no", ["mlx_lm does not serve GGUF files; convert to MLX or use llama.cpp for GGUF."]

    def build_argv(self, model, os_name=None, backend=None, port=None, context=None,
                   n_cpu_moe=None, n_gpu_layers=None, kv_type=STOCK_KV, binary=None, **kw):
        port = self.default_port if port is None else int(port)
        return [self.launch_exe(os_name, binary), "--model", str(model),
                "--host", "127.0.0.1", "--port", str(port)]


class VllmLaunchAdapter(EngineLaunchAdapter):
    name = "vllm"
    title = "vLLM (vllm serve)"
    oses = ("linux",)
    model_formats = ("safetensors",)
    backends = ("cuda", "rocm")
    kind = "python"
    binaries = ("vllm",)
    packages = ("vllm",)
    default_port = 18284
    model_hint = "Qwen/Qwen2.5-7B-Instruct"
    default_format_hint = "safetensors"
    why = ("Continuous batching and PagedAttention keep high concurrency and prefill throughput "
           "on NVIDIA CUDA GPUs (and AMD GPUs with ROCm builds).")
    pros = ("OpenAI-compatible server, strong multi-user throughput, HF/safetensors repo id or local folder.")
    cons = ("Linux CUDA/ROCm server path; needs GPU memory sized for weights plus KV cache; "
            "does not natively serve macOS Metal, and native Windows support is not confirmed by Saint.")
    technical = ("Python package and entry point vllm. Command: vllm serve MODEL --host 127.0.0.1 "
                 "--port PORT --max-model-len CTX. Default dtype/KV stay stock (auto = model precision); "
                 "on ROCm use a ROCm build of vLLM. GGUF verdict is unknown (experimental GGUF plugin path), "
                 "never a stock recommendation. Backends: cuda, rocm on Linux.")
    install_hint = ("Text hint only: install vllm into a fresh Python venv per vLLM docs (CUDA or ROCm wheel). "
                    "Saint never runs pip or creates environments.")
    output_changing_options = (
        "FP8, AWQ or INT4 weight quantization (--quantization or a pre-quantized checkpoint) changes output versus BF16 weights.",
        "--kv-cache-dtype fp8_e4m3 (quantized KV cache) changes output versus default auto/fp16 KV.",
    )

    def _backend_rule(self, sensor, backend, fmt):
        b = (backend or "").lower() or None
        if b in ("cuda", "rocm"):
            return "yes", ["Backend %s is a supported vLLM Linux server backend." % b]
        if b in (None, "unknown", "none"):
            return "unknown", ["CUDA or ROCm GPU was not confirmed by the sensor; vLLM needs a supported GPU on Linux."]
        return "no", ["vLLM Linux server adapter targets CUDA or ROCm GPUs, not %s." % b]

    def build_argv(self, model, os_name=None, backend=None, port=None, context=None,
                   n_cpu_moe=None, n_gpu_layers=None, kv_type=STOCK_KV, binary=None, **kw):
        port = self.default_port if port is None else int(port)
        context = int(context or self.default_context)
        return [self.launch_exe(os_name, binary), "serve", str(model),
                "--host", "127.0.0.1", "--port", str(port),
                "--max-model-len", str(context)]


class SglangLaunchAdapter(EngineLaunchAdapter):
    name = "sglang"
    title = "SGLang (python -m sglang.launch_server)"
    oses = ("linux",)
    model_formats = ("safetensors",)
    backends = ("cuda",)
    kind = "python"
    binaries = ()
    packages = ("sglang",)
    default_port = 18285
    model_hint = "Qwen/Qwen2.5-7B-Instruct"
    default_format_hint = "safetensors"
    why = ("SGLang's RadixAttention prefix reuse and fast structured/agent decoding help "
           "repeated-prefix and tool-calling workloads on Linux NVIDIA CUDA GPUs.")
    pros = ("Strong prefix caching and agent/serving throughput on CUDA; takes an HF repo id or local safetensors folder.")
    cons = ("Requires Linux plus NVIDIA CUDA in this adapter's rule set; no GGUF loading and "
            "not a native macOS/Windows Metal/CUDA path.")
    technical = ("Launches via Python module: python -m sglang.launch_server --model-path MODEL "
                 "--host 127.0.0.1 --port PORT --context-length CTX. Detection checks find_spec('sglang'). "
                 "Supported OS: linux. Supported backend: cuda (explicit non-CUDA backend gets verdict no). "
                 "Formats: safetensors/HF yes, gguf no.")
    install_hint = ("Text hint only: install sglang into a fresh CUDA Python environment following upstream SGLang docs. "
                    "Saint never installs packages.")
    output_changing_options = (
        "--kv-cache-dtype fp8_e4m3 (fp8 KV cache) changes output versus stock f16/bf16 KV.",
        "FP8 or other quantized weight checkpoints change output relative to BF16 stock weights.",
    )

    def _backend_rule(self, sensor, backend, fmt):
        b = (backend or "").lower() or None
        if b in (None, "unknown", "cuda"):
            return "yes", ["Linux CUDA launch plan (NVIDIA CUDA GPU required by SGLang here)."]
        return "no", ["SGLang adapter plan is for Linux CUDA, not backend %s." % b]

    def launch_exe(self, os_name, binary=None):
        return binary or "python"

    def build_argv(self, model, os_name=None, backend=None, port=None, context=None,
                   n_cpu_moe=None, n_gpu_layers=None, kv_type=STOCK_KV, binary=None, **kw):
        port = self.default_port if port is None else int(port)
        context = int(context or self.default_context)
        return [self.launch_exe(os_name, binary), "-m", "sglang.launch_server",
                "--model-path", str(model), "--host", "127.0.0.1", "--port", str(port),
                "--context-length", str(context)]


class StrataLaunchAdapter(EngineLaunchAdapter):
    name = "strata"
    title = "Strata (strata serve)"
    oses = ("linux", "windows", "macos")
    model_formats = ("strata", "strata_profile")
    backends = ("cuda", "rocm", "vulkan", "metal")
    kind = "binary"
    binaries = ("strata",)
    detect_binaries = ("strata", "strata-server")
    default_port = 18080
    model_hint = "/path/to/strata-run-config.json"
    default_format_hint = "strata_profile"
    why = ("Strata serves curated MoE models with GPU/CPU expert placement and a local "
           "OpenAI-compatible server managed by Strata run profiles.")
    pros = ("Handles big-MoE expert placement from a tuned run profile; `strata serve` starts the "
            "foreground inference server from an existing profile without downloading anything.")
    cons = ("Catalog notes curated weight packs and project-reported speed claims not measured by Saint; "
            "`strata serve` needs a Strata run profile JSON rather than a raw GGUF file; curated packs can change output.")
    technical = ("Flags verified from local Strata Terminal docs/source (strata_cli/cli.py and "
                 "docs/TERMINAL_LAUNCH.md), without launching Strata: `strata serve --profile CONFIG.json "
                 "--host 127.0.0.1 --port PORT` (plus optional --parallel N). Detection checks PATH for "
                 "strata and strata-server. MoE expert memory flags (--vram-experts-gb, --ram-experts-gb) and "
                 "--max-context appear in the inner engine 'args' of the run profile JSON (see "
                 "strata-default.json), not on `strata serve`. `strata launch --model-path PATH --no-tui` exists "
                 "in upstream docs but can download model/engine components, so Saint does not emit it as default.")
    install_hint = ("Use an existing Strata Terminal install (bin/strata on PATH) and its run profile config JSON. "
                    "Saint never downloads Strata or model packs.")
    output_changing_options = (
        "Curated or re-quantized weight packs that differ from your stock pack: changes output (catalog notes curated packs change output).",
        "Changing the profile KV format away from fp16 (for example int8 or q4_0 in `strata launch --kv` or profile args) changes output.",
    )
    uncertain_notes = (
        "Run-profile requirement: `strata serve --profile` expects an existing Strata run config JSON (CONFIG.json), "
        "not a bare GGUF path; if given a .strata pack or folder, pass its matching run profile JSON path via --model or --profile.",
        "MoE flags note: `--n-cpu-moe` and `-ngl` are llama.cpp flags and are NOT valid on `strata serve`; Strata MoE "
        "placement uses inner engine profile args such as --vram-experts-gb and --ram-experts-gb whose exact GB split for "
        "your model Saint does not guess (edit via Strata profile tools or profile JSON).",
        "Uncertainty statement: `strata-server` was checked as an optional PATH binary name, but local Strata docs and CLI "
        "source document `strata serve`; if only a differently named wrapper exists on another version, verify flags with "
        "`strata serve --help` or validate read-only with `strata serve --profile CONFIG.json --plan` (Saint runs neither).",
    )

    def _format_rule(self, fmt, raw_fmt=None):
        if fmt in ("strata", "strata_profile"):
            return "yes", ["Strata pack or run profile input; command passes a run config JSON to --profile."]
        if fmt in ("gguf", "safetensors"):
            return "unknown", ["Raw %s input is not directly a `strata serve --profile` config; supply the matching Strata run profile JSON before running." % fmt]
        return "no", ["Format %s is not a known Strata profile or pack format." % fmt]

    def _backend_rule(self, sensor, backend, fmt):
        b = (backend or "").lower() or None
        os_name = sensor.get("os")
        if b in (None, "unknown", "cuda"):
            return "yes", ["CUDA is Strata's primary documented backend in the local catalog; backend %s noted." % (b or "cuda/auto")]
        if os_name in ("linux", "windows") and b in ("rocm", "vulkan"):
            return "unknown", ["Backend %s support for Strata is project-reported, not live-verified by Saint; verify with `strata doctor`." % b]
        if os_name == "macos" and b == "metal":
            return "unknown", ["Apple Silicon support is project-reported in Strata v0.2.38 notes, not live-verified by Saint here."]
        return "unknown", ["Backend %s was not confirmed for Strata; verify locally before relying on it." % b]

    def build_argv(self, model, os_name=None, backend=None, port=None, context=None,
                   n_cpu_moe=None, n_gpu_layers=None, kv_type=STOCK_KV, binary=None, profile=None,
                   parallel=None, **kw):
        port = self.default_port if port is None else int(port)
        cfg = profile or str(model)
        argv = [self.launch_exe(os_name, binary), "serve", "--profile", str(cfg),
                "--host", "127.0.0.1", "--port", str(port)]
        if parallel is not None and int(parallel) > 0:
            argv += ["--parallel", str(int(parallel))]
        return argv

    def stock_and_output(self, kv_type=STOCK_KV, extra_output_change=False):
        base_unch, changes, note = super().stock_and_output(kv_type=kv_type, extra_output_change=extra_output_change)
        if not extra_output_change:
            note = ("Stock weights by default when pointed at your stock run profile; curated or non-stock "
                    "Strata packs and non-fp16 profile KV formats are opt-in choices that change output.")
        return base_unch, changes, note


class IkLlamaLaunchAdapter(EngineLaunchAdapter):
    name = "ik_llama.cpp"
    title = "ik_llama.cpp (llama-server MoE/hybrid fork)"
    aliases = ("ik-llama", "ik_llama", "ik-llama.cpp")
    oses = ("linux", "windows", "macos")
    model_formats = ("gguf",)
    backends = ("cuda", "rocm", "hip", "vulkan", "cpu", "metal")
    kind = "binary"
    binaries = ("llama-server",)
    detect_binaries = ("ik-llama-server", "ik_llama", "llama-server")
    default_port = 18080
    model_hint = "/path/to/model.gguf"
    default_format_hint = "gguf"
    why = ("ik_llama.cpp focuses on MoE and CPU/GPU hybrid decoding with low-bit quants, keeping "
           "non-expert layers on GPU (-ngl 99) and expert layers on CPU (--n-cpu-moe or -ot).")
    pros = ("Strong CPU-heavy MoE hybrid offload controls (--n-cpu-moe and tensor override -ot); "
            "uses the familiar llama-server OpenAI-compatible CLI.")
    cons = ("Binary is also named llama-server so PATH order matters; CPU-expert splits can change "
            "greedy output slightly; Vulkan/Metal support varies by fork build.")
    technical = ("ik_llama.cpp server binary is llama-server (on Windows llama-server.exe). Flags used: "
                 "-m, --host, --port, -c, -ngl 99, --n-cpu-moe N (MoE expert CPU layers), optional "
                 "-ot PATTERN=BUFFER (--override-tensor) for explicit tensor buffer placement, "
                 "-ctk f16 -ctv f16 stock KV. All are real llama.cpp/ik_llama flags. Detection checks "
                 "ik-llama-server, ik_llama, then llama-server on PATH (the last may be stock llama.cpp, "
                 "so pass binary_path to pin an ik_llama build).")
    install_hint = ("Build ik_llama.cpp from source (its server target is build/bin/llama-server) or pass an "
                    "explicit binary path. Text hint only; Saint never builds or installs engines.")
    output_changing_options = (
        "-ctk q8_0 -ctv q8_0 (quantized KV cache): changes output relative to stock f16 KV.",
        "Switching to a different IQK/trellis weight quant file changes output relative to another quant file.",
    )

    def build_argv(self, model, os_name=None, backend=None, port=None, context=None,
                   n_cpu_moe=None, n_gpu_layers=None, kv_type=STOCK_KV, binary=None,
                   override_tensor=None, **kw):
        port = self.default_port if port is None else int(port)
        context = int(context or self.default_context)
        ngl = 99 if n_gpu_layers is None else int(n_gpu_layers)
        kv = kv_type or STOCK_KV
        exe = binary or ("llama-server.exe" if os_name == "windows" else "llama-server")
        argv = [exe, "-m", str(model), "--host", "127.0.0.1", "--port", str(port),
                "-c", str(context), "-ngl", str(ngl)]
        if n_cpu_moe is not None and int(n_cpu_moe) > 0:
            argv += ["--n-cpu-moe", str(int(n_cpu_moe))]
        if override_tensor:
            argv += ["-ot", str(override_tensor)]
        argv += ["-ctk", kv, "-ctv", kv]
        return argv


_REGISTRY = {}
_ALIASES = {}


def register_adapter(adapter):
    """Register an EngineLaunchAdapter instance or subclass under its canonical name."""
    inst = adapter() if isinstance(adapter, type) else adapter
    if not inst.name:
        raise ValueError("adapter needs a non-empty name")
    _REGISTRY[inst.name] = inst
    for a in getattr(inst, "aliases", ()) or ():
        _ALIASES.setdefault(inst.name, []).append(a)
    return inst


register_adapter(LlamaCppLaunchAdapter())
register_adapter(MlxLmLaunchAdapter())
register_adapter(VllmLaunchAdapter())
register_adapter(SglangLaunchAdapter())
register_adapter(StrataLaunchAdapter())
register_adapter(IkLlamaLaunchAdapter())


def get_adapter(name):
    canon = canonical_engine_name(name)
    if canon is None or canon not in _REGISTRY:
        raise ValueError("unknown runnable engine %r (known runnable: %s)" % (
            name, ", ".join(CANONICAL_ENGINES)))
    return _REGISTRY[canon]


def list_adapters():
    """Registered adapters in registration order (6 built-in by default)."""
    return list(_REGISTRY.values())


def _model_size_bytes(path):
    try:
        if path and os.path.isfile(str(path)):
            return os.path.getsize(str(path))
    except OSError:
        pass
    return None


def _sensor_gpu_backend(sensor):
    gb = (sensor or {}).get("gpu_backend")
    if gb in ("cuda", "rocm", "metal", "vulkan"):
        return gb
    if gb in ("none", "cpu"):
        return "cpu"
    return None


def build_launch(name, model=None, sensor=None, os_name=None, backend=None, port=None,
                 context=None, n_cpu_moe=None, n_gpu_layers=None, kv_type=STOCK_KV,
                 binary=None, model_format=None, profile=None, override_tensor=None,
                 parallel=None, which=None, find_spec=None, memory_runner=None,
                 extra_output_change=False):
    """Build one engine's launch command plan (data + shell strings), never executes it."""
    adapter = get_adapter(name)
    if sensor is None:
        sensor = {"os": os_name or "unknown", "chip": None, "features": {}}
    sensor = dict(sensor)
    if os_name is not None:
        sensor["os"] = os_name
    osn = sensor.get("os", "unknown")
    canon = adapter.name
    default_fmt = adapter.default_format_hint
    fmt = detect_model_format(model, explicit=model_format, default=default_fmt)
    ctx = int(context or adapter.default_context)

    mem_runner = memory_runner
    macos_mem = None
    if osn == "macos":
        if model and not isinstance(model, str):
            model = str(model)
        mbytes = _model_size_bytes(model)
        try:
            if mem_runner is not None:
                macos_mem = osport.macos_unified_memory_plan(
                    run=mem_runner, context_tokens=ctx, model_bytes=mbytes)
            else:
                macos_mem = osport.macos_unified_memory_plan(
                    context_tokens=ctx, model_bytes=mbytes)
        except Exception:
            macos_mem = None
        if macos_mem and context is None and canon == "llama.cpp":
            ctx = int(macos_mem.get("context_tokens") or ctx)

    support, support_reasons = adapter.supports(sensor, fmt, backend=backend)
    notes = list(support_reasons)
    uncertain = list(adapter.uncertain_notes)
    if fmt == "safetensors" and canon == "mlx_lm":
        notes.append("Model is HF safetensors: mlx_lm loads supported architectures by converting on load; an mlx-community MLX repo avoids that step.")

    if osn == "unknown":
        return {
            "engine": canon, "title": adapter.title, "os": "unknown", "backend": backend or "unknown",
            "model": model, "model_format": fmt, "model_placeholder": model is None,
            "port": port if port is not None else adapter.default_port,
            "context_tokens": ctx, "kv_type": kv_type or STOCK_KV,
            "n_gpu_layers": (99 if n_gpu_layers is None else n_gpu_layers), "n_cpu_moe": n_cpu_moe,
            "argv": [], "command": "", "powershell_command": "", "cmd_command": "", "zsh_command": "",
            "support": "unknown", "supported": False, "support_reasons": [UNKNOWN_PHRASE],
            "ready": False, "recommend": False, "stock_weights": True, "changes_output": False,
            "output_note": UNKNOWN_PHRASE, "placement_note": None,
            "why": UNKNOWN_PHRASE, "pros": adapter.pros, "cons": adapter.cons,
            "technical": adapter.technical, "install_hint": adapter.install_hint,
            "output_changing_options": list(adapter.output_changing_options),
            "uncertain_flags": uncertain, "notes": [UNKNOWN_PHRASE],
            "detection": {"engine": canon, "installed": False, "note": UNKNOWN_PHRASE},
            "installed": False, "binary_path": None, "model_hint": adapter.model_hint,
            "macos_memory": None, "job_object": None,
        }

    stock_weights, changes_output, out_note = adapter.stock_and_output(
        kv_type=kv_type or STOCK_KV, extra_output_change=extra_output_change)
    ngl = n_gpu_layers
    if canon == "llama.cpp" and backend == "cpu" and ngl is None and osn == "windows":
        ngl = 0
    if ngl is None:
        ngl = 99
    ncmoe = n_cpu_moe if (n_cpu_moe and int(n_cpu_moe) > 0) else None
    if canon in ("vllm", "sglang", "mlx_lm", "strata"):
        ngl = None if n_gpu_layers is None else ngl

    model_str = str(model) if model is not None else adapter.model_hint
    argv = adapter.build_argv(
        model_str, os_name=osn, backend=backend,
        port=port, context=ctx, n_cpu_moe=ncmoe, n_gpu_layers=ngl,
        kv_type=(kv_type or STOCK_KV), binary=binary, profile=profile,
        override_tensor=override_tensor, parallel=parallel)

    det = adapter.detect(which=which, find_spec=find_spec)
    installed = bool(det.get("installed"))
    detected_bin = det.get("binary_path")
    port_val = port if port is not None else adapter.default_port
    is_windows = osn == "windows"
    command = format_powershell(argv) if is_windows else format_zsh(argv)
    zsh_cmd = format_zsh(argv)
    ps_cmd = format_powershell(argv)
    cmd_cmd = format_cmd(argv) if is_windows else ""

    if ncmoe:
        notes.append("MoE expert CPU offload (--n-cpu-moe %d) keeps stock weights and f16 KV; see placement note." % ncmoe)
    if canon == "llama.cpp" and osn == "macos":
        notes.append("Metal full offload uses -ngl 99 with f16 KV; context %d tokens is budgeted for unified memory." % ctx)
    if canon == "llama.cpp" and osn == "windows":
        notes.append("PowerShell form uses the & call operator; CMD form omits & because & separates commands in CMD.")
    if canon in ("vllm", "sglang") and fmt == "safetensors" and model is None:
        notes.append("Model shown is the adapter default format hint (%s); pass your HF repo id or safetensors folder with --model." % adapter.model_hint)

    job_obj = None
    return {
        "engine": canon, "title": adapter.title, "os": osn, "backend": backend or _sensor_gpu_backend(sensor) or "auto",
        "model": model, "model_used": model_str, "model_format": fmt, "model_placeholder": model is None,
        "port": port_val, "context_tokens": ctx, "kv_type": kv_type or STOCK_KV,
        "n_gpu_layers": ngl, "n_cpu_moe": ncmoe,
        "argv": list(argv), "command": command, "powershell_command": ps_cmd,
        "cmd_command": cmd_cmd, "zsh_command": zsh_cmd,
        "support": support, "supported": support == "yes", "support_reasons": list(support_reasons),
        "ready": True, "recommend": support == "yes",
        "stock_weights": bool(stock_weights), "changes_output": bool(changes_output),
        "output_note": out_note, "placement_note": (MOE_PLACEMENT_NOTE if ncmoe else None),
        "why": adapter.why, "pros": adapter.pros, "cons": adapter.cons,
        "technical": adapter.technical, "install_hint": adapter.install_hint,
        "output_changing_options": list(adapter.output_changing_options),
        "uncertain_flags": uncertain, "notes": notes,
        "detection": det, "installed": installed,
        "binary_path": binary or detected_bin, "model_hint": adapter.model_hint,
        "macos_memory": macos_mem, "job_object": job_obj,
    }


def _job_default_limit_mib(os_name, memory_runner=None):
    try:
        mem = osport.memory_info(run=memory_runner, platform=os_name) if memory_runner else osport.memory_info(platform=os_name)
        total = mem.get("total")
        if total:
            mib = int(total // (1 << 20))
            target = max(1024, int(mib * 0.5) // 256 * 256)
            return target
    except Exception:
        pass
    return 8192


def job_object_powershell_wrapper(argv, limit_mib=None, limit_bytes=None):
    """Build a runnable, opt-in PowerShell Job Object memory-cap wrapper script.

    Creates a Windows Job Object, sets JOB_OBJECT_LIMIT_PROCESS_MEMORY via
    SetInformationJobObject, launches the command and assigns its process handle
    with AssignProcessToJobObject. Returns text only; never runs anything.
    """
    argv = [str(a) for a in (argv or [])]
    if not argv:
        raise ValueError("argv must contain at least the executable")
    if limit_bytes is None:
        mib = int(limit_mib or 8192)
        if mib <= 0:
            raise ValueError("limit_mib must be positive")
        limit_bytes = mib * (1 << 20)
    limit_bytes = int(limit_bytes)
    if limit_bytes <= 0:
        raise ValueError("limit_bytes must be positive")

    ps_exe = "'" + argv[0].replace("'", "''") + "'"
    ps_args = "@(" + ", ".join("'" + a.replace("'", "''") + "'" for a in argv[1:]) + ")"

    csharp = r'''
using System;
using System.Diagnostics;
using System.Runtime.InteropServices;

public static class SaintJobMemoryCap {
    public const uint JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100;
    public const int JobObjectExtendedLimitInformation = 9;

    [StructLayout(LayoutKind.Sequential)]
    public struct JOBOBJECT_BASIC_LIMIT_INFORMATION {
        public long PerProcessUserTimeLimit;
        public long PerJobUserTimeLimit;
        public uint LimitFlags;
        public UIntPtr MinimumWorkingSetSize;
        public UIntPtr MaximumWorkingSetSize;
        public uint ActiveProcessLimit;
        public UIntPtr Affinity;
        public uint PriorityClass;
        public uint SchedulingClass;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct JOBOBJECT_EXTENDED_LIMIT_INFORMATION {
        public JOBOBJECT_BASIC_LIMIT_INFORMATION BasicLimitInformation;
        public ulong ReadOperationCount;
        public ulong WriteOperationCount;
        public ulong OtherOperationCount;
        public ulong ReadTransferCount;
        public ulong WriteTransferCount;
        public ulong OtherTransferCount;
        public UIntPtr ProcessMemoryLimit;
        public UIntPtr JobMemoryLimit;
        public UIntPtr PeakProcessMemoryUsed;
        public UIntPtr PeakJobMemoryUsed;
    }

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    public static extern IntPtr CreateJobObject(IntPtr lpJobAttributes, string lpName);

    [DllImport("kernel32.dll", SetLastError = true)]
    public static extern bool SetInformationJobObject(
        IntPtr hJob, int infoType, IntPtr lpJobObjectInfo, uint cbJobObjectInfoLength);

    [DllImport("kernel32.dll", SetLastError = true)]
    public static extern bool AssignProcessToJobObject(IntPtr hJob, IntPtr hProcess);

    [DllImport("kernel32.dll", SetLastError = true)]
    public static extern bool CloseHandle(IntPtr hObject);

    private static string QuoteWin32Arg(string arg) {
        if (arg.Length > 0 && arg.IndexOfAny(new char[] { ' ', '\t', '\"' }) < 0) {
            return arg;
        }
        string escaped = arg.Replace("\\", "\\\\").Replace("\"", "\\\"");
        return "\"" + escaped + "\"";
    }

    public static int Run(string fileName, string[] args, ulong memoryLimitBytes) {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION info = new JOBOBJECT_EXTENDED_LIMIT_INFORMATION();
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_PROCESS_MEMORY;
        info.ProcessMemoryLimit = new UIntPtr(memoryLimitBytes);

        int size = Marshal.SizeOf(typeof(JOBOBJECT_EXTENDED_LIMIT_INFORMATION));
        IntPtr buf = Marshal.AllocHGlobal(size);
        IntPtr job = IntPtr.Zero;
        Process proc = null;
        try {
            Marshal.StructureToPtr(info, buf, false);
            job = CreateJobObject(IntPtr.Zero, null);
            if (job == IntPtr.Zero) {
                throw new System.ComponentModel.Win32Exception(Marshal.GetLastWin32Error(), "CreateJobObject failed");
            }
            if (!SetInformationJobObject(job, JobObjectExtendedLimitInformation, buf, (uint)size)) {
                throw new System.ComponentModel.Win32Exception(Marshal.GetLastWin32Error(), "SetInformationJobObject failed");
            }
            ProcessStartInfo psi = new ProcessStartInfo();
            psi.FileName = fileName;
            string[] quoted = new string[args.Length];
            for (int i = 0; i < args.Length; i++) { quoted[i] = QuoteWin32Arg(args[i]); }
            psi.Arguments = string.Join(" ", quoted);
            psi.UseShellExecute = false;
            proc = Process.Start(psi);
            if (proc == null) { throw new Exception("Process.Start returned null"); }
            if (!AssignProcessToJobObject(job, proc.Handle)) {
                throw new System.ComponentModel.Win32Exception(Marshal.GetLastWin32Error(), "AssignProcessToJobObject failed");
            }
            proc.WaitForExit();
            return proc.ExitCode;
        } finally {
            if (buf != IntPtr.Zero) { Marshal.FreeHGlobal(buf); }
            if (proc != null) { proc.Dispose(); }
            if (job != IntPtr.Zero) { CloseHandle(job); }
        }
    }
}
'''.strip("\n")

    lines = [
        "# OPT-IN ONLY: Windows Job Object memory cap wrapper. Copy into PowerShell and run yourself.",
        "# Sets JOB_OBJECT_LIMIT_PROCESS_MEMORY and assigns the launched process to the job object.",
        "# Built and unit-tested by Saint; Saint never auto-runs this wrapper or elevates privileges.",
        "# Launch is assigned right after Process.Start (a brief startup window before assignment applies).",
        "Add-Type -TypeDefinition @'",
        csharp,
        "'@",
        "",
        ("$limitBytes = [uint64]%d  # %d MiB process memory cap; edit to fit your machine" % (
            limit_bytes, limit_bytes // (1 << 20))),
        ("$exitCode = [SaintJobMemoryCap]::Run(%s, %s, $limitBytes)" % (ps_exe, ps_args)),
        "exit $exitCode",
    ]
    return "\n".join(lines)


def macos_launch_pair(model=None, sensor=None, port=None, context=None, n_cpu_moe=None,
                      kv_type=STOCK_KV, model_format=None, which=None, find_spec=None,
                      memory_runner=None):
    """Both native macOS Apple Silicon commands: llama-server Metal and mlx_lm.server."""
    sensor = sensor or {"os": "macos", "chip": "apple_silicon"}
    s = dict(sensor, os="macos")
    fmt = model_format
    if model is not None and fmt is None:
        fmt = detect_model_format(model, default="gguf")
    llama = build_launch("llama.cpp", model=model, sensor=s, backend="metal",
                         port=port or 18080, context=context, n_cpu_moe=n_cpu_moe,
                         n_gpu_layers=99, kv_type=kv_type, model_format="gguf",
                         which=which, find_spec=find_spec, memory_runner=memory_runner)
    mlx_input = model if (model is not None and fmt != "gguf") else None
    mlx = build_launch("mlx_lm", model=mlx_input, sensor=s, backend="metal",
                       port=port or 8080, context=context, n_cpu_moe=None,
                       n_gpu_layers=99, kv_type="f16", model_format=None if mlx_input else "mlx",
                       which=which, find_spec=find_spec, memory_runner=memory_runner)
    if model is not None and fmt == "gguf":
        mlx["notes"].append("Your --model is GGUF: mlx_lm cannot load GGUF, so the mlx_lm command uses a model placeholder; replace it with an MLX model folder or mlx-community repo id.")
        mlx["model_format"] = "mlx"
    return {"llama_cpp_metal": llama, "mlx_lm": mlx, "macos_memory": llama.get("macos_memory")}


def platform_launch_set(sensor=None, model=None, model_format=None, backend=None, port=None,
                        context=None, n_cpu_moe=None, kv_type=STOCK_KV, engine=None,
                        which=None, find_spec=None, memory_runner=None, run_probe=None,
                        moe_layers_example=8):
    """Build the recommended and alternative runnable launches for this OS/hardware."""
    if sensor is None:
        sensor = oslayer.detect()
    sensor = dict(sensor)
    os_name = sensor.get("os", "unknown")
    if os_name == "unknown":
        return {
            "os": "unknown", "phrase": UNKNOWN_PHRASE, "recommend": False,
            "primary": None, "commands": [], "alternatives": [], "job_object": None,
            "notes": [UNKNOWN_PHRASE],
        }

    det = {"backend": backend or _sensor_gpu_backend(sensor) or "cpu"}
    if os_name == "windows":
        if backend is None and _sensor_gpu_backend(sensor) is None:
            det = detect_windows_backend(which=which, run=run_probe)
        det_b = det.get("backend") or "cpu"
    else:
        det_b = backend or _sensor_gpu_backend(sensor) or ("metal" if os_name == "macos" else "auto")

    primary_name = canonical_engine_name(engine) if engine else None
    commands = []
    job_obj = None

    if os_name == "macos":
        pair = macos_launch_pair(model=model, sensor=sensor, port=port, context=context,
                                 n_cpu_moe=n_cpu_moe, kv_type=kv_type, model_format=model_format,
                                 which=which, find_spec=find_spec, memory_runner=memory_runner)
        primary_name = primary_name or ("mlx_lm" if (model_format == "mlx" or detect_model_format(model) == "mlx") else "llama.cpp")
        primary = pair["mlx_lm"] if primary_name == "mlx_lm" else pair["llama_cpp_metal"]
        commands = [primary, pair["mlx_lm"] if primary is not pair["mlx_lm"] else pair["llama_cpp_metal"]]
        return {
            "os": os_name, "phrase": oslayer.detected_os_phrase(sensor), "recommend": True,
            "primary": primary, "commands": commands,
            "alternatives": [c for c in commands if c is not primary],
            "backend": det_b, "backend_detection": {"backend": "metal", "tool": "sysctl/unified_memory"},
            "job_object": None, "macos_memory": primary.get("macos_memory"),
            "notes": list(primary.get("notes") or ()) + [MAC_WIN_BUILT_NOTE],
        }

    if os_name == "windows":
        backend_used = det_b if det_b in ("cuda", "rocm", "vulkan") else (backend or "cpu")
        gpu_b = backend_used if backend_used != "cpu" else "cuda"
        if primary_name is None:
            primary_name = "llama.cpp"
        if primary_name == "llama.cpp":
            ncmoe = n_cpu_moe if (n_cpu_moe and int(n_cpu_moe) > 0) else None
            primary = build_launch("llama.cpp", model=model, sensor=sensor, os_name="windows",
                                   backend=gpu_b if backend_used != "cpu" else backend_used,
                                   port=port, context=context, n_cpu_moe=ncmoe,
                                   n_gpu_layers=(99 if backend_used != "cpu" else 99),
                                   kv_type=kv_type, model_format=model_format,
                                   which=which, find_spec=find_spec, memory_runner=memory_runner)
            if backend_used == "cpu":
                primary["notes"].append("Primary GPU command keeps -ngl 99 for a Vulkan/CUDA build; CPU-only fallback below uses -ngl 0.")
            variants = []
            variants.append(build_launch("llama.cpp", model=model, sensor=sensor, os_name="windows",
                                         backend="cuda", port=port, context=context, n_cpu_moe=ncmoe,
                                         n_gpu_layers=99, kv_type=kv_type, model_format="gguf",
                                         which=which, find_spec=find_spec, memory_runner=memory_runner))
            variants[-1]["variant"] = "NVIDIA CUDA (-ngl 99)"
            variants.append(build_launch("llama.cpp", model=model, sensor=sensor, os_name="windows",
                                         backend="vulkan", port=port, context=context, n_cpu_moe=ncmoe,
                                         n_gpu_layers=99, kv_type=kv_type, model_format="gguf",
                                         which=which, find_spec=find_spec, memory_runner=memory_runner))
            variants[-1]["variant"] = "AMD/Vulkan build (-ngl 99)"
            variants.append(build_launch("llama.cpp", model=model, sensor=sensor, os_name="windows",
                                         backend="rocm", port=port, context=context, n_cpu_moe=ncmoe,
                                         n_gpu_layers=99, kv_type=kv_type, model_format="gguf",
                                         which=which, find_spec=find_spec, memory_runner=memory_runner))
            variants[-1]["variant"] = "AMD ROCm/HIP build (-ngl 99; use a HIP/ROCm llama.cpp build)"
            moe_n = int(n_cpu_moe) if ncmoe else int(moe_layers_example)
            moe_v = build_launch("llama.cpp", model=model, sensor=sensor, os_name="windows",
                                 backend="cuda", port=port, context=context, n_cpu_moe=moe_n,
                                 n_gpu_layers=99, kv_type="f16", model_format="gguf",
                                 which=which, find_spec=find_spec, memory_runner=memory_runner)
            moe_v["variant"] = "MoE hybrid split (-ngl 99 --n-cpu-moe %d; adjust N to model layers)" % moe_n
            variants.append(moe_v)
            cpu_v = build_launch("llama.cpp", model=model, sensor=sensor, os_name="windows",
                                 backend="cpu", port=port, context=context, n_cpu_moe=None,
                                 n_gpu_layers=0, kv_type="f16", model_format="gguf",
                                 which=which, find_spec=find_spec, memory_runner=memory_runner)
            cpu_v["variant"] = "CPU fallback (-ngl 0, no GPU offload)"
            variants.append(cpu_v)
        else:
            primary = build_launch(primary_name, model=model, sensor=sensor, os_name="windows",
                                   backend=det_b, port=port, context=context, n_cpu_moe=n_cpu_moe,
                                   n_gpu_layers=(99 if backend_used != "cpu" else None),
                                   kv_type=kv_type, model_format=model_format,
                                   which=which, find_spec=find_spec, memory_runner=memory_runner)
            variants = []

        cap_mib = _job_default_limit_mib("windows", memory_runner=memory_runner)
        j_bytes = cap_mib * (1 << 20)
        j_script = job_object_powershell_wrapper(primary["argv"], limit_mib=cap_mib)
        job_obj = {
            "opt_in": True, "auto_run": False, "memory_cap_mib": cap_mib,
            "memory_cap_bytes": j_bytes,
            "powershell_wrapper": j_script,
            "note": ("Opt-in Windows Job Object memory-cap wrapper (sets JOB_OBJECT_LIMIT_PROCESS_MEMORY "
                     "and calls AssignProcessToJobObject). Copy into PowerShell and run yourself; "
                     "built and unit-tested, live Windows GPU benchmarks are post-release."),
        }
        commands = [primary] + [v for v in variants if v["argv"] != primary["argv"]]
        return {
            "os": os_name, "phrase": oslayer.detected_os_phrase(sensor), "recommend": True,
            "primary": primary, "commands": commands, "alternatives": variants,
            "backend": backend_used, "backend_detection": det,
            "job_object": job_obj, "macos_memory": None,
            "notes": [MAC_WIN_BUILT_NOTE],
        }

    # Linux and other supported non-mac/non-win confirmed OSes
    fmt = detect_model_format(model, explicit=model_format)
    names_to_build = []
    if primary_name:
        names_to_build.append(primary_name)
    for cand in CANONICAL_ENGINES:
        if cand not in names_to_build:
            a = _REGISTRY[cand]
            if os_name in a.oses:
                names_to_build.append(cand)
    built = []
    for nm in names_to_build:
        eff_backend = backend
        if nm == "mlx_lm" and os_name != "macos":
            continue
        l = build_launch(nm, model=model, sensor=sensor, os_name=os_name, backend=eff_backend,
                         port=port, context=context, n_cpu_moe=n_cpu_moe, kv_type=kv_type,
                         model_format=(model_format if nm == primary_name else None),
                         which=which, find_spec=find_spec, memory_runner=memory_runner)
        if model is not None and l["support"] == "no":
            continue
        built.append(l)
    if not built:
        built = [build_launch("llama.cpp", model=model, sensor=sensor, os_name=os_name,
                              backend=backend, port=port, context=context, n_cpu_moe=n_cpu_moe,
                              kv_type=kv_type, which=which, find_spec=find_spec,
                              memory_runner=memory_runner)]
    primary = next((b for b in built if b["engine"] == (primary_name or "llama.cpp")), built[0])
    ordered = [primary] + [b for b in built if b is not primary]
    return {
        "os": os_name, "phrase": oslayer.detected_os_phrase(sensor),
        "recommend": primary.get("support") != "no",
        "primary": primary, "commands": ordered, "alternatives": ordered[1:],
        "backend": det_b, "backend_detection": det, "job_object": None,
        "macos_memory": None, "notes": [],
    }


def render_launch_text(launch, technical=False, heading=None):
    """Plain-text block for one build_launch result; never executes anything."""
    if launch.get("os") == "unknown":
        return "\n".join(x for x in (heading, UNKNOWN_PHRASE) if x)
    lines = []
    if heading:
        lines.append(heading)
    title = launch.get("title") or launch.get("engine")
    lines.append("Engine: %s (%s)" % (launch.get("engine"), title))
    det = launch.get("detection") or {}
    if det.get("installed"):
        where = launch.get("binary_path") or det.get("source")
        lines.append("Detection: found (%s: %s); read-only lookup only." % (det.get("source"), where))
    else:
        lines.append("Detection: not found on PATH/modules on this machine (command still printed for copy-paste).")
    lines.append("Support: %s - %s" % (launch.get("support"), "; ".join(launch.get("support_reasons") or ())))
    lines.append("Model format: %s | Backend: %s | Port: %s | Context: %s | KV: %s" % (
        launch.get("model_format"), launch.get("backend"), launch.get("port"),
        launch.get("context_tokens"), launch.get("kv_type")))
    lines.append("Stock weights: %s | Changes output: %s" % (
        "yes" if launch.get("stock_weights") else "no",
        "yes" if launch.get("changes_output") else "no"))
    lines.append("Output note: %s" % launch.get("output_note"))
    if launch.get("placement_note"):
        lines.append("Placement note: %s" % launch["placement_note"])
    if launch.get("model_placeholder"):
        lines.append("Model placeholder: replace %s with your model path, folder or HF/MLX repo id (or pass --model)." % launch.get("model_used"))
    lines.append("Ready-to-run command (native shell):")
    lines.append("  " + launch.get("command", ""))
    os_name = launch.get("os")
    if os_name == "windows":
        lines.append("PowerShell form:")
        lines.append("  " + launch.get("powershell_command", ""))
        lines.append("CMD form:")
        lines.append("  " + launch.get("cmd_command", ""))
    else:
        lines.append("zsh/POSIX shell form:")
        lines.append("  " + launch.get("zsh_command", ""))
        if launch.get("powershell_command"):
            lines.append("PowerShell reference form (for Windows):")
            lines.append("  " + launch.get("powershell_command"))
    for label in launch.get("uncertain_flags") or ():
        lines.append("Flag/format note: " + label)
    for note in launch.get("notes") or ():
        lines.append("Note: " + note)
    lines.append("Why it helps: " + (launch.get("why") or ""))
    lines.append("Pros: " + (launch.get("pros") or ""))
    lines.append("Cons: " + (launch.get("cons") or ""))
    lines.append("Output-changing options (off by default; changes output):")
    for opt in launch.get("output_changing_options") or ():
        lines.append("  - " + opt)
    lines.append("Install guidance (text only, never auto-installed): " + (launch.get("install_hint") or "Use your existing engine install."))
    if technical:
        lines.append("Technical detail:")
        lines.append("  " + (launch.get("technical") or ""))
        lines.append("  OS rules: %s; model formats: %s; detection kind: %s." % (
            os_name, launch.get("model_format"), det.get("source") or "not found"))
    return "\n".join(lines)


def render_platform_set_text(lset, technical=False, include_alternatives=True, include_job_object=True):
    if not lset or lset.get("os") == "unknown":
        return "\n".join([lset.get("phrase") if lset and lset.get("phrase") else UNKNOWN_PHRASE])
    lines = [lset.get("phrase") or ("OS: " + str(lset.get("os")))]
    lines.append("Backend plan: %s (%s)" % (
        lset.get("backend") or "auto",
        (lset.get("backend_detection") or {}).get("note") or "sensor backend"))
    primary = lset.get("primary")
    if primary:
        lines.append("")
        lines.extend(render_launch_text(primary, technical=technical,
                                        heading="Recommended engine command (stock weights, f16 KV default):").splitlines())
    if lset.get("os") == "macos" and lset.get("macos_memory"):
        mm = lset["macos_memory"]
        lines.append("")
        lines.append("Apple Silicon unified memory plan (built and unit-tested; live Mac GPU benchmarks are post-release):")
        lines.append("  RAM total: %s MB | available: %s MB | swap used: %s MB | iogpu.wired_limit_mb: %s MB" % (
            mm.get("total_mb"), mm.get("available_mb"), mm.get("swap_used_mb"), mm.get("wired_limit_mb")))
        lines.append("  Model+KV policy budget: %s MB | recommended context: %s tokens (KV f16)" % (
            mm.get("model_budget_mb"), mm.get("context_tokens")))
        for g in mm.get("guidance") or ():
            lines.append("  - " + g)
    if include_alternatives and lset.get("alternatives"):
        lines.append("")
        lines.append("Other runnable engine/backend commands for this machine:")
        for alt in lset["alternatives"]:
            variant = alt.get("variant")
            heading = ("  Variant: %s [%s]" % (variant, alt.get("engine"))) if variant else ("  Alternative engine: %s" % alt.get("engine"))
            lines.append(heading)
            lines.append("    zsh/POSIX: " + (alt.get("zsh_command") or ""))
            lines.append("    PowerShell: " + (alt.get("powershell_command") or ""))
            if alt.get("cmd_command"):
                lines.append("    CMD: " + alt.get("cmd_command"))
            if not alt.get("recommend") and alt.get("support") != "yes":
                lines.append("    Support note (%s): %s" % (alt.get("support"), "; ".join(alt.get("support_reasons") or ())))
    if include_job_object and lset.get("job_object"):
        jo = lset["job_object"]
        lines.append("")
        lines.append(jo.get("note") or "Opt-in Job Object wrapper:")
        lines.append(jo.get("powershell_wrapper") or "")
    lines.append("")
    lines.append(MAC_WIN_BUILT_NOTE if lset.get("os") in ("windows", "macos")
                 else "Linux commands are planned for native shells; Saint never auto-launches or auto-installs.")
    return "\n".join(lines)


def execute_with_approval(launch, approved=False, dry_run=False, json_mode=False,
                          stdin=None, input_fn=None, runner=None):
    """Opt-in execution hook: launches ONLY on explicit approval on an interactive TTY.

    Never installs anything. Piped stdin, --dry-run and --json always return without
    spawning a process. The user must type y/yes to the confirmation prompt.
    """
    if dry_run or json_mode:
        return {"launched": False, "reason": "dry-run or json mode never launches"}
    if not approved:
        return {"launched": False, "reason": "explicit approval (approved=True) required"}
    if not launch or not launch.get("argv") or launch.get("os") == "unknown":
        return {"launched": False, "reason": "no runnable command or OS support unconfirmed (%s)" % UNKNOWN_PHRASE}
    sin = stdin if stdin is not None else sys.stdin
    try:
        is_tty = bool(getattr(sin, "isatty", lambda: False)())
    except Exception:
        is_tty = False
    if not is_tty:
        return {"launched": False, "reason": "standard input is not a terminal (piped stdin never launches)"}

    ask = input_fn if input_fn is not None else input
    try:
        answer = ask("Launch this engine command now? y/N ")
    except (EOFError, KeyboardInterrupt):
        answer = ""
    if str(answer or "").strip().lower() not in ("y", "yes"):
        return {"launched": False, "reason": "user did not confirm y"}
    run = runner or (lambda argv: subprocess.run(list(argv), check=False))
    try:
        res = run(list(launch["argv"]))
    except (OSError, subprocess.SubprocessError) as exc:
        return {"launched": False, "reason": "launch failed: %s: %s" % (type(exc).__name__, exc)}
    return {"launched": True, "returncode": getattr(res, "returncode", None),
            "reason": "user confirmed y on an interactive terminal"}


ACTIVE_ENGINE_SIGNATURES = {
    "llama.cpp": {"process": ["llama-server", "llama-cli", "llama-bench"], "ports": [], "binaries": ["llama-server", "llama-cli", "llama-bench"], "modules": []},
    "ollama": {"process": ["ollama", "ollama serve"], "ports": [11434], "binaries": ["ollama"], "modules": []},
    "vllm": {"process": ["vllm serve", "python -m vllm"], "ports": [8000], "binaries": ["vllm"], "modules": ["vllm"]},
    "sglang": {"process": ["sglang.launch_server"], "ports": [30000], "binaries": ["sglang"], "modules": ["sglang"]},
    "strata": {"process": ["strata serve"], "ports": [18080, 18081], "binaries": ["strata"], "modules": ["strata"]},
    "mlx_lm": {"process": ["mlx_lm.server"], "ports": [], "binaries": ["mlx_lm"], "modules": ["mlx_lm"]},
    "ik_llama.cpp": {"process": [], "ports": [], "binaries": ["ik_llama"], "modules": []},
    "lmstudio": {"process": ["lms", "lm studio"], "ports": [1234], "binaries": ["lms"], "modules": []},
    "koboldcpp": {"process": ["koboldcpp"], "ports": [5001], "binaries": ["koboldcpp"], "modules": []},
    "tabbyapi": {"process": ["tabbyapi"], "ports": [5000], "binaries": ["tabbyapi"], "modules": ["tabbyapi"]},
    "exllamav2": {"process": ["exllamav2"], "ports": [], "binaries": ["exllamav2"], "modules": ["exllamav2"]},
}

_UNIQUE_PORT_ENGINE = {11434: "ollama", 1234: "lmstudio", 5001: "koboldcpp"}
_SHARED_PORT_PROCESS_GATED = {8000: "vllm", 8080: "llama.cpp", 5000: "tabbyapi", 18081: "strata", 30000: "sglang", 18080: "strata"}


def _default_process_list():
    try:
        if sys.platform.startswith("linux"):
            out = []
            for d in os.listdir("/proc"):
                if not d.isdigit():
                    continue
                try:
                    with open("/proc/%s/cmdline" % d, "rb") as fh:
                        raw = fh.read()
                    cmd = raw.replace(b"\x00", b" ").decode("utf-8", "replace").strip()
                    if cmd:
                        out.append(cmd)
                except Exception:
                    continue
            return out
    except Exception:
        pass
    try:
        rc, out = _run_readonly(["ps", "-eo", "args"])
        if out:
            return [ln.strip() for ln in out.splitlines() if ln.strip()]
    except Exception:
        pass
    return []


def _default_listening_ports():
    try:
        if sys.platform.startswith("linux"):
            ports = set()
            for path in ("/proc/net/tcp", "/proc/net/tcp6"):
                try:
                    with open(path, "r") as fh:
                        for i, line in enumerate(fh):
                            if i == 0:
                                continue
                            parts = line.split()
                            if len(parts) >= 4 and parts[3] == "0A":
                                hexport = parts[1].rsplit(":", 1)[-1]
                                try:
                                    ports.add(int(hexport, 16))
                                except ValueError:
                                    pass
                except Exception:
                    continue
            if ports:
                return sorted(ports)
    except Exception:
        pass
    for argv in (["ss", "-ltn"], ["lsof", "-nP", "-iTCP", "-sTCP:LISTEN"]):
        try:
            rc, out = _run_readonly(argv)
            if out:
                ports = set()
                for match in re.finditer(r":(\d{1,5})\s", out):
                    try:
                        p = int(match.group(1))
                        if 1 <= p <= 65535:
                            ports.add(p)
                    except ValueError:
                        pass
                if ports:
                    return sorted(ports)
        except Exception:
            continue
    return []


def _needle_in_process(needle, line):
    n = needle.lower()
    l = line.lower()
    if " " in n:
        return n in l
    pattern = r"(?<![a-z0-9_])" + re.escape(n) + r"(?![a-z0-9_])"
    return re.search(pattern, l) is not None

def _engine_process_match(engine, proc_lines):
    lines = list(proc_lines)
    if engine == "llama.cpp":
        lines = [ln for ln in lines if "ik_llama" not in ln.lower() and "ik-llama" not in ln.lower()]
    sig = ACTIVE_ENGINE_SIGNATURES[engine]
    procs = sig.get("process") or []
    for needle in procs:
        if any(_needle_in_process(needle, line) for line in lines):
            return True
    if engine == "ik_llama.cpp":
        for line in proc_lines:
            l = line.lower()
            if "ik_llama" in l or "ik-llama" in l:
                return True
    if engine == "strata":
        for line in proc_lines:
            l = line.lower()
            if "strata" in l and "strata" in line:
                return True
    return False


def _engine_installed(engine, which, find_spec):
    sig = ACTIVE_ENGINE_SIGNATURES[engine]
    if which is not None:
        for b in sig.get("binaries") or []:
            try:
                if which(b):
                    return True
            except Exception:
                pass
        if engine == "ik_llama.cpp":
            try:
                w = which("ik_llama") if which else None
                if w and ("ik_llama" in str(w).lower()):
                    return True
            except Exception:
                pass
    if find_spec is not None:
        for m in sig.get("modules") or []:
            try:
                if find_spec(m):
                    return True
            except Exception:
                pass
    return False


def detect_active_engines(process_reader=None, port_reader=None, which=None, find_spec=None):
    if process_reader is None:
        process_reader = _default_process_list
    if port_reader is None:
        port_reader = _default_listening_ports
    if which is None:
        which = _default_which
    if find_spec is None:
        find_spec = _default_find_spec
    processes = []
    try:
        processes = process_reader() or []
    except Exception:
        processes = []
    try:
        ports = port_reader() or []
    except Exception:
        ports = []
    ports = set(ports)
    running = []
    listening = []
    installed = []
    for engine, sig in ACTIVE_ENGINE_SIGNATURES.items():
        procs = sig.get("process") or []
        proc_hit = _engine_process_match(engine, processes)
        ports_hit = []
        for p in (sig.get("ports") or []):
            if p not in ports:
                continue
            if p in _UNIQUE_PORT_ENGINE and _UNIQUE_PORT_ENGINE[p] == engine:
                ports_hit.append(p)
            elif p in _SHARED_PORT_PROCESS_GATED and _SHARED_PORT_PROCESS_GATED[p] == engine and proc_hit:
                ports_hit.append(p)
            elif engine == "strata" and p == 18081 and proc_hit:
                ports_hit.append(p)
            elif engine == "strata" and p == 18080 and proc_hit:
                ports_hit.append(p)
        if proc_hit:
            running.append(engine)
        for p in ports_hit:
            listening.append({"engine": engine, "port": p})
        if _engine_installed(engine, which, find_spec):
            installed.append(engine)
    active = []
    for engine in ACTIVE_ENGINE_SIGNATURES:
        if engine in running or any(x["engine"] == engine for x in listening):
            active.append(engine)
    detected = list(active)
    for name in installed:
        if name not in detected:
            detected.append(name)
    return {
        "running": running,
        "listening": listening,
        "installed": installed,
        "active": active,
        "detected": detected,
        "primary": active[0] if active else None,
    }


def render_active_engines_text(result):
    lines = ["Engines in use right now:"]
    active = result.get("active") or []
    listening = result.get("listening") or []
    running = result.get("running") or []
    installed = result.get("installed") or []
    if not active and not installed:
        lines.append("  none")
        lines.append("No running or installed engines detected.")
    else:
        if active:
            for engine in active:
                bits = []
                if engine in running:
                    bits.append("running process")
                ps = [x["port"] for x in listening if x["engine"] == engine]
                if ps:
                    bits.append("listening port " + ",".join(str(p) for p in ps))
                lines.append("  %s (%s)" % (engine, ", ".join(bits) if bits else "detected"))
        else:
            lines = ["Engines in use right now:", "  none"]
        non_active_installed = [n for n in installed if n not in active]
        if non_active_installed:
            lines.append("Installed engines:")
            for name in non_active_installed:
                lines.append("  %s" % name)
        elif not active and not non_active_installed:
            lines.append("Installed engines:")
            lines.append("  none")
    lines.append("Saint optimizes the engine you already use first.")
    return "\n".join(lines)


def strata_prefill_chunk_guard(vram_mib=None, context=None, display_shared=False):
    applies = (vram_mib is not None and vram_mib <= 16800 and context is not None and context >= 65536)
    if not applies:
        return {
            "applies": False,
            "env": None,
            "recommended_chunk": None,
            "warning": "",
            "why": "",
            "pros": "",
            "cons": "",
        }
    warning = (
        "Strata's auto-tuner can silently pick chunk=256 when free VRAM is tight, "
        "which on a 16 GB GPU at 128K context cut prefill to about 547 tok/s versus "
        "about 1178 tok/s at chunk=2048 (a reported measurement on an RX 9070 XT with "
        "Strata 0.2.38)."
    )
    why = (
        "On a 16 GB class GPU (<= 16800 MiB) with context >= 65536, auto-tuned chunk=256 "
        "can badly hurt prefill. 2048 is the recommended chunk; 1024 is the safer choice "
        "when VRAM headroom is tight. chunk=4096 adds about 0.9 GB VRAM overhead and can "
        "tip a display-shared 16 GB GPU over at 128K context, so avoid 4096 unless headroom "
        "is verified."
    )
    return {
        "applies": True,
        "env": "GLIMMER_PREFILL_CHUNK=2048",
        "recommended_chunk": 2048,
        "warning": warning,
        "why": why,
        "pros": "Restores about 1178 tok/s prefill at 128K context; keeps VRAM in check on 16 GB class GPUs.",
        "cons": "Forcing 2048 spends more VRAM than 256; 4096 is not safe on display-shared 16 GB GPUs without verified headroom.",
    }


def render_strata_chunk_guard_text(guard):
    if not guard or not guard.get("applies"):
        return ""
    lines = ["Strata prefill chunk guard:", guard["env"]]
    lines.append("Why: " + guard["why"])
    lines.append("Pros: " + guard["pros"])
    lines.append("Cons: " + guard["cons"])
    lines.append("Check the chosen value via \"chunk=\" in Strata startup logs.")
    return "\n".join(lines)


def strata_chunk_guard_env_prefix(guard, os_name):
    if not guard or not guard.get("applies"):
        return ""
    name = str(os_name).lower() if os_name else ""
    if name in ("windows", "win32", "nt") or name.startswith("windows"):
        return '$env:GLIMMER_PREFILL_CHUNK="2048"; '
    return "GLIMMER_PREFILL_CHUNK=2048 "


def sensor_vram_mib(sensor=None, run=None):
    try:
        if isinstance(sensor, dict):
            for key in ("vram_total_mib", "vram_mib", "vram_mb"):
                val = sensor.get(key)
                if val is not None:
                    try:
                        n = int(val)
                        if n > 0:
                            return n
                    except (TypeError, ValueError):
                        pass
            # fall through to nvidia-smi probe
        runner = run or _run_readonly
        rc, text = _norm_probe(runner(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"]))
        if rc is None or rc != 0:
            return None
        first_line = (text or "").strip().splitlines()
        if not first_line:
            return None
        token = first_line[0].strip().split()[0] if first_line[0].strip() else ""
        try:
            n = int(token)
            return n if n > 0 else None
        except (TypeError, ValueError):
            return None
    except Exception:
        return None


def active_engines_prefix_text():
    try:
        result = detect_active_engines()
        return render_active_engines_text(result) + "\n"
    except Exception:
        return ""


def active_engines_dict_safe():
    try:
        return detect_active_engines()
    except Exception:
        return None


def active_engine_first_line(active=None, engine_given=None):
    try:
        if active is None:
            active = active_engines_dict_safe()
        if engine_given:
            return ""
        primary = active.get("primary") if isinstance(active, dict) else None
        if primary in CANONICAL_ENGINES:
            return "Active engine first: " + primary + "\n"
        return ""
    except Exception:
        return ""


def strata_guard_lines(vram_mib, context, os_name, context_is_default=False, context_flag_exists=True):
    try:
        guard = strata_prefill_chunk_guard(vram_mib, context)
        if not (isinstance(guard, dict) and guard.get("applies")):
            return ""
        lines = [render_strata_chunk_guard_text(guard)]
        prefix = strata_chunk_guard_env_prefix(guard, os_name)
        lines.append("Prefix for the Strata command: " + str(prefix or "").strip())
        if context_is_default:
            if context_flag_exists:
                lines.append("Shown for 128K long-context planning; pass --context TOKENS to match your setup.")
            else:
                lines.append("Shown for 128K long-context planning.")
        return "\n".join(lines) + "\n"
    except Exception:
        return ""


def strata_shown_in_launch_set(lset, engine_given=None):
    try:
        if engine_given:
            if canonical_engine_name(engine_given) == "strata":
                return True
        if isinstance(lset, dict):
            primary = lset.get("primary")
            if isinstance(primary, dict):
                if primary.get("engine") == "strata":
                    return True
            elif primary == "strata":
                return True
            for key in ("commands", "alternatives"):
                items = lset.get(key)
                if isinstance(items, list):
                    for item in items:
                        if isinstance(item, dict):
                            if item.get("engine") == "strata":
                                return True
                        elif isinstance(item, str) and "strata" in item.lower():
                            return True
            return False
        return False
    except Exception:
        return False
