"""Read-only, copy-only local agent CLI snippets."""
from . import oslayer

LAUNCH_SNIPPETS_LAY = {
    "why": (
        "It saves setup time when connecting an agent CLI to a local "
        "OpenAI-compatible server that you already started."
    ),
    "pros": (
        "The snippets are short, loopback-only, and separated for POSIX "
        "shells and PowerShell."
    ),
    "cons": (
        "The server and agent CLI must already exist and support the shown "
        "base-URL setting; Saint starts neither one."
    ),
    "technical": (
        "The output sets OPENAI_BASE_URL to 127.0.0.1 and lists the models "
        "endpoint with curl or curl.exe. It executes no shell command."
    ),
}


# Catalog engines that serve an OpenAI-compatible local endpoint; Saint
# lists them as advice-only, copy-only text. Port defaults are the typical
# local serve port, not a Saint-measured number; Saint does not start any of
# them.
ENDPOINT_ENGINES = (
    ("llama.cpp", "18080", "GGUF, CUDA / HIP / Metal / Vulkan / SYCL / CPU"),
    ("llama.cpp-crossover", "18080", "GGUF, the same stock flags as llama.cpp"),
    ("ik_llama.cpp", "18080", "GGUF plus IQK / trellis quants"),
    ("vllm", "18284", "safetensors, AWQ, NVFP4, FP8"),
    ("sglang", "18285", "safetensors, NVFP4, FP8"),
    ("mlx", "not set", "MLX safetensors (Metal-native, Apple Silicon)"),
    ("mlx-lm", "not set", "explicit serving-side alias of the mlx row"),
    ("mlx-vlm", "not set", "vision-language models, MLX safetensors"),
    ("ollama", "11434", "wrapper around llama.cpp / mlx-lm backends"),
    ("lm-studio", "1234", "wrapper around llama.cpp / mlx-lm backends"),
    ("localai", "not set", "OpenAI-compatible server, backends unverified"),
    ("tgi", "not set", "Hugging Face serving, safetensors / AWQ / GPTQ"),
    ("koboldcpp", "5000", "GGUF, CUDA / Vulkan / ROCm / Metal / CPU"),
    ("exllamav3-tabbyapi", "not set", "EXL3 / FP16 / BF16, NVIDIA / AMD"),
    ("mistral.rs", "not set", "ISQ at load, GGUF, UQFF"),
)


# Catalog/advice-only engine notes (Dec 22 2026 pass): Saint neither starts
# nor benchmarks these from this list; speeds are project-reported unless
# explicitly marked live-verified by Saint.
ENGINE_ADVICE_NOTES = (
    "Ult v0.2 (catalog/advice-only, not live-benchmarked on Linux by Saint): "
    "Windows-first C++ local inference server, reported about 60 tok/s on "
    "Qwen4-35B-A3B and fast speculative decoding on small models; pros are "
    "reported speed, cons are Windows focus and unverified Linux support.",
    "Qwengine 2.3 (catalog/advice-only, NVIDIA-only): uses DFlash2 plus a "
    "suffix cache (~40% project-reported suffix-cache hit rate on repeated "
    "code) on big GPUs like 3090/4090/5090, with v2.3 continuous batching "
    "(--max-batch 1..8) and opt-in --idx-keys fp8/fp4 plus v2.2 SM86 prefill "
    "NaN, Windows build, prefix reuse and /v1/messages vision fixes (all "
    "project-reported, not measured by Saint); not directly comparable to "
    "16 GB cards, and never use its default abliterated checkpoint.",
    "Strata v0.2.38 (catalog/advice-only update): adds project-reported Meta "
    "Muse-Glimmer 1.5 30B support across NVIDIA, AMD, Intel Arc and Apple "
    "Silicon (M1 to M5) plus updater improvements, alongside earlier project "
    "notes of Mistral 5 Nano on 8 GB+ GPUs with long context; all v0.2.38 "
    "features are project-reported and not measured by Saint here.",
    "Project Maya (Maya Engine) v1.2.35 (github.com/mw00/project-maya, "
    "changes output, opt-in): hybrid GPU+CPU huge-MoE runner with custom "
    "Maya-XS / Maya-M / Maya-L quants; community-reported figures only, not "
    "live-verified by Saint. Needs combined RAM plus VRAM to keep experts "
    "off SSD or speed tanks on SSD spill. Advice only.",
    "LLM-SMDX (github.com/qingcaimaomao/LLM-SMDX): about 4.6 MB pure-C "
    "GGUF/.mtmd runtime for Linux x86_64 and Android/Termux (no official "
    "Windows or macOS build listed); technical preview per author, 386 tok/s "
    "on 5 cores is author-reported and unverified by Saint. Advice only.",
    "DoSA++ (flash-indexer) is not a standalone engine: it is opt-in changes "
    "output sparse top-K indexer advice for DeepSeek Sparse Attention (DSA) "
    "models at up to 1M tokens on CUDA/Linux via DoSA for SGLang and DoSA "
    "for vLLM patches/integrations (not official upstream releases). "
    "Author-reported 17.5x indexing, 6.04x TTFT, 99.9% mean recall at 1M "
    "tokens, unverified by Saint.",
    "Basalt v0.10.0 (github.com/jesdga95/basalt, released 2026-12-19): "
    "project-reported Muse Glimmer 1.5 30B from a Meta NVFP4 byte-preserving "
    "pack with DFlash 2, up to 64 requests, 8-card layer split and --kv nvfp4, "
    "plus faster Mistral 5 Nano attention and drafter (all project-reported, "
    "not measured by Saint). Earlier Basalt 0.9.0 (pack "
    "huggingface.co/jesdga/Mistral-5-Nano-Basalt) reported ~80 tok/s chat "
    "and ~143 tok/s structured output on Mistral 5 Nano (95B) on an RTX "
    "5060 Ti 16 GB VRAM; caveat: requires ~47 GB of system RAM for expert "
    "weights, so it will not fit 14-16 GB RAM machines like Laplace without "
    "huge swap. Reported figures are advice-only and not live-verified by Saint.",
    "Speculative decoding policy note: tree-based speculative decoding can "
    "slow down at long context (32K-40K+ tokens) unless context KV attention "
    "is separated from the draft-tree mask.",
)


def endpoint_notes(sensor):
    """List catalog engines that serve an OpenAI-compatible local endpoint.

    Advice only, copy-only text: Saint does not start any server. OS is
    named; Linux is verified live, and runnable macOS and Windows commands
    are built and unit-tested, with live GPU benchmarks post-release.
    """
    os_name = sensor.get("os", "unknown") if isinstance(sensor, dict) else "unknown"
    detected = oslayer.detected_os_phrase(sensor) if isinstance(sensor, dict) else "OS detected unknown."
    lines = [
        "OpenAI-compatible local endpoint engines (advice only, copy-only):",
        "OS detected: " + detected,
        "Source for every row: the engine's official project page in the catalog.",
        "Linux is verified live; runnable macOS and Windows commands are built and unit-tested, with live GPU benchmarks post-release.",
    ]
    for name, port, formats in ENDPOINT_ENGINES:
        lines.append("  %s: port default %s, %s" % (name, port, formats))
    lines.append("Engine catalog and speculative-decoding advice notes (advice only, nothing installed or started):")
    for note in ENGINE_ADVICE_NOTES:
        lines.append("  - " + note)
    if os_name not in ("linux", "windows", "macos"):
        lines.append(oslayer.UNKNOWN_PHRASE)
    else:
        lines.append("None of these is started by Saint; the ports are typical serve ports, not Saint-measured numbers.")
    return "\n".join(lines)


def os_explanation(sensor):
    """Explain shell-specific copying and use for this feature."""
    os_name = sensor.get("os", "unknown") if isinstance(sensor, dict) else "unknown"
    supported = os_name in ("linux", "windows", "macos")
    if not supported:
        detected = "OS detected unknown."
    else:
        detected = oslayer.detected_os_phrase(sensor)
    lines = [
        "OS notes for launch-snippets: " + detected,
        "Linux: Copy the POSIX export line into the shell that will run your agent CLI; use curl for the models endpoint.",
        "Windows: Copy the PowerShell $env line into that same PowerShell session; use curl.exe because curl may be an alias.",
        "macOS: Copy the POSIX export line into the shell that will run your agent CLI; use curl for the models endpoint.",
        "The endpoint is loopback, so the local OpenAI-compatible server must already be running on this same machine.",
        "Saint only prints text; it does not start a server or agent and does not change settings.",
        "Stock weights only; this read-only helper does not access or modify model weights and makes no speedup claim.",
        "Why it helps: " + LAUNCH_SNIPPETS_LAY["why"],
        "Pros: " + LAUNCH_SNIPPETS_LAY["pros"],
        "Cons: " + LAUNCH_SNIPPETS_LAY["cons"],
        "Technical details: " + LAUNCH_SNIPPETS_LAY["technical"],
    ]
    if not supported:
        lines.insert(0, oslayer.UNKNOWN_PHRASE)
        lines.append("Saint cannot confirm which shell or OS is in use, so it will not recommend copying these snippets.")
    return "\n".join(lines)


def render_text(sensor):
    """Render OS guidance and ready-to-copy snippets without executing them."""
    explanation = os_explanation(sensor)
    endpoint = endpoint_notes(sensor)
    if not isinstance(sensor, dict) or sensor.get("os") not in ("linux", "windows", "macos"):
        return "\n".join((explanation, "", endpoint))
    return "\n".join((endpoint, "", explanation, "",
        "Copy-only snippets for a local server you already started (Saint does not start it):",
        "",
        "COPY ONLY: POSIX shell environment (Linux or macOS)",
        'export OPENAI_BASE_URL="http://127.0.0.1:18080/v1"',
        "",
        "COPY ONLY: PowerShell environment (Windows)",
        '$env:OPENAI_BASE_URL = "http://127.0.0.1:18080/v1"',
        "",
        "Use OPENAI_BASE_URL only with an agent CLI that supports this variable; otherwise use that CLI's documented base-URL option.",
        "",
        "COPY ONLY: list models on the local server (Linux or macOS)",
        'curl "http://127.0.0.1:18080/v1/models"',
        "",
        "COPY ONLY: list models on the local server (Windows PowerShell)",
        'curl.exe "http://127.0.0.1:18080/v1/models"',
    ))
