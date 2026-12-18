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


def endpoint_notes(sensor):
    """List catalog engines that serve an OpenAI-compatible local endpoint.

    Advice only, copy-only text: Saint does not start any server. OS is
    named; Linux is verified live, Windows and macOS are simulated until
    after release.
    """
    os_name = sensor.get("os", "unknown") if isinstance(sensor, dict) else "unknown"
    detected = oslayer.detected_os_phrase(sensor) if isinstance(sensor, dict) else "OS detected unknown."
    lines = [
        "OpenAI-compatible local endpoint engines (advice only, copy-only):",
        "OS detected: " + detected,
        "Source for every row: the engine's official project page in the catalog.",
        "Linux is verified live; Windows and macOS are simulated until after release.",
    ]
    for name, port, formats in ENDPOINT_ENGINES:
        lines.append("  %s: port default %s, %s" % (name, port, formats))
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
