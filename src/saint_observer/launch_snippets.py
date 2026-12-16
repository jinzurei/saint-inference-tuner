"""Read-only, copy-only local agent CLI snippets."""
from . import oslayer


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
    ]
    if not supported:
        lines.insert(0, oslayer.UNKNOWN_PHRASE)
        lines.append("Saint cannot confirm which shell or OS is in use, so it will not recommend copying these snippets.")
    return "\n".join(lines)


def render_text(sensor):
    """Render OS guidance and ready-to-copy snippets without executing them."""
    explanation = os_explanation(sensor)
    if not isinstance(sensor, dict) or sensor.get("os") not in ("linux", "windows", "macos"):
        return explanation
    return "\n".join((
        explanation,
        "",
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
