"""llama.cpp adapter (build step 40): the stock build and Jin's crossover build.

Every llama-server flag used below was checked against the two reference help
files in bench/kimi-prompts/ref/ (Jin's b12977 build and the
crossover-0c602eb6 build). The two files are byte-identical, so no flag used
here exists in only one build: -m/--model, --host, --port, -c/--ctx-size,
-ngl/--gpu-layers, -fa/--flash-attn, --metrics, -ncmoe/--n-cpu-moe,
--moe-cache-mib, --moe-cache-cpu-share, -lm/--load-mode, -md/--model-draft,
--spec-type, --spec-draft-n-max, -b/--batch-size, -ub/--ubatch-size,
-t/--threads.

The two variants share the adapter; the crossover build adds the MoE expert
cache flags (--moe-cache-mib, --moe-cache-cpu-share, -cmoe) that Saint's
update-1 evidence is about, and its launch config defaults to the expert
cache level Saint times. Detection is a PATH lookup only.
"""
import re

from saint_observer.engines.base import EngineSpec, register_parser

SPEC = EngineSpec(
    name="llama.cpp",
    title="llama.cpp llama-server (stock)",
    kind="binary",
    binaries=("llama-server",),
    install_hint=("no install command: llama.cpp is built from source; "
                  "see the user's existing build"),
    health_path="/health",
    metrics_path="/metrics",
    default_port=18080,
    notes="the reference engine; Saint's observer already speaks its API",
)

CROSSOVER = EngineSpec(
    name="llama.cpp-crossover",
    title="llama.cpp llama-server (crossover build, MoE expert cache)",
    kind="binary",
    binaries=("llama-server-crossover", "llama-server"),
    install_hint=("no install command: the crossover build is built from "
                  "source; see the user's existing build"),
    health_path="/health",
    metrics_path="/metrics",
    default_port=18080,
    notes=("adds the MoE expert cache flags (-cmoe/--n-cpu-moe, "
           "--moe-cache-mib) and direct I/O (-lm dio); same help text as the "
           "stock ref build"),
)


# The crossover level Saint plans to time: a 3 GiB VRAM expert cache with
# the CPU share off (the expert-cache-3gib ladder level's measured flags).
CROSSOVER_MOE_CACHE_MIB = 3072
CROSSOVER_MOE_CACHE_CPU_SHARE = 0


def build_argv(model_path, port=None, spec=SPEC, ctx_size=8192, n_gpu_layers=99,
               flash_attn="on", n_cpu_moe=None, moe_cache_mib=None,
               moe_cache_cpu_share=None, load_mode=None, extra=()):
    """A llama-server launch command line, as data. Never executed by Saint.

    Only flags from the ref help files are emitted. n_cpu_moe /
    moe_cache_mib / moe_cache_cpu_share / load_mode are None-safe: omitted
    when not given, except that the crossover spec defaults to its expert
    cache level (CROSSOVER_MOE_CACHE_MIB / CROSSOVER_MOE_CACHE_CPU_SHARE) so
    the timing plan for that level carries the expert cache flags.
    """
    if spec is CROSSOVER:
        if moe_cache_mib is None:
            moe_cache_mib = CROSSOVER_MOE_CACHE_MIB
        if moe_cache_cpu_share is None:
            moe_cache_cpu_share = CROSSOVER_MOE_CACHE_CPU_SHARE
    argv = [spec.binaries[0],
            "-m", model_path,
            "--host", "127.0.0.1",
            "--port", str(spec.default_port if port is None else port),
            "-c", str(ctx_size),
            "-ngl", str(n_gpu_layers),
            "-fa", flash_attn,
            "--metrics"]
    if n_cpu_moe is not None:
        argv += ["--n-cpu-moe", str(n_cpu_moe)]
    if moe_cache_mib is not None:
        argv += ["--moe-cache-mib", str(moe_cache_mib)]
    if moe_cache_cpu_share is not None:
        argv += ["--moe-cache-cpu-share", str(moe_cache_cpu_share)]
    if load_mode is not None:
        argv += ["-lm", str(load_mode)]
    argv += list(extra)
    return argv


_NUM = r"([0-9.]+)"
_PROMPT_RE = re.compile(r"prompt eval time\s*=\s*" + _NUM + r" ms /\s*(\d+) tokens.*?"
                        + _NUM + r" tokens per second")
_DECODE_RE = re.compile(r"eval time\s*=\s*" + _NUM + r" ms /\s*(\d+) (?:tokens|runs).*?"
                        + _NUM + r" tokens per second")


@register_parser("llama.cpp")
@register_parser("llama.cpp-crossover")
def parse_speed(text):
    """The last prompt-eval and eval timing lines in a llama.cpp log."""
    out = {}
    for line in (text or "").splitlines():
        m = _PROMPT_RE.search(line)
        if m:
            out["prompt_tps"] = float(m.group(3))
            continue
        m = _DECODE_RE.search(line)
        if m:
            out["decode_tps"] = float(m.group(3))
    if out:
        return out
    return {"note": "no llama.cpp timing lines found"}


def supports(model_facts, machine=None):
    """llama.cpp runs GGUF files; any quant in the file is its own business.

    model_facts: {"architecture": ..., "quant": ..., "file_size": ...} as far
    as known. Returns (verdict, reason) with verdict yes/no/unknown.
    """
    arch = (model_facts or {}).get("architecture")
    if not arch:
        return ("unknown", "model architecture unknown; the GGUF header was "
                "not read, so support cannot be confirmed")
    return ("yes", "GGUF model, architecture %r; llama.cpp runs GGUF" % arch)
