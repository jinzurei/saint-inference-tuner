"""Semi-trusted engine catalog (Dec 11 2026 research pass): data only.

Every engine from the research report's section 3 tables, tagged with trust
tier, hardware, weight formats, speculative-decoding support, the regime it
wins in, and a source URL from the report. This catalog is ADVICE ONLY: it
never installs, downloads, starts, or switches anything, and no row here is
an endorsement; the numbers behind each row live in the report, not here.

Counts match the report: 17 general-purpose engines plus 9 specialized or
per-model engines, plus the P17 additions from the Atomic Chat and
LookAtMyQuant READMEs and the Buckwell patch, plus five explicit additions
from the engine lineup, plus Ult v0.2 and the later catalog additions
(26 general + 18 specialized = 44 catalog rows).
Ult v0.2 and Qwengine 2 (now bumped to v2.3, verified upstream) are explicit
catalog/advice-only additions from the Dec 22 2026 pass: neither is
live-benchmarked on Linux by Saint. Strata (v0.2.38, project-reported Meta
Muse-Glimmer 1.5 30B support and earlier Mistral 5 Nano on 8 GB+ GPUs notes)
and Basalt (now bumped to v0.10.0 with project-reported Muse Glimmer 1.5 30B
support, alongside the 0.9.0 Mistral 5 Nano 95B report needing about 47 GB of
system RAM) carry reported-update notes that are not Saint live
measurements. Project Maya (v1.2.35) and LLM-SMDX are Dec 22 2026
catalog/advice-only rows, not live-verified by Saint. TensorFold is
refreshed to v1.4.8 (ashhart/TensorFold) as an advice-only row that is not
live-verified by Saint. DoSA / DoSA++ is
long-context advice on the SGLang and vLLM rows, never a standalone engine.
Report rows folded out, with the reason:
  - ExLlamaV2 is legacy; the report points at its successor ExLlamaV3.
  - hyperflare-inference / recipes is unverified beyond PRs and one post;
    the report says watch-list only.
Explicit additions, honestly labeled advice only: ollama, lm-studio, mlx-lm,
localai, and tgi. Ollama and LM Studio are explicit wrapper/community rows
(not first-class engines); mlx-lm is the explicit serving side of the MLX
framework; localai and tgi are OpenAI-compatible local servers. None is
measured by Saint; each is advice-only and adds no per-engine knobs.

Qwengine guard (Jin's hard rule: no edited or abliterated weights): qwengine
must NEVER be recommended with its default checkpoint, which is abliterated
(edits 7 BF16 DeltaNet matrices). Only the untouched base weights via
--model-dir (Integral-Inference/Qwen4-35B-A3B-NVFP4) may ever be suggested,
and that NVFP4 weight reference is an optional hint only, never the default
abliterated checkpoint. The qwengine row carries this guard in its "note".
"""

import json

from saint_observer import hints
from saint_observer import oslayer

GENERAL = "general"
SPECIALIZED = "specialized"

ADVICE_ONLY = ("advice only: this catalog never installs, downloads, starts, "
               "or switches an engine, and every change needs your explicit "
               "approval each time")

QWENGINE_GUARD = (
    "never recommend qwengine with its default checkpoint: the default is "
    "abliterated (it edits 7 BF16 DeltaNet matrices); only the untouched "
    "base weights via --model-dir (Integral-Inference/Qwen4-35B-A3B-NVFP4) "
    "may ever be suggested, and that NVFP4 weight reference is an optional "
    "hint only, never the default abliterated checkpoint, and only as "
    "advice")

_REQUIRED = ("name", "scope", "tier", "hardware", "formats", "spec_decoding",
             "wins_when", "source")


def _row(name, scope, tier, hardware, formats, spec_decoding, wins_when,
         source, note=None):
    row = {"name": name, "scope": scope, "tier": tier, "hardware": hardware,
           "formats": formats, "spec_decoding": spec_decoding,
           "wins_when": wins_when, "source": source,
           "label": "changes output"}
    if note:
        row["note"] = note
    return row


GENERAL_ENGINES = (
    _row("llama.cpp", GENERAL, "wide",
         "CUDA, HIP/ROCm, Metal, Vulkan, SYCL, CPU; hybrid CPU+GPU offload "
         "(--n-cpu-moe)",
         "GGUF",
         "ngram-mod (no draft model), draft-mtp, draft-dflash, eagle3",
         "default baseline; long-prompt prefill; any GPU or OS; MoE with "
         "experts in RAM; small VRAM",
         "https://github.com/ggml-org/llama.cpp"),
    _row("ik_llama.cpp", GENERAL, "community",
         "llama.cpp fork; CUDA incl. native W4A4 NVFP4 MMQ on Blackwell; "
         "CPU focus",
         "GGUF plus IQK and trellis quants (IQ1_KT to IQ4_KT)",
         "draft, MTP, DFlash, self-speculation via --spec-type",
         "CPU-only or CPU-heavy MoE decode; low-bit quality per byte; not "
         "consistently faster in hybrid GPU runs",
         "https://github.com/ikawrakow/ik_llama.cpp",
         note="single lead dev, widely followed"),
    _row("vllm", GENERAL, "wide",
         "NVIDIA incl. sm_120 consumer Blackwell; CUDA first; others per docs",
         "safetensors, AWQ, NVFP4 (CUTLASS FP4 or Marlin), FP8; GGUF "
         "experimental via plugin",
         "EAGLE-3, MTP, n-gram, suffix decoding",
         "concurrency and prefill; agent loops via suffix decoding; NVFP4 "
         "with MTP on 5090",
         "https://github.com/vllm-project/vllm"),
    _row("sglang", GENERAL, "wide",
         "NVIDIA incl. 5090 (NVFP4 target needed on 32 GB), DGX Spark",
         "safetensors, NVFP4, FP8",
         "EAGLE-3, DFLASH, DFlash2 verified on Qwen3.8-27B",
         "structured/agent serving; DFlash2 on 5090; KTransformers hybrid "
         "integration (sglang-kt)",
         "https://github.com/sgl-project/sglang"),
    _row("tensorrt-llm", GENERAL, "wide (vendor)",
         "NVIDIA; RTX 5090 NVFP4 works via source builds (issue 5018)",
         "NVFP4, FP8, W4A16 and others",
         "EAGLE-3 (Eagle3DecodingConfig), dynamic trees optional",
         "datacenter and tuned NVIDIA stacks; heavier setup for consumer "
         "cards",
         "https://github.com/NVIDIA/TensorRT-LLM"),
    _row("exllamav3-tabbyapi", GENERAL, "community",
         "NVIDIA Turing (sm_75) or newer; AMD RDNA gfx10+ on Linux ROCm; "
         "batching needs Ampere+",
         "EXL3 (recommended), FP16/BF16",
         "TabbyAPI: draft model, mtp, ngram modes",
         "low-bpw quality per byte on small VRAM, single-user GPU-resident "
         "models",
         "https://github.com/turboderp-org/exllamav3",
         note="ExLlamaV3 plus the TabbyAPI server; single main author, "
              "active; Zedong Peng found EXL3 trellis not decode-faster "
              "than their path"),
    _row("ktransformers", GENERAL, "community",
         "CPU+GPU hybrid MoE; Intel AMX (INT4/INT8), AVX-512 (BF16, FP8, "
         "RAWINT4); AVX2 much weaker",
         "AMX INT4/INT8 converted weights, FP8, BF16, GGUF via LLAMAFILE "
         "backend",
         "via SGLang integration (unverified for specific methods)",
         "large MoE with big RAM and AMX-capable Xeons; on consumer AVX2 "
         "much weaker (20.6 tok/s example in the report)",
         "https://github.com/kvcache-ai/ktransformers",
         note="university lab, active"),
    _row("mlx", GENERAL, "wide (vendor)",
         "Apple Silicon (Metal)",
         "MLX safetensors; NVFP4, MXFP4, MXFP8 via --q-mode",
         "draft model in mlx-lm; MTP in mlx-vlm, not mlx-lm",
         "any Apple Silicon Mac; Metal-native speed",
         "https://github.com/ml-explore/mlx-lm",
         note="mlx-lm on the MLX framework"),
    _row("koboldcpp", GENERAL, "community",
         "CUDA, Vulkan, ROCm (experimental Linux build), Metal, CPU",
         "GGUF",
         "draft model with identical vocab (--draftmodel, --draftamount); "
         "Vulkan drafting poorly supported",
         "easy single-binary use, role-play and long-context UI, mixed GPU "
         "vendors",
         "https://github.com/LostRuins/koboldcpp",
         note="wrapper-plus-fork of llama.cpp"),
    _row("mistral.rs", GENERAL, "community",
         "CUDA (Ampere+ prebuilts), Metal, CPU",
         "ISQ at load, GGUF 2 to 8 bit, UQFF",
         "speculative decoding incl. built-in MTP (--mtp) on compatible "
         "models",
         "Rust single binary; ISQ quantize on load",
         "https://github.com/EricLBuehler/mistral.rs"),
    _row("aphrodite", GENERAL, "community",
         "NVIDIA CUDA mainly (unverified for others)",
         "GPTQ, AWQ, Exllama V2, GGUF, Marlin, SmoothQuant+, BitsAndBytes, "
         "QuIP#, AQLM; FP8/INT8 KV",
         "not verified",
         "throughput serving with exotic quants; low priority for "
         "single-user speed",
         "https://github.com/aphrodite-engine/aphrodite-engine",
         note="vLLM-derived; the fetched page names dphnAI/sonar; re-check "
              "the redirect before linking"),
    _row("mlc-llm", GENERAL, "community",
         "Vulkan, CUDA, ROCm, Metal, WebGPU",
         "compiled MLC format",
         "small_draft, EAGLE, Medusa modes",
         "portability (phones, odd GPUs); compile step",
         "https://github.com/mlc-ai/mlc-llm",
         note="research origin"),
    _row("powerinfer", GENERAL, "specialized (research)",
         "hot neurons on GPU, cold on CPU; SmallThinker targets x86 PCs and "
         "ARM boards; PowerInfer-2 targets Snapdragon phones",
         "sparsity-aware models (SmallThinker)",
         "not verified",
         "models built for sparse activation; not general-purpose for "
         "Qwen-class",
         "https://github.com/Tiiny-AI/PowerInfer"),
    _row("bitnet.cpp", GENERAL, "specialized (vendor research)",
         "x86 (I2_S, TL2), ARM (TL1) CPU; GPU kernel for BitNet-b1.58-2B-4T "
         "on A100",
         "1.58-bit BitNet-family models only",
         "none found",
         "only when the model is a ternary BitNet model; CPU speedups 2.37x "
         "to 6.17x vs full precision (x86)",
         "https://github.com/microsoft/BitNet"),
    _row("onnxruntime-genai", GENERAL, "wide (vendor)",
         "CPU, CUDA, DirectML, NvTensorRtRtx, OpenVINO, QNN, WebGPU "
         "execution providers",
         "ONNX models",
         "not verified",
         "Windows and NPU deployments",
         "https://github.com/microsoft/onnxruntime-genai"),
    _row("openvino-genai", GENERAL, "wide (vendor)",
         "Intel CPU, iGPU/dGPU, NPU",
         "OpenVINO IR (INT4/NF4 on NPU)",
         "Fast Draft and EAGLE3 on NPU; strategies on CPU/GPU",
         "Intel hardware only",
         "https://github.com/openvinotoolkit/openvino.genai"),
    _row("tensorrt-edge-llm", GENERAL, "specialized (vendor)",
         "NVIDIA edge (Jetson-class)",
         "not verified",
         "not verified",
         "edge devices, not desktop GPUs; low priority",
         "https://github.com/NVIDIA/TensorRT-Edge-LLM"),
    _row(
        "atomic-llama-cpp-turboquant",
        GENERAL,
        "community",
        "macOS, Windows, Linux; CPU, Metal, CUDA, Vulkan backends",
        "GGUF",
        "unknown",
        "Need a longer context or larger model on limited memory and accept output changes from TurboQuant KV compression",
        "https://github.com/AtomicBot-ai/atomic-llama-cpp-turboquant",
        note="Fork of llama.cpp; trails upstream in features and fixes; up to about 4.3x smaller KV cache footprint per README; not measured on this machine yet"),
    _row(
        "prismml-llama.cpp",
        GENERAL,
        "community",
        "macOS, Windows x64, Linux x64",
        "PrismML Bonsai models only (1-bit and 2-bit tensor types)",
        "unknown",
        "Want to run PrismML Bonsai models locally that no other llama.cpp build can load",
        "https://github.com/PrismML-Eng/llama.cpp",
        note="Only loads PrismML Bonsai models; cannot load standard GGUF files"),
    _row(
        "mlx-vlm",
        GENERAL,
        "community",
        "macOS only; Apple Silicon",
        "MLX models including vision-language models",
        "DFlash, EAGLE-3, MTP drafting; TurboQuant KV on MLX-VLM",
        "Running vision-language models on Apple Silicon with speculative decoding",
        "https://github.com/Blaizzy/mlx-vlm",
        note="Does not run on Linux or NVIDIA hardware; macOS Apple Silicon only"),
    _row(
        "ollama",
        GENERAL,
        "wrapper",
        "NVIDIA, AMD, Intel, Apple Silicon, CPU; Linux, Windows, macOS",
        "GGUF (its own bundles)",
        "draft model where supported through llama.cpp / mlx-lm backends",
        "easy single-user local use; simple UI and an OpenAI-compatible endpoint; not measured by Saint yet",
        "https://github.com/ollama/ollama",
        note="wrapper around llama.cpp / mlx-lm, not an engine of its own; advice only, not measured by Saint yet; no per-engine knobs"),
    _row(
        "lm-studio",
        GENERAL,
        "wrapper",
        "NVIDIA, AMD, Intel, Apple Silicon; Windows, macOS",
        "GGUF; MLX-style builds (bundled)",
        "draft model where supported through llama.cpp / mlx-lm backends",
        "easy single-user local use with a GUI and an OpenAI-compatible endpoint; not measured by Saint yet",
        "https://github.com/LMStudio-AI/LM-Studio",
        note="wrapper around llama.cpp / mlx-lm, not an engine of its own; advice only, not measured by Saint yet; no per-engine knobs"),
    _row(
        "mlx-lm",
        GENERAL,
        "wide (vendor)",
        "Apple Silicon (Metal)",
        "MLX safetensors",
        "draft model in mlx-lm; MTP in mlx-vlm, not mlx-lm",
        "any Apple Silicon Mac; Metal-native speed; explicit mlx-lm alias of the MLX framework",
        "https://github.com/ml-explore/mlx-lm",
        note="explicit serving-side alias of the mlx row; advice only, not measured by Saint yet"),
    _row(
        "localai",
        GENERAL,
        "community",
        "Linux, macOS, Windows; CPU, CUDA, ROCm",
        "GGUF, ggml/safetensors",
        "not verified",
        "OpenAI-compatible local server for many backends; single-user API; not measured by Saint yet",
        "https://github.com/localai/localai",
        note="advice only, not measured by Saint yet; wrapper-ish for llama.cpp / MLX-class backends; no per-engine knobs"),
    _row(
        "tgi",
        GENERAL,
        "wide (vendor)",
        "NVIDIA CUDA, macOS (Metal), CPU; Linux, Windows, macOS",
        "safetensors, AWQ, GPTQ, FP8/FP16",
        "not verified",
        "single-user or agent-loop endpoints; Hugging Face serving; not measured by Saint yet",
        "https://github.com/huggingface/text-generation-inference",
        note="advice only, not measured by Saint yet; heavier setup; no per-engine knobs"),
    _row(
        "ult",
        GENERAL,
        "community (catalog/advice-only)",
        "Ult v0.2: Windows-first C++ server, currently Windows-focused; "
        "not live-benchmarked on Linux by Saint",
        "not verified by Saint (check upstream Ult v0.2 release notes)",
        "fast speculative decoding on small models reported by the project; "
        "acceptance and mechanism not verified by Saint",
        "Windows-first fast local inference; reported about 60 tok/s on "
        "Qwen4-35B-A3B and fast speculative decoding on small models "
        "(project-reported, not live-benchmarked on Linux)",
        "https://github.com/search?q=Ult+v0.2+inference+engine&type=repositories",
        note="Ult v0.2 is catalog/advice-only and not live-benchmarked on Linux "
             "by Saint. Its C++ server is currently Windows-focused. The "
             "reported ~60 tok/s on Qwen4-35B-A3B and fast small-model "
             "speculative decoding are project-reported figures, not Saint "
             "measurements. Pros: fast reported decode and drafting. Cons: "
             "Windows-focused server, unverified Linux path, reported-only "
             "speeds. Upstream repo URL not confirmed by Saint; the source "
             "link is a GitHub search. No per-engine knobs; advice only."),
)

SPECIALIZED_ENGINES = (
    _row("qwengine", SPECIALIZED, "specialized",
         "Qwen4-35B-A3B only; RTX 3090 (sm_86), 4090 (sm_89), 5090 "
         "(sm_120a); Linux x86_64, >=24 GB VRAM, >=32 GB RAM; native "
         "Windows build documented",
         "NVFP4 safetensors (zero-conversion load), FP8 dense, K8V8/K8V4 KV",
         "DFlash2 auto, MTP, prefix cache, optional recurrent --loop "
         "(T=1 to 3)",
         "Qwen4-35B-A3B on code with NVFP4 on 24 to 32 GB cards",
         "https://github.com/satellitedown/qwengine",
         note=QWENGINE_GUARD + "; Apache-2.0 badge; single author (also "
              "known as Nerv)"),
    _row(
        "qwengine-2", SPECIALIZED, "specialized (catalog/advice-only)",
        "Qwengine 2.3: NVIDIA-only, high-VRAM and big-GPU oriented "
        "(RTX 3090 24 GB with 2.2 SM86 MoE prefill NaN fix, 4090 24 GB, "
        "5090 32 GB class); not aimed at 16 GB cards",
        "upstream qwengine weight packs (exact 2.3 format list not "
        "verified by Saint)",
        "DFlash2 plus suffix cache (~40% suffix-cache hit rate on repeated "
        "code, project-reported); 2.3 continuous batching (--max-batch 1..8, "
        "default 1 unchanged); 2.2 multi-turn prefix cache reuse fixes",
        "Qwengine 2.3 on high-VRAM NVIDIA cards (3090/4090/5090) running "
        "repeated code, agent loops or concurrent batched requests; NOT "
        "directly comparable to 16 GB cards",
        "https://github.com/satellitedown/qwengine",
        note="Qwengine v2.3 (released 2026-12-22, superseding v2.2 from "
             "2026-12-20) is catalog/advice-only and not live-benchmarked "
             "by Saint. Verified upstream 2.3 notes: continuous batching "
             "(--max-batch 1..8, host-RAM KV spill via QWENGINE_KV_SPILL_MB) "
             "and opt-in FP8/NVFP4 QSA indexer block keys (--idx-keys "
             "bf16|fp8|fp4, default bf16; project-reported 50% fp8 / 72% "
             "fp4 QSA indexer VRAM cut). Verified 2.2 notes: RTX 3090/3090 "
             "Ti (SM86) MoE prefill NaN fix, native Windows build fix, "
             "multi-turn prefix cache reuse fixes, and Anthropic "
             "/v1/messages vision. NVIDIA-only and big-GPU oriented "
             "(3090/4090/5090): speed numbers are project-reported and not "
             "directly comparable to 16 GB cards; the ~40% suffix-cache hit "
             "rate drops on fresh prompts. " + QWENGINE_GUARD),
    _row("basalt", SPECIALIZED, "community",
         "NVIDIA Blackwell (sm_120 consumer incl. RTX 5060 Ti 16 GB, sm_121 "
         "Spark); Linux and Windows x64; experts in system RAM; Basalt "
         "0.10.0 layer split (--gpu-mode split) over up to 8 cards on Muse "
         "Glimmer and --gpu-mode peer up to 6 cards on Mistral 5 Nano. "
         "Basalt 0.9.0 Mistral 5 Nano needs ~47 GB system RAM",
         "own .basalt packs (format v2, v3 in parts); Basalt 0.10.0 Muse "
         "Glimmer 1.5 30B pack (17.98 GiB) keeps Meta's NVFP4 release tensors "
         "byte for byte (convert.py --verify); Basalt 0.9.0 Mistral 5 Nano "
         "pack at huggingface.co/jesdga/Mistral-5-Nano-Basalt",
         "DFlash2 auto-selected on Qwen4; Basalt 0.10.0 runs Meta's DFlash 2 "
         "drafter on Muse Glimmer (--spec 16 default with drafter); "
         "Mistral 5 Nano expert offloading with speculative decoding",
         "Blackwell cards (5070 Ti and up, 5090) for live-verified Qwen4 "
         "packs; project-reported Basalt 0.10.0 Muse Glimmer 1.5 30B "
         "(text, images, video, tools, up to 64 concurrent requests, "
         "layer split up to 8 cards, Meta 4-bit KV cache --kv nvfp4) and "
         "faster Mistral 5 Nano attention and drafter; earlier Basalt "
         "0.9.0 reported Mistral 5 Nano (95B) at ~80 tok/s chat / ~143 "
         "tok/s structured output on RTX 5060 Ti 16 GB (~47 GB system RAM)",
         "https://github.com/jesdga95/basalt",
         note="MIT; github.com/jesdga95/basalt. Live-verified on Saint (Laplace): "
              "Qwen4-35B-A3B NVFP4 and STQ packs. Catalog/advice-only, NOT "
              "live-benchmarked by Saint for Basalt v0.10.0 (released "
              "2026-12-19, verified upstream): project-reported Muse Glimmer "
              "1.5 30B support from a pack keeping Meta's NVFP4 release "
              "weights byte for byte (so weights are Meta NVFP4, a different "
              "file from GGUF), with text, images, video (--vision dynamic), "
              "tools, Meta's DFlash 2 drafter, up to 64 requests at once, "
              "layer split over up to 8 cards, and --kv nvfp4 (opt-in 4-bit "
              "KV on 13 global layers, window rings stay f16); Mistral 5 "
              "Nano attention and drafter run faster per project notes. "
              "Earlier Basalt 0.9.0 Mistral 5 Nano figures (~80 tok/s chat, "
              "~143 tok/s structured on RTX 5060 Ti 16 GB VRAM via expert "
              "offloading plus speculative decoding) remain 0.9.0 project "
              "reports. Honest caveat: that Mistral 5 Nano setup requires "
              "~47 GB of system RAM for expert weights, so it will NOT fit "
              "in 14-16 GB RAM machines like Laplace without huge swap."),
    _row("strata", SPECIALIZED, "specialized/community",
         "CUDA (5090 tested; a 16 GB tier exists); project-reported support "
         "across NVIDIA, AMD, Intel Arc and Apple Silicon for Meta Muse-Glimmer "
         "1.5 30B in Strata v0.2.38; earlier Mistral 5 Nano notes on 8 GB+ GPUs",
         "curated pack (Q4-lite) for Qwen4-35B-A3B and a prior-gen model; "
         "Mistral 5 Nano support; Strata v0.2.38 project-reported Meta "
         "Muse-Glimmer 1.5 30B support",
         "MTP; DFlash2 per user posts",
         "decode-bound chat and agents on 5090/3090; Strata v0.2.38 adds "
         "project-reported Meta Muse-Glimmer 1.5 30B support across NVIDIA, "
         "AMD, Intel Arc and Apple Silicon (M1 to M5) plus updater "
         "improvements, and earlier project notes reported Mistral 5 Nano on "
         "8 GB+ GPUs with long context; earlier 16 GB Balanced profile weak "
         "on huge prompts (issue 7953)",
         "https://github.com/Niko1221/Strata",
         note="Strata v0.2.38 (0.2.38) bump dated Dec 22 2026: new Meta "
              "Muse-Glimmer 1.5 30B support across NVIDIA, AMD, Intel Arc "
              "and Apple Silicon (M1 to M5), plus updater improvements. "
              "These v0.2.38 features and the earlier Mistral 5 Nano 8 GB+ "
              "long-context support are project-reported, not measured by "
              "Saint. Catalog/advice-only, not live-benchmarked by Saint; "
              "the installed Strata runtime is untouched. Pros: broad new "
              "hardware support and large MoE on 8 GB+ VRAM with long "
              "context. Cons: speeds unverified here, curated packs change "
              "output, and license terms are unverified. Updater notes are "
              "project notes only; Saint never auto-updates Strata."),
    _row("seppia", SPECIALIZED, "specialized",
         "sm_86, sm_89, sm_120 prebuilts; Windows and Linux; 1M context on "
         "24 GiB",
         "GGUF, Safetensors, native EXL3; SealKV KV compression",
         "native MTP, DFlash2, DSpark",
         "very long context on 24 GB; GGUF or EXL3 weights without "
         "conversion",
         "https://github.com/sfumato-ai/seppia",
         note="BUSL-1.1 (converts to Apache-2.0 after four years; paid "
              "above 1M revenue); README warns super early beta; Qwen4-35B-"
              "A3B and Inkling-2-Mini scope"),
    _row("tensorfold", SPECIALIZED, "community",
         "Zig binary; Apple Silicon macOS Metal (M1 to M5; Llama family needs "
         "M5 tensor units); Linux NVIDIA CUDA archives (release images sm_80, "
         "sm_86, sm_120, sm_121; sm_86 image also runs on sm_89 RTX 4090; no "
         "Hopper sm_90 kernels); Linux AMD ROCm/HIP; Windows NVIDIA CUDA and "
         "opt-in HIP from source only (Zig 0.17.0, CUDA 13.x, MSVC cl.exe); "
         "standalone Vulkan vulkan_tf packaging doc covers a separate Qwen4 "
         "archive and is not a v1.4.8 release asset",
         "reads published Hugging Face or local checkpoints directly (BF16, "
         "FP8, NVFP4, MXFP4, MLX 4/6/8-bit, EXL3/TR3 per model table and device "
         "docs), plus custom TFQ3 and TFQ v6 (.tffp6) expert quants and "
         "oQ/XSFP4 conversions; no general GGUF format listed in README or "
         "supported-models.md (GGUF code is scoped to vulkan_tf and specific "
         "Metal/Gemma paths)",
         "MTP, DFlash2 and DSpark drafters on supported model/backend pairs "
         "(--drafter, --drafter-bits); --no-drafts runs the plain reference; "
         "run-guide requires accepted drafts to equal that same engine's "
         "no-draft reference",
         "no-Python, no-MLX serving from a Zig binary for Apple Silicon Metal, "
         "Linux NVIDIA CUDA and Linux AMD ROCm/HIP with OpenAI and Anthropic "
         "compatible endpoints; project-reported v1.4.8 highlights include "
         "lossless Metal 4 NAX and MXFP4 paths and native Gemma 4 26B-A4B MoE "
         "CUDA Blackwell sm_120 fast paths (supported-models.md still lists "
         "Gemma 4 26B-A4B as Python-only, so verify the specific recipe)",
         "https://github.com/ashhart/TensorFold",
         note="TensorFold v1.4.8 (published 2026-12-21, Apache-2.0; upstream "
              "ashhart/TensorFold, repo description: LLM Inference Engine for "
              "Metal, CUDA and Vulkan). Advice only: Saint does not install, "
              "download, launch or benchmark TensorFold, and TensorFold is "
              "not live-verified by Saint. Requirements: macOS Apple Silicon "
              "via Homebrew or macos-arm64 archive; Linux NVIDIA archives "
              "require glibc 2.28+ and NVIDIA driver R580+ (CUDA 13.0) on "
              "x86_64 or aarch64; Linux AMD ROCm/HIP per runbook; Windows "
              "PowerShell builds from source (no v1.4.8 Windows release "
              "asset). Model weights have their own licenses. Persistent "
              "tensorfold start requires a nonempty TENSORFOLD_API_KEY. "
              "Output label is stock weights by default because published "
              "checkpoints in the HF cache or a local checkpoint directory "
              "load directly without conversion; custom TFQ/oQ/XSFP4 requant "
              "checkpoints are opt-in and changes output relative to BF16 "
              "(run-guide: different quantizations and backends can produce "
              "different outputs). Pros: native Zig serving without Python or "
              "MLX, OpenAI (/v1/chat/completions, /v1/completions, "
              "/v1/responses) and Anthropic (/v1/messages) APIs, /v1/models, "
              "MCP support, Apple Metal and CUDA reach. Cons: Hopper sm_90 "
              "unsupported, Windows source build only, no general GGUF path "
              "in the main docs, and model/hardware support is specific and "
              "memory-hungry. v1.4.8 notes describe lossless Metal 4 NAX and "
              "MXFP4 upgrades for DeepSeek-V4.1 and NemoChonk Flash-422B, but "
              "known-issues.md and supported-models.md say no release binary "
              "serves DeepSeek checkpoints until whole-model gate #827 passes "
              "and Metal support is experimental opt-in. All features and "
              "figures here are project-reported, not Saint measurements."),
    _row("qengine", SPECIALIZED, "specialized",
         "Qwen3.8 models only; RTX 3000 to 5000, Linux only (WSL2 worked "
         "for the tester; 2080 Ti build fails, needs sm_80 BF16)",
         "W4A16 INT4 (RedHatAI)",
         "DFlash2",
         "Qwen3.8-27B on one 3090/4090/5090",
         "https://ai-muninn.com/en/blog/qengine-rtx5090-qwen38-27b-wsl2",
         note="MIT, one author; repo URL not verified, the source is the "
              "blog post; separate from qwengine"),
    _row("ninfer-4090", SPECIALIZED, "specialized",
         "Qwen3.8-27B; RTX 4090 (sm_89)",
         "not verified",
         "MTP, K8V4 KV",
         "4090 baseline in Zedong Peng's chart (178 tok/s)",
         "https://github.com/jram4/ninfer-4090",
         note="Cinference port; upstream satellitedown/cinference"),
    _row("zedong-qwen38-decode", SPECIALIZED, "specialized (research code)",
         "Qwen3.8-27B; RTX 4090",
         "official 4-bit or the author's own 4-bit build",
         "DFlash2 tree drafts",
         "reference for tree drafts and agent replay (prefix and "
         "conversation-state reuse)",
         "https://github.com/zedong-peng/qwen38-4090-decode",
         note="Zedong Peng's engine; code and data published with the blog "
              "post"),
    _row("hyperqwen", SPECIALIZED, "specialized",
         "Qwen3.8-27B on one 24 GB NVIDIA card",
         "requant pipeline",
         "vLLM patches",
         "vLLM-style concurrent serving (1,035 tok/s at 64 concurrent; 127 "
         "single stream, so never compare its aggregate with single-stream "
         "numbers)",
         "https://github.com/syv-ai/hyperqwen",
         note="early"),
    _row(
        "foundry-local",
        SPECIALIZED,
        "specialized (vendor)",
        "Windows x64/arm64; macOS 15+ on Apple Silicon",
        "ONNX",
        "unknown",
        "Running ONNX models on Windows or macOS with CPU, GPU, or NPU acceleration",
        "https://github.com/microsoft/Foundry-Local",
        note="Microsoft runtime; uses ONNX files not GGUF; not available on Linux"),
    _row(
        "litert-lm",
        SPECIALIZED,
        "specialized (vendor)",
        "macOS on Apple Silicon; Windows (including Intel NPU via OpenVINO)",
        ".litertlm (Gemma and compatible models)",
        "unknown",
        "Running Gemma or compatible models on-device with NPU acceleration on Windows or macOS",
        "https://github.com/google-ai-edge/LiteRT-LM",
        note="Google runtime; uses .litertlm files not GGUF; not available on Linux"),
    _row(
        "geniex",
        SPECIALIZED,
        "specialized (vendor)",
        "Windows on Snapdragon X only; Hexagon NPU, Adreno GPU, or CPU",
        "GGUF; Qualcomm AI Hub bundles",
        "unknown",
        "Running GGUF models on a Snapdragon X laptop with NPU acceleration",
        "https://github.com/qualcomm/GenieX",
        note="Qualcomm runtime; Windows on Snapdragon X only; not available on Linux or non-Snapdragon hardware"),
    _row(
        "fastflowlm",
        SPECIALIZED,
        "specialized/community",
        "Windows 11 x64 and Linux x64; requires AMD XDNA2 NPU",
        "Shared catalog with pinned files and hashes",
        "unknown",
        "Running local text models on AMD XDNA2 NPU with reproducible pinned installs",
        "https://github.com/AtomicBot-ai/Atomic-Chat",
        note="Requires prepared AMD XDNA2 NPU hardware; installed from shared catalog with pinned files and hashes"),
    _row(
        "lamq",
        SPECIALIZED,
        "community",
        "Apple Silicon (MLX/Swift) and NVIDIA CUDA",
        "Own distilled/compiled checkpoints (not GGUF)",
        "README lists Turbo4 speculative decoding and DSpark drafters on some builds",
        "Need tiered memory footprints (3.5 GB to 18.6 GB peak) for large MoE models with disk-streaming expert splits",
        "https://github.com/ShinMegamiBoson/lookatmyquant",
        note="Checkpoints are not current GGUF so output changes; published speeds are from M5 Max and H100, not measured on this machine"),
    _row(
        "buckwell",
        SPECIALIZED,
        "semi-trusted, built locally; live smoke test generated tokens, not a speed or output-identity result",
        "NVIDIA Blackwell",
        "patch on Basalt; MIT license; upstream https://github.com/fawnster/buckwell-v1",
        "Full tier 8/8 default repacks dense weights at load (changes output); Balanced (changes output) and Fast (changes output) can skip experts; Fast also relaxes draft verification so it is not lossless",
        "reported by the author on a laptop RTX 5070 Ti (383 tok/s Full tier vs 238 stock Basalt), not measured by Saint",
        "https://github.com/fawnster/buckwell-v1",
        note="Public MIT patch on Basalt; built locally and live smoke tested by Saint, which generated tokens and is not a speed or output-identity result; "
             "opt-in and labeled changes output; "
             "advice only; launch refused unless a buckwell binary path is configured; "
             "gated by oslayer (Basalt must be available on this OS)"),
    _row(
        "project-maya", SPECIALIZED, "community (catalog/advice-only)",
        "Hybrid GPU+CPU MoE runner; NVIDIA CUDA from Volta V100 through RTX "
        "50-series on Linux and Windows per community posts; AMD/Windows "
        "support active via PRs (not a released claim); tensor parallelism "
        "(TP=2); not live-verified by Saint on any OS",
        "custom Maya-XS / Maya-M / Maya-L (MXFP4) GGUF quants (Maya-M: IQ3_S "
        "experts + Q8_0 dense; Maya-L: MXFP4 at 59.96 GB); q8 KV cache "
        "(changes output, opt-in)",
        "MTP speculative drafting and DSpark (opt-in, changes output)",
        "huge MoE models such as Mistral 5 Nano / NemoChonk 95B-A7B and "
        "DeepSeek V4.1 Flash 1214 748B where combined RAM plus VRAM keeps "
        "experts off SSD; community-reported figures (reported/external, "
        "not measured by Saint on Laplace): DeepSeek V4.1 Flash 1214 (748B) "
        "Maya-XS + DSpark on 1x RTX 5070 12 GB + 4-channel DDR4-2666 at "
        "32.0 tok/s decode, 1,094 tok/s 8K prefill, 128K context (PR #1812); "
        "Mistral 5 Nano (95B-A7B) Maya-M + q8 KV + MTP on RTX 3090 at 78 to "
        "96.5 tok/s decode (32K to 256K) and 72.4 tok/s at 512K; Maya-L MXFP4 "
        "(59.96 GB) on 2x V100 32 GB, v1.2.35, TP=2, q8 KV, MTP at 107 tok/s "
        "at 20K, 105 tok/s at 250K, 81 tok/s at 500K",
        "https://github.com/mw00/project-maya",
        note="Project Maya (Maya Engine), latest cited release v1.2.35 "
             "(Dec 21-22, 2026 @mayaengine posts). Label: changes output; "
             "custom Maya-XS / Maya-M / Maya-L quant builds and q8 KV cache "
             "or MTP drafting are opt-in and not stock lossless (changes "
             "output). Pros: runs huge MoEs on mixed consumer GPUs plus DDR4 "
             "RAM, wide Volta-to-RTX-50 CUDA reach, TP=2 and MTP/DSpark. "
             "Cons: custom quants change output, performance tanks once "
             "experts spill to SSD, community-reported numbers unverified by "
             "Saint. RAM+VRAM spill caveat: needs enough combined RAM + VRAM "
             "to keep experts off SSD. On Laplace (16 GB VRAM + 14.7 GiB RAM, "
             "about 30.7 GiB total) a 60 GB Maya-L build (59.96 GB) still "
             "spills to SSD unless a smaller quant such as Maya-XS or "
             "Maya-M fits or RAM is upgraded. Advice-only: Saint does not "
             "install, launch, or benchmark Maya; Maya is not live-verified "
             "by Saint."),
    _row(
        "llm-smdx", SPECIALIZED, "community (catalog/advice-only)",
        "Linux (x86_64) and Android/Termux; CPU by default, optional CUDA, "
        "Vulkan, OpenGL and OpenGL ES backends (includes prebuilt/ x86_64 "
        "Linux GPU libs); no official Windows or macOS build listed",
        "GGUF and .mtmd (multimodal)",
        "not verified by Saint (check upstream README for drafting options)",
        "tiny about 4.6 MB pure-C zero-dependency local GGUF + multimodal "
        "runtime (llm-smdx-cli, llm-smdx-http, llm-smdx-completion, "
        "llm-smdx-mm) where a small footprint and no Python/PyTorch matter",
        "https://github.com/qingcaimaomao/LLM-SMDX",
        note="LLM-SMDX (https://github.com/qingcaimaomao/LLM-SMDX, README "
             "and @qingcaimaomao post Dec 21, 2026). Pros: tiny about 4.6 MB "
             "pure-C footprint, zero Python/PyTorch dependencies, GGUF plus "
             ".mtmd multimodal support, Vulkan/CUDA/OpenGL/OpenGL ES backends "
             "and Android Termux reach. Cons: author labels it a technical "
             "preview (non-production service), Linux/Android only with no "
             "official Windows or macOS build listed, and benchmarks are "
             "unverified. Author-reported speed on 5 cores: 386 tok/s vs 332 "
             "(vLLM) / 161 (llama.cpp); strictly author-reported and "
             "unverified by Saint, not measured by Saint. Advice only: this "
             "is an advice only catalog/advice-only row placed alongside "
             "Project Maya; Saint never installs, launches, or benchmarks "
             "LLM-SMDX."),
)

CATALOG = GENERAL_ENGINES + SPECIALIZED_ENGINES

for _row_obj in CATALOG:
    if _row_obj["name"] == "qwengine-2":
        _row_obj["version"] = "v2.3"
    elif _row_obj["name"] == "basalt":
        _row_obj["version"] = "v0.10.0"
    elif _row_obj["name"] == "strata":
        _row_obj["version"] = "v0.2.38"
    elif _row_obj["name"] == "project-maya":
        _row_obj["version"] = "v1.2.35"
    elif _row_obj["name"] == "tensorfold":
        _row_obj["version"] = "v1.4.8"
        _row_obj["label"] = "stock weights by default (advice only)"
        _row_obj["requirements"] = (
            "macOS Apple Silicon (Homebrew or macos-arm64 archive); Linux "
            "NVIDIA linux-x86_64 or linux-aarch64 archives with glibc 2.28+ "
            "and NVIDIA driver R580+ (CUDA 13.0); Linux AMD ROCm/HIP per "
            "upstream runbook; Windows PowerShell from source with Zig "
            "0.17.0, CUDA 13.x and MSVC cl.exe; model weights have their own "
            "licenses; TENSORFOLD_API_KEY for persistent start")


DOSA_SGLANG_REPO = "https://github.com/llm-sys/dosa-sglang"
DOSA_VLLM_REPO = "https://github.com/llm-sys/dosa-vllm/tree/dosa-main"
DOSA_ARTIFACT_URL = "https://github.com/llm-sys/dosapp-artifact"
DOSA_HUB_URL = "https://github.com/llm-sys/flash-indexer"
DOSA_README_URL = "https://github.com/llm-sys/flash-indexer/blob/main/README.md"
DOSA_SCOPE = "DeepSeek Sparse Attention (DSA) models on CUDA/Linux"

DOSA_BENCHMARK_TEXT = (
    "Author-reported paper numbers (unverified by Saint): at 1M tokens on "
    "DSA models, 17.5x faster indexing, 6.04x faster TTFT, 99.9% mean "
    "recall, no retraining required."
)

DOSA_PATCH_NOTE = (
    "DoSA for SGLang and DoSA for vLLM are patches/integrations, not "
    "official upstream releases (Saint does not claim upstream PRs "
    "sgl-project/sglang#44439 or vllm-project/vllm#63381 are merged)."
)

DOSA_SCOPE_NOTE = (
    "Scope: DeepSeek Sparse Attention (DSA) models on CUDA/Linux only; on "
    "Windows, macOS or non-CUDA hardware DoSA is scoped to CUDA/Linux and "
    "is not recommended."
)


def dosa_advice(engine):
    """DoSA++ long-context DSA advice for SGLang or vLLM (never an engine row)."""
    if engine == "sglang":
        integ = ("DoSA for SGLang: %s (upstream integration PR "
                 "sgl-project/sglang#44439)" % DOSA_SGLANG_REPO)
    elif engine == "vllm":
        integ = ("DoSA for vLLM: %s (upstream integration PR "
                 "vllm-project/vllm#63381)" % DOSA_VLLM_REPO)
    else:
        raise ValueError("DoSA advice applies only to SGLang and vLLM")
    note = (
        "DoSA++ (flash-indexer) long-context DSA advice for %s [changes "
        "output, opt-in]: a training-free sparse-attention top-K indexer "
        "kernel specifically for DeepSeek Sparse Attention (DSA) models at "
        "ultra-long context (up to 1M tokens), NOT a standalone engine. "
        "99.9%% mean recall is approximate recall, so this optimization "
        "changes output (opt-in). %s Integration: %s. DoSA++ artifact: %s. "
        "Hub: %s (README %s). %s %s"
        % (engine, DOSA_BENCHMARK_TEXT, integ, DOSA_ARTIFACT_URL,
           DOSA_HUB_URL, DOSA_README_URL, DOSA_PATCH_NOTE, DOSA_SCOPE_NOTE))
    return {
        "id": "dosa-plus-plus",
        "name": "DoSA / DoSA++ (flash-indexer)",
        "engine": engine,
        "standalone_engine": False,
        "label": "changes output",
        "changes_output": True,
        "opt_in": True,
        "approximate_recall": "99.9% mean recall (author-reported)",
        "scope": DOSA_SCOPE,
        "platforms": ("linux",),
        "requires_cuda": True,
        "models": "DeepSeek Sparse Attention (DSA) models, up to 1M tokens",
        "numbers_basis": "author-reported paper numbers, unverified by Saint",
        "benchmarks": {
            "indexing_speedup": 17.5,
            "ttft_speedup": 6.04,
            "mean_recall_pct": 99.9,
            "context_tokens": 1000000,
            "retraining_required": False,
        },
        "integration_repo": DOSA_SGLANG_REPO if engine == "sglang" else DOSA_VLLM_REPO,
        "artifact_url": DOSA_ARTIFACT_URL,
        "hub_url": DOSA_HUB_URL,
        "upstream_pr": "sgl-project/sglang#44439" if engine == "sglang" else "vllm-project/vllm#63381",
        "upstream_merged": False,
        "patch_note": DOSA_PATCH_NOTE,
        "note": note,
        "advice_only": True,
    }


for _row_obj in CATALOG:
    if _row_obj["name"] in ("sglang", "vllm"):
        _d = dosa_advice(_row_obj["name"])
        _row_obj["dosa"] = _d
        _row_obj["note"] = (_row_obj.get("note", "") + " " if _row_obj.get("note") else "") + _d["note"]


def _gh_meta(owner_repo, baseline="unpinned", notes=(), local_binaries=()):
    meta = {
        "kind": "github",
        "repo": owner_repo,
        "owner": owner_repo.split("/", 1)[0],
        "name": owner_repo.split("/", 1)[1],
        "baseline": baseline,
        "catalog_version": baseline,
        "release_url": "https://github.com/%s/releases" % owner_repo,
        "notes": list(notes),
    }
    if local_binaries:
        meta["local_binaries"] = list(local_binaries)
    return meta


def _pypi_meta(package, baseline="unpinned"):
    return {
        "kind": "pypi",
        "package": package,
        "baseline": baseline,
        "catalog_version": baseline,
        "release_url": "https://pypi.org/project/%s/" % package,
        "notes": [],
    }


def _none_meta(baseline, reason, release_url):
    return {
        "kind": "none",
        "baseline": baseline,
        "catalog_version": baseline,
        "release_url": release_url,
        "upstream_status": "no upstream check",
        "reason": reason,
        "notes": [],
    }


_DOSA_UPDATE_NOTE = (
    "DoSA / DoSA++ (flash-indexer) is an opt-in changes output patch for "
    "DSA models on CUDA/Linux, not an engine and not an official upstream "
    "release: " + DOSA_HUB_URL)

UPDATE_METADATA = {
    "llama.cpp": _gh_meta("ggml-org/llama.cpp", "unpinned",
                         local_binaries=("llama-server", "llama-cli")),
    "ik_llama.cpp": _gh_meta("ikawrakow/ik_llama.cpp", "unpinned"),
    "vllm": _gh_meta("vllm-project/vllm", "unpinned", (_DOSA_UPDATE_NOTE,)),
    "sglang": _gh_meta("sgl-project/sglang", "unpinned", (_DOSA_UPDATE_NOTE,)),
    "tensorrt-llm": _gh_meta("NVIDIA/TensorRT-LLM", "unpinned"),
    "exllamav3-tabbyapi": _gh_meta("turboderp-org/exllamav3", "unpinned"),
    "ktransformers": _gh_meta("kvcache-ai/ktransformers", "unpinned"),
    "mlx": _gh_meta("ml-explore/mlx-lm", "unpinned"),
    "koboldcpp": _gh_meta("LostRuins/koboldcpp", "unpinned"),
    "mistral.rs": _gh_meta("EricLBuehler/mistral.rs", "unpinned"),
    "aphrodite": _gh_meta("aphrodite-engine/aphrodite-engine", "unpinned"),
    "mlc-llm": _gh_meta("mlc-ai/mlc-llm", "unpinned"),
    "powerinfer": _gh_meta("Tiiny-AI/PowerInfer", "unpinned"),
    "bitnet.cpp": _gh_meta("microsoft/BitNet", "unpinned"),
    "onnxruntime-genai": _gh_meta("microsoft/onnxruntime-genai", "unpinned"),
    "openvino-genai": _gh_meta("openvinotoolkit/openvino.genai", "unpinned"),
    "tensorrt-edge-llm": _gh_meta("NVIDIA/TensorRT-Edge-LLM", "unpinned"),
    "atomic-llama-cpp-turboquant": _gh_meta(
        "AtomicBot-ai/atomic-llama-cpp-turboquant", "unpinned"),
    "prismml-llama.cpp": _gh_meta("PrismML-Eng/llama.cpp", "unpinned"),
    "mlx-vlm": _pypi_meta("mlx-vlm", "unpinned"),
    "ollama": _gh_meta("ollama/ollama", "unpinned", local_binaries=("ollama",)),
    "lm-studio": _none_meta(
        "unpinned",
        "no upstream check: LM Studio is a closed-source desktop app and "
        "the catalog source URL is not a verified public release feed",
        "https://github.com/LMStudio-AI/LM-Studio"),
    "mlx-lm": _pypi_meta("mlx-lm", "unpinned"),
    "localai": _gh_meta("mudler/LocalAI", "unpinned"),
    "tgi": _gh_meta("huggingface/text-generation-inference", "unpinned"),
    "ult": _none_meta(
        "v0.2",
        "no upstream check: Ult v0.2 upstream repo URL is unconfirmed and "
        "the catalog source is a GitHub search link",
        "https://github.com/search?q=Ult+v0.2+inference+engine&type=repositories"),
    "qwengine": _gh_meta("satellitedown/qwengine", "unpinned"),
    "qwengine-2": _gh_meta(
        "satellitedown/qwengine", "v2.3",
        ("Advice only: v2.3 claims project-reported; never default abliterated weights.",)),
    "basalt": _gh_meta(
        "jesdga95/basalt", "v0.10.0",
        ("Advice only: v0.10.0 claims project-reported, not measured by Saint.",)),
    "strata": _gh_meta("Niko1221/Strata", "v0.2.38"),
    "seppia": _gh_meta("sfumato-ai/seppia", "unpinned"),
    "tensorfold": _gh_meta(
        "ashhart/TensorFold", "v1.4.8",
        ("Advice only, not live-verified by Saint: stock checkpoints load "
         "directly; custom TFQ or requant weights are opt-in and changes "
         "output relative to BF16.",),
        local_binaries=("tensorfold",)),
    "qengine": _none_meta(
        "unpinned",
        "no upstream check: no verified public release repository URL; "
        "the catalog source is a blog post",
        "https://ai-muninn.com/en/blog/qengine-rtx5090-qwen38-27b-wsl2"),
    "ninfer-4090": _gh_meta("jram4/ninfer-4090", "unpinned"),
    "zedong-qwen38-decode": _gh_meta("zedong-peng/qwen38-4090-decode", "unpinned"),
    "hyperqwen": _gh_meta("syv-ai/hyperqwen", "unpinned"),
    "foundry-local": _gh_meta("microsoft/Foundry-Local", "unpinned"),
    "litert-lm": _gh_meta("google-ai-edge/LiteRT-LM", "unpinned"),
    "geniex": _gh_meta("qualcomm/GenieX", "unpinned"),
    "fastflowlm": _gh_meta("AtomicBot-ai/Atomic-Chat", "unpinned"),
    "lamq": _gh_meta("ShinMegamiBoson/lookatmyquant", "unpinned"),
    "buckwell": _gh_meta("fawnster/buckwell-v1", "unpinned"),
    "project-maya": _gh_meta("mw00/project-maya", "v1.2.35"),
    "llm-smdx": _gh_meta("qingcaimaomao/LLM-SMDX", "unpinned"),
}

_NAME_ALIASES = {
    "project maya": "project-maya",
    "project-maya": "project-maya",
    "maya": "project-maya",
    "maya engine": "project-maya",
    "maya-engine": "project-maya",
    "maya engine (maya engine)": "project-maya",
    "project maya (maya engine)": "project-maya",
    "llm-smdx": "llm-smdx",
    "llm smdx": "llm-smdx",
}


def by_name(name):
    """The catalog row for name, or ValueError for an unknown engine."""
    raw = str(name or "")
    canonical = _NAME_ALIASES.get(raw.strip().lower(), raw)
    for row in CATALOG:
        if row["name"] == canonical:
            return row
    raise ValueError("unknown engine %r (catalog: %s)"
                     % (name, ", ".join(r["name"] for r in CATALOG)))


def os_advice_notes(sensor):
    """OS-specific notes for the Dec 22 catalog additions and DoSA++ advice."""
    os_name = sensor.get("os", "unknown") if isinstance(sensor, dict) else "unknown"
    notes = []
    if os_name not in CONFIRMED_OS_NAMES_LOCAL:
        notes.append(oslayer.UNKNOWN_PHRASE)
    if os_name == "windows":
        notes.append(
            "LLM-SMDX on Windows (simulated OS notes, not tested on a real "
            "Windows machine): no official LLM-SMDX build is listed for "
            "Windows; LLM-SMDX is Linux (x86_64) and Android/Termux only.")
    elif os_name == "macos":
        notes.append(
            "LLM-SMDX on macOS (simulated OS notes, not tested on a real "
            "macOS machine): no official LLM-SMDX build is listed for macOS; "
            "LLM-SMDX is Linux (x86_64) and Android/Termux only.")
    else:
        notes.append(
            "LLM-SMDX: Linux (x86_64) and Android/Termux only; no official "
            "Windows or macOS build is listed.")
    if os_name == "linux":
        backend = (sensor.get("gpu_backend") or "") if isinstance(sensor, dict) else ""
        if backend and backend != "cuda":
            notes.append(
                "DoSA++ scope here: DoSA is scoped to CUDA/Linux; this "
                "Linux host reports a non-CUDA GPU backend (%s), so DoSA is "
                "not recommended on this hardware." % backend)
        else:
            notes.append(
                "DoSA++ scope: CUDA/Linux for DeepSeek Sparse Attention "
                "(DSA) models (opt-in, changes output); DoSA for SGLang and "
                "DoSA for vLLM are patches/integrations, not official "
                "upstream releases. On Windows, macOS or non-CUDA hardware "
                "it is out of scope.")
    else:
        label = "Windows" if os_name == "windows" else (
            "macOS" if os_name == "macos" else "this OS")
        notes.append(
            "DoSA++ scope on %s: DoSA is scoped to CUDA/Linux (DeepSeek "
            "Sparse Attention models on CUDA on Linux), so it is not "
            "recommended here; DoSA++ remains changes output and opt-in." % label)
    return notes


CONFIRMED_OS_NAMES_LOCAL = ("linux", "windows", "macos")


def advice_choice(machine, model, engine_rows, os_sensor=None,
                  current_engine="llama.cpp",
                  include_output_changing=False):
    """Return a conservative advice-only choice from compatibility and records.

    The rows must already be checked by the engine adapters. Unknown OS
    detection withholds the choice; measured decode results can select only
    among compatible installed engines. Without a comparison, keep the
    current supported engine rather than inventing a speed ranking.
    """
    if not isinstance(machine, dict):
        raise ValueError("machine must be a dict")
    if not isinstance(model, dict):
        raise ValueError("model must be a dict")
    if not isinstance(engine_rows, (list, tuple)):
        raise ValueError("engine_rows must be a list or tuple")
    if any(not isinstance(row, dict) or not row.get("engine")
           for row in engine_rows):
        raise ValueError("every engine row must be a dict with an engine name")
    known_os = isinstance(os_sensor, dict) and os_sensor.get("os") in (
        "linux", "windows", "macos")
    if not known_os:
        return {"engine": None, "status": "withheld",
                "reason": oslayer.UNKNOWN_PHRASE, "advice_only": True}

    candidates = [row for row in engine_rows
                  if row.get("support") == "yes"
                  and (include_output_changing
                       or not row.get("changes_output", False))
                  and (row.get("memory_fit") or {}).get("verdict")
                  not in ("no",)
                  and (row.get("installed")
                       or row.get("engine") == current_engine)]
    measured = []
    for row in candidates:
        value = row.get("decode_tps")
        if isinstance(value, dict):
            value = value.get("value")
        if (row.get("basis") in ("measured", "measured on this machine")
                and isinstance(value, (int, float))
                and not isinstance(value, bool)):
            measured.append((row, value))
    if measured:
        chosen, _value = max(measured, key=lambda entry: (
            entry[1], entry[0]["engine"] == current_engine))
        return {"engine": chosen["engine"], "status": "measured candidate",
                "reason": ("highest recorded decode throughput among "
                           "compatible installed candidates; prompt and "
                           "decode results remain separate"),
                "basis": chosen["basis"],
                "changes_output": bool(chosen.get("changes_output", False)),
                "advice_only": True}
    current = next((row for row in candidates
                    if row.get("engine") == current_engine), None)
    if current is not None:
        return {"engine": current_engine, "status": "keep current",
                "reason": ("current engine supports this model; no "
                           "comparable recorded engine results were supplied"),
                "changes_output": bool(current.get("changes_output", False)),
                "advice_only": True}
    if candidates:
        chosen = candidates[0]
        return {"engine": chosen["engine"], "status": "compatible candidate",
                "reason": ("only a compatible installed candidate was "
                           "confirmed; no measured comparison was supplied"),
                "changes_output": bool(chosen.get("changes_output", False)),
                "advice_only": True}
    return {"engine": None, "status": "withheld",
            "reason": "no supported installed engine was confirmed",
            "advice_only": True}


def lay_for(name):
    lay = hints.lay("engine:" + name)
    if lay is not None:
        return lay
    return {
        "what": "No plain-English entry has been written yet for this engine.",
        "pros": "No pros listed yet; this engine has no curated plain-English entry.",
        "cons": "No cons listed yet; this engine has no curated plain-English entry.",
        "who": "No suitability note yet; this engine has no curated plain-English entry.",
    }


def attach_lay(catalog=CATALOG):
    for row in catalog:
        row["lay"] = lay_for(row["name"])
        row["update_check"] = UPDATE_METADATA.get(row["name"])
    return catalog


def catalog_json(catalog=CATALOG):
    return json.dumps({"advice": ADVICE_ONLY, "engines": list(catalog)}, indent=1)


def catalog_text(catalog=CATALOG):
    catalog = list(catalog)
    lines = []
    lines.append(ADVICE_ONLY)
    lines.append(
        "semi-trusted engine catalog (Dec 11 2026 research pass): "
        "%d general-purpose + %d specialized/per-model engines"
        % (sum(row["scope"] == GENERAL for row in catalog),
           sum(row["scope"] == SPECIALIZED for row in catalog))
    )
    for row in catalog:
        lines.append("")
        lines.append("%s [%s, %s]" % (row["name"], row.get("scope", ""), row.get("tier", "")))
        if row.get("version"):
            lines.append("  version: %s" % row["version"])
        lines.append("  label: %s" % row.get("label", "changes output"))
        lines.append("  hardware: %s" % row.get("hardware", ""))
        if row.get("requirements"):
            lines.append("  requirements: %s" % row["requirements"])
        lines.append("  weight formats: %s" % row.get("formats", ""))
        lines.append("  speculative decoding: %s" % row.get("spec_decoding", ""))
        lines.append("  wins when: %s" % row.get("wins_when", ""))
        lines.append("  source: %s" % row.get("source", ""))
        if row.get("note"):
            lines.append("  note: %s" % row["note"])
        lay = row.get("lay") or lay_for(row["name"])
        lines.append("  what: %s" % lay["what"])
        if lay.get("why"):
            lines.append("  why it helps: %s" % lay["why"])
        lines.append("  pros: %s" % lay["pros"])
        lines.append("  cons: %s" % lay["cons"])
        lines.append("  who it suits: %s" % lay["who"])
    return "\n".join(lines)


attach_lay()
