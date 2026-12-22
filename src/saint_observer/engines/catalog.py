"""Semi-trusted engine catalog (Dec 11 2026 research pass): data only.

Every engine from the research report's section 3 tables, tagged with trust
tier, hardware, weight formats, speculative-decoding support, the regime it
wins in, and a source URL from the report. This catalog is ADVICE ONLY: it
never installs, downloads, starts, or switches anything, and no row here is
an endorsement; the numbers behind each row live in the report, not here.

Counts match the report: 17 general-purpose engines plus 9 specialized or
per-model engines, plus the P17 additions from the Atomic Chat and
LookAtMyQuant READMEs and the Buckwell patch, plus five explicit additions
from the engine lineup, plus Ult v0.2 (26 general + 16 specialized).
Ult v0.2 and Qwengine 2.0 are explicit catalog/advice-only additions
from the Dec 22 2026 pass: neither is live-benchmarked on Linux by
Saint. Strata (0.2.36, Mistral 5 Nano on 8 GB+ GPUs with long context)
and Basalt (0.9.0, Mistral 5 Nano 95B on an RTX 5060 Ti 16 GB needing
about 47 GB of system RAM for expert weights) carry reported-update
notes that are not Saint live measurements.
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
        "Qwengine 2.0: NVIDIA-only, high-VRAM and big-GPU oriented "
        "(RTX 3090 24 GB, 4090 24 GB, 5090 32 GB class); not aimed at "
        "16 GB cards",
        "upstream qwengine weight packs (exact 2.0 format list not "
        "verified by Saint)",
        "DFlash2 plus suffix cache (~40% suffix-cache hit rate on repeated "
        "code, project-reported)",
        "Qwengine 2.0 on high-VRAM NVIDIA cards (3090/4090/5090) running "
        "repeated code or agent loops where suffix cache hits; NOT directly "
        "comparable to 16 GB cards",
        "https://github.com/satellitedown/qwengine",
        note="Qwengine 2.0 is catalog/advice-only and not live-benchmarked on "
             "Linux by Saint. NVIDIA-only and big-GPU oriented (3090/4090/"
             "5090): its speed numbers are not directly comparable to 16 GB "
             "cards. The ~40% suffix-cache hit rate on repeated code is "
             "project-reported, so gains shrink on fresh or non-repeating "
             "prompts. " + QWENGINE_GUARD),
    _row("basalt", SPECIALIZED, "community",
         "NVIDIA Blackwell (sm_120 consumer incl. RTX 5060 Ti 16 GB, sm_121 "
         "Spark); Linux and Windows x64; experts in system RAM; optional "
         "multi-GPU. Basalt 0.9.0 Mistral 5 Nano needs ~47 GB system RAM",
         "own .basalt NVFP4 packs (GGUF mentioned in README); Basalt 0.9.0 "
         "Mistral 5 Nano pack at huggingface.co/jesdga/Mistral-5-Nano-Basalt",
         "DFlash2 auto-selected on Qwen4; Basalt 0.9.0 combines expert "
         "offloading with speculative decoding on Mistral 5 Nano",
         "Blackwell cards (5070 Ti and up, 5090) for live-verified Qwen4 "
         "packs; reported Basalt 0.9.0 Mistral 5 Nano (95B) at ~80 tok/s "
         "chat / ~143 tok/s structured output on an RTX 5060 Ti 16 GB VRAM "
         "(needs ~47 GB system RAM for expert weights)",
         "https://github.com/jesdga95/basalt",
         note="MIT; github.com/jesdga95/basalt. Live-verified on Saint (Laplace): "
              "Qwen4-35B-A3B NVFP4 and STQ packs. Catalog/advice-only, NOT "
              "live-benchmarked by Saint: Basalt 0.9.0 running Mistral 5 Nano "
              "(95B, pack huggingface.co/jesdga/Mistral-5-Nano-Basalt) at ~80 "
              "tok/s chat and ~143 tok/s structured output on an RTX 5060 Ti "
              "16 GB VRAM via expert offloading plus speculative decoding. "
              "Honest caveat: requires ~47 GB of system RAM for expert "
              "weights, so it will NOT fit in 14-16 GB RAM machines like "
              "Laplace without huge swap (which would kill speed)."),
    _row("strata", SPECIALIZED, "specialized/community",
         "CUDA (5090 tested; a 16 GB tier exists); Strata 0.2.36 runs large "
         "MoE models like Mistral 5 Nano on 8 GB+ GPUs",
         "curated pack (Q4-lite) for Qwen4-35B-A3B and a prior-gen model; "
         "Mistral 5 Nano support in Strata 0.2.36",
         "MTP; DFlash2 per user posts",
         "decode-bound chat and agents on 5090/3090; Strata 0.2.36 reported "
         "to run large MoE models like Mistral 5 Nano on 8 GB+ GPUs with "
         "long context; earlier 16 GB Balanced profile weak on huge prompts "
         "(issue 7953)",
         "https://github.com/Niko1221/Strata",
         note="license unverified; the engine Bojie Li's reproduction used. "
              "Strata 0.2.36 support for Mistral 5 Nano on 8 GB+ GPUs with "
              "long context is a project-reported update: catalog/advice-only, "
              "not live-benchmarked by Saint. Pros: large MoE on 8 GB+ VRAM "
              "with long context. Cons: 8 GB+ long-context speeds unverified "
              "here and curated packs change output."),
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
         "Apple Metal, NVIDIA CUDA, AMD (HIP, vulkan_tf on Windows); Zig "
         "binary, no Python",
         "own TFQ quants",
         "--no-drafts flag exists; drafting details not verified",
         "Mac and AMD users who want a non-Python engine; multi-model incl. "
         "Qwen4-35B-A3B support (v1.3.10)",
         "https://github.com/ashhart/TensorFold",
         note="Apache-2.0"),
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
)

CATALOG = GENERAL_ENGINES + SPECIALIZED_ENGINES


def by_name(name):
    """The catalog row for name, or ValueError for an unknown engine."""
    for row in CATALOG:
        if row["name"] == name:
            return row
    raise ValueError("unknown engine %r (catalog: %s)"
                     % (name, ", ".join(r["name"] for r in CATALOG)))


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
        lines.append("  label: %s" % row.get("label", "changes output"))
        lines.append("  hardware: %s" % row.get("hardware", ""))
        lines.append("  weight formats: %s" % row.get("formats", ""))
        lines.append("  speculative decoding: %s" % row.get("spec_decoding", ""))
        lines.append("  wins when: %s" % row.get("wins_when", ""))
        lines.append("  source: %s" % row.get("source", ""))
        if row.get("note"):
            lines.append("  note: %s" % row["note"])
        lay = row.get("lay") or lay_for(row["name"])
        lines.append("  what: %s" % lay["what"])
        lines.append("  pros: %s" % lay["pros"])
        lines.append("  cons: %s" % lay["cons"])
        lines.append("  who it suits: %s" % lay["who"])
    return "\n".join(lines)


attach_lay()
