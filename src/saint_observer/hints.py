"""Advice-only speed hints (update 2, P14) plus the plain-English text
every Saint action, upgrade method, and engine entry carries (P15).

Two small hints, both text and data only; nothing here changes a setting,
and every change needs your explicit approval each time:

  ngram_ram_residency_hint   when n-gram drafting is in use, advise keeping
                             the n-gram table resident in RAM rather than
                             memory-mapped. Labeled as an observed
                             single-run community result, not a guarantee.
  prefix_reuse_hint          for agent loops with repeated long shared
                             prefixes, advise enabling prompt-prefix
                             caching. Output-neutral: the same prompt
                             returns the same tokens.

The LAY table (P15) is the one source of truth for lay-terms text, keyed
"engine:<name>", "method:<id>", "knob:<name>", "upgrade:<id>" and
"hint:<id>". Every entry has six fields:

  what   what it does, in one sentence a non-expert understands
  why    why it helps, in one sentence a non-expert understands
  technical  the mechanism in technical terms, with unmeasured claims labeled
  pros   perks beyond speed (quality, features, memory, context length)
  cons   the trade-offs (output identity, VRAM/RAM, start time, disk,
         stability, setup effort, restart)
  who    who it suits and when to skip it

Rules for the text: short sentences, no jargon without an inline
explanation, honest about uncertainty ("not measured on this machine yet"
where Saint has no number), no marketing. The speed ladder, the engine
recommender and the engine catalog all render from this table.
"""

ADVICE_ONLY = ("advice only: no setting is changed; every change needs "
               "your explicit approval each time")

NGRAM_RAM_LABEL = "observed single-run community result, not a guarantee"

PREFIX_LABEL = "output-neutral"

# Catalog/advice-only warning: not a live measurement on this machine.
TREE_DRAFT_LONG_CONTEXT_NOTE = (
    "tree-based speculative decoding can slow down at long context "
    "(32K-40K+ tokens) unless context KV attention is separated from "
    "the draft-tree mask")


def ngram_ram_residency_hint(spec_type=None, config=None):
    """The Qwen4 n-gram RAM residency hint.

    spec_type: the drafting spec type in use (for example "ngram-mod" from
    a sweep config or ladder row), or pass config={"spec_type": ...}. The
    hint applies only when an n-gram spec type is in use; otherwise it
    returns applies=False with the reason.
    """
    st = spec_type
    if st is None and isinstance(config, dict):
        st = config.get("spec_type")
    if not (isinstance(st, str) and "ngram" in st):
        return {"applies": False, "advice": ADVICE_ONLY,
                "reason": ("no n-gram spec type in use (got %r), so the "
                           "n-gram RAM residency hint does not apply"
                           % (st,))}
    return {
        "applies": True,
        "spec_type": st,
        "label": NGRAM_RAM_LABEL,
        "advice": ADVICE_ONLY,
        "hint": ("keep the n-gram table resident in RAM rather than "
                 "memory-mapped while n-gram drafting is in use"),
        "reason": ("an observed single-run community result on Qwen4 found "
                   "the memory-mapped n-gram table slower than keeping it "
                   "resident in RAM; that is one run on one machine, so "
                   "this is a hint, not a guarantee; if you try it, keep it "
                   "only when the A/B speed check confirms it and the "
                   "identity check passes"),
    }


def prefix_reuse_hint(agent_loop=False, shared_prefix_tokens=0,
                      min_prefix_tokens=512):
    """The prefix / conversation-state reuse hint for agent loops.

    agent_loop: the workload is an agent loop (many requests re-sending one
    long shared prefix: system prompt, tool results, conversation state).
    shared_prefix_tokens: length of the shared prefix the requests carry
    (the caller measures or estimates it; a rough count is fine). The hint
    applies when an agent loop repeats a prefix of at least
    min_prefix_tokens.
    """
    if isinstance(shared_prefix_tokens, bool) or \
            not isinstance(shared_prefix_tokens, (int, float)) or \
            shared_prefix_tokens < 0:
        raise ValueError("shared_prefix_tokens must be a non-negative "
                         "number, got %r" % (shared_prefix_tokens,))
    if not agent_loop:
        return {"applies": False, "advice": ADVICE_ONLY,
                "reason": ("not an agent loop workload, so the prefix reuse "
                           "hint does not apply")}
    if shared_prefix_tokens < min_prefix_tokens:
        return {"applies": False, "advice": ADVICE_ONLY,
                "reason": ("the shared prefix is %d tokens (< %d), too "
                           "short for prefix caching to pay"
                           % (shared_prefix_tokens, min_prefix_tokens))}
    return {
        "applies": True,
        "label": PREFIX_LABEL,
        "advice": ADVICE_ONLY,
        "shared_prefix_tokens": shared_prefix_tokens,
        "hint": ("enable prompt-prefix caching so the repeated long shared "
                 "prefix is prefilled once and reused instead of "
                 "re-processed on every request"),
        "how": ("llama.cpp: --cache-prompt (on by default) and "
                "--cache-reuse N for shifted reuse; vLLM and SGLang: "
                "automatic prefix caching; Saint changes nothing itself"),
        "reason": ("an agent loop re-sends a %d-token shared prefix every "
                   "request; prefix caching skips re-prefilling it and "
                   "returns the same tokens for the same prompt, so it is "
                   "output-neutral"
                   % shared_prefix_tokens),
    }


# ---------------------------------------------------------------------------
# P15: plain-English text for every action, method and engine entry.
# ---------------------------------------------------------------------------

# Each lay field must hold at least a short sentence.
LAY_MIN_LEN = 24

LAY_FIELDS = ("what", "why", "technical", "pros", "cons", "who")

# Output-identity statements the renderers print next to each row.
OUTPUT_SAME = ("output: the same prompt returns the same tokens "
               "(output-neutral)")
OUTPUT_CHANGES = ("output: changes output; tokens may differ from today's "
                  "setup, and this stays opt-in")
OUTPUT_ENGINE = ("output: a different engine can differ token for token; "
                 "the identity check decides before any recommendation")
OUTPUT_CURRENT = ("output: this is the reference every other row is "
                  "compared against")

_NOT_MEASURED = "not measured on this machine yet"


def _lay(what, pros, cons, who):
    return {"what": what, "pros": pros, "cons": cons, "who": who}


LAY = {
    # ---------------- engines (adapters + the semi-trusted catalog) -------
    "engine:llama.cpp": _lay(
        "The reference engine Saint already uses; it loads GGUF model files and serves them on this machine.",
        "Runs on almost any GPU or on the CPU alone. Can keep MoE experts in RAM so a big model fits a small card. Output stays token-identical when the settings stay neutral.",
        "Not the fastest engine for every model. New versions are built from source, so updates take compile time.",
        "The default choice and the baseline every other row is compared against. Skip it only when a measured test shows another engine winning on this machine."),
    "engine:llama.cpp-crossover": _lay(
        "Jin's llama.cpp build with the MoE expert cache and load-mode patches on top.",
        "The expert cache level was measured on this machine at 39.1 decode tok/s, up from 33.7 on the stock build, with output unchanged. Same flags and API as stock llama.cpp.",
        "A custom build, so keeping it current with upstream llama.cpp is manual work. The expert cache uses extra VRAM (3 GiB at the measured level).",
        "Suits this machine and this model, where it is already measured. Skip it when you want a build that tracks upstream by itself."),
    "engine:qwengine": _lay(
        "A per-model engine built only for Qwen4-35B-A3B on NVIDIA cards with 24 GB or more of VRAM.",
        "Made for exactly this model: NVFP4 weights, DFlash2 drafting and a prefix cache are built in, per the Dec 11 2026 research pass.",
        "Loads its own NVFP4 file, not the current GGUF, so output changes. Needs 24 GB or more of VRAM, more than this card has. Single author. Saint only ever suggests the untouched base weights, never the default edited checkpoint.",
        "Suits a 24 GB or larger card running Qwen4-35B-A3B where a small output change is acceptable. Skip it on this machine; " + _NOT_MEASURED + "."),
    "engine:basalt": _lay(
        "An engine for Blackwell-generation NVIDIA cards that serves .basalt packs; Basalt v0.10.0 (github.com/jesdga95/basalt, released 2026-12-19) adds project-reported Muse Glimmer 1.5 30B support from a 17.98 GiB pack keeping Meta's NVFP4 tensors byte for byte, alongside the earlier Basalt 0.9.0 Mistral 5 Nano (95B, pack huggingface.co/jesdga/Mistral-5-Nano-Basalt) support.",
        "Verified on this machine: Qwen4-35B-A3B NVFP4 reached 276.05 tok/s under a 13 GiB cap (run p31b-cap13g-20261214-025106), and STQ 2.75-bit reached 322.5 with identical output across reps. Project-reported for Basalt v0.10.0 (not measured by Saint): Muse Glimmer 1.5 30B runs with text, images, video (--vision dynamic), tools, Meta's DFlash 2 drafter, up to 64 requests at once, layer split over up to 8 cards, and Meta's 4-bit KV cache (--kv nvfp4), and Mistral 5 Nano attention and drafter run faster. Earlier Basalt 0.9.0 report: Mistral 5 Nano at about 80 tok/s chat and about 143 tok/s structured on RTX 5060 Ti 16 GB.",
        "The Mistral 5 Nano 95B setup requires about 47 GB of system RAM for expert weights (reported for Basalt 0.9.0), so it will NOT fit 14-16 GB RAM machines like Laplace without huge swap. Blackwell cards on Linux for the verified packs; .basalt packs differ from GGUF so output changes versus GGUF, and --kv nvfp4 is opt-in KV quantization. Verified Qwen4 packs had 93.7, 91.2 and 90.0 percent top-token agreement on smaller packs.",
        "Suits a Blackwell card running Qwen4-35B-A3B (live-verified here) or users evaluating project-reported Basalt 0.10.0 Muse Glimmer or Mistral 5 Nano support on multi-GB RAM and multi-GPU setups. Skip the Mistral 5 Nano 95B pack on 14-16 GB RAM machines like Laplace or when output must stay identical to GGUF."),
    "engine:vllm": _lay(
        "A Python serving engine built to run many requests at the same time.",
        "Strong when several users or agent loops share one model. Automatic prefix caching helps repeated long prompts. Supports NVFP4 and FP8 weight files, per the Dec 11 2026 research pass.",
        "Its tested path is safetensors weight files, not the current GGUF, so a different download and a change of output. Heavier to install and tune. " + _NOT_MEASURED + ".",
        "Suits multi-user or heavy agent-loop work on NVIDIA cards. Skip it for a single quiet chat where llama.cpp already does the job."),
    "engine:sglang": _lay(
        "A Python serving engine aimed at structured and agent-style workloads.",
        "Automatic prefix caching, and EAGLE-3 and DFlash2 drafting in its feature list, per the Dec 11 2026 research pass.",
        "Does not load GGUF files, so the current model file would not load; a safetensors download changes output. " + _NOT_MEASURED + ".",
        "Suits agent serving on NVIDIA cards. Skip it when the GGUF file already in use must stay the one in use."),
    "engine:ik_llama.cpp": _lay(
        "A community fork of llama.cpp with a CPU focus and its own low-bit quant formats.",
        "Strong low-bit quality per byte, and CPU-only or CPU-heavy MoE decode is its home ground, per the Dec 11 2026 research pass.",
        "Not consistently faster in hybrid GPU runs, per the same pass. Mostly one lead developer. " + _NOT_MEASURED + ".",
        "Suits CPU-heavy setups and tight memory budgets. Skip it when the GPU already does the heavy lifting well."),
    "engine:buckwell": _lay(
        "Buckwell is fawn's public MIT patch on Basalt at github.com/fawnster/buckwell-v1.",
        "Its Full, Balanced, and Fast tiers are opt-in advice only; reported by the author on a laptop RTX 5070 Ti (383 tok/s Full tier vs 238 stock Basalt), not measured by Saint.",
        "It changes output, is built locally and live smoke tested by Saint, which generated tokens and is not a speed or output-identity result, and is only offered when Basalt is available on this OS. Full 8/8 repacks dense weights at load; Balanced and Fast can skip experts; Fast also relaxes draft verification.",
        "Blackwell users who explicitly opt in to an untested Basalt patch and accept output changes."),
    "engine:tensorrt-llm": _lay(
        "NVIDIA's own datacenter-grade inference engine.",
        "Deep NVIDIA tuning, including NVFP4 on RTX 5090 via source builds, per the Dec 11 2026 research pass.",
        "A heavy setup for a consumer card, and it does not load GGUF files. " + _NOT_MEASURED + ".",
        "Suits datacenter or carefully tuned NVIDIA stacks. Skip it on a single desktop card."),
    "engine:exllamav3-tabbyapi": _lay(
        "The ExLlamaV3 engine with the TabbyAPI server, run by a small community.",
        "Good quality per byte at low bit rates on small VRAM, for a single user with the model resident on the GPU, per the Dec 11 2026 research pass.",
        "NVIDIA Turing or newer, or AMD RDNA on Linux. Its own EXL3 weight format means a conversion step and a change of output. " + _NOT_MEASURED + ".",
        "Suits a single user on a small NVIDIA card who wants maximum quality per byte. Skip it when the current GGUF file must stay in use."),
    "engine:ktransformers": _lay(
        "A university-lab engine for running big MoE models split between CPU and GPU.",
        "Very strong on Intel servers with AMX instructions and lots of RAM, per the Dec 11 2026 research pass.",
        "Much weaker on ordinary consumer CPUs without AMX (a 20.6 tok/s example in the research report). Setup is involved. " + _NOT_MEASURED + ".",
        "Suits a big-RAM Intel server with AMX. Skip it on a consumer desktop CPU."),
    "engine:mlx": _lay(
        "Apple's own inference framework, with mlx-lm serving the models.",
        "Metal-native speed on any Apple Silicon Mac, per the Dec 11 2026 research pass.",
        "Apple Silicon only, so it cannot run on this machine. Different weight files, so output would change. " + _NOT_MEASURED + ".",
        "Suits Apple Silicon Macs. Skip it everywhere else."),
    "engine:koboldcpp": _lay(
        "A single-binary llama.cpp fork with a built-in chat and role-play interface.",
        "Easy to install and run, with a friendly UI and long-context features, per the Dec 11 2026 research pass.",
        "Its drafting support on Vulkan is poor, per the same pass. A wrapper-plus-fork, so it can lag upstream llama.cpp. " + _NOT_MEASURED + ".",
        "Suits role-play and casual chat where the interface matters. Skip it when you want the fastest drafting path."),
    "engine:mistral.rs": _lay(
        "A Rust engine shipped as a single binary, with quantization done at load time.",
        "Simple deployment, and it can quantize a model while loading it (ISQ), per the Dec 11 2026 research pass.",
        "CUDA prebuilts need Ampere or newer. ISQ at load means slower first starts and changed output. " + _NOT_MEASURED + ".",
        "Suits someone who wants one Rust binary and no Python. Skip it when the current GGUF setup already works."),
    "engine:aphrodite": _lay(
        "A vLLM-derived serving engine focused on throughput and unusual quant formats.",
        "Supports many exotic weight formats, per the Dec 11 2026 research pass.",
        "Aimed at many-user throughput, so low priority for single-user speed, per the same pass. " + _NOT_MEASURED + ".",
        "Suits throughput serving with exotic quant files. Skip it for a single user on this machine."),
    "engine:mlc-llm": _lay(
        "A research-origin engine that compiles models for many targets, including phones.",
        "Runs on Vulkan, CUDA, ROCm, Metal and WebGPU, so it covers unusual hardware, per the Dec 11 2026 research pass.",
        "Needs a compile step per model, and its own compiled format changes output. " + _NOT_MEASURED + ".",
        "Suits phones and odd GPUs. Skip it on a desktop NVIDIA card that llama.cpp already covers."),
    "engine:powerinfer": _lay(
        "A research engine that keeps hot neurons on the GPU and cold ones on the CPU.",
        "Interesting for models built for sparse activation, per the Dec 11 2026 research pass.",
        "Not general-purpose for Qwen-class models, per the same pass. " + _NOT_MEASURED + ".",
        "Suits sparse-activation research models. Skip it for the model on this machine."),
    "engine:bitnet.cpp": _lay(
        "Microsoft's CPU engine for 1.58-bit ternary BitNet models only.",
        "Large CPU speedups (2.37x to 6.17x) when the model is a BitNet model, per the Dec 11 2026 research pass.",
        "Only BitNet-family models load at all, so the current model cannot use it. " + _NOT_MEASURED + ".",
        "Suits a ternary BitNet model on a CPU. Skip it for every other model."),
    "engine:onnxruntime-genai": _lay(
        "Microsoft's ONNX-based generation runtime with many execution providers.",
        "Covers Windows, NPUs and other deployment targets, per the Dec 11 2026 research pass.",
        "Needs ONNX-format models, so the current GGUF file would not load. " + _NOT_MEASURED + ".",
        "Suits Windows and NPU deployments. Skip it on this Linux NVIDIA setup."),
    "engine:openvino-genai": _lay(
        "Intel's generation runtime for Intel CPUs, GPUs and NPUs.",
        "The natural choice on Intel-only hardware, per the Dec 11 2026 research pass.",
        "Intel hardware only, and it needs OpenVINO-format models. " + _NOT_MEASURED + ".",
        "Suits Intel-only machines. Skip it on this NVIDIA setup."),
    "engine:tensorrt-edge-llm": _lay(
        "NVIDIA's TensorRT variant for edge devices like Jetson boards.",
        "Covers edge hardware, per the Dec 11 2026 research pass.",
        "Meant for edge devices, not desktop GPUs, and its weight format is unverified in the same pass. " + _NOT_MEASURED + ".",
        "Suits Jetson-class edge devices. Skip it on a desktop card."),
    "engine:strata": _lay(
        "A curated local inference engine with weight packs for Qwen4-35B-A3B and prior-gen models, plus Strata v0.2.38 with project-reported Meta Muse-Glimmer 1.5 30B support across NVIDIA, AMD, Intel Arc and Apple Silicon (M1 to M5) and earlier Mistral 5 Nano notes on 8 GB or more of VRAM.",
        "Tuned for decode-bound chat and agents per the research pass. Strata v0.2.38 also brings project-reported Meta Muse-Glimmer 1.5 30B support and updater improvements, and earlier notes reported Mistral 5 Nano on 8 GB+ GPUs with long context (all project-reported, not measured by Saint, catalog/advice-only).",
        "The earlier 16 GB Balanced profile was weak for huge prompts (issue 7953), and the Strata v0.2.38 Muse-Glimmer and Mistral 5 Nano claims are project-reported rather than measured by Saint here. Its curated pack changes output, and license terms should be checked upstream. " + _NOT_MEASURED + " for Strata v0.2.38.",
        "Suits someone on NVIDIA, AMD, Intel Arc or Apple Silicon wanting project-reported Muse-Glimmer 1.5 30B support, or a 5090/3090 owner testing chat and agents, or an 8 GB+ VRAM GPU owner testing Mistral 5 Nano long context. Treat all v0.2.38 claims as advice-only until measured on your own card."),
    "engine:project-maya": _lay(
        "Project Maya (Maya Engine) v1.2.35 is a hybrid GPU+CPU MoE runner aimed at huge MoEs such as Mistral 5 Nano / NemoChonk 95B-A7B and DeepSeek V4.1 Flash 1214 748B, using custom Maya-XS, Maya-M and Maya-L (MXFP4) GGUF quants.",
        "It combines experts in system RAM with GPU compute, DSpark and MTP speculative drafting, tensor parallelism (TP=2) and q8 KV cache on NVIDIA CUDA from Volta V100 to RTX 50-series. Community-reported speeds include 32.0 tok/s decode on a 748B model with one RTX 5070 12 GB and 78 to 96.5 tok/s on Mistral 5 Nano on an RTX 3090 (all reported/external, not measured by Saint).",
        "Custom Maya quants and q8 KV or MTP are opt-in and labeled changes output rather than stock lossless. It needs enough combined RAM plus VRAM to keep experts off SSD and speed tanks on SSD spill; on Laplace (16 GB VRAM + 14.7 GiB RAM, about 30.7 GiB total) a 60 GB Maya-L build still spills to SSD unless Maya-XS or Maya-M fits or RAM is upgraded. Not live-verified by Saint; AMD/Windows support is still via PRs.",
        "Suits owners of huge MoE models with enough combined RAM and VRAM to hold experts off SSD who accept changes output quants and community-reported numbers. Skip it on machines where experts would spill to SSD, such as a 60 GB Maya-L build on Laplace without a RAM upgrade."),
    "engine:llm-smdx": _lay(
        "LLM-SMDX is a tiny pure-C local inference runtime (about 4.6 MB, zero dependencies) that loads GGUF and .mtmd multimodal files on Linux x86_64 and Android/Termux through llm-smdx-cli, llm-smdx-http, llm-smdx-completion and llm-smdx-mm.",
        "Its tiny pure-C footprint needs no Python or PyTorch and reaches CPU plus optional CUDA, Vulkan, OpenGL and OpenGL ES backends, with prebuilt x86_64 Linux GPU libs. The author reports 386 tok/s vs 332 (vLLM) / 161 (llama.cpp) on 5 cores, strictly author-reported and unverified by Saint.",
        "The author README calls it a technical preview (non-production service), so stability is unproven. It lists Linux and Android/Termux only, with no official Windows or macOS build. Third-party speed numbers are author-reported and unverified by Saint; not measured on this machine.",
        "Suits Linux x86_64 or Android/Termux tinkerers who want a tiny GGUF and multimodal binary without Python. Skip it for production services or on Windows and macOS, where no official LLM-SMDX build is listed."),
    "engine:seppia": _lay(
        "A beta engine that reaches 1M tokens of context on a 24 GB card with its own KV compression.",
        "Very long context on modest VRAM, and it reads GGUF or EXL3 weights without conversion, per the Dec 11 2026 research pass.",
        "Its own README warns it is a super early beta, so expect rough edges and crash risk. A business-source license applies above a revenue line. " + _NOT_MEASURED + ".",
        "Suits someone who needs very long context on 24 GB and accepts beta risk. Skip it when stability matters."),
    "engine:tensorfold": _lay(
        "A Zig inference engine and local server for Apple Silicon, NVIDIA and AMD GPUs that reads model checkpoints directly without Python or MLX.",
        "Serving needs no Python or MLX runtime. It offers OpenAI and Anthropic compatible APIs, runs on Metal, CUDA and HIP backends, and loads published BF16, FP8, NVFP4 and MLX checkpoints directly. TensorFold is Apache-2.0.",
        "Not live-verified by Saint. Windows native builds are source-only, Hopper (sm_90) GPUs have no kernels, and general GGUF loading is not documented in the main guide. Custom TFQ or requantized checkpoints are opt-in and change output relative to BF16, and big models need substantial memory. Model weights have their own licenses.",
        "Suits Apple Silicon Mac, Linux NVIDIA or Linux AMD ROCm users who want a self-contained binary with OpenAI or Anthropic compatible local endpoints. Skip it on Hopper data-center cards, when arbitrary GGUF files must load unchanged, or when prebuilt Windows binaries are required. " + _NOT_MEASURED + "."),
    "engine:qengine": _lay(
        "A one-author engine for Qwen3.8 models on a single RTX card, Linux only.",
        "Purpose-built for Qwen3.8-27B with DFlash2 drafting, per the Dec 11 2026 research pass.",
        "Covers Qwen3.8 models only, so the model on this machine cannot use it. Linux only, and the source URL is a blog post. " + _NOT_MEASURED + ".",
        "Suits a Qwen3.8-27B owner on one NVIDIA card. Skip it for any other model."),
    "engine:ninfer-4090": _lay(
        "A Cinference port tuned for Qwen3.8-27B on an RTX 4090.",
        "The 4090 baseline in Zedong Peng's comparison chart (178 tok/s), per the Dec 11 2026 research pass.",
        "One model and one card only; weight format unverified in the same pass. " + _NOT_MEASURED + ".",
        "Suits Qwen3.8-27B on a 4090. Skip it for anything else."),
    "engine:zedong-qwen38-decode": _lay(
        "Zedong Peng's published research code for Qwen3.8-27B on an RTX 4090.",
        "The reference for tree drafts and agent replay with prefix and conversation-state reuse, per the Dec 11 2026 research pass.",
        "Research code for one model and one card, not a general engine. " + _NOT_MEASURED + ".",
        "Suits study and reproduction of the tree-draft results. Skip it as a daily driver."),
    "engine:hyperqwen": _lay(
        "A set of vLLM patches for Qwen3.8-27B on one 24 GB NVIDIA card.",
        "High aggregate throughput when many requests run at once, per the Dec 11 2026 research pass.",
        "Early stage, and its 1,035 tok/s figure is at 64 concurrent requests (127 tok/s single stream), so it must never be compared with single-stream numbers. " + _NOT_MEASURED + ".",
        "Suits concurrent serving of Qwen3.8-27B. Skip it for single-stream use."),

    # ---------------- stackable methods (upgrade_stacker.py) --------------
    "method:quantization": _lay(
        "Use a model file whose weights are stored at lower precision, so each token reads fewer bytes from memory.",
        "Less VRAM and RAM needed, often faster decode because less data moves per token, and a longer context fits on the same card.",
        "Lower precision changes the numbers slightly, so output may change; it needs a different model file on disk (extra disk space), and Saint never downloads or converts it for you.",
        "Suits a card short on VRAM. Skip it when the output must stay token-identical to today's file."),
    "method:expert_cache": _lay(
        "Keep the most-used MoE expert weights in GPU memory and the rest in RAM, instead of pulling them from disk for every token.",
        "Measured on this machine at the 3 GiB cache level: 39.1 decode tok/s, up from 33.7, with output unchanged.",
        "Uses extra VRAM (3 GiB at the measured level) and needs a restart. On engines other than the crossover build it is unverified; " + _NOT_MEASURED + " there.",
        "Suits this machine and model on the crossover build. Skip it when VRAM is already tight."),
    "method:kv_cache_type": _lay(
        "Store the KV cache (the saved keys and values of past tokens) at lower precision, for example q8_0 instead of f16.",
        "The cache takes less VRAM, so a longer context or a bigger KV pool fits on the same card, and long prompts can run faster.",
        "Quantizing the cache changes output slightly, and it changes the KV layout, so it cannot stack with an attention-variant change. Needs a restart.",
        "Suits long-context work that runs out of VRAM. Skip it when output must stay token-identical."),
    "method:attention_variant": _lay(
        "Switch the attention kernel, for example flash attention (-fa on).",
        "Often faster prompt processing and less KV memory traffic; on this machine flash attention is part of the measured baseline with the identity check passed.",
        "Numerics can differ, so output may change on other setups; it changes the KV layout, so it cannot stack with a KV cache type change. Needs a restart.",
        "Suits almost everyone on this setup, where it is already on. Skip it when you must bit-match a run made without it."),
    "method:prefix_reuse": _lay(
        "Remember a prompt's processed prefix (the shared beginning of repeated requests) and reuse it instead of processing it again.",
        "Agent loops and chat history prefill once instead of on every request, which cuts waiting on long shared prompts. Output-neutral: the same prompt returns the same tokens.",
        "The cache takes memory to hold prefixes, and there is no gain when prompts never share a beginning.",
        "Suits agent loops and long shared system prompts. Skip it for one-off prompts."),
    "method:speculative_drafting": _lay(
        "A drafter guesses the next few tokens and the target model verifies them, so accepted guesses cost almost nothing.",
        "Faster decode when the guesses land; every kept token is the target's own greedy token, and the ngram-mod level measured token-identical on 6 out of 6 prompts in the Dec 10 one-repetition sweep, a result that did not repeat in P14 and P5.",
        "On a MoE model each drafted token the target checks pulls more experts through memory, so a verify step costs more than a plain step; long drafts can lose; and the Dec 10 identity result did not repeat in the later 3-repetition P14 and P5 runs, so it is unproven and off the lossless Update 2 bar. Also, " + TREE_DRAFT_LONG_CONTEXT_NOTE + ". Needs a restart.",
        "Suits decode-bound chat with decent acceptance at moderate context lengths. Skip it when measured acceptance stays below break-even, or at 32K-40K+ context when context KV attention is not separated from the draft-tree mask."),

    # ---------------- knobs (knobs.py) ------------------------------------
    "knob:verify_width": _lay(
        "How many drafted tokens Saint's own engine checks in one step (the verify width K, 0 to 7).",
        "A well-chosen K raises decode speed, and the adaptive policy learns it from measured step times on this machine.",
        "Too large a K wastes work on rejected drafts; it exists only in Saint's own engine, not as a llama-server flag.",
        "Suits the adaptive mode, which picks it by itself. Skip hand-tuning unless you have measurements."),
    "knob:drafter": _lay(
        "Which drafter proposes tokens in Saint's own engine: DFlash2, n-gram, or loop-pass self-draft.",
        "Each drafter wins in a different regime, and every kept token is verified at full depth by the target model, so output stays the target's.",
        "The wrong drafter for the workload can be slower than no drafting; it exists only in Saint's own engine.",
        "Suits workloads matched to the drafter's strength. Skip the choice and let the policy switch off drafting when it stops paying."),
    "knob:early_stop": _lay(
        "Let the drafter stop proposing early when it runs out of good guesses.",
        "Saves drafter time on hard stretches of text, and the full-depth verify still decides every token, so output is unchanged.",
        "One more moving part in Saint's own engine; the benefit is workload-dependent and " + _NOT_MEASURED + " for every workload.",
        "Suits mixed workloads where draft quality swings. Skip it when you want the simplest possible loop."),
    "knob:cache_prompt": _lay(
        "Reuse the server's prompt cache for a request when the beginning of the prompt matches a previous one.",
        "A repeated long prompt is processed once instead of every time, and the same prompt returns the same tokens.",
        "Uses memory to hold the cache, and it helps only when prompts actually repeat.",
        "Suits chat and agent loops with a shared beginning. Skip it for one-off prompts."),
    "knob:n_cache_reuse": _lay(
        "The smallest chunk size the server may shift-reuse from the prompt cache for a request.",
        "Recovers cache hits when a prompt shifted slightly, so less is re-processed; output-neutral.",
        "A value set too small can reuse chunks that barely help; the right value depends on the workload.",
        "Suits prompts that drift by a few tokens between requests. Skip it when prompts are identical or never repeat."),
    "knob:id_slot": _lay(
        "Pin a request to a specific server slot instead of letting the server pick one.",
        "A warm slot keeps its cached prefix, so a repeated conversation starts faster; output-neutral.",
        "Pinning badly can defeat the server's own balancing when several requests run at once.",
        "Suits a single long conversation you return to. Skip it when many requests share the server."),
    "knob:load_mode": _lay(
        "How the model weights reach memory: memory-mapped, direct I/O, or fully resident.",
        "Direct I/O can keep the file cache from crowding RAM; fully resident loading avoids disk reads during generation.",
        "The measured expert-cache level on this machine runs with direct I/O off, so its effect here is unproven; needs a restart.",
        "Suits setups where disk or page-cache behavior is the bottleneck. Skip it when the measured default already performs."),
    "knob:moe_cache_mib": _lay(
        "The size in MiB of the GPU cache for MoE expert weights that live on the CPU (0 disables the cache).",
        "Measured on this machine at 3072 MiB: 39.1 decode tok/s, up from 33.7, with output unchanged.",
        "Takes VRAM away from the KV cache and context; needs a restart; the flag is a crossover-build feature.",
        "Suits this machine and model on the crossover build. Skip it when VRAM is needed for context."),
    "knob:moe_cache_cpu_share": _lay(
        "The share of MoE cache misses the CPU computes from host experts instead of fetching them, from 0 to 1.",
        "Can smooth the cost of a cache miss by letting the CPU do part of the work.",
        "Documented as a crossover-build feature and unmeasured on this machine; needs a restart.",
        "Suits experiments on the crossover build. Skip it without a measurement that it helps."),
    "knob:cpu_moe": _lay(
        "Keep all MoE expert weights on the CPU instead of the GPU.",
        "Frees a large amount of VRAM, so a big MoE model fits a small card at all.",
        "Expert work on the CPU is slower than on the GPU, so decode speed drops; needs a restart.",
        "Suits fitting a model that otherwise would not load. Skip it when the model fits on the GPU comfortably."),
    "knob:n_cpu_moe": _lay(
        "Keep the MoE expert weights of the first N layers on the CPU.",
        "A middle ground: some VRAM freed, most expert work still on the GPU; part of the measured baseline on this machine.",
        "Each layer moved to the CPU trades decode speed for freed VRAM; needs a restart.",
        "Suits a card that is a little short of VRAM. Skip it when everything fits on the GPU already."),
    "knob:threads": _lay(
        "How many CPU threads the server uses while generating tokens.",
        "Matching the thread count to the real cores can speed up the CPU side of generation.",
        "Too many threads can slow things down through coordination overhead; needs a restart; the best count is machine-specific.",
        "Suits hybrid CPU-plus-GPU setups. Skip it when the server's own choice already measures well."),
    "knob:threads_batch": _lay(
        "How many CPU threads the server uses for batch and prompt processing.",
        "More batch threads can shorten the wait before the first token on long prompts.",
        "Like all thread settings, too many can hurt; needs a restart.",
        "Suits long-prompt workloads. Skip it when prompt speed is already fine."),
    "knob:numa": _lay(
        "The NUMA placement strategy: how CPU work is spread across the memory zones of a multi-zone machine.",
        "On a machine with several memory zones it can keep memory access local and faster.",
        "Meaningless on a single-zone desktop; a wrong choice can slow things down; needs a restart.",
        "Suits multi-CPU or multi-zone servers. Skip it on an ordinary desktop."),
    "knob:batch_size": _lay(
        "The logical maximum batch size: how many tokens the server may process in one go.",
        "A larger batch can raise prompt-processing throughput.",
        "Too large wastes compute buffers and VRAM; needs a restart.",
        "Suits long-prompt or multi-user workloads. Skip it when the default measures fine."),
    "knob:ubatch_size": _lay(
        "The physical maximum batch size: the largest chunk actually computed in one pass.",
        "Tuning it changes the trade-off between memory use and prompt speed.",
        "The prompt batch boundaries of the stock server depend on it, so it interacts with output identity on recurrent models; needs a restart.",
        "Suits careful tuning with measurements in hand. Skip it without a measurement."),
    "knob:flash_attn": _lay(
        "Flash attention on, off, or auto: a faster way to compute attention.",
        "Faster prompt processing and lower memory traffic; on this machine it is on in the measured baseline with the identity check passed.",
        "Numerics can differ, so output may change on other setups; the identity check decides; needs a restart.",
        "Suits nearly everyone on this setup. Skip it when you must bit-match a run made without it."),
    "knob:cache_type_k": _lay(
        "The data type of the K half of the KV cache (the stored keys of past tokens).",
        "A smaller type shrinks the cache, so a longer context fits on the same VRAM.",
        "Anything other than f16 quantizes the cache and changes output; changes the KV layout, so it cannot stack with a flash-attention change; needs a restart.",
        "Suits long-context work short on VRAM, with the opt-in accepted. Skip it when output must stay identical."),
    "knob:cache_type_v": _lay(
        "The data type of the V half of the KV cache (the stored values of past tokens).",
        "A smaller type shrinks the cache, so a longer context fits on the same VRAM.",
        "Anything other than f16 quantizes the cache and changes output; with flash attention on, V quantization may be ignored; needs a restart.",
        "Suits long-context work short on VRAM, with the opt-in accepted. Skip it when output must stay identical."),
    "knob:tensor_split": _lay(
        "How the model is divided between several GPUs, as proportions like 3,1.",
        "Lets a model that fits no single card run across several cards.",
        "A bad split wastes the faster card; meaningless with one GPU; needs a restart.",
        "Suits multi-GPU machines. Skip it on a single card."),
    "knob:split_mode": _lay(
        "How the model is split across multiple GPUs: by layer, by row, or not at all.",
        "The right mode balances speed and memory across cards.",
        "Only matters with several GPUs; a wrong mode can cost speed; needs a restart.",
        "Suits multi-GPU machines. Skip it on a single card."),
    "knob:model_draft": _lay(
        "The draft model file used for speculative decoding.",
        "A good draft model raises decode speed while the target model verifies every token, so output stays the target's.",
        "The draft file takes extra VRAM and disk space, and a poor one slows things down; needs a restart.",
        "Suits setups with VRAM to spare and a matching draft file. Skip it when n-gram drafting already pays."),
    "knob:spec_type": _lay(
        "Which speculative decoding scheme the server runs (n-gram, MTP, DFlash2, and so on).",
        "The right scheme raises decode speed, and verification keeps the output the target model's own.",
        "Some schemes changed output on this build in the Dec 10 sweep, so they stay opt-in; needs a restart.",
        "Suits decode-bound workloads after a sweep picks a winner. Skip schemes the identity check flagged."),
    "knob:spec_draft_n_max": _lay(
        "How many tokens the server drafts per speculative step.",
        "A well-matched value raises the tokens gained per step.",
        "Too large wastes verify work on rejected drafts, and on a MoE model each drafted token costs extra expert reads; needs a restart.",
        "Suits tuning after acceptance is measured. Skip it when the default already measures well."),
    "knob:ctx_size": _lay(
        "The prompt context size in tokens: how much conversation the model can see at once.",
        "A larger context holds longer documents and longer conversations.",
        "The KV cache grows with the context size, using VRAM that a bigger cache or the expert cache could have used; needs a restart.",
        "Suits long documents and long conversations. Skip raising it when the current size is never reached."),

    # ---------------- ladder upgrades (ladder_defaults.py) ----------------
    "upgrade:ngram-mod": _lay(
        "N-gram drafting: repeated text patterns propose the next tokens, and the target model verifies each one.",
        "Saint's default spec candidate: measured token-identical on 6 out of 6 prompts on this machine in the Dec 10 one-repetition sweep, with a decode ratio of 35.8 over 29.4 from that sweep.",
        "The ratio is a cost-model estimate applied to the current row, and gains shrink on text that never repeats; the Dec 10 identity result did not repeat in the later 3-repetition P14 and P5 runs (repetitions 1 and 2 diverged on 5 of 6 prompts), so identity is unproven and the level is excluded from the lossless Update 2 bar; needs a restart.",
        "Suits most decode-bound work on this machine. Skip it when the draft guard measures acceptance below break-even."),
    "upgrade:expert-cache-3gib": _lay(
        "A 3 GiB GPU cache for the MoE expert weights that live in RAM, with direct I/O off.",
        "Measured on this machine on the crossover build: 39.1 decode tok/s and 481.9 prompt tok/s, up from 33.7 and 331, with output unchanged.",
        "Takes 3 GiB of VRAM and needs the crossover build plus a restart; that VRAM cannot hold context instead.",
        "Suits this machine and model, where it is measured. Skip it when VRAM is needed for a longer context."),
    "upgrade:mtp-drafting": _lay(
        "Greedy MTP drafting: the model's own MTP head proposes tokens and the target verifies them.",
        "The Dec 10 sweep measured a decode ratio of 38.2 over 29.4 on this machine.",
        "Changed output on this build (1 of 6 prompts identical), so it stays opt-in; not stackable with the other drafting levels; needs a restart.",
        "Suits someone who accepts a possible output change for more speed. Skip it when output must stay identical."),
    "upgrade:dflash2-drafting": _lay(
        "Greedy DFlash2 drafting: a DFlash2 drafter proposes tokens and the target verifies them.",
        "Drafted tokens come cheap when they land.",
        "Measured slower than no drafting in the Dec 10 sweep on this machine (29.3 versus 29.4 decode tok/s), changed output (1 of 6 prompts identical), and the measured stack with n-gram was slower still; needs a restart.",
        "Suits no one on this machine today; the numbers say skip it here."),
    "upgrade:ngram-mod-mtp-stack": _lay(
        "N-gram and MTP drafting stacked: both propose, the target verifies.",
        "The Dec 10 sweep measured a decode ratio of 36.3 over 29.4 on this machine.",
        "Changed output (1 of 6 prompts identical), so it stays opt-in, and it does not stack further; needs a restart.",
        "Suits someone who accepts a possible output change for the extra speed. Skip it when output must stay identical."),
    # ---------------- the two hints in this module ------------------------
    "hint:ngram-ram-residency": _lay(
        "Keep the n-gram drafting table resident in RAM rather than memory-mapped while n-gram drafting runs.",
        "One observed community run on Qwen4 found the resident table faster than the memory-mapped one.",
        "That is a single run on one machine, so it is a hint and not a guarantee; it holds the table in RAM, which uses memory; keep it only if the A/B speed check confirms it and the identity check passes.",
        "Suits anyone already running n-gram drafting who wants to test one more lever. Skip it without an A/B check."),
    "hint:prefix-reuse": _lay(
        "For agent loops that re-send one long shared prefix, enable prompt-prefix caching so the prefix is processed once.",
        "The shared prefix stops costing prefill time on every request, and the same prompt returns the same tokens.",
        "The cache uses memory, and a prefix shorter than about 512 tokens is too short to pay.",
        "Suits agent loops and long shared system prompts. Skip it when prompts never share a beginning."),
}


# P17 additions (engines from the Atomic Chat and LookAtMyQuant reads, the
# TurboQuant and thinking-budget methods, and the two zero-edit hint cards).
LAY.update({
    "engine:atomic-llama-cpp-turboquant": _lay(
        "A fork of llama.cpp by Atomic Chat that adds TurboQuant KV cache compression, which stores the saved attention keys and values of past tokens in a smaller form to use less memory during generation.",
        "Up to about 4.3x smaller KV cache footprint per Atomic Chat's README, runs GGUF models on macOS, Windows, and Linux with CPU, Metal, CUDA, or Vulkan backends, and the compressed cache frees memory for longer contexts or larger models on the same hardware.",
        "It is a fork so it trails upstream llama.cpp in features and fixes, the compressed cache changes output compared to the standard KV cache, and the speed and quality trade-offs are not measured on this machine yet.",
        "Suits someone who needs a longer context window or a larger model on limited memory and can accept that output will differ from the standard llama.cpp baseline; skip it when output must stay token-identical."),
    "engine:prismml-llama.cpp": _lay(
        "PrismML's build of llama.cpp that can load their Bonsai models, which use 1-bit and 2-bit tensor types that no other llama.cpp build can read.",
        "It is the only way to run PrismML Bonsai models locally, works on macOS, Windows x64, and Linux x64, and the extreme quantization means very small model files that fit on modest hardware.",
        "It only works for PrismML Bonsai models and cannot load standard GGUF files, so it is not a general-purpose replacement for your current llama.cpp build, and the 1-bit and 2-bit precision may affect output quality in ways not measured on this machine yet.",
        "Suits someone who wants to try PrismML Bonsai models specifically; skip it if you need to run your existing GGUF model files because this build does not load them."),
    "engine:mlx-vlm": _lay(
        "An MLX-based runtime for Apple Silicon Macs that runs MLX-format models including vision-language models, with speculative decoding techniques like DFlash, EAGLE-3, and MTP drafting, plus TurboQuant KV compression on MLX-VLM.",
        "Supports vision-language models on Apple Silicon with several speculative decoding methods for faster output, and TurboQuant KV compression is available in the MLX-VLM variant to reduce memory use.",
        "It is macOS-only on Apple Silicon and does not run on this Linux NVIDIA machine at all, so it is irrelevant unless you have a Mac; it also uses MLX model files rather than the GGUF format you already have.",
        "Suits someone with an Apple Silicon Mac who wants to run vision-language models locally with speculative decoding; skip it entirely on a Linux NVIDIA machine because it cannot run here."),
    "engine:ollama": _lay(
        "A wrapper-style local server for many llama.cpp and mlx-lm backends, with a simple UI and an OpenAI-compatible endpoint.",
        "Easy to install and run for casual chats; the OpenAI-compatible endpoint is the same shape as a local llama.cpp serve, so no setup beyond the wrapper.",
        "It is a wrapper, not an engine of its own: it does not carry per-engine knobs, the per-backend speed numbers come from llama.cpp or mlx-lm behind it, and it is not measured on this machine by Saint.",
        "Suits someone on Linux, Windows, or macOS who wants a simple local use with OpenAI-style endpoints; skip it if you need per-engine knobs or want to compare backends directly."),
    "engine:lm-studio": _lay(
        "A wrapper-style local server with a GUI, bundled llama.cpp and MLX builds, and an OpenAI-compatible endpoint.",
        "Easy single-user use on Windows and macOS; the GUI and the endpoint stay the same shape as a llama.cpp serve, and it does not require separate tooling.",
        "It is a wrapper, not an engine of its own: it carries no per-engine knobs of its own, per-backend speed comes from the bundled llama.cpp or MLX build, and it is not measured on this machine by Saint.",
        "Suits a Mac or Windows user with a simple GUI who wants OpenAI-style local endpoints; skip it for scripted workflows that need per-engine knobs."),
    "engine:mlx-lm": _lay(
        "The explicit serving side of the MLX framework, the mlx-lm runtime for Apple Silicon Macs.",
        "Metal-native speed on Apple Silicon; the same runtime as the mlx row, used explicitly as the serving-side alias.",
        "Apple Silicon macOS only, so it cannot run on this Linux NVIDIA machine; it is the same engine as mlx rather than a separate one.",
        "Suits someone with an Apple Silicon Mac who wants Metal-native speed; skip it on a Linux NVIDIA machine."),
    "engine:localai": _lay(
        "An OpenAI-compatible local server for many backends, including llama.cpp-class and MLX-class loaders.",
        "Runs the same OpenAI-style endpoint across backends; useful for quick demos and single-user API access.",
        "No per-engine knobs, no measured speed by Saint; the backend in front is llama.cpp-class or MLX-class, so speed is whatever that backend does.",
        "Suits a single-user API session on Linux, Windows, or macOS; skip it if you already have a tuned per-engine wrapper."),
    "engine:tgi": _lay(
        "A Hugging Face text-generation-inference server with an OpenAI-compatible endpoint and safetensors/AWQ/GPTQ support.",
        "Built for single-user or agent-loop endpoints; loads HF-style safetensors weights rather than GGUF.",
        "Heavier setup; not measured by Saint on this machine; GGUF support is limited or absent.",
        "Suits someone with HF-style safetensors weights wanting an agent-loop endpoint; skip it for GGUF users."),
    "engine:foundry-local": _lay(
        "Microsoft's local runtime that runs ONNX-format models on CPU, GPU, or NPU hardware, available on Windows x64 and arm64 and macOS 15+ on Apple Silicon.",
        "Can use NPU hardware for efficient inference on supported machines, runs ONNX models which are a widely supported format, and is backed by Microsoft.",
        "It uses ONNX files rather than the GGUF format you already have, so you would need different model files; it is not available on Linux, and its performance with your specific models is not measured on this machine yet.",
        "Suits someone on Windows or macOS who has or wants ONNX model files and wants to use NPU acceleration; skip it if you only have GGUF files or are on Linux."),
    "engine:litert-lm": _lay(
        "Google's on-device runtime for .litertlm model files (used by Gemma and similar models), supporting macOS on Apple Silicon, Windows including Intel NPU through OpenVINO, and other platforms.",
        "Supports Intel NPU on Windows through OpenVINO for hardware-accelerated inference, runs Google's Gemma and compatible models on-device, and works across macOS and Windows.",
        "It uses .litertlm files rather than GGUF, so you need different model files; it is not available on Linux; and its performance on your hardware is not measured on this machine yet.",
        "Suits someone on Windows with an Intel NPU or on macOS who wants to run Gemma or compatible models locally; skip it if you need GGUF support or are on Linux."),
    "engine:geniex": _lay(
        "Qualcomm's runtime for Snapdragon X laptops that runs GGUF models on the Hexagon NPU, Adreno GPU, or CPU, and also supports Qualcomm AI Hub bundles on the NPU.",
        "Can use the Hexagon NPU on Snapdragon X for efficient local inference, supports GGUF format so your existing model files may work, and runs on Windows on Snapdragon.",
        "It only works on Windows on Snapdragon X laptops, so it is not available on this Linux NVIDIA machine or on most desktops; NPU performance with specific models is not measured on this machine yet.",
        "Suits someone with a Snapdragon X laptop on Windows who wants to run GGUF models using NPU acceleration; skip it if you are on Linux, macOS, or non-Snapdragon hardware."),
    "engine:fastflowlm": _lay(
        "A runtime that runs local text models on AMD XDNA2 NPUs, installed from a shared catalog with pinned files and hashes for reproducibility.",
        "Uses the AMD XDNA2 NPU for hardware-accelerated inference, the shared catalog with pinned files and hashes gives reproducible installs, and it works on both Windows 11 x64 and Linux x64.",
        "It requires a prepared AMD XDNA2 NPU which is specific hardware you may not have, it is not measured on this machine yet, and the pinned catalog means updates are controlled rather than rolling.",
        "Suits someone with an AMD XDNA2 NPU on Windows 11 or Linux who wants reproducible local model serving on that hardware; skip it if you do not have an AMD XDNA2 NPU."),
    "engine:lamq": _lay(
        "LookAtMyQuant (command lamq) is a quantization compiler with Apple Silicon (MLX/Swift) and NVIDIA CUDA runtimes that uses its own distilled and compiled checkpoints rather than standard GGUF files.",
        "Offers tiered checkpoints from about 3.5 GB to 18.6 GB of peak RAM or GPU memory for models like Qwen4-35B-A3B, supports disk-streaming splits that keep hot experts in memory and read cold experts from storage, and works on both Apple Silicon and NVIDIA CUDA.",
        "Its checkpoints are not the current GGUF files so output changes, the published speed figures in its README are from an M5 Max and an H100 and are not measured on this machine yet, and you need its specific compiled checkpoints on disk.",
        "Suits someone who wants tiered memory footprints for large MoE models and can accept different output from their current GGUF files; skip it when output must stay token-identical or when you cannot store additional compiled checkpoints."),
    "method:turboquant_kv": _lay(
        "TurboQuant KV cache compression (turbo3 or turbo4) stores the saved keys and values of past tokens in a compressed form, using up to about 4.3x less memory per Atomic Chat's README.",
        "Frees significant memory during generation which can allow longer contexts or larger models on the same hardware, and it is opt-in so you only use it when you want the memory savings.",
        "It changes output compared to the standard KV cache, it needs an engine build that has it (the atomic llama.cpp fork), it cannot stack with another KV cache type or attention change because they share the same KV layout lane, and it is not measured on this machine yet.",
        "Suits someone who needs more context or a larger model on limited memory and accepts that output will differ; skip it when output must stay token-identical or when your engine build does not include TurboQuant support."),
    "engine:ult": _lay(
        "Ult v0.2 is a Windows-first fast local inference engine whose C++ server is currently Windows-focused, with project-reported about 60 tok/s on Qwen4-35B-A3B and fast speculative decoding on small models.",
        "Reported fast local decode (about 60 tok/s on Qwen4-35B-A3B) and fast speculative decoding on small models; this entry is catalog/advice-only and the numbers come from project reports, not Saint measurements.",
        "The C++ server is Windows-focused right now, Linux support is not live-benchmarked by Saint, and real speed depends on GPU, weight format and draft acceptance. Catalog/advice-only: not live-benchmarked on Linux yet, and " + _NOT_MEASURED + ".",
        "Suits Windows users who want to try a fast C++ local server themselves; Linux users should treat it strictly as advice-only until it is benchmarked on Linux. Skip it if you need Saint-verified Linux numbers today."),
    "engine:qwengine-2": _lay(
        "Qwengine 2.3 (v2.3, released 2026-12-22 superseding v2.2) is a high-VRAM NVIDIA-only inference engine using DFlash2 plus a suffix cache, aimed at big GPUs like the RTX 3090, 4090 and 5090.",
        "DFlash2 plus suffix caching has a project-reported ~40% suffix-cache hit rate on repeated code. Verified v2.3 notes add continuous batching (--max-batch 1..8, default 1 unchanged, with host-RAM KV spill) and opt-in FP8/NVFP4 QSA indexer block keys (--idx-keys bf16|fp8|fp4, default bf16); v2.2 notes fixed RTX 3090/3090 Ti SM86 MoE prefill NaN, native Windows builds, multi-turn prefix cache reuse and added Anthropic /v1/messages vision. Catalog/advice-only and " + _NOT_MEASURED + ".",
        "NVIDIA-only and big-GPU oriented (24 to 32 GB cards like 3090/4090/5090), so project-reported results are not directly comparable to 16 GB cards, and suffix-cache benefit drops when code does not repeat. FP8/NVFP4 indexer keys are opt-in precision changes. Not live-benchmarked by Saint.",
        "Suits owners of 24 GB or larger NVIDIA cards running repetitive coding, agent or batched workloads. Skip it on 16 GB cards or non-NVIDIA hardware. Saint never recommends the default abliterated qwengine checkpoint; only untouched base weights via --model-dir may ever be suggested."),
    "hint:tree_draft_long_context": _lay(
        "A policy warning that tree-based speculative decoding can lose speed once the conversation reaches long context (32K-40K+ tokens).",
        "It keeps you from turning on tree drafting and accidentally getting slower decode at long context, and points to separating context KV attention from the draft-tree mask as the fix.",
        "Verify passes over draft trees attend over the whole KV cache plus candidate tree branches; when context KV attention is not separated from the draft-tree mask, long 32K-40K+ contexts inflate attention work per verify step. Advice-only policy note, " + _NOT_MEASURED + ".",
        "Anyone using or recommending tree-based drafting (for example DFlash2 trees or EAGLE trees) on long prompts; skip tree drafting at 32K-40K+ tokens unless the engine separates context KV attention from the draft-tree mask."),
    "method:thinking_budget": _lay(
        "A runtime cap or nudge on how long a reasoning model thinks before answering, set with the server flag --reasoning-budget N (a token budget for thinking) or a --logit-bias on the end-of-thinking token.",
        "Shorter thinking means a faster finished answer, it requires zero weight edits to the model, it is opt-in and easy to undo by restarting without the flag, and it applies at server start so no mid-session changes are needed.",
        "Shorter thinking can lower answer quality on hard problems because the model has fewer tokens to reason through, and it changes output compared to running without the flag.",
        "Suits someone who wants faster responses and can accept slightly lower quality on complex problems, or who wants to experiment with the speed-quality trade-off; skip it when answer quality on hard problems matters more than response time."),
    "hint:thinking_budget": _lay(
        "A hint card explaining that a thinking budget changes wall-clock time to a finished answer rather than tokens per second, because it caps how many tokens the model spends thinking before it starts answering.",
        "It gives you a direct knob to trade answer quality for faster finished responses, it is easy to set at server start and easy to undo by restarting without the flag, and it needs no changes to the model file itself.",
        "It does not make each token faster (tokens per second stays the same), it can lower quality on hard problems where more thinking helps, and it changes output compared to running without any budget set.",
        "Suits someone who notices that reasoning models take too long to finish and wants to cap the thinking phase; skip it when you need the best possible answer on complex problems regardless of wait time."),
    "hint:gguf_audit": _lay(
        "A read-only check of a model file that produces a SHA-256 fingerprint to compare with a pin you trust, plus a header and tokenizer sanity scan and fingerprints of the rows for control tokens like the end-of-thinking tag.",
        "It never edits or repairs the file so it is completely safe to run, it gives you a concrete fingerprint to compare against a known-good pin, and the header and tokenizer scan can catch obvious file corruption or tampering.",
        "A mismatch means the file differs from your pin but not necessarily that it is harmful, and reading a large file takes a while for the full hash so it is not instant on multi-gigabyte models.",
        "Suits someone who wants to verify that their model file matches a trusted fingerprint before loading it; skip it if you already trust the file source and do not need verification."),
})


# P24: lay terms for the two ladder rows that have no upgrade or engine key.
LAY.update({
    "ladder:current": _lay(
        "This row is your current engine and settings. If Saint has timing data, it shows the measured baseline; if not, it says no estimate rather than making up a speed.",
        "A measured baseline shows what your setup delivers before a change; without timing data, the row makes clear that a fair speed comparison is not available yet.",
        "Without a measurement there is no speed comparison. Even with one, context length, background load, and temperature can change the result.",
        "Everyone, as the reference point before deciding whether to change anything."
    ),
    "ladder:stacked": _lay(
        "A stacked row shows two or more upgrades applied together. Saint includes a speed only when the recorded results contain numbers for that complete combination; otherwise it says no estimate possible.",
        "A real combined run can help when one upgrade removes a bottleneck left by another, and it shows the interaction directly instead of guessing from separate speed changes.",
        "Upgrades may compete for the same memory bandwidth or memory capacity, so their combination can be slower than either one alone. A stack that changes output stays hidden until you opt in.",
        "People comparing a recorded combination; skip an unmeasured stack rather than treating separate gains as additive."
    ),
})


# P31: verified Laplace advice rows (draft pair, near-optimal verdict,
# Basalt packs, the --moe-cache-mib warning, measured bandwidth).
LAY.update({
    "hint:qwen3_draft": _lay(
        "Pair a small draft model from the same model family with your main model in llama.cpp; the draft guesses tokens and the big model checks them, so the answers stay identical.",
        "Verified on this machine (P30 run M1): Qwen3-8B with the Qwen3-0.6B draft ran 134.3 tok/s versus 64.6 stock, a 2.08x speedup, with output byte-identical to stock under greedy settings.",
        "It only helps when a small same-family draft model is on your disk, it uses extra VRAM for the draft, and the identity holds only with greedy settings.",
        "People running a dense model who already have the small same-family model on disk; skip it for MoE models or when VRAM is tight."),
    "hint:near_optimal": _lay(
        "A verdict that says the stock engine settings already match Saint's tuned plan for this model, so there is nothing worth changing.",
        "It saves you a tuning session and a restart: verified on this machine (P30 run M2), Qwen3-30B-A3B stock auto-fit reached 76.9 tok/s and Saint's offload tuning 75.9, a wash.",
        "It is one measurement on one machine and one prompt set, so a different workload could still leave a little on the table.",
        "Anyone running Qwen3-30B-A3B on this class of hardware; trust it and measure first before changing anything."),
    "hint:basalt_packs": _lay(
        "The Basalt engine runs Qwen4-35B-A3B from its own .basalt packs on a Blackwell card; Saint knows three verified packs and their checksums.",
        "Verified on this machine: after the Dec 14 reboot the NVFP4 pack reached 276.05 tok/s on the SVG+JS prompt under a 13 GiB memory cap (run p31b-cap13g-20261214-025106), up from 140.2 before the reboot, and the all-VRAM STQ 2.75-bit pack reached 322.5 with identical output across reps; the STQ 3.0-bit pack measured 273.7 on Dec 12 before the reboot.",
        "Every pack changes output relative to the GGUF, smaller packs agree with the full model's top token less often (93.7, 91.2 and 90.0 percent), and it needs a Blackwell GPU on Linux.",
        "People with a compute capability 12.x card who accept a labeled output change for a large speed win."),
    "hint:moe_cache_mib_warn": _lay(
        "A warning against the --moe-cache-mib expert cache flag on cards with 16 GB or less VRAM and a PCIe x8 or narrower link.",
        "It is verified on this machine (P29 runs): every configuration with the flag was slower, llama.cpp fell from 71.8 to 49.9 tok/s and ik_llama.cpp from 63.7 to 42.5, with zero cache hits and about 8.8 GB of PCIe uploads per run.",
        "The warning covers the measured hardware class; a wider PCIe link or more VRAM could change the picture, but that is not measured.",
        "Anyone tempted to turn on the MoE expert cache on a 16 GB card with tight RAM; skip the flag there."),
    "hint:measured_bandwidth": _lay(
        "Real measured memory bandwidths beat spec-sheet figures in Saint's planners: pass them with the measured-hardware JSON or the flags.",
        "Verified on this machine: DDR5 read bandwidth measured 55.3 GB/s where the spec sheet says 72, and the PCIe host-to-device link measured 14.2 GB/s, so ceilings built on measurements are more honest.",
        "A measurement covers one machine and one moment; thermals and background load can shift it, so re-measure when the machine changes.",
        "Anyone using roofline or bandwidth-pool numbers to plan an offload split."),
    "hint:autofit": _lay(
        "Auto-fit is the planner for models too big for the card: it splits the expert layers between the GPU and the CPU, picks the KV cache type, context, load mode and batch, and keeps only what fits.",
        "Verified on this machine: the looped Inkling-2-Mini went from about 6 tok/s with the old layout (stopped by the watchdog) to about 50 tok/s with 4 expert layers on the CPU and a q8_0 KV cache, or 49.39 with 6 layers on the CPU and direct I/O at half the RAM.",
        "Its speed figures are estimates from a cost model until Saint measures the top candidates on your machine, and the q8_0 and q4_0 KV options change output and are labeled.",
        "Anyone whose model got a flat 'too big' before; skip it when the model already fits the card comfortably."),
    "hint:time_to_answer": _lay(
        "Time to a finished answer is the wall-clock seconds from sending a prompt to the last answer token, split into prefill, thinking and answer; it sits next to tok/s because it is the number people actually feel.",
        "It catches the case where a model is fast in tok/s but slow in real life because it spends most of the clock thinking, and it medians over seeds and reps so one lucky run does not win.",
        "It needs responses that expose timings or a wall clock; when thinking cannot be separated from the answer it says 'thinking unknown' instead of guessing.",
        "Everyone comparing engines, packs or settings; tok/s stays as the fallback when the run folders have no timing data."),
    "hint:swift_pack": _lay(
        "The Swift-Qwen4-35B-A3B NVFP4 Basalt pack is a fine-tune of the stock model's attention weights, so it is opt-in only and never a default: it appears only when you enable it.",
        "Verified on this machine in one window: 317.95 tok/s median versus 311.85 stock on the SVG+JS prompt, and about 1.08x faster time to a finished answer (median 1.545 s versus 1.81 s over 30 runs); needs Basalt 0.7.0 or newer.",
        "It is a different model, so output changes; long prefill measured about 12 percent lower in a single 2-rep sample (unconfirmed), and the decode edge was within run-to-run noise.",
        "People who opted in on purpose after reading the trade-off; skip it when stock weights must stay."),
    "hint:diagnose": _lay(
        "Diagnose reads the measurements Saint already has (bench rows, server logs, cgroup peaks, memory pressure and swap samples) and names the current bottleneck with the evidence line, a concrete fix and an estimated gain.",
        "Every fix shows the exact change first, asks for your y, goes through the logged and reversible setting path, and is re-measured with a paired A/B; Saint keeps it only when it is better and reverts by itself when it is not.",
        "Estimates carry their basis and are only as good as the data behind them; a fix that cannot be re-measured is printed as a plan instead of applied.",
        "Anyone who wants Saint to find the weakness and resolve it instead of reading logs by hand."),
})


# P27: --defer-ple and TensorFold-inspired advice hints (Update 2, advice only).
LAY.update({
    "control:memory": _lay(
        "The memory size setting: one number, in GiB, for the most RAM Saint's engine launch may use, shown as a bar of your whole RAM (system and apps, /tmp, what Saint can use, what stays free for your desktop).",
        "One slider or one command instead of guessing: the recommended size, the safe max and the hard ceiling are marked, and saving always asks for your explicit y first and logs the old and new values.",
        "Above the safe max your desktop may slow down or swap if Saint fills the space, and a bigger cap is not always faster: on Laplace the engine never used more than about 12.4 GiB even with a 14 GiB cap.",
        "Anyone who wants to give the local model more RAM without reading kernel documentation."),
    "hint:memory_ceiling": _lay(
        "The hard ceiling is your total RAM minus 0.5 GiB: the most Saint will ever put in a launch scope, and on Laplace the size measured safe on Dec 14.",
        "It leaves the kernel room to keep the desktop alive, and Saint's OOM kill inside the scope stops the engine before the whole PC can freeze.",
        "Between the safe max and the ceiling the desktop loses its reserve if Saint fills the cap, and the ceiling was verified on one machine (Laplace) only.",
        "People who measured that their desktop stays calm near the safe max and want the last half GiB for the model."),
})

LAY.update({ "hint:defer_ple": _lay("ik_llama.cpp's --defer-ple flag keeps the big NVFP4 n-gram table (called PLE) on disk and lets the kernel page it in and drop it, instead of copying the whole table into RAM.", "It fits under a 10 GiB memory cap, with a measured peak of 8.93 GiB on one Laplace run, needs no sudo, and leaves the output unchanged.", "It only matters for ik_llama.cpp with NVFP4 files that carry that table, disk reads can add latency on slow drives, and it was measured once on one machine.", "People on 16 GB or smaller RAM budgets running NVFP4 in ik_llama.cpp; skip it with other engines or quants."), "hint:expert_telemetry": _lay("Count which experts tokens route to so the hottest ones can stay in VRAM.", "It tells you where memory helps most and it is read-only, so it changes nothing about your run.", "It adds a small logging overhead, the advice only appears in Update 2, and the live cache is still Update 3 work.", "MoE users who offload experts to CPU or disk and want to know which ones to keep close."), "hint:next_layer_prefetch": _lay("Start reading the next layer's predicted experts from disk early, before the model asks for them.", "It is lossless and changes timing only, so the answers stay the same while reads happen sooner.", "It wastes reads when the forecast misses, it needs engine support, and a live version is Update 3 engine work.", "People streaming experts from SSD or Optane who want fewer stalls between layers."), "hint:layer_major_prefill": _lay("Process long prompts layer by layer so each expert is read once per layer, not once per token; TensorFold measured 147.7 to 51.0 MB per token on a phone.", "It is a big cut in bytes read during long prompts, which can mean faster warmup and less disk traffic.", "It needs engine support, the phone number may not carry over to a desktop GPU, and it has not been measured on Laplace.", "People with long prompts and experts offloaded to CPU or disk who want to reduce repeated reads.") })


LAY_EXPLANATIONS = {
    "engine:llama.cpp": (
        "It helps by giving Saint a broadly compatible, known baseline before comparing alternatives.",
        "GGUF loading and CPU/GPU backends make it a portable reference; no universal speed advantage is measured."),
    "engine:llama.cpp-crossover": (
        "It helps this model because its expert cache keeps frequently used weights closer to the GPU.",
        "The measured cache placement reduces expert-transfer work on this workload; the listed speed result is specific to this machine and build."),
    "engine:qwengine": (
        "It can help supported Qwen4 users because its engine and weight pack are tailored to that model.",
        "Its specialized kernels, NVFP4 weights, DFlash2, and prefix cache target Qwen4 inference; performance is not measured on this machine."),
    "engine:basalt": (
        "It can help a Blackwell setup run large models from .basalt packs, and Basalt v0.10.0 adds project-reported Muse Glimmer 1.5 30B support while Basalt 0.9.0 reported Mistral 5 Nano 95B on a 16 GB RTX 5060 Ti.",
        "Basalt uses pack-specific Blackwell kernels and host-RAM expert offload; Qwen4 numbers are live-verified here, while v0.10.0 Muse Glimmer 1.5 30B features (Meta NVFP4 byte-exact pack, DFlash 2, up to 64 requests, 8-card layer split, --kv nvfp4) and Mistral 5 Nano faster attention and drafter are project-reported, as are the 0.9.0 Mistral figures (80/143 tok/s, ~47 GB RAM needed); none of those are live-benchmarked by Saint."),
    "engine:ult": (
        "It can give Windows users a fast local C++ inference option with reported strong decode and small-model speculative speed.",
        "Ult v0.2 uses a native C++ server with speculative decoding; its ~60 tok/s Qwen4-35B-A3B figure is project-reported, Windows-focused, and not measured or live-benchmarked on Linux by Saint."),
    "engine:qwengine-2": (
        "It can speed up repeated-code or concurrent agent workloads on high-VRAM NVIDIA cards through DFlash2, suffix cache hits and 2.3 continuous batching.",
        "Qwengine 2.3 (superseding 2.2 on 2026-12-22) pairs DFlash2 and a suffix cache (reported ~40% hit rate on repeated code) with --max-batch 1..8 and opt-in --idx-keys fp8/fp4; 2.2 fixed SM86 MoE prefill NaN on 3090/3090 Ti, Windows builds, prefix reuse and /v1/messages vision. All are project-reported, catalog/advice-only, and not measured by Saint."),
    "hint:tree_draft_long_context": (
        "It helps you avoid slower decoding at long context when using tree-based speculative drafting.",
        "Draft-tree verification must mask KV positions across context and tree branches; without separating context KV attention from the draft-tree mask, attention cost grows at 32K-40K+ tokens. This warning is advice-only and not measured on this machine."),
    "engine:vllm": (
        "It can help when many requests share a server because it is designed to serve them together.",
        "Continuous batching and automatic prefix caching can reuse accelerator work across requests; performance is not measured on this machine."),
    "engine:sglang": (
        "It can help agent workloads because it has features for repeated structured requests and shared prefixes.",
        "Request scheduling, prefix caching, and supported drafting reduce repeated inference work in applicable workloads; performance is not measured here."),
    "engine:ik_llama.cpp": (
        "It can help CPU-heavy users because its low-bit formats and CPU paths target tight-memory systems.",
        "Low-bit weights reduce bytes per parameter and CPU-focused execution can suit MoE offload; hybrid-GPU speed is not measured consistently here."),
    "engine:buckwell": (
        "It may help a Basalt user because its added tiers offer alternative expert-placement choices.",
        "The patch changes expert loading and draft verification behavior; the cited tier speed is author-reported, not measured by Saint."),
    "engine:tensorrt-llm": (
        "It can help a tuned NVIDIA deployment by exposing hardware-specific inference optimizations.",
        "TensorRT-LLM compiles and schedules inference for NVIDIA hardware; benefit for this model and machine is not measured."),
    "engine:exllamav3-tabbyapi": (
        "It can help a single-user, memory-limited GPU by using weight formats aimed at quality per byte.",
        "EXL3 quantization reduces resident weight size, potentially allowing higher-quality weights within VRAM; performance is not measured here."),
    "engine:ktransformers": (
        "It can help large-model users with suitable Intel servers by splitting work between CPU and GPU.",
        "CPU/GPU MoE placement can fit more experts in host memory, while AMX accelerates supported CPU operations; performance is not measured here."),
    "engine:mlx": (
        "It can help Mac users because it uses Apple's native acceleration for local models.",
        "MLX maps tensor operations to Apple Silicon and Metal; performance on this machine is not measured and this host is unsupported."),
    "engine:koboldcpp": (
        "It can help casual chat users by bundling a simple interface with the inference engine.",
        "The integrated server/UI reduces setup steps rather than establishing a decode-speed gain; speed is not measured here."),
    "engine:mistral.rs": (
        "It can help deployments that prefer a self-contained Rust program and load-time quantization.",
        "ISQ converts weights to a selected lower precision during loading, trading startup work for lower runtime memory; performance is not measured here."),
    "engine:aphrodite": (
        "It can help serving workloads that need its broader set of model formats.",
        "Format support expands compatible deployments, but its throughput focus may not benefit a single stream; performance is not measured here."),
    "engine:mlc-llm": (
        "It can help users on less common devices because it targets several kinds of hardware.",
        "Model compilation maps operators to Vulkan, CUDA, ROCm, Metal, or WebGPU backends; performance is not measured here."),
    "engine:powerinfer": (
        "It can help compatible sparse models by keeping frequently used neurons on the GPU.",
        "Sparse activation can reduce accelerator work when the model and runtime support it; benefit for this model is not measured."),
    "engine:bitnet.cpp": (
        "It can help BitNet users because its CPU runtime is built for that model family.",
        "Ternary 1.58-bit weights reduce storage and memory traffic on compatible models; the published speedups are not measured on this machine."),
    "engine:onnxruntime-genai": (
        "It can help deployments that need Windows or NPU support across different hardware.",
        "Execution providers dispatch ONNX graph operations to available CPU, GPU, or NPU backends; performance is not measured here."),
    "engine:openvino-genai": (
        "It can help Intel-only systems by using Intel's runtime for their processors and accelerators.",
        "OpenVINO compiles and dispatches supported graph operations to Intel devices; performance is not measured here."),
    "engine:tensorrt-edge-llm": (
        "It can help edge-device users because it targets Jetson-class hardware rather than desktop servers.",
        "Its runtime targets embedded NVIDIA accelerators and their resource limits; desktop performance is not measured here."),
    "engine:strata": (
        "It can help supported chat workloads, with project-reported Strata v0.2.38 Meta Muse-Glimmer 1.5 30B support across NVIDIA, AMD, Intel Arc and Apple Silicon (M1 to M5), updater improvements, and earlier Mistral 5 Nano 8 GB+ notes.",
        "The curated runtime targets decode-bound workloads; Strata v0.2.38 Muse-Glimmer support, updater improvements and Mistral 5 Nano capabilities are project-reported, catalog/advice-only and not measured on this machine."),
    "engine:project-maya": (
        "It can help run huge MoEs like Mistral 5 Nano or DeepSeek V4.1 Flash 748B on mixed GPU plus system RAM hardware by streaming experts from host RAM instead of fitting them all in VRAM.",
        "Project Maya uses custom Maya-XS / Maya-M / Maya-L MXFP4-family GGUF quants, q8 KV cache, MTP or DSpark drafting and TP=2; figures such as 32.0 tok/s on 748B or 107 tok/s on 2x V100 are community-reported, labeled changes output and not measured by Saint."),
    "engine:llm-smdx": (
        "It can give a very small zero-dependency binary for local GGUF and multimodal inference on Linux x86_64 and Android/Termux without a Python runtime.",
        "The about 4.6 MB pure-C runtime supports CPU plus optional CUDA, Vulkan and OpenGL backends; the 386 tok/s five-core figure is author-reported, technical preview only, and not measured by Saint."),
    "engine:seppia": (
        "It can help users who need unusually long prompts to fit on a modest-memory GPU.",
        "Its KV compression reduces cache residency per token, increasing feasible context; stability and speed are not measured here."),
    "engine:tensorfold": (
        "It can help Apple Silicon, Linux NVIDIA and Linux AMD users run a local OpenAI or Anthropic compatible server without a Python or MLX runtime.",
        "The compiled Zig binary loads published checkpoints directly and runs Metal, CUDA or HIP kernels; accepted drafts are checked against the engine's no-draft reference, and performance here is not measured by Saint."),
    "engine:qengine": (
        "It can help owners of its supported Qwen3.8 model because the engine is specialized for that model.",
        "Model-specific DFlash2 drafting proposes tokens for target verification; performance is not measured on this machine."),
    "engine:ninfer-4090": (
        "It can help researchers reproduce a published Qwen3.8-27B setup on an RTX 4090.",
        "The implementation is tuned for one model/GPU pair; its reported comparison is not measured on this machine."),
    "engine:zedong-qwen38-decode": (
        "It can help researchers study prefix reuse and tree drafting on its documented model and GPU.",
        "The research code replays shared prefixes and tree candidates; it is not a general engine and performance is not measured here."),
    "engine:hyperqwen": (
        "It can help a busy server because its patches target many simultaneous requests.",
        "Concurrent batching aggregates work across requests; its published high-concurrency throughput does not predict single-stream speed."),
    "method:quantization": (
        "It helps a memory-limited computer because a smaller model file needs less room while running.",
        "Lower-bit weight representation reduces parameter bytes and memory traffic; any speed or quality effect is not measured unless stated."),
    "method:expert_cache": (
        "It helps by keeping frequently used experts in fast GPU memory instead of fetching them each time.",
        "Caching reduces host-to-device expert transfers on cache hits; the cited result is measured only for this machine and cache level."),
    "method:kv_cache_type": (
        "It helps long conversations fit because saved attention history takes less memory.",
        "Lower-precision K/V tensors reduce bytes per cached token; speed and quality effects are not measured generally."),
    "method:attention_variant": (
        "It can help by doing attention work with fewer memory transfers.",
        "The alternate attention kernel changes tensor tiling and memory access; the cited baseline passed its identity check, but broader gains are unmeasured."),
    "method:prefix_reuse": (
        "It helps repeated conversations because the shared beginning need not be processed from scratch each time.",
        "Reusing a matching KV prefix skips prefill computation for cached tokens; the same prompt remains output-neutral."),
    "method:speculative_drafting": (
        "It can help when the drafter guesses several next words correctly and the main model checks them together.",
        "Speculative decoding amortizes target-model work over accepted draft tokens; acceptance and end-to-end gain are workload-dependent and unmeasured generally."),
    "knob:verify_width": (
        "It helps when the chosen number of guesses balances useful accepted tokens against wasted checks.",
        "K controls the speculative verification span; the adaptive policy uses measured step times, while manual gains are not measured."),
    "knob:drafter": (
        "It helps when the selected drafter makes useful guesses cheaply for this kind of text.",
        "Draft quality and proposal cost determine speculative acceptance throughput; no drafter is uniformly faster."),
    "knob:early_stop": (
        "It helps when weak guesses can be stopped before spending time on the rest.",
        "Early termination reduces draft-side work when confidence falls; workload benefit is not measured."),
    "knob:cache_prompt": (
        "It helps repeated chats because the server can reuse a matching processed beginning.",
        "A prefix-cache hit reuses stored KV states and avoids corresponding prompt prefill; performance depends on reuse and is not measured here."),
    "knob:n_cache_reuse": (
        "It helps when a returning prompt shifts slightly, because matching pieces may still be reused.",
        "Chunked cache matching can recover partial prefix hits after token shifts; the useful threshold is workload-dependent and unmeasured."),
    "knob:id_slot": (
        "It helps one returning conversation by keeping it with the server slot that remembers its prompt.",
        "Slot affinity preserves per-slot KV cache state across requests; it can reduce repeated prefill, but gains are not measured here."),
    "knob:load_mode": (
        "It can help when disk reads or RAM file caching are slowing model loading or generation.",
        "Direct I/O bypasses page-cache behavior and residency avoids demand reads; the effect on this machine is not measured."),
    "knob:moe_cache_mib": (
        "It helps when a small GPU cache can hold the experts used most often.",
        "The cache trades VRAM for fewer host-to-device expert transfers on hits; only the stated 3072 MiB result is measured here."),
    "knob:moe_cache_cpu_share": (
        "It may help when CPU work can cover some expert-cache misses instead of waiting for transfers.",
        "CPU miss computation overlaps or substitutes for host-to-device movement; performance is not measured on this machine."),
    "knob:cpu_moe": (
        "It helps a model fit when its expert weights would otherwise exceed available GPU memory.",
        "Placing MoE expert tensors in host RAM releases VRAM but adds CPU execution or transfer cost; no speed gain is claimed."),
    "knob:n_cpu_moe": (
        "It helps when moving only some experts to RAM frees enough GPU space without moving them all.",
        "Partial layer offload trades VRAM residency for host-memory access and CPU work; speed depends on the selected layers."),
    "knob:threads": (
        "It helps CPU-assisted work when the server uses the number of cores that actually improves throughput.",
        "Thread count affects parallel CPU kernels and synchronization overhead; the best value is machine-specific and unmeasured."),
    "knob:threads_batch": (
        "It can help long prompts by sharing prompt-processing work across more CPU threads.",
        "Batch-thread parallelism can increase prompt-processing throughput until memory bandwidth or coordination becomes limiting; local gain is unmeasured."),
    "knob:numa": (
        "It can help multi-zone servers by keeping CPU work near the memory it uses.",
        "NUMA placement reduces remote memory-zone access when locality is configured correctly; benefit is not measured on a single-zone machine."),
    "knob:batch_size": (
        "It can help long prompts or busy servers by processing more tokens together.",
        "A larger logical batch can improve accelerator utilization and amortize launch overhead, subject to buffer and VRAM limits."),
    "knob:ubatch_size": (
        "It can help prompt processing by choosing a chunk size that fits memory and keeps the GPU busy.",
        "Physical microbatching sets per-pass tensor sizes and memory use; throughput and recurrent-model identity effects are not measured here."),
    "knob:flash_attn": (
        "It can help by doing attention with less memory traffic, especially on long prompts.",
        "Flash attention tiles attention computation to reduce intermediate memory reads/writes; the local baseline passed identity checks, broader effects are unmeasured."),
    "knob:cache_type_k": (
        "It helps long context fit because the saved keys use fewer bytes per token.",
        "K-cache quantization reduces key-state storage; memory savings are structural, while speed and output effects are not measured generally."),
    "knob:cache_type_v": (
        "It helps long context fit because the saved values use fewer bytes per token.",
        "V-cache quantization reduces value-state storage; actual use depends on the attention backend and its layout."),
    "knob:tensor_split": (
        "It helps when no one GPU has enough memory by spreading the model across several cards.",
        "Tensor split assigns model tensors across devices, increasing aggregate available VRAM; interconnect overhead means speed is not guaranteed."),
    "knob:split_mode": (
        "It can help several GPUs share the model in the way that best matches their memory and connection.",
        "Layer and row splits distribute different units of computation and communication; throughput depends on topology and is not measured here."),
    "knob:model_draft": (
        "It can help when a small related model makes good guesses for the larger model to verify.",
        "The auxiliary draft model proposes candidate tokens; target verification preserves target decisions, while acceptance and speed are workload-dependent."),
    "knob:spec_type": (
        "It helps by letting a workload use the kind of draft guesses that fit its text and model.",
        "Speculative algorithms differ in proposal generation and verification cost; no scheme is a general speed win and unmeasured schemes stay unclaimed."),
    "knob:spec_draft_n_max": (
        "It can help by choosing a draft length that captures useful guesses without checking too many rejected ones.",
        "Draft length controls proposal work and target verification cost; the optimum depends on acceptance rate and is not measured here."),
    "knob:ctx_size": (
        "It helps when a prompt or conversation is longer than the current limit.",
        "Context capacity sets the maximum token sequence and KV allocation; raising it consumes memory rather than increasing token generation speed."),
    "upgrade:ngram-mod": (
        "It can help on text with repeated patterns because prior token sequences provide cheap guesses.",
        "N-gram lookup proposes candidates for target verification; recorded speed is a cost-model ratio and repeatable output identity is unproven."),
    "upgrade:expert-cache-3gib": (
        "It helps this model by keeping often-used experts in GPU memory rather than repeatedly fetching them.",
        "A 3 GiB expert cache reduces transfer work on hits; the stated throughput is measured on this machine and configuration only."),
    "upgrade:mtp-drafting": (
        "It can help when the model's extra prediction head correctly guesses tokens the main path would produce.",
        "MTP proposes candidates for greedy target verification; the reported speed ratio is measured here, but output changed in the sweep."),
    "upgrade:dflash2-drafting": (
        "It is intended to help by proposing several likely next tokens for the target to verify, but it did not help in the recorded run.",
        "DFlash2 proposal plus target verification adds work when acceptance is insufficient; the local sweep measured it slower than no drafting."),
    "upgrade:ngram-mod-mtp-stack": (
        "It can help if combining two guess sources gives the target more acceptable tokens per step.",
        "The stacked proposal path incurs both drafter costs; the local ratio is a cost-model estimate and output identity is changed."),
    "hint:ngram-ram-residency": (
        "It may help n-gram drafting by avoiding disk-backed table access while generating.",
        "Keeping the lookup table resident avoids memory-mapped page faults; this is one community run, not measured by Saint."),
    "hint:prefix-reuse": (
        "It helps repeated long prompts because the shared beginning is processed once and reused.",
        "Prefix caching reuses KV state and skips repeated prefill; the behavior is output-neutral for the same prompt."),
    "engine:atomic-llama-cpp-turboquant": (
        "It can help memory-limited users fit more context or a larger model by shrinking saved attention state.",
        "TurboQuant compresses KV tensors; the stated footprint is from the project's README, and local speed/quality is not measured."),
    "engine:prismml-llama.cpp": (
        "It helps users run Bonsai models that ordinary llama.cpp builds cannot load.",
        "Its custom tensor types and loader enable those model files; performance and quality are not measured on this machine."),
    "engine:mlx-vlm": (
        "It can help Mac users run local vision-and-text models with Apple hardware acceleration.",
        "MLX maps multimodal model operations to Apple Silicon; speed and quality for this workload are not measured here."),
    "engine:ollama": (
        "It can help casual chat users by bundling a simple interface with a local llama.cpp or mlx-lm backend.",
        "The wrapper carries no per-engine knobs of its own; speed comes from the backend beneath it and is not measured here."),
    "engine:lm-studio": (
        "It can help a Mac or Windows casual user by bundling a GUI with a local llama.cpp or mlx-lm backend.",
        "The wrapper carries no per-engine knobs of its own; speed comes from the bundled backend and is not measured here."),
    "engine:mlx-lm": (
        "It can help Apple Silicon Mac users by providing the Metal-native serving side of the MLX framework.",
        "MLX maps tensor operations to Apple Silicon; performance with this workload is not measured."),
    "engine:localai": (
        "It can help single-user API sessions by running OpenAI-compatible endpoints on one local machine.",
        "The server dispatches requests to available backends; llama.cpp-class and MLX-class speeds are not measured here."),
    "engine:tgi": (
        "It can help HF-style users by serving safetensors weights through an OpenAI-compatible endpoint.",
        "The server dispatches HF-style weights; GGUF support is limited or absent, and performance is not measured here."),
    "engine:foundry-local": (
        "It can help supported Windows or Mac users use local ONNX models and available NPUs.",
        "ONNX execution providers dispatch graph operations to supported accelerators; performance with these models is not measured."),
    "engine:litert-lm": (
        "It can help supported device users run compatible Gemma models locally, including on an Intel NPU.",
        "LiteRT-LM executes its model format through available platform backends; performance on this machine is not measured."),
    "engine:geniex": (
        "It can help Snapdragon laptop owners use their built-in NPU for compatible local models.",
        "The runtime dispatches inference to Hexagon, Adreno, or CPU backends; model-specific NPU speed is not measured here."),
    "engine:fastflowlm": (
        "It can help AMD XDNA2 owners use their NPU with repeatable, pinned model installs.",
        "Pinned artifacts improve install reproducibility and XDNA2 executes supported inference operations; performance is not measured here."),
    "engine:lamq": (
        "It can help fit large MoE models by offering compiled checkpoints with different memory footprints.",
        "Quantized/compiled checkpoints and disk-streamed expert splits trade compute, storage, and memory; published speeds are not measured here."),
    "method:turboquant_kv": (
        "It can help fit a longer conversation or larger model by using less memory for attention history.",
        "TurboQuant compresses KV tensors; the claimed footprint is from its README, while local speed and quality are not measured."),
    "method:thinking_budget": (
        "It can help finish sooner by asking a reasoning model to spend fewer tokens thinking.",
        "The cap limits pre-answer generation, reducing total tokens rather than increasing per-token throughput; local quality impact is not measured."),
    "hint:thinking_budget": (
        "It helps when the wait is mostly the model thinking, by setting a limit on that phase.",
        "A reasoning-token cap changes wall-clock work and output length, not tokens-per-second; local quality impact is not measured."),
    "hint:gguf_audit": (
        "It helps check whether a model file is the trusted one before it is loaded.",
        "SHA-256 comparison verifies byte identity to a trusted pin, while header and tokenizer checks detect structural inconsistencies; it does not prove safety."),
    "ladder:current": (
        "It helps show what your current setup actually delivers before you decide whether to change anything.",
        "A live measurement establishes the baseline for comparison; it is one observed setup, not a prediction for other workloads."),
    "ladder:stacked": (
        "A complete recorded run can show whether the upgrades help together or interfere, including contention for memory bandwidth; Saint never multiplies or composes separate speed estimates to create this row.",
        "Prompt and decode values come directly from the recorded combination; Saint never multiplies separate factors. The memory verdict uses the stack's declared memory requirements, or reports unknown when those requirements are missing; only a Saint-timed run on this machine is labeled measured."),
    "hint:qwen3_draft": (
        "It can help a supported dense model by letting a small same-family model guess tokens cheaply.",
        "Draft-model proposals are checked by the target; the stated 2.08x result is a measured, greedy-settings result for this specific setup."),
    "hint:near_optimal": (
        "It helps avoid a risky tuning change when the measured stock setup is already close to the tuned plan.",
        "The local comparison found no advantage beyond measurement variation for the tested prompt set; it is not a universal result."),
    "hint:basalt_packs": (
        "It can help supported Blackwell users by offering model packs tuned for that engine and GPU.",
        "Pack-specific low-bit kernels and placement affect throughput and agreement; all cited results are for named local runs, not general guarantees."),
    "hint:moe_cache_mib_warn": (
        "It helps avoid enabling a cache that made the tested small-VRAM, narrow-link setup slower.",
        "The measured configurations had zero cache hits and substantial PCIe traffic; the warning is limited to tested hardware and workload."),
    "hint:measured_bandwidth": (
        "It helps planners use the bandwidth this computer can really deliver instead of an optimistic label.",
        "Measured read and transfer rates bound the memory model more accurately than peak specifications; measurements vary with load and conditions."),
    "hint:autofit": (
        "It helps a model that will not fit by finding a combination of settings that stays within available memory.",
        "Auto-fit searches candidate offload, cache, context, and batch configurations; reported speeds remain estimates until benchmarked."),
    "hint:time_to_answer": (
        "It helps compare how long a complete answer takes, not just how quickly tokens appear.",
        "Separating prefill, reasoning, and answer wall time captures phases that tokens-per-second omits; timing quality depends on available measurements."),
    "hint:swift_pack": (
        "It may help opted-in users on this workload, but the measured decode edge is within run-to-run noise.",
        "The pack is fine-tuned and changes weights; the single-window timing comparison does not establish a reliable speedup."),
    "hint:diagnose": (
        "It helps turn existing measurements into a specific, checked fix instead of manual log hunting.",
        "Evidence-based diagnosis proposes reversible changes and uses paired A/B measurement; estimates are only as reliable as their inputs."),
    "control:memory": (
        "It helps set a clear RAM limit so the model has room without guessing at a safe amount.",
        "The launch memory cap constrains the process scope; a higher cap does not improve throughput if the workload does not use it."),
    "hint:memory_ceiling": (
        "It helps keep a small reserve for the operating system while setting a firm upper limit for the model.",
        "The ceiling derives from total RAM minus a reserve; safety was verified on Laplace only and is not universal."),
    "hint:defer_ple": (
        "It helps lower RAM use by letting the operating system bring expert-table pages in only when needed.",
        "Deferred PLE uses demand-paged file-backed mappings instead of eagerly resident table memory; 8.93 GiB is one measured run, with disk latency risk."),
    "hint:expert_telemetry": (
        "It helps show which experts are used most, so a later cache can prioritize the right ones.",
        "Routing counts estimate expert frequency but do not change placement; telemetry overhead and any speed effect are not measured here."),
    "hint:next_layer_prefetch": (
        "It can help hide disk waits by starting likely expert reads before the next layer needs them.",
        "Asynchronous prefetch overlaps storage I/O with current-layer computation; effectiveness depends on prediction accuracy and is not measured here."),
    "hint:layer_major_prefill": (
        "It can help long prompts by avoiding repeated reads of the same offloaded experts for every prompt token.",
        "Layer-major traversal reuses loaded experts across token positions, reducing transfer bytes; the cited phone result does not measure this machine."),
}

for _key, (_why, _technical) in LAY_EXPLANATIONS.items():
    LAY[_key]["why"] = _why
    if "not measured" not in _technical.lower():
        _technical += " Other speed effects are not measured on this machine."
    LAY[_key]["technical"] = _technical



def lay(key):
    """The lay-terms entry for key ("engine:x", "method:y", "knob:z",
    "upgrade:w", "hint:h"), or None when the key has no entry."""
    entry = LAY.get(key)
    return dict(entry) if entry is not None else None


def lay_lines(key, indent="  ", technical=False):
    """Render the lay explanation, or [] if unknown.

    The lay reason, pros, and cons are shown by default. Technical detail is
    included only when technical is true, so a dropdown or --technical can
    reveal it without crowding the plain view.
    """
    entry = LAY.get(key)
    if entry is None:
        return []
    lines = [indent + "what: " + entry["what"],
             indent + "why it helps: " + entry["why"],
             indent + "pros: " + entry["pros"],
             indent + "cons: " + entry["cons"],
             indent + "who it suits: " + entry["who"]]
    if technical:
        lines.insert(2, indent + "technical: " + entry["technical"])
    return lines


def lay_problems(entries=None):
    """Missing or too-short lay text, as a list of strings; an empty list
    means every entry is complete. Used by the renderers' tests so a new
    action, method or engine added without text fails loudly."""
    entries = LAY if entries is None else entries
    out = []
    for key, entry in sorted(entries.items()):
        for field in LAY_FIELDS:
            value = (entry or {}).get(field)
            if not isinstance(value, str) or \
                    len(value.strip()) < LAY_MIN_LEN:
                out.append("%s: field %r is missing or shorter than a "
                           "sentence" % (key, field))
    return out


THINKING_LABEL = ("opt-in, output-changing: shorter thinking can lower "
                  "answer quality on hard problems")


def thinking_budget_hint(is_reasoning_model=False, budget_tokens=None,
                         think_end_token_id=None, bias=None):
    """The thinking-budget hint for reasoning models.

    is_reasoning_model: whether the loaded model is a reasoning model.
    budget_tokens: maximum number of thinking tokens to allow; 0 ends
    thinking immediately.
    think_end_token_id: the token id that signals end-of-thinking.
    bias: a numeric logit bias to apply at that token id (positive or
    negative).
    """
    if not is_reasoning_model:
        return {"applies": False, "advice": ADVICE_ONLY,
                "reason": "not a reasoning model"}

    if budget_tokens is not None:
        if isinstance(budget_tokens, bool) or \
                not isinstance(budget_tokens, int) or \
                budget_tokens < 0:
            raise ValueError("budget_tokens must be a non-negative int, "
                             "got %r" % (budget_tokens,))

    if think_end_token_id is not None:
        if isinstance(think_end_token_id, bool) or \
                not isinstance(think_end_token_id, int) or \
                think_end_token_id < 0:
            raise ValueError("think_end_token_id must be a non-negative "
                             "int, got %r" % (think_end_token_id,))

    if bias is not None:
        if isinstance(bias, bool) or not isinstance(bias, (int, float)):
            raise ValueError("bias must be a number, got %r" % (bias,))

    if bias is not None and think_end_token_id is None:
        raise ValueError("bias requires think_end_token_id to be set")
    if think_end_token_id is not None and bias is None:
        raise ValueError("think_end_token_id requires bias to be set")

    suggested_flags = []

    if budget_tokens is not None:
        suggested_flags.append("--reasoning-budget %d" % budget_tokens)

    if think_end_token_id is not None and bias is not None:
        if bias >= 0:
            bias_str = "%d+%s" % (think_end_token_id, bias)
        else:
            bias_str = "%d-%s" % (think_end_token_id, abs(bias))
        suggested_flags.append("--logit-bias %s" % bias_str)

    if budget_tokens == 0:
        hint_text = ("set budget to 0 to end thinking immediately; the "
                     "model will produce an answer without any reasoning "
                     "tokens")
    elif budget_tokens is not None:
        hint_text = ("limit thinking to %d tokens to reduce latency at "
                     "the cost of reasoning depth" % budget_tokens)
    else:
        hint_text = ("consider setting a thinking budget or logit bias on "
                     "the end-of-thinking token to control reasoning "
                     "length")

    return {
        "applies": True,
        "label": THINKING_LABEL,
        "advice": ADVICE_ONLY,
        "output_changing": True,
        "opt_in": True,
        "suggested_flags": suggested_flags,
        "hint": hint_text,
        "measures": "wall-clock time to a finished answer, not tokens per second",
        "lay": lay("hint:thinking_budget"),
    }
