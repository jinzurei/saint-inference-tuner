"""Shared plain-language coverage for Update 2 advice features."""

from . import oslayer


# Fields describe the feature's current evidence and limits, not promised gains.
WHY_COVERAGE = {
    "speed-levers": (
        "It connects the existing speed evidence to stock-weight tuning levers, so you can focus on changes that match the observed bottleneck.",
        "It keeps advice tied to retained measurements and avoids suggesting a weight change.",
        "Old or incomplete measurements may not describe your current workload or machine.",
        "Reads saved benchmark summaries and derives recommendations; it does not run a benchmark.",
    ),
    "upgrade-stacker": (
        "It lays out compatible engine and method choices together instead of making you combine them by guesswork.",
        "It exposes combinations and known constraints before you change a launch setup.",
        "The matrix is not a measurement, and compatibility depends on your actual build and hardware.",
        "Evaluates the caller-selected engine and methods against the local compatibility matrix; no engine is started.",
    ),
    "prompt-cache": (
        "It spots repeated prompt prefixes that may be reusable, helping you decide whether cache reuse is worth checking.",
        "It analyzes supplied prompt text locally and can show repetition rather than relying on memory.",
        "Repeated text alone does not prove a running engine will reuse a cache or become faster.",
        "Compares caller-supplied prompts and token-prefix lengths; it does not inspect a live server cache.",
    ),
    "reuse-hints": (
        "It estimates whether caller-described n-gram or prefix reuse could fit in memory before you test a method.",
        "It makes the memory and workload assumptions visible without changing engine settings.",
        "A size estimate cannot prove reuse rate, output identity, or a speed gain.",
        "Uses caller-supplied workload and memory values to estimate residency and prefix opportunities.",
    ),
    "batch-tuning": (
        "It relates batch, thread, and flash-attention choices to the hardware details you provide.",
        "It offers a focused, output-neutral checklist without applying settings.",
        "Best values vary by engine, model, workload, and available memory.",
        "Computes advice from supplied topology and offload inputs; no tuning sweep is run.",
    ),
    "draft-policy": (
        "It compares recorded draft sweeps by workload so a policy can be based on observations rather than a universal guess.",
        "It keeps the decision tied to caller-provided records and shows when evidence is absent.",
        "A replay is only as representative as the records; it does not test a live engine.",
        "Reads supplied sweep records and applies the configured gain and workload rules.",
    ),
    "spec-candidates": (
        "It filters speculative-decoding candidates against the build and model details you supply.",
        "It can rule out mismatched candidates before you spend time building or testing them.",
        "A candidate listing is not proof that the method builds, preserves output, or improves speed.",
        "Checks caller-supplied build inputs against supported candidate requirements; experimental choices are labeled changes output.",
    ),
    "spec-policy": (
        "It lets you inspect draft-length and early-stop decisions from supplied observations before enabling them.",
        "It exposes policy thresholds and keeps the feature opt-in rather than silently changing generation.",
        "The replay cannot establish identity or performance beyond the observations provided.",
        "Replays caller-supplied per-step observations; any generation-changing policy is opt-in and labeled changes output.",
    ),
    "cost-model": (
        "It compares draft choices using the costs and acceptance rates you provide, making the assumptions explicit.",
        "It provides repeatable arithmetic for ranking alternatives without launching an engine.",
        "The result is only as reliable as the supplied costs and acceptance observations.",
        "Computes caller-supplied step-cost and acceptance arithmetic; it does not measure token speed.",
    ),
    "roofline": (
        "It shows whether a workload appears limited by memory bandwidth and whether drafting could break even.",
        "It separates measured inputs from specification-based estimates and exposes the assumptions.",
        "A ceiling is not a speed prediction; inaccurate bandwidth or active-weight inputs can mislead.",
        "Calculates a bandwidth ceiling from supplied active-size and bandwidth inputs, then evaluates the draft-cost guard.",
    ),
    "autofit": (
        "It checks a supplied model and hardware budget before you try a placement that may not fit.",
        "It produces a plan without changing offload, memory, or engine settings.",
        "The plan depends on accurate model metadata and free-memory values; runtime overhead can differ.",
        "Reads model metadata and caller-supplied memory budgets to estimate fit and whole-layer residency.",
    ),
    "cold-experts": (
        "It estimates cache and placement needs for cold MoE experts before you configure their storage.",
        "It can identify alignment, capacity, and pinning considerations from the model file.",
        "Sizing advice does not prove that the engine supports the proposed cache path.",
        "Reads GGUF tensor metadata and computes expert byte ranges and cache-size guidance; it does not move weights.",
    ),
    "cold-stream": (
        "It checks that the in-process streaming path returns the same bytes as its reference path.",
        "It catches a data-path mismatch without touching a model or claiming speed.",
        "Synthetic self-check results do not establish throughput or real-model behavior.",
        "Compares streamed byte slices with in-memory reference rows in process.",
    ),
    "bandwidth-pool": (
        "It makes the PCIe, VRAM, system-memory, and NVMe limits visible when planning expert placement.",
        "It provides a single view of the bandwidth assumptions behind a split.",
        "Inputs and published bandwidth tiers are estimates; actual transfer rates may be lower.",
        "Combines link-width, memory-budget, and bandwidth inputs into a placement plan; it does not benchmark links.",
    ),
    "bandwidth-runtime": (
        "It checks that two expert-offload schemes move the expected bytes and produce the same result.",
        "It can catch implementation inconsistencies without running a model or reporting speed.",
        "The in-process check does not represent real device transfer latency.",
        "Runs two in-process byte-movement schemes and compares their outputs and byte counts.",
    ),
    "dio-check": (
        "It helps decide whether recorded direct-I/O pairs justify keeping or reverting that choice.",
        "It compares paired records rather than treating one run as conclusive.",
        "The result depends on the quality and comparability of the supplied measurements.",
        "Replays caller-supplied paired measurements; no direct-I/O test is started.",
    ),
    "headroom": (
        "It checks whether supplied free memory can cover draft weights, cache, and verification buffers.",
        "It exposes the memory components that make a proposed speculative setup fit or fail.",
        "Free memory and allocations can change after the estimate; it is not a live reservation.",
        "Adds caller-supplied byte counts and compares the total with the supplied free-memory budget.",
    ),
    "optane-experts": (
        "It checks whether a proposed cold-expert directory is on an Optane device before you plan placement.",
        "It keeps the storage-path check read-only and can show the detected device context.",
        "Device detection and directory permissions vary; this does not prove the engine can use the path.",
        "Inspects local device and mount information for a caller-supplied expert directory; it moves no files.",
    ),
    "optane-snapshot": (
        "It checks whether a snapshot directory is on Optane before you choose a storage location.",
        "It can help distinguish a proposed placement from an assumed one without writing a snapshot.",
        "Placement alone does not establish snapshot performance or application compatibility.",
        "Inspects local storage and mount information for the snapshot path; it creates no snapshot.",
    ),
    "tensor-split": (
        "It estimates a tensor split from the GPU and model sizes you provide, highlighting an obvious capacity mismatch.",
        "It makes the requested memory budgets visible before a launch command is assembled.",
        "The simulation does not account for all runtime allocations or establish inter-GPU speed.",
        "Computes a simulated split from caller-supplied GPU memory, bandwidth, and model-size values.",
    ),
    "nvfp4-hints": (
        "It checks caller-provided GPU and file names for a possible NVFP4 match before you choose a model variant.",
        "It provides a file-name and hardware hint without downloading or converting weights.",
        "A naming match does not validate the file contents, quality, or speed on this machine.",
        "Matches supplied GPU capability and model/quantization names against hint rules; the suggestion changes output.",
    ),
    "loop-plan": (
        "It identifies shared-expert storage and cache details that can change how a looped model fits in memory.",
        "It separates logical layers from physical storage using model metadata and optional engine logs.",
        "Incomplete metadata or logs can leave the plan uncertain; no engine behavior is changed.",
        "Reads GGUF headers and optional caller-supplied engine logs to report deduplication and residency facts.",
    ),
    "loop-drafting": (
        "It checks caller-provided pass agreement and shorter-draft choices without starting live self-drafting.",
        "It makes the proposed K choices and evidence inspectable while leaving stock behavior unchanged.",
        "Supplied token runs do not establish general identity or a speed gain; live self-drafting is not part of this feature.",
        "Reuses the loop-plan agreement and K-set rules on caller-supplied inputs; it collects no token runs.",
    ),
    "turboquant": (
        "It shows which listed engines have a documented TurboQuant KV path so you can assess an optional memory tradeoff.",
        "It reports per-engine support without changing the model or server configuration.",
        "Support varies by engine and build, and KV compression can change generated output.",
        "Renders the local per-engine support table; TurboQuant is opt-in and labeled changes output.",
    ),
    "route": (
        "It selects which already-warm server fits a request description, avoiding an unnecessary cold start in the proposed route.",
        "It gives a routing decision from configuration and request metadata without forwarding the request.",
        "The result depends on the configured servers and health inputs; it does not validate a live response.",
        "Applies the configured workload and token rules to choose a warm-pair route; it sends no request.",
    ),
    "gpu-unlock": (
        "It shows available GPU power and clock controls with a rollback path before you decide whether to change them.",
        "It can expose per-GPU limits and a fallback/undo command before any approval.",
        "Changing power or clocks can crash or damage hardware, void a warranty, or lose work; the printed proposal is not a guarantee.",
        "Reads supported GPU control data and prints per-GPU commands; it never executes the change or rollback command.",
    ),
    "graph-bar": (
        "A retained bar makes it clear whether a change is a reproducible improvement over the recorded controls.",
        "It keeps the lossless result and rejected candidates visible with their evidence sources.",
        "Retained measurements may be stale and do not prove speed on another machine or protocol.",
        "Reads retained P14 summary JSON and RESULT.md fields; it runs no benchmark or speed calculation.",
    ),
    "engine-catalog": (
        "It compares engine scope, hardware, formats, and evidence notes before you decide what to investigate.",
        "It keeps trust and compatibility caveats beside the engine descriptions and starts nothing.",
        "The catalog is research guidance, not a local compatibility test or endorsement.",
        "Renders locally stored catalog rows and source references; it does not install, download, or switch engines.",
    ),
    "engine-recommender": (
        "It narrows engine choices using the detected hardware and the workload described in the plan.",
        "It keeps estimates and compatibility considerations together without selecting or starting an engine.",
        "Recommendations are not measurements and may be limited by incomplete local detection.",
        "Builds the recommendation from the guided plan and the registered engine capability data.",
    ),
    "cpu-topology": (
        "It shows CPU and NUMA placement information that can inform thread and memory placement.",
        "It uses a read-only topology report and leaves affinity settings unchanged.",
        "Topology advice is hardware-specific and may be incomplete on non-Linux systems.",
        "Reads available CPU topology interfaces and formats placement guidance; it applies no affinity.",
    ),
    "speedcheck": (
        "It compares recorded A/B pairs so a speed claim can separate prompt work from token generation.",
        "It preserves the pairing and reports on supplied records without starting a measurement.",
        "Recorded pairs can be noisy or unrepresentative and are not new evidence for another machine.",
        "Replays caller-supplied paired timing records with prompt and decode considered separately.",
    ),
    "profile-slow": (
        "It points to slow paths already present in retained summaries so you can inspect likely bottlenecks.",
        "It reuses existing evidence instead of launching a new profile or benchmark.",
        "The review cannot diagnose workloads absent from those retained summaries.",
        "Reads retained NVFP4 MoE and speculative-path summaries and reports their recorded fields.",
    ),
    "time-to-answer": (
        "It compares saved completion records by total time, which can be more useful than token speed alone.",
        "It uses saved responses and does not contact a server.",
        "The estimate only describes the saved records and their recorded workload.",
        "Reads caller-selected completion JSON and computes time-to-answer from its saved timing fields.",
    ),
    "reasoning-guard": (
        "It checks whether the requested context and reasoning budget leave room for the prompt.",
        "It gives a limit warning before a request is made and does not send one.",
        "Token estimates and model context limits must match the model actually in use.",
        "Compares supplied context, prompt, and reasoning token counts with the configured context limit.",
    ),
    "thinking-budget": (
        "It helps choose a bounded thinking budget from the request context rather than silently using an arbitrary value.",
        "It leaves the choice with you and does not change a server setting.",
        "A different budget can change generated output and response time; it is opt-in and labeled changes output.",
        "Calculates a hint from supplied budget inputs; it does not apply the budget to a request.",
    ),
    "memory": (
        "It shows the current memory-cap setting and what a proposed cap means before you choose to save it.",
        "The default view is informational; a setting write requires the existing explicit approval flow.",
        "A cap that is too low can prevent a model from fitting or running correctly.",
        "Reads or proposes the Saint memory-cap value; a write occurs only through an explicit approved action.",
    ),
    "idle-hardware": (
        "It lists idle accelerators and storage that may be relevant before you plan a workload.",
        "It gathers inventory without starting an engine or drafter.",
        "Detected hardware does not guarantee that an engine supports or can use it.",
        "Combines local read-only iGPU, NPU, Optane, and second-GPU checks.",
    ),
    "igpu-check": (
        "It reports whether an integrated GPU is visible before you consider it for a future workload.",
        "It is an inventory check and runs no drafter.",
        "Visibility does not prove that an inference engine supports the device.",
        "Reads available integrated-GPU inventory through the local OS and hardware interfaces.",
    ),
    "npu-check": (
        "It reports visible NPU hardware so you can distinguish detection from actual engine support.",
        "It inventories without starting an engine or model.",
        "A detected NPU has no implied inference adapter or performance result.",
        "Performs a read-only local NPU inventory and reports registered support information.",
    ),
    "second-gpu": (
        "It shows whether a second GPU is visible before you consider a multi-GPU layout.",
        "It reports inventory and advice without allocating model memory.",
        "Detection alone does not prove compatible interconnects, split behavior, or speed.",
        "Reads local GPU inventory and displays a second-device report; it loads no model.",
    ),
    "idle-drafter": (
        "It checks the drafter's basic in-process behavior before you consider spending idle CPU time on it.",
        "It is a bounded local self-check and starts no external engine.",
        "A CPU self-check is not representative of GPU performance or a real model workload.",
        "Runs the local in-process drafter self-check and reports its result without loading model weights.",
    ),
    "ternary-kernel": (
        "It checks that packed ternary values decode consistently with an unpacked reference.",
        "It validates the arithmetic path without claiming a speed gain.",
        "A correctness self-check does not establish kernel performance or model quality.",
        "Compares packed and reference integer-kernel results in process.",
    ),
    "diagnose": (
        "It organizes available symptoms into likely bottlenecks before you choose a next step.",
        "It presents advice before any optional memory-cap change.",
        "A diagnosis is limited by the readings supplied; any setting change remains an explicitly approved separate action.",
        "Combines local observer evidence and caller-selected checks into a diagnosis; it starts no engine.",
    ),
    "findings": (
        "It brings retained Update 2 findings and open evidence into one place for review.",
        "It distinguishes recorded results from work that still needs evidence.",
        "A findings report is not a new experiment and may not apply to a different setup.",
        "Reads checked-in findings and retained summary data; it launches no benchmark.",
    ),
    "find-models": (
        "It locates local model files and estimates fit so you can narrow choices before loading anything.",
        "It scans files read-only and can show why a candidate may or may not fit the reported memory budget.",
        "A file-size estimate does not include every runtime allocation or guarantee the model will load.",
        "Scans configured directories and reads model metadata for a local fit estimate; it does not load model weights.",
    ),
    "output-labels": (
        "It makes output-changing options easier to distinguish from settings intended to preserve generated text.",
        "It gives a visible label and can compare caller-supplied token evidence when provided.",
        "A label is not an output-quality guarantee, and comparisons need matched inputs.",
        "Renders the local knob catalog and optionally compares supplied token IDs or per-position probabilities.",
    ),
    "cliff-replay": (
        "It replays recorded pressure signals so you can see where a warning rule would have fired.",
        "It allows offline review without generating new pressure or changing a system setting.",
        "Replay results do not establish future warning accuracy; the recorded evidence is mixed.",
        "Evaluates supplied or retained event records against the cliff-warning rule; no live monitor is started.",
    ),
}

CLI_FEATURES = {
    "speed-levers": "speed-levers",
    "upgrade-stacker": "upgrade-stacker",
    "prompt-cache": "prompt-cache",
    "reuse-hints": "reuse-hints",
    "batch-tuning": "batch-tuning",
    "draft-policy": "draft-policy",
    "spec-candidates": "spec-candidates",
    "spec-policy": "spec-policy",
    "cost-model": "cost-model",
    "roofline": "roofline",
    "autofit": "autofit",
    "cold-experts": "cold-experts",
    "cold-stream": "cold-stream",
    "bandwidth-pool": "bandwidth-pool",
    "bandwidth-runtime": "bandwidth-runtime",
    "dio-check": "dio-check",
    "headroom": "headroom",
    "optane-experts": "optane-experts",
    "optane-snapshot": "optane-snapshot",
    "tensor-split": "tensor-split",
    "nvfp4-hints": "nvfp4-hints",
    "loop-plan": "loop-plan",
    "loop-drafting": "loop-drafting",
    "turboquant": "turboquant",
    "route": "route",
    "gpu-unlock": "gpu-unlock",
    "graph-bar": "graph-bar",
    "engine-catalog": "engine-catalog",
    "cpu-topology": "cpu-topology",
    "speedcheck": "speedcheck",
    "profile-slow": "profile-slow",
    "time-to-answer": "time-to-answer",
    "reasoning-guard": "reasoning-guard",
    "thinking-budget": "thinking-budget",
    "memory": "memory",
    "idle-hardware": "idle-hardware",
    "igpu-check": "igpu-check",
    "npu-check": "npu-check",
    "second-gpu": "second-gpu",
    "idle-drafter": "idle-drafter",
    "ternary-kernel": "ternary-kernel",
    "diagnose": "diagnose",
    "findings": "findings",
    "find-models": "find-models",
    "output-labels": "output-labels",
    "cliff-replay": "cliff-replay",
}

OS_DIFFERENCES = (
    "Linux: local POSIX paths and Linux-only hardware interfaces may be available.",
    "Windows: drive paths and Windows permissions apply; Linux-only interfaces are not assumed.",
    "macOS: local POSIX paths apply, with privacy permissions potentially limiting file access.",
)


def os_sensor():
    """Detect the OS the same way the commands do, so simulations match.

    Calls oslayer.detect() with no arguments: tests simulate an OS by
    replacing oslayer.detect, and the advice commands detect the same way.
    """
    return oslayer.detect()


def explanation(feature, sensor=None, technical=False):
    """Return user-facing explanation fields for an inventoried feature."""
    if feature not in WHY_COVERAGE:
        raise ValueError("unregistered why-coverage feature: %s" % feature)
    sensor = os_sensor() if sensor is None else sensor
    os_name = sensor.get("os", "unknown") if isinstance(sensor, dict) else "unknown"
    result = {
        "feature": feature,
        "why": WHY_COVERAGE[feature][0],
        "pros": WHY_COVERAGE[feature][1],
        "cons": WHY_COVERAGE[feature][2],
        "os": os_name,
        "os_explanation": "\n".join(
            (oslayer.detected_os_phrase(sensor),) + OS_DIFFERENCES
        ) if os_name != "unknown" else "\n".join(
            (oslayer.UNKNOWN_PHRASE,) + OS_DIFFERENCES
        ),
    }
    if technical:
        result["technical_detail"] = WHY_COVERAGE[feature][3]
    return result


def render_text(feature, sensor=None, technical=False):
    """Render the plain-language section, with technical details only on request.

    On an unknown OS the exact unknown-OS phrase is left to the feature's own
    output (which always prints it), so this text never duplicates that phrase.
    """
    report = explanation(feature, sensor=sensor, technical=technical)
    if report["os"] == "unknown":
        detected = "Detected OS: unknown"
    else:
        detected = "Detected OS: " + oslayer.detected_os_phrase(
            sensor if isinstance(sensor, dict) else {"os": "unknown"})
    lines = [
        "Why it helps: " + report["why"],
        "Pros: " + report["pros"],
        "Cons: " + report["cons"],
        detected,
        "OS differences:",
    ]
    lines.extend("  " + note for note in OS_DIFFERENCES)
    if technical:
        lines.append("Technical detail: " + report["technical_detail"])
    return "\n".join(lines)


def attach_json(report, feature, sensor=None, technical=False):
    """Add plain explanation fields to an existing JSON object without changing its shape."""
    if not isinstance(report, dict):
        raise ValueError("expected a JSON object for why-coverage metadata")
    report["why_coverage"] = explanation(
        feature, sensor=sensor, technical=technical)
    return report


