"""Knob catalog for Saint update 2 (build step 10).

One entry per tunable: its name, the llama-server flag(s) or request field it
maps to, its class, its output label, its value domain, and a one-line plain
description.

Classes:
  per-token    Saint's own engine only; no llama-server flag exists.
  per-request  a JSON request field, set per call, never on the command line.
  restart      a llama-server command-line flag; applying it needs a restart.

Labels start with "output-neutral" or "changes output". Anything that changes
output stays opt-in: knobs_for() hides it unless the caller asks for it.
Nothing here modifies a model file; NVFP4 appears only as a file hint.

Every flag string below was checked against the two reference help files in
bench/kimi-prompts/ref/ (Jin's b12977 build and crossover-0c602eb6 build).
The two files are byte-identical, so no flag is single-build. "--no-mmap" is
NOT in either help file and is therefore not used; direct I/O is expressed
through "-lm/--load-mode dio" or the LLAMA_MOE_CACHE_DIRECT_IO env hint.
"""

CLASSES = ("per-token", "per-request", "restart")

LABEL_NEUTRAL = "output-neutral"
LABEL_CHANGES = "changes output"

KV_CACHE_TYPES = ("f32", "f16", "bf16", "f8_e4m3", "q8_0", "q4_0", "q4_1",
                  "iq4_nl", "q5_0", "q5_1")

LOAD_MODES = ("auto", "none", "mmap", "mlock", "mmap+mlock", "dio")

SPEC_TYPES = ("none", "draft-simple", "draft-eagle3", "draft-mtp",
              "draft-dflash", "draft-dspark", "draft-dflash2",
              "draft-lilicorr", "ngram-simple", "ngram-map-k",
              "ngram-map-k4v", "ngram-mod", "ngram-cache")


def _knob(name, klass, label, domain, description, flags=(), field=None,
          env=None, note=None):
    return {"name": name, "klass": klass, "label": label, "flags": tuple(flags),
            "field": field, "env": env, "domain": domain,
            "description": description, "note": note}


KNOBS = [
    # ---- per-token: Saint's own engine only, no llama-server flag ----
    _knob("verify_width", "per-token", LABEL_NEUTRAL,
          {"type": "int", "min": 0, "max": 7},
          "Verify width K: how many drafted tokens Saint's engine checks per step (0..7)."),
    _knob("drafter", "per-token", "output-neutral, verified at full depth",
          {"type": "choice", "values": ("dflash2", "ngram", "loop-pass")},
          "Which drafter proposes tokens: DFlash2, n-gram, or loop-pass self-draft."),
    _knob("early_stop", "per-token", "output-neutral, verified at full depth",
          {"type": "bool"},
          "Let the drafter stop proposing early when it runs out of steam; the full-depth verify still decides every token."),

    # ---- per-request: JSON request fields, never command-line flags ----
    _knob("cache_prompt", "per-request", LABEL_NEUTRAL,
          {"type": "bool"}, field="cache_prompt",
          description="Reuse the server's prompt cache for this request when the prefix matches."),
    _knob("n_cache_reuse", "per-request", LABEL_NEUTRAL,
          {"type": "int", "min": 0}, field="n_cache_reuse",
          description="Smallest chunk size the server may shift-reuse from the prompt cache for this request."),
    _knob("id_slot", "per-request", LABEL_NEUTRAL,
          {"type": "int", "min": -1}, field="id_slot",
          description="Pin this request to a server slot (-1 lets the server pick); a warm slot keeps its cached prefix."),

    # ---- restart: llama-server command-line flags ----
    _knob("load_mode", "restart", LABEL_NEUTRAL,
          {"type": "choice", "values": LOAD_MODES},
          flags=("-lm", "--load-mode"), env="LLAMA_MOE_CACHE_DIRECT_IO",
          description="How weights reach memory: mmap, direct I/O (dio, or the LLAMA_MOE_CACHE_DIRECT_IO hint), or fully resident."),
    _knob("moe_cache_mib", "restart", LABEL_NEUTRAL,
          {"type": "int", "min": 0}, flags=("--moe-cache-mib",),
          description="GPU cache size in MiB for MoE experts kept on the CPU (0 disables it)."),
    _knob("moe_cache_cpu_share", "restart", LABEL_NEUTRAL,
          {"type": "float", "min": 0.0, "max": 1.0}, flags=("--moe-cache-cpu-share",),
          description="Share of MoE cache misses the CPU computes from host experts instead of uploading, 0 to 1.",
          note="documented as a crossover-build feature, but the flag string appears in both ref help files"),
    _knob("cpu_moe", "restart", LABEL_NEUTRAL,
          {"type": "flag"}, flags=("-cmoe", "--cpu-moe"),
          description="Keep all MoE expert weights on the CPU."),
    _knob("n_cpu_moe", "restart", LABEL_NEUTRAL,
          {"type": "int", "min": 0}, flags=("-ncmoe", "--n-cpu-moe"),
          description="Keep the MoE expert weights of the first N layers on the CPU."),
    _knob("threads", "restart", LABEL_NEUTRAL,
          {"type": "int", "min": -1}, flags=("-t", "--threads"),
          description="CPU threads used during generation (-1 lets the server decide)."),
    _knob("threads_batch", "restart", LABEL_NEUTRAL,
          {"type": "int", "min": -1}, flags=("-tb", "--threads-batch"),
          description="CPU threads used during batch and prompt processing."),
    _knob("numa", "restart", LABEL_NEUTRAL,
          {"type": "choice", "values": ("distribute", "isolate", "numactl")},
          flags=("--numa",),
          description="NUMA placement strategy for CPU work."),
    _knob("batch_size", "restart", LABEL_NEUTRAL,
          {"type": "int", "min": 1}, flags=("-b", "--batch-size"),
          description="Logical maximum batch size."),
    _knob("ubatch_size", "restart", LABEL_NEUTRAL,
          {"type": "int", "min": 1}, flags=("-ub", "--ubatch-size"),
          description="Physical maximum batch size."),
    _knob("flash_attn", "restart", "output-neutral, identity-checked",
          {"type": "choice", "values": ("on", "off", "auto")},
          flags=("-fa", "--flash-attn"),
          description="Flash attention on, off, or auto; numerics can differ, so the identity check decides."),
    _knob("cache_type_k", "restart", LABEL_CHANGES,
          {"type": "choice", "values": KV_CACHE_TYPES},
          flags=("-ctk", "--cache-type-k"),
          description="KV cache data type for K; quantizing the cache changes output."),
    _knob("cache_type_v", "restart", LABEL_CHANGES,
          {"type": "choice", "values": KV_CACHE_TYPES},
          flags=("-ctv", "--cache-type-v"),
          description="KV cache data type for V; quantizing the cache changes output."),
    _knob("tensor_split", "restart", LABEL_NEUTRAL,
          {"type": "string"}, flags=("-ts", "--tensor-split"),
          description="Fraction of the model on each GPU as comma-separated proportions, e.g. 3,1."),
    _knob("split_mode", "restart", LABEL_NEUTRAL,
          {"type": "choice", "values": ("none", "layer", "row", "tensor")},
          flags=("-sm", "--split-mode"),
          description="How the model is split across multiple GPUs."),
    _knob("model_draft", "restart", LABEL_NEUTRAL,
          {"type": "string"}, flags=("-md", "--model-draft"),
          description="Draft model file for speculative decoding; the target model verifies, so output stays the target's."),
    _knob("spec_type", "restart", LABEL_NEUTRAL,
          {"type": "choice", "values": SPEC_TYPES}, flags=("--spec-type",),
          description="Which speculative decoding scheme the server runs; verification keeps output the target's."),
    _knob("spec_draft_n_max", "restart", LABEL_NEUTRAL,
          {"type": "int", "min": 0}, flags=("--spec-draft-n-max",),
          description="How many tokens the server drafts per speculative step."),
    _knob("ctx_size", "restart", LABEL_NEUTRAL,
          {"type": "int", "min": 0}, flags=("-c", "--ctx-size"),
          description="Prompt context size in tokens (0 takes the model's own)."),
]

_BY_NAME = dict((k["name"], k) for k in KNOBS)


def knob(name):
    """The catalog entry for name, or ValueError for an unknown knob."""
    try:
        return _BY_NAME[name]
    except KeyError:
        raise ValueError("unknown knob %r" % (name,))


def changes_output(k):
    """True when the knob's label marks it as changing output."""
    return k["label"].startswith(LABEL_CHANGES)


def knobs_for(include_output_changing=False):
    """Catalog entries, as copies. "changes output" knobs are hidden unless
    include_output_changing is True; step 21's labels build on this gate."""
    return [dict(k) for k in KNOBS
            if include_output_changing or not changes_output(k)]


def _check_domain(domain, value, where):
    t = domain["type"]
    if t in ("bool", "flag"):
        if not isinstance(value, bool):
            raise ValueError("%s must be a bool, got %r" % (where, value))
        return
    if t == "int":
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError("%s must be an int, got %r" % (where, value))
        if "min" in domain and value < domain["min"]:
            raise ValueError("%s must be >= %d, got %r" % (where, domain["min"], value))
        if "max" in domain and value > domain["max"]:
            raise ValueError("%s must be <= %d, got %r" % (where, domain["max"], value))
        return
    if t == "float":
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ValueError("%s must be a number, got %r" % (where, value))
        if "min" in domain and value < domain["min"]:
            raise ValueError("%s must be >= %s, got %r" % (where, domain["min"], value))
        if "max" in domain and value > domain["max"]:
            raise ValueError("%s must be <= %s, got %r" % (where, domain["max"], value))
        return
    if t == "choice":
        if value not in domain["values"]:
            raise ValueError("%s must be one of %s, got %r"
                             % (where, ", ".join(domain["values"]), value))
        return
    if t == "string":
        if not isinstance(value, str) or not value:
            raise ValueError("%s must be a non-empty string, got %r" % (where, value))
        return
    raise ValueError("%s has an unknown domain type %r" % (where, t))


def validate(k, value):
    """Check value against the knob's domain. k is a catalog entry or a knob
    name. Returns the value; raises ValueError with a plain reason when it
    does not fit."""
    if isinstance(k, str):
        k = knob(k)
    _check_domain(k["domain"], value, "knob %s" % k["name"])
    return value


def _canonical_flag(k):
    for f in k["flags"]:
        if f.startswith("--"):
            return f
    return k["flags"][0]


def render_flags(knob_values):
    """Render {knob name: value} as a llama-server argv list.

    Only restart knobs with flags produce argv entries, in catalog order;
    per-token and per-request knobs are validated but produce nothing (they
    have no command-line form). Boolean flag knobs emit their flag only when
    True. Unknown knob names and out-of-domain values raise ValueError.
    """
    for name in knob_values:
        knob(name)  # reject unknown names first
    argv = []
    for k in KNOBS:
        if k["name"] not in knob_values:
            continue
        value = validate(k, knob_values[k["name"]])
        if not k["flags"]:
            continue
        flag = _canonical_flag(k)
        if k["domain"]["type"] in ("bool", "flag"):
            if value:
                argv.append(flag)
        else:
            argv.extend([flag, str(value)])
    return argv
