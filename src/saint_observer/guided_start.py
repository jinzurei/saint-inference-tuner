"""Guided start: a walkthrough from zero to a tuned run (Phase 22).

For a non-technical user (default) or an expert (--expert), Saint walks
through three steps and prints one ordered plan:

  1. hardware   GPU (an nvidia-smi query when it exists, read-only, plus
                the spec-sheet bandwidth table) and RAM and CPU topology
                (read-only /proc and sysfs).
  2. models     the find_models scan; the chosen model is --model when
                given, else the largest model whose fit verdict is best.
  3. the plan   an ordered list of actions: which model to run, the CPU
                thread settings, the engine recommendation
                (engine_recommender.recommend), and, when the chosen
                model is a readable GGUF, the cold-expert and
                bandwidth-pool advice. Every action carries its lay dict
                (what, pros, cons, who).

Without --apply this prints advice and changes nothing. With --apply it
needs explicit approval (--yes, or an interactive y typed on a real
terminal; anything else refuses with exit 2 and nothing is written), then
writes exactly one new profile JSON under the state directory
(<state-dir>/profiles/guided-profile-<UTC>.json) with the plan summary,
after first writing a timestamped backup record and an audit log line.
Every write goes through the existing helpers (apply.write_new creates
exclusively, statelog.append_jsonl appends only), so nothing is ever
overwritten and nothing is ever deleted. The exact undo command (an
mv -n line) is printed. Model weights are never touched, no service is
started or stopped, and nothing is enabled on boot.

The runner, clock and input are injectable, so tests never touch a real
terminal, a real GPU or a real state directory.

Delete-nothing rule (verbatim): "nothing under the project directories
and nothing derived from measurements is ever deleted, and self-created
scratch is not deleted either. Leave it in place and let /tmp reap itself
on reboot. The rule stays absolute with zero cleanup actions."
"""
import json
import os
import sys
from dataclasses import dataclass, field

from . import apply as _apply
from . import cpu_topology, find_models, gpu_bandwidth, statelog, theme

EXIT_OK = 0
EXIT_REFUSED = 2

PROFILE_DIR = "profiles"
BACKUP_DIR = "backups"
AUDIT_LOG = "guided-start-audit.jsonl"

# The fit verdicts, best first, for picking a model when none is given.
_FIT_RANK = {"fits-gpu": 0, "fits-with-cpu-offload": 1, "fits-ram-only": 2,
             "unknown": 3, "too-big": 4}

GUIDED_START_LAY = {
    "what": (
        "A guided walkthrough that looks at your hardware and your "
        "local models and prints a numbered plan for a first tuned run, "
        "in plain English."
    ),
    "pros": (
        "You get one ordered list instead of a dozen separate tools: "
        "what to run, which engine, which thread settings, and what to "
        "measure, each with an honest reason and trade-off."
    ),
    "cons": (
        "The plan is built from file sizes, spec sheets and read-only "
        "checks, so its speed figures are estimates until you measure "
        "them on your machine."
    ),
    "who": (
        "Someone setting up local inference for the first time, or an "
        "expert who wants Saint's full recommendation in one pass."
    ),
}

LAY_CHOOSE_MODEL = {
    "what": "Run this model: it is the best fit Saint found on your PC.",
    "pros": "It is already on your disk, it fits your hardware, and a "
            "GGUF file runs as-is with no conversion step.",
    "cons": "Fit is estimated from file size, so a model marked as "
            "fitting can still feel slow on a small card.",
    "who": "Anyone who wants to know which of their models to start "
           "with.",
}

LAY_CPU_THREADS = {
    "what": "CPU thread settings for the engine: use the physical "
            "performance cores for the compute loops.",
    "pros": "Free speed on the CPU side with no quality change, and "
            "easy to undo by restarting without the flags.",
    "cons": "Pinning threads to cores can make the desktop feel less "
            "responsive while a long prompt is being processed.",
    "who": "Anyone whose model does CPU work (offloaded layers or a "
           "CPU-only run).",
}

LAY_MEASURE = {
    "what": "Measure before you tune: run the observer for a while and "
            "time the current setup, so later changes can be compared "
            "against real numbers.",
    "pros": "Every later recommendation gets a trustworthy baseline on "
            "your own machine instead of a guess.",
    "cons": "It takes a little time, and the first numbers only cover "
            "the prompts you actually ran.",
    "who": "Everyone; Saint's rule is measure first, then change one "
           "thing at a time.",
}

LAY_PROFILE = {
    "what": "Save this plan as a Saint profile JSON in the state "
            "directory, so you can re-read or share it later.",
    "pros": "The plan is kept exactly as printed, with a timestamped "
            "backup record and an audit line, and the undo command is "
            "printed.",
    "cons": "It is one more file in the state directory (never "
            "overwritten, never auto-loaded; nothing reads it until you "
            "do).",
    "who": "Someone who wants the plan saved rather than only printed.",
}

LAY_ENGINE_FALLBACK = {
    "what": "Engine suggestion from Saint's engine table for this "
            "model and machine.",
    "pros": "Picks an engine that supports the model's format and fits "
            "your memory, with an honest basis label for every number.",
    "cons": "Speed figures are estimates unless Saint measured them on "
            "this machine.",
    "who": "Anyone unsure which local engine to run the model with.",
}


@dataclass
class GuidedPlan:
    """The full guided-start plan (advice only)."""
    hardware: dict = field(default_factory=dict)
    cpu: dict = field(default_factory=dict)
    models_found: int = 0
    chosen_model: dict = field(default_factory=dict)
    actions: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    lay: dict = field(default_factory=lambda: dict(GUIDED_START_LAY))
    advice_only: bool = True

    def to_dict(self):
        return {
            "hardware": dict(self.hardware),
            "cpu": dict(self.cpu),
            "models_found": self.models_found,
            "chosen_model": dict(self.chosen_model),
            "actions": [dict(a) for a in self.actions],
            "notes": list(self.notes),
            "lay": dict(self.lay),
            "advice_only": self.advice_only,
        }


class Deps:
    """Injectable seams for guided start: hardware probe, model scan,
    engine recommender, terminal input and the clock. Tests replace
    every one of them; the defaults touch the real machine read-only."""

    def __init__(self, hardware=None, scan_fn=None, recommend_fn=None,
                 cpu_fn=None, has_tty=None, tty_input=None, clock=None):
        self.hardware = hardware          # dict, or None to detect now
        self.scan_fn = scan_fn            # (dirs) -> ScanResult
        self.recommend_fn = recommend_fn  # (machine, model) -> dict
        self.cpu_fn = cpu_fn              # () -> cpu_topology.detect()
        self.has_tty = has_tty            # () -> bool
        self.tty_input = tty_input        # (prompt) -> answer str or None
        self.clock = clock                # () -> (stamp, iso)

    def hardware_dict(self):
        return self.hardware if self.hardware is not None \
            else find_models.detect_hardware()

    def scan(self, dirs):
        if self.scan_fn is not None:
            return self.scan_fn(dirs)
        return find_models.scan(dirs=dirs)

    def recommend(self, machine, model):
        if self.recommend_fn is not None:
            return self.recommend_fn(machine, model)
        from . import engine_recommender
        return engine_recommender.recommend(machine, model)

    def cpu(self):
        if self.cpu_fn is not None:
            return self.cpu_fn()
        return cpu_topology.detect()

    def stamps(self):
        if self.clock is not None:
            return self.clock()
        return _apply.utc_stamp(), _apply.utc_iso()

    def tty_present(self):
        if self.has_tty is not None:
            return bool(self.has_tty())
        try:
            return sys.stdin.isatty()
        except (ValueError, OSError):
            return False

    def ask(self, prompt):
        if self.tty_input is not None:
            return self.tty_input(prompt)
        try:
            return input(prompt)
        except (EOFError, OSError):
            return None


def _machine_from_hardware(hw):
    return {
        "gpu_name": hw.get("gpu_name"),
        "vram_mb": hw.get("vram_total_mib"),
        "ram_mb": hw.get("ram_total_mib"),
    }


def _pick_model(result, want=None):
    """The model the plan is built around: the --model path when given,
    else the best-fitting found model (then the largest)."""
    models = result.models
    if want:
        for m in models:
            if m.path == want or os.path.abspath(m.path) == \
                    os.path.abspath(want):
                return m, None
        if os.path.isfile(want):
            verdict, reason = find_models.fit_verdict(
                os.stat(want).st_size, result.hardware)
            ext = os.path.splitext(want)[1].lower().lstrip(".")
            return find_models.FoundModel(
                path=want,
                size_bytes=os.stat(want).st_size,
                format=ext or "unknown",
                source="custom",
                label=os.path.basename(want),
                parts=[want],
                fit={"verdict": verdict, "reason": reason},
                lay=find_models.format_lay(ext)), None
        return None, "the model you named was not found: %s" % want
    if not models:
        return None, None
    best = sorted(models, key=lambda m: (_FIT_RANK.get(m.fit["verdict"], 9),
                                         -m.size_bytes))[0]
    return best, None


def _action(aid, title, lay, command=None, expert=None):
    a = {"id": aid, "title": title,
         "what": lay["what"], "pros": lay["pros"], "cons": lay["cons"],
         "who": lay["who"]}
    if command:
        a["command"] = command
    if expert:
        a["expert"] = expert
    return a


def build_plan(dirs=None, model=None, expert=False, deps=None):
    """The guided-start plan as data. Advice only; it changes nothing.

    deps: a Deps (or None for the real, read-only defaults). Every
    helper that can fail on a real machine is wrapped, so a missing GPU,
    an unreadable GGUF or a missing engine never breaks the plan; the
    step is skipped with a note instead.
    """
    deps = deps or Deps()
    notes = []
    hw = deps.hardware_dict()
    try:
        topo = deps.cpu()
    except (OSError, ValueError) as e:
        topo = {}
        notes.append("CPU topology could not be read (%s)" % e)

    scan_result = deps.scan(dirs)
    notes.extend(scan_result.notes)
    chosen, err = _pick_model(scan_result, model)
    if err:
        raise ValueError(err)

    actions = []
    order = [0]

    def add(*a, **k):
        order[0] += 1
        act = _action(*a, **k)
        act["step"] = order[0]
        actions.append(act)
        return act

    if chosen is not None:
        m = chosen.to_dict()
        expert_bits = ["file size: %s" % m["size_human"],
                       "fit verdict: %s" % m["fit"]["verdict"]]
        add("choose-model",
            "Use %s (%s)" % (m["label"], m["size_human"]),
            dict(LAY_CHOOSE_MODEL),
            command="llama-server -m %s" % m["path"],
            expert="; ".join(expert_bits))
    else:
        notes.append("no local model was found; step 2 of the plan says "
                     "where to look")

    try:
        sugg = cpu_topology.suggest(topo) if topo else {"offered": False}
    except ValueError:
        sugg = {"offered": False}
    if sugg.get("offered"):
        add("cpu-threads",
            "CPU: %d threads on the performance cores" % sugg["threads"],
            dict(LAY_CPU_THREADS),
            command=" ".join(sugg["argv"]),
            expert="physical cores: %d, performance cores: %d, "
                   "efficiency cores: %d" % (topo.get("physical_cores", 0),
                                             topo.get("p_cores", 0),
                                             topo.get("e_cores", 0)))

    if chosen is not None:
        _engine_actions(chosen, hw, deps, add, notes)
        _gguf_advice_actions(chosen, hw, add, notes)

    add("measure-first",
        "Measure the current speed before changing anything",
        dict(LAY_MEASURE),
        command="saint-tuner run --interval 5",
        expert="the observer appends JSONL records; report turns one day "
               "into a table")

    return GuidedPlan(hardware={k: v for k, v in hw.items() if k != "notes"},
                      cpu=topo if isinstance(topo, dict) else {},
                      models_found=len(scan_result.models),
                      chosen_model=chosen.to_dict() if chosen else {},
                      actions=actions, notes=notes)


def _engine_actions(chosen, hw, deps, add, notes):
    """One action per installed engine that supports the model."""
    if chosen.format != "gguf":
        notes.append("engine recommendations need a GGUF file; %s is %s"
                     % (chosen.label, chosen.format))
        return
    machine = _machine_from_hardware(hw)
    try:
        rec = deps.recommend(machine, {"path": chosen.path})
    except (ValueError, OSError, KeyError, TypeError) as e:
        notes.append("the engine table could not be built for this "
                     "model (%s)" % e)
        return
    for row in rec.get("engine_rows", []):
        if not row.get("installed"):
            continue
        lay = row.get("lay") or dict(LAY_ENGINE_FALLBACK)
        nums = []
        fit = row.get("memory_fit") or {}
        if fit.get("detail"):
            nums.append("memory fit: %s" % fit["detail"])
        if row.get("decode_tps") is not None:
            nums.append("estimated decode: %s tok/s (%s)"
                        % (row["decode_tps"], row.get("basis", "estimate")))
        if row.get("note"):
            nums.append("note: %s" % row["note"])
        add("engine-%s" % row["engine"],
            "Engine: %s" % row["engine"],
            {k: lay.get(k) or LAY_ENGINE_FALLBACK[k] for k in
             ("what", "pros", "cons", "who")},
            expert="; ".join(nums) if nums else None)
    for x in rec.get("not_installed", []):
        notes.append("engine %s is not installed; Saint never installs "
                     "anything itself" % x["engine"])


def _gguf_advice_actions(chosen, hw, add, notes):
    """Cold-expert and bandwidth-pool advice for a readable GGUF."""
    if chosen.format != "gguf":
        return
    vram_free = hw.get("vram_free_mib") or 0
    ram_free = hw.get("ram_free_mib") or 0
    try:
        from . import cold_expert_tuner as cet
        plan = cet.analyze(chosen.path, vram_free_mib=vram_free,
                           ram_free_mib=ram_free)
        d = plan.to_dict()
        add("cold-experts",
            "MoE cold-expert cache plan for this model",
            dict(plan.lay),
            command="saint-tuner cold-experts --model %s" % chosen.path,
            expert="MoE layers: %d, expert weights: %.1f MiB, worst case "
                   "%.3f MiB streamed per token" % (
                       d["n_moe_layers"], d["expert_bytes_total"] / cet.MIB,
                       d["cache"]["worst_case_mib_per_token"]))
    except (ValueError, OSError, KeyError) as e:
        notes.append("the cold-expert plan could not be built (%s)" % e)
    try:
        from . import bandwidth_pool as bp
        gpu_name = hw.get("gpu_name") or ""
        bw = gpu_bandwidth.lookup(gpu_name) if gpu_name else None
        plan2 = bp.plan(vram_gbs=bw["bandwidth_gbs"] if bw else
                        bp.DEFAULT_VRAM_GBS,
                        vram_budget_mib=max(0.0, vram_free *
                                            bp.RAM_EFFICIENCY))
        d2 = plan2.to_dict()
        best = d2["split"]["best"]
        add("bandwidth-pool",
            "GPU/CPU expert-layer split from the bandwidth pool",
            dict(plan2.lay),
            command="saint-tuner bandwidth-pool",
            expert="best split: %d layers on GPU, %d on CPU, ceiling "
                   "%.2f tok/s, bottleneck %s" % (best["gpu_layers"],
                                                  best["cpu_layers"],
                                                  best["tok_per_s"],
                                                  best["bottleneck"]))
    except (ValueError, OSError, KeyError) as e:
        notes.append("the bandwidth-pool plan could not be built (%s)" % e)


def render_text(plan, expert=False, color=None):
    """The plan as plain text; expert mode adds the numbers."""
    d = plan.to_dict() if hasattr(plan, "to_dict") else plan
    hw = d["hardware"]
    lines = [theme.halo("Saint guided start", color=color), ""]
    lines.append(theme.section("Step 1: your hardware", color=color))
    gpu = hw.get("gpu_name") or "no NVIDIA GPU data"
    vram = hw.get("vram_total_mib")
    ram = hw.get("ram_total_mib")
    lines.append("GPU: %s%s" % (gpu, ", %.1f GiB VRAM" % (vram / 1024.0)
                                if vram else ""))
    lines.append("RAM: %s" % ("%.1f GiB" % (ram / 1024.0)
                              if ram else "unknown"))
    cpu = d.get("cpu") or {}
    if cpu.get("physical_cores"):
        lines.append("CPU: %d performance cores, %d efficiency cores"
                     % (cpu.get("p_cores", 0), cpu.get("e_cores", 0)))
    lines.append("")
    lines.append(theme.section("Step 2: your models", color=color))
    if d["chosen_model"]:
        m = d["chosen_model"]
        lines.append("Chosen: %s (%s, %s)" % (m["label"], m["size_human"],
                                              m["fit"]["verdict"]))
        lines.append("  path: %s" % m["path"])
    else:
        lines.append("No local model was found in the usual folders.")
    lines.append("Models found: %d" % d["models_found"])
    lines.append("")
    lines.append(theme.section("Step 3: the plan", color=color))
    for a in d["actions"]:
        lines.append("%d. %s" % (a["step"], a["title"]))
        if a.get("command"):
            lines.append("   command (you run it, Saint never does): %s"
                         % a["command"])
        if expert and a.get("expert"):
            lines.append("   numbers: %s" % a["expert"])
        lines.extend(theme.lay_lines(a, indent="   "))
    if d["notes"]:
        lines.append("")
        lines.append(theme.section("Notes", color=color))
        lines.extend("- " + n for n in d["notes"])
    lines.append("")
    lay = d["lay"]
    lines.extend(theme.lay_lines(lay, indent=""))
    lines.append("advice only: without --apply nothing is written; with "
                 "--apply only a profile JSON is saved, after your "
                 "explicit approval")
    return "\n".join(lines)


def render_json(plan):
    """Stable JSON text version of a guided-start plan."""
    d = plan.to_dict() if hasattr(plan, "to_dict") else plan
    return json.dumps(d, indent=2, sort_keys=True)


def _apply_writes(plan, state_dir, stamp, iso):
    """Write the backup record, the audit line and the profile JSON, in
    that order. Every name is fresh and timestamped; apply.write_new
    creates exclusively and statelog.append_jsonl only appends, so
    nothing is overwritten and nothing is deleted. Returns the paths."""
    profiles = os.path.join(state_dir, PROFILE_DIR)
    backups = os.path.join(state_dir, BACKUP_DIR)
    os.makedirs(profiles, exist_ok=True)
    os.makedirs(backups, exist_ok=True)
    profile_path = _apply.unused_name(
        os.path.join(profiles, "guided-profile-%s.json" % stamp))
    backup_path = _apply.unused_name(
        os.path.join(backups, "guided-backup-%s.json" % stamp))
    try:
        before = sorted(os.listdir(profiles))
    except OSError:
        before = []
    backup = {"schema": 1, "kind": "saint-guided-start-backup",
              "ts": iso, "profile_path": profile_path,
              "profile_existed_before": os.path.basename(profile_path) in before,
              "profiles_before": before,
              "undo": ("the profile was a new file and nothing was "
                       "overwritten; to undo, rename it aside: "
                       "mv -n %s %s.rolled-back-%s"
                       % (profile_path, profile_path, stamp))}
    _apply.write_new(backup_path, json.dumps(backup, indent=2,
                                             sort_keys=True) + "\n", 0o600)
    profile = {"schema": 1, "kind": "saint-guided-start-profile",
               "created": iso,
               "model": plan.chosen_model.get("path"),
               "hardware": plan.hardware,
               "actions": [{"step": a["step"], "id": a["id"],
                            "title": a["title"],
                            "command": a.get("command")}
                           for a in plan.actions],
               "note": "inert data: nothing loads this file "
                       "automatically; it records the plan Saint "
                       "printed"}
    _apply.write_new(profile_path,
                     json.dumps(profile, indent=2, sort_keys=True) + "\n")
    audit = {"schema": 1, "ts": iso, "event": "guided-start-apply",
             "profile": profile_path, "backup": backup_path,
             "model": plan.chosen_model.get("path"),
             "actions": [a["id"] for a in plan.actions]}
    statelog.append_jsonl(os.path.join(state_dir, AUDIT_LOG), audit)
    return profile_path, backup_path


def run(args, out=None, err=None, deps=None):
    """The start command. Exit 0 on success, 2 on bad input or a refusal.

    Without --apply: print the plan, write nothing. With --apply: require
    --yes or an interactive y on a real terminal, then save the profile
    JSON with a backup record and an audit line, and print the undo
    command. Never touches a model file, never starts or stops anything.
    """
    out = out if out is not None else sys.stdout
    err = err if err is not None else sys.stderr
    deps = deps or Deps()
    try:
        plan = build_plan(dirs=getattr(args, "dirs", None),
                          model=getattr(args, "model", None),
                          expert=getattr(args, "expert", False), deps=deps)
    except ValueError as e:
        print("error: %s" % e, file=err)
        return EXIT_REFUSED
    if getattr(args, "json", False):
        print(render_json(plan), file=out)
        status = err          # keep stdout pure JSON
    else:
        print(render_text(plan, expert=getattr(args, "expert", False)),
              file=out)
        status = out
    if not getattr(args, "apply", False):
        print("advice only: nothing was written (add --apply to save the "
              "plan as a profile)", file=status)
        return EXIT_OK

    stamp, iso = deps.stamps()
    approved = bool(getattr(args, "yes", False))
    if not approved:
        if not deps.tty_present():
            print("refused: --apply needs --yes or an interactive "
                  "terminal; nothing was written.", file=err)
            return EXIT_REFUSED
        answer = deps.ask("Save this plan as a Saint profile JSON? "
                          "[y/N] ")
        approved = _apply.approved(answer)
    if not approved:
        print("Not applied. Nothing was written.", file=out)
        return EXIT_REFUSED

    state_dir = getattr(args, "state_dir", None) or statelog.state_dir()
    try:
        profile_path, backup_path = _apply_writes(plan, state_dir,
                                                  stamp, iso)
    except OSError as e:
        print("error: could not write the profile (%s); a partially "
              "written set is left in place, nothing was deleted" % e,
              file=err)
        return EXIT_REFUSED
    print("Saved the plan as %s" % profile_path, file=status)
    print("Backup record: %s" % backup_path, file=status)
    print("Audit log: %s" % os.path.join(state_dir, AUDIT_LOG),
          file=status)
    print("Undo (never overwrites): mv -n %s %s.rolled-back-%s"
          % (profile_path, profile_path, stamp), file=status)
    print("No model file was touched and no service was started, "
          "stopped or enabled.", file=status)
    return EXIT_OK
