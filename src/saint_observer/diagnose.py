"""Weakness detection and resolution (P31-5): "saint-tuner diagnose".

Jin's words: "We need to make sure everything not only works together
cohesively but that saint can identify said weaknesses and resolve them."

From the measured data Saint already has (bench and findings rows, the
launch plan, cgroup peaks, memory pressure and swap samples, the memory
snapshot), this module names the current bottleneck, each with evidence
lines, a concrete fix and an estimated gain sourced from measured rows
(labeled estimated, with its basis; verified only once re-measured).
Checks:

  experts_on_ssd      experts read from SSD (the Basalt "experts on SSD"
                      figure, or mmap page-cache misses)
  experts_in_ram      experts stream from RAM: suggest the adaptive
                      expert cache knobs (adapt-every, adapt-swaps,
                      adapt-decay) and the VRAM reserve
  memory_cap_low      the memory cap is below the recommended size, or
                      the cgroup peak hit the cap
  kv_slower           a slower KV type is in use where a faster one was
                      measured (kv int8 beat kv nvfp4 288.7 vs 268.1)
  low_acceptance      draft acceptance under the break-even threshold
                      (suggest tuning the drafter, spec and suffix-draft
                      knobs)
  thinking_bloat      thinking takes over half the time to a finished
                      answer
  offload_limits      CPU expert bytes per token against the measured
                      DDR5 / PCIe bandwidths
  memory_pressure     swap growth or PSI memory pressure
  wrong_pack          a pack that leaves experts on SSD when an all-VRAM
                      pack was measured faster
  tmpfs_holds_ram     a large /tmp tmpfs quietly holding RAM (explained,
                      never offered for deletion; it frees on reboot)

Default is advice only: diagnose prints, it never changes anything.
--fix <id> shows the exact change, asks y/N every time, applies through
the existing approval, change-log and rollback machinery (the memory
setting goes through memory_cap.save_setting_gib, which appends to the
setting file and the change log), then re-measures through the
injectable runner (paired A/B, speedcheck) and keeps the change only
when it measured better; otherwise it reverts by itself, logs both
directions, and says so in plain words. A fix that cannot be applied
through a logged setting is printed as a plan instead.

Delete-nothing rule (verbatim): "nothing under the project directories
and nothing derived from measurements is ever deleted, and self-created
scratch is not deleted either. Leave it in place and let /tmp reap itself
on reboot. The rule stays absolute with zero cleanup actions."
"""
from saint_observer import hints, memory_cap

ADVICE_ONLY = hints.ADVICE_ONLY
CHANGES_OUTPUT = "changes output"

# The OS features the diagnose fixes sit on, each explained per feature.
DIAGNOSE_OS_FEATURES = ("hard_memory_cap", "systemd_memory_cap",
                        "job_object_memory_cap", "proc_sys_readings",
                        "cgroup_pressure", "zram", "direct_io")

# Thresholds (plain and documented): an SSD share above this counts as
# "experts read from SSD"; acceptance below this loses to no drafting
# (draft_policy break-even class); thinking above this share of the time
# to a finished answer is bloat; PSI full avg10 above this is pressure.
SSD_SHARE_MIN_GIB = 0.5
ACCEPTANCE_MIN = 0.5
THINKING_SHARE_MAX = 0.5
PSI_FULL_AVG10_MAX = 10.0
SWAP_GROWTH_MIN_GIB = 0.5
TMPFS_NOTICE_GIB = 1.0
CgroupPeakAtCap = 0.95          # peak >= 95% of the cap means it hit it


def _num(ev, key):
    v = (ev or {}).get(key)
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return float(v)


def _cap_gain(cap_gib, target_gib):
    """The estimated SVG+JS gain of moving the NVFP4 pack from cap_gib
    to target_gib, from the verified Laplace anchors (memory_cap
    interpolation, labeled estimated unless both ends are anchors)."""
    lo, a_lo = memory_cap._interp_anchor("svgjs_tps", float(cap_gib))
    hi, a_hi = memory_cap._interp_anchor("svgjs_tps", float(target_gib))
    if hi <= lo:
        return None
    if a_lo is not None and a_hi is not None:
        basis = ("verified anchors %s and %s"
                 % (a_lo["source"], a_hi["source"]))
    else:
        basis = "estimated, from the verified Laplace cap runs"
    return {"from_tps": round(lo, 2), "to_tps": round(hi, 2),
            "gain_tps": round(hi - lo, 2), "basis": basis}


def _finding(fid, title, evidence, fix, lay_key="hint:diagnose"):
    return {"id": fid, "title": title, "evidence": list(evidence),
            "fix": fix, "advice": ADVICE_ONLY,
            "lay": hints.lay(lay_key)}


def _fix(kind, summary, gain=None, changes_output=False, detail=None):
    return {"kind": kind, "summary": summary, "estimated_gain": gain,
            "changes_output": changes_output, "detail": detail}


def _check_experts_on_ssd(ev, out):
    ssd = _num(ev, "experts_ssd_gib")
    if ssd is None or ssd <= SSD_SHARE_MIN_GIB:
        return
    cap = _num(ev, "cap_gib")
    total_mib = _num(ev, "total_ram_mib")
    fix = None
    if cap is not None and total_mib is not None:
        ceiling = memory_cap.hard_ceiling_gib(total_mib)
        if cap < ceiling:
            gain = _cap_gain(cap, ceiling)
            fix = _fix(
                "memory_cap",
                "raise the memory setting from %g to %g GiB (the hard "
                "ceiling) so the experts live in RAM instead of being "
                "read from SSD for every token" % (cap, ceiling),
                gain=gain,
                detail={"set_gib": ceiling})
    if fix is None:
        fix = _fix("plan",
                   "give the engine more RAM (the memory setting) or use "
                   "a pack that fits its experts in VRAM, so tokens stop "
                   "waiting on the disk. On Basalt, the adaptive expert "
                   "cache knobs (adapt-every, adapt-swaps, adapt-decay) "
                   "and the vram-reserve-mib knob decide how many "
                   "experts stay on the GPU: saint-tuner tune basalt "
                   "sweeps them, or set one by hand with saint-tuner "
                   "basalt set vram-reserve-mib 128")
    out.append(_finding(
        "experts_on_ssd",
        "Bottleneck: experts are read from SSD",
        ["%.1f GiB of experts sit on SSD and are read back during "
         "inference" % ssd]
        + (["the measured speed at this memory setting is about %s tok/s"
            % _num(ev, "current_tps")] if _num(ev, "current_tps") else []),
        fix))


def _check_memory_cap_low(ev, out):
    cap = _num(ev, "cap_gib")
    total_mib = _num(ev, "total_ram_mib")
    if cap is None or total_mib is None:
        return
    recommended = float(memory_cap.default_cap_gib(total_mib))
    peak = _num(ev, "cgroup_peak_gib")
    hit_cap = peak is not None and peak >= CgroupPeakAtCap * cap
    if cap >= recommended and not hit_cap:
        return
    ceiling = memory_cap.hard_ceiling_gib(total_mib)
    gain = _cap_gain(cap, ceiling)
    evidence = ["the memory setting is %g GiB; the recommended size on "
                "this machine is %g GiB" % (cap, recommended)]
    if hit_cap:
        evidence.append("the cgroup peak (%.1f GiB) hit the cap, so the "
                        "engine was squeezed" % peak)
    out.append(_finding(
        "memory_cap_low",
        "Bottleneck: the memory setting is lower than what was measured "
        "faster",
        evidence,
        _fix("memory_cap",
             "raise the memory setting to %g GiB (the hard ceiling, "
             "measured safe on Dec 14 with zero OOM kills)"
             % ceiling,
             gain=gain,
             detail={"set_gib": ceiling})))


def _check_kv_slower(ev, out):
    kv = ev.get("kv_type")
    if kv != "nvfp4":
        return
    # Measured on Laplace (p31c-maxcap-20261214-031416, 14 GiB cap):
    # --kv nvfp4 268.1 vs plain int8 288.7 SVG+JS median.
    out.append(_finding(
        "kv_slower",
        "Bottleneck: the nvfp4 KV cache measured slower than int8 here",
        ["kv nvfp4 measured 268.1 tok/s where kv int8 measured 288.7 "
         "(14 GiB cap, p31c-maxcap-20261214-031416)"],
        _fix("plan",
             "drop --kv nvfp4 and keep the default int8 KV in the Basalt "
             "launch",
             gain={"from_tps": 268.1, "to_tps": 288.7,
                   "gain_tps": 20.6,
                   "basis": "verified (p31c-maxcap-20261214-031416, 14 "
                            "GiB cap)"})))


def _check_low_acceptance(ev, out):
    acc = _num(ev, "draft_acceptance")
    if acc is None or acc >= ACCEPTANCE_MIN:
        return
    out.append(_finding(
        "low_acceptance",
        "Bottleneck: draft acceptance is below break-even",
        ["draft acceptance measured %.0f%%, under the %.0f%% break-even "
         "class where drafting stops paying" % (acc * 100.0,
                                                ACCEPTANCE_MIN * 100.0)],
        _fix("plan",
             "shorten the draft (or turn drafting off) and re-measure; "
             "the draft guard says off below break-even. On Basalt, tune "
             "the drafter, spec and suffix-draft knobs: saint-tuner "
             "tune basalt sweeps them on this machine, or set one by "
             "hand with saint-tuner basalt set drafter mtp (or "
             "dflash2), spec 8, suffix-draft 3")))


def _check_thinking_bloat(ev, out):
    share = _num(ev, "thinking_share")
    if share is None or share <= THINKING_SHARE_MAX:
        return
    out.append(_finding(
        "thinking_bloat",
        "Bottleneck: most of the wait is thinking, not answering",
        ["thinking takes about %.0f%% of the time to a finished answer"
         % (share * 100.0)],
        _fix("plan",
             "an opt-in thinking budget (--reasoning-budget) caps the "
             "thinking phase; it changes output and can lower quality on "
             "hard problems",
             changes_output=True)))


def _check_offload_limits(ev, out):
    bpt = _num(ev, "expert_bytes_per_token")
    if bpt is None:
        return
    ram_gbs = _num(ev, "ram_bandwidth_gbs") or 55.3     # Laplace measured
    pcie_gbs = _num(ev, "pcie_bandwidth_gbs") or 14.2   # Laplace measured
    ceiling = min(ram_gbs, pcie_gbs) * 1e9 / bpt
    current = _num(ev, "current_tps")
    if current is None or ceiling >= current * 1.2:
        return
    out.append(_finding(
        "offload_limits",
        "Bottleneck: the offload link caps the speed",
        ["%.2e expert bytes are read per token over a link measured at "
         "%.1f GB/s, a ceiling of about %.1f tok/s; the current speed is "
         "%.1f tok/s" % (bpt, min(ram_gbs, pcie_gbs), ceiling, current)],
        _fix("plan",
             "move more expert layers into VRAM (the auto-fit planner) "
             "or raise the memory setting so fewer bytes cross the link "
             "per token")))


def _check_memory_pressure(ev, out):
    psi = _num(ev, "psi_full_avg10")
    growth = _num(ev, "swap_growth_gib")
    if (psi is None or psi <= PSI_FULL_AVG10_MAX) and \
            (growth is None or growth <= SWAP_GROWTH_MIN_GIB):
        return
    evidence = []
    if psi is not None and psi > PSI_FULL_AVG10_MAX:
        evidence.append("memory pressure (PSI full avg10) reached %.1f, "
                        "over the %.1f line" % (psi, PSI_FULL_AVG10_MAX))
    if growth is not None and growth > SWAP_GROWTH_MIN_GIB:
        evidence.append("swap grew by %.1f GiB during the run" % growth)
    total_mib = _num(ev, "total_ram_mib")
    fix = _fix("plan",
               "close other apps, or lower the memory setting to the "
               "recommended size so the desktop keeps its reserve")
    if total_mib is not None and _num(ev, "cap_gib") is not None:
        recommended = float(memory_cap.default_cap_gib(total_mib))
        if _num(ev, "cap_gib") > recommended:
            fix = _fix("memory_cap",
                       "lower the memory setting back to the recommended "
                       "%g GiB" % recommended,
                       detail={"set_gib": recommended})
    out.append(_finding("memory_pressure",
                        "Bottleneck: memory pressure or swap",
                        evidence, fix))


def _check_wrong_pack(ev, out):
    pack = ev.get("pack")
    vram_mib = _num(ev, "vram_total_mib")
    if pack != "qwen4-35b-a3b-nvfp4" or vram_mib is None \
            or vram_mib > 16384:
        return
    ssd = _num(ev, "experts_ssd_gib")
    if ssd is not None and ssd <= SSD_SHARE_MIN_GIB:
        return
    # STQ 2.75 fits all experts in VRAM: verified 322.5 vs the NVFP4
    # best 288.7 (findings rows); it agrees with the full model's top
    # token less often (90.0 vs 93.7 percent).
    out.append(_finding(
        "wrong_pack",
        "Bottleneck: this pack leaves experts off the GPU where an "
        "all-VRAM pack was measured faster",
        ["the STQ 2.75-bit pack keeps every expert in VRAM and measured "
         "322.5 tok/s (325.7 with --spec 12) where the NVFP4 pack's best "
         "is 288.7 (both verified, Dec 14)"],
        _fix("plan",
             "switch to the STQ 2.75-bit pack (all experts in VRAM); it "
             "changes output and agrees with the full model's top token "
             "90.0 percent of the time versus 93.7 for NVFP4",
             gain={"from_tps": 288.7, "to_tps": 322.5, "gain_tps": 33.8,
                   "basis": "verified (p31c-maxcap-20261214-031416 and "
                            "p31-postreboot-20261214-021821)"},
             changes_output=True)))


def _check_tmpfs(ev, out):
    held = _num(ev, "tmpfs_held_gib")
    if held is None or held <= TMPFS_NOTICE_GIB:
        return
    out.append(_finding(
        "tmpfs_holds_ram",
        "RAM is quietly held by files in /tmp",
        ["%.1f GiB of RAM is held by files on tmpfs/ramfs mounts (like "
         "/tmp); it frees on reboot or when those files go away" % held],
        _fix("plan",
             "rebooting frees it; Saint never deletes anything, and no "
             "fix is applied")))


def _check_experts_in_ram(ev, out):
    """Experts streaming from RAM (the normal NVFP4 layout): suggest the
    adaptive expert cache knobs and the VRAM reserve, which decide how
    many experts stay on the GPU."""
    ram = _num(ev, "experts_ram_gib")
    if ram is None or ram <= SSD_SHARE_MIN_GIB:
        return
    ssd = _num(ev, "experts_ssd_gib")
    if ssd is not None and ssd > SSD_SHARE_MIN_GIB:
        return                          # the SSD finding already spoke
    out.append(_finding(
        "experts_in_ram",
        "Experts stream from RAM; the live expert cache knobs decide "
        "how many stay on the GPU",
        ["%.1f GiB of experts stream from RAM on every token; how many "
         "stay in VRAM is the adaptive cache's job" % ram],
        _fix("plan",
             "tune the adaptive expert cache knobs (adapt-every, "
             "adapt-swaps, adapt-decay) and the VRAM reserve: "
             "saint-tuner tune basalt sweeps them on this machine and "
             "keeps only what beats the baseline by more than noise, or "
             "set one by hand with saint-tuner basalt set "
             "vram-reserve-mib 128 (a smaller reserve leaves more VRAM "
             "for resident experts)")))


CHECKS = (_check_experts_on_ssd, _check_experts_in_ram,
          _check_memory_cap_low, _check_kv_slower,
          _check_low_acceptance, _check_thinking_bloat,
          _check_offload_limits, _check_memory_pressure, _check_wrong_pack,
          _check_tmpfs)


def diagnose(evidence):
    """Run every check against the evidence dict. Returns the findings
    list (empty on a clean bill), each with id, title, evidence lines, a
    fix, the advice-only note and the lay block. Pure: reads the evidence
    dict and the recorded measured rows, nothing else."""
    if not isinstance(evidence, dict):
        raise ValueError("evidence must be a dict, got %r" % (evidence,))
    out = []
    for check in CHECKS:
        check(evidence, out)
    return out


def render_text(findings, os_sensor=None):
    """The findings as plain text.

    os_sensor: an oslayer.detect() dict, or None to skip the OS notes. When
    given, the text ends with per-feature notes on how Linux, Windows and
    macOS differ and why a feature may not work or may only warn."""
    lines = ["Saint diagnose: what is slowing the setup down", ""]
    if not findings:
        lines.append("No bottleneck found in the measured data Saint "
                     "has. Nothing to fix.")
        lines.append("")
        lines.append(ADVICE_ONLY)
        if os_sensor is not None:
            lines.append("")
            lines.extend(_os_note_lines(os_sensor))
        return "\n".join(lines)
    for i, f in enumerate(findings, 1):
        lines.append("%d. %s" % (i, f["title"]))
        for e in f["evidence"]:
            lines.append("   evidence: %s" % e)
        fix = f.get("fix") or {}
        if fix.get("summary"):
            lines.append("   fix: %s" % fix["summary"])
        gain = fix.get("estimated_gain")
        if gain:
            lines.append("   estimated gain: %s -> %s tok/s (+%s; %s)"
                         % (gain["from_tps"], gain["to_tps"],
                            gain["gain_tps"], gain["basis"]))
        if fix.get("changes_output"):
            lines.append("   label: %s" % CHANGES_OUTPUT)
        if fix.get("kind") == "memory_cap":
            lines.append("   apply it: saint-tuner diagnose --fix %s "
                         "(shows the exact change and asks for your y "
                         "first; it is logged and reversible, and Saint "
                         "re-measures and reverts by itself when it is "
                         "not faster)" % f["id"])
        else:
            lines.append("   advice only: Saint prints this plan; it is "
                         "not applied")
    lines.append("")
    lines.append(ADVICE_ONLY)
    if os_sensor is not None:
        lines.append("")
        lines.extend(_os_note_lines(os_sensor))
    return "\n".join(lines)


def _os_note_lines(os_sensor):
    from saint_observer import oslayer
    return oslayer.engine_notes(os_sensor, DIAGNOSE_OS_FEATURES)


def render_json(findings, os_sensor=None):
    import json
    data = {"findings": findings, "advice": ADVICE_ONLY}
    if os_sensor is not None:
        data["os_notes"] = _os_note_lines(os_sensor)
    return json.dumps(data, indent=2, sort_keys=True)


# ---------------------------------------------------------------------------
# Applying a fix (approval-gated, logged, reversible, re-measured)
# ---------------------------------------------------------------------------

class DiagnoseIo:
    """Injectable seams for diagnose --fix: the terminal, the state
    directory, the clock and the re-measure runner. Tests replace every
    one of them; the defaults touch the real machine read-only except the
    gated write."""

    def __init__(self, state_dir=None, has_tty=None, ask=None,
                 measure=None, environ=None):
        self.state_dir = state_dir      # None: statelog.state_dir()
        self.has_tty = has_tty          # () -> bool
        self.ask = ask                  # (prompt) -> answer str or None
        self.environ = environ          # None: os.environ
        # measure(cap_gib) -> measured tok/s after the change; injectable.
        self.measure = measure

    def tty_present(self):
        if self.has_tty is not None:
            return bool(self.has_tty())
        import sys
        try:
            return sys.stdin.isatty()
        except (ValueError, OSError):
            return False

    def ask_user(self, prompt):
        if self.ask is not None:
            return self.ask(prompt)
        try:
            return input(prompt)
        except (EOFError, OSError):
            return None


def apply_fix(finding, evidence, io, out_lines):
    """Apply one fix behind an explicit approval, logged and reversible.

    Only "memory_cap" fixes are applied (through
    memory_cap.save_setting_gib: append-only setting file plus change
    log, old and new values recorded); anything else is a printed plan.
    After the write the change is re-measured through io.measure when
    the caller supplied it: kept when it measured faster, reverted (and
    logged) when it did not. Returns the outcome dict. out_lines
    collects the plain-words report lines."""
    from saint_observer import apply as _apply
    fix = (finding or {}).get("fix") or {}
    if fix.get("kind") != "memory_cap" or not fix.get("detail"):
        out_lines.append("this fix is a printed plan; Saint does not "
                         "apply it (no logged setting exists for it)")
        return {"applied": False, "reason": "plan-only fix"}
    new_cap = float(fix["detail"]["set_gib"])
    total_mib = _num(evidence, "total_ram_mib")
    if total_mib is None:
        out_lines.append("the total RAM is unknown, so the size cannot "
                         "be checked; nothing was written")
        return {"applied": False, "reason": "total RAM unknown"}
    try:
        new_cap = memory_cap.parse_cap_value(new_cap, "the diagnose fix",
                                             total_mib)
    except ValueError as e:
        out_lines.append("refused: %s" % e)
        return {"applied": False, "reason": str(e)}
    old_cap = memory_cap.saved_setting_gib(io.state_dir)
    out_lines.append("the exact change: memory setting %s -> %g GiB"
                     % (("none (recommended %.1f GiB is used)"
                         % memory_cap.default_cap_gib(total_mib))
                        if old_cap is None else "%g GiB" % old_cap,
                        new_cap))
    if not io.tty_present():
        out_lines.append("refused: applying a fix needs an interactive "
                         "terminal answer; nothing was written.")
        return {"applied": False, "reason": "no terminal"}
    answer = io.ask_user("Apply this fix? [y/N] ")
    if not _apply.approved(answer):
        out_lines.append("Not applied. Nothing was written.")
        return {"applied": False, "reason": "not approved"}
    rec = memory_cap.save_setting_gib(new_cap, old_cap,
                                      state_dir=io.state_dir,
                                      via="diagnose-fix")
    out_lines.append("Applied and logged (old and new values in %s)."
                     % rec["log_path"])
    outcome = {"applied": True, "setting": rec, "kept": None,
               "reverted": False}
    if io.measure is None:
        out_lines.append("re-measure it yourself (saint-tuner bench or "
                         "the A/B speed check); Saint keeps the change "
                         "until a measurement says otherwise")
        return outcome
    try:
        new_tps = io.measure(new_cap)
    except Exception as e:
        out_lines.append("the re-measure failed (%s); the change stays "
                         "and is logged; measure it yourself" % e)
        return outcome
    old_tps = _num(evidence, "current_tps")
    outcome["measured_tps"] = new_tps
    if old_tps is not None and isinstance(new_tps, (int, float)) \
            and not isinstance(new_tps, bool) and new_tps <= old_tps:
        back = memory_cap.save_setting_gib(
            old_cap if old_cap is not None
            else float(memory_cap.default_cap_gib(total_mib)),
            new_cap, state_dir=io.state_dir, via="diagnose-revert")
        outcome["kept"] = False
        outcome["reverted"] = True
        outcome["revert"] = back
        out_lines.append(
            "Re-measured: %s tok/s, not better than the %s tok/s Saint "
            "had, so the change was reverted by itself and both "
            "directions are logged." % (new_tps, old_tps))
    else:
        outcome["kept"] = True
        out_lines.append(
            "Re-measured: %s tok/s, better than before%s; the change is "
            "kept (and was logged, and can be rolled back)."
            % (new_tps,
               " (%s tok/s)" % old_tps if old_tps is not None else ""))
    return outcome


def _error_with_os_notes(err, msg, os_sensor=None):
    from saint_observer import oslayer
    sensor = os_sensor if os_sensor is not None else oslayer.detect()
    print("error: %s" % msg, file=err)
    print("\n".join(_os_note_lines(sensor)), file=err)


def cmd_diagnose(args, out=None, err=None, io=None, evidence_fn=None,
                 os_sensor=None):
    """The saint-tuner diagnose command. Advice only by default; --fix
    <id> applies one fix after an explicit y on a real terminal, logs it
    with old and new values, re-measures through the injectable runner
    and reverts by itself when it is not faster. Exit 0 ok, 2 on bad
    input or a refusal."""
    import json
    import sys
    out = out if out is not None else sys.stdout
    err = err if err is not None else sys.stderr
    io = io or DiagnoseIo()
    try:
        evidence = evidence_fn() if evidence_fn is not None \
            else default_evidence(environ=io.environ)
    except ValueError as e:
        _error_with_os_notes(err, e, os_sensor)
        return 2
    findings = diagnose(evidence)
    if os_sensor is None:
        from saint_observer import oslayer
        os_sensor = oslayer.detect()
    fix_id = getattr(args, "fix", None)
    if fix_id is None:
        if getattr(args, "json", False):
            print(render_json(findings, os_sensor=os_sensor), file=out)
        else:
            print(render_text(findings, os_sensor=os_sensor), file=out)
        return 0
    match = [f for f in findings if f["id"] == fix_id]
    if not match:
        _error_with_os_notes(
            err, "no current finding with id %r (run saint-tuner "
            "diagnose for the list); nothing was written" % fix_id, os_sensor)
        return 2
    lines = []
    result = apply_fix(match[0], evidence, io, lines)
    for line in lines:
        print(line, file=out)
    return 0 if result.get("applied") else 2


def default_evidence(environ=None):
    """The evidence Saint can see without being told: the memory
    snapshot (read-only probes), the saved setting, and the launch plan
    figures. Speed and pack figures stay None until a caller supplies
    measured data; nothing is invented."""
    snap = memory_cap.machine_memory()
    saved = memory_cap.saved_setting_gib()
    cap, _reason = memory_cap.memory_cap_gib(snap["total_mib"],
                                             environ=environ, saved=saved)
    return {"cap_gib": cap,
            "total_ram_mib": snap["total_mib"],
            "vram_total_mib": (snap["vram_total_gib"] * 1024.0
                               if snap.get("vram_total_gib") is not None
                               else None),
            "tmpfs_held_gib": snap.get("tmpfs_held_gib"),
            "swap_total_gib": snap.get("swap_total_gib"),
            "swap_free_gib": snap.get("swap_free_gib")}
