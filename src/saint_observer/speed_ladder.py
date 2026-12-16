"""The speed ladder (core feature, Jin Dec 10): every level of speedup for one
computer + model pair, each with an estimate and its basis.

Rows: the current measured setup; each Saint upgrade alone on the current
engine (expert cache, direct I/O, speculative configs from spec_candidates,
batch/threads, prompt cache, the NVFP4 hint labeled "changes output"); the
upgrades not flagged as changes output stacked (any part with unproven
output identity, such as ngram-mod after the Dec 10 one-repetition result
did not repeat in P14 and P5, marks the stack unproven); other engines
(rows supplied by the step 41 recommender). Every row carries prompt and decode tok/s with a low-high
range, the basis, a memory fit verdict, a changes-output flag and a restart
flag. A row with no basis gets "no estimate possible" with the reason instead
of a number; estimates are always labeled "estimate" and a row says
"measured" only when Saint timed it on this machine.

Pure arithmetic on caller-supplied numbers: measured inputs come from the
profile store (from_profile_entry) or a caller dict. This module never
measures, installs, starts or switches anything. Output-changing rows are
hidden unless include_output_changing=True, same gate as knobs.py.
"""

from . import hints

BASES = ("measured", "measured on this machine", "cost model",
         "published number", "prior from similar hardware")

BASIS_MEASURED_HERE = "measured on this machine"

MEASURED_BASES = ("measured", "measured on this machine")

NO_ESTIMATE = "no estimate possible"

LABEL_CHANGES = "changes output"

MIB = 1 << 20

# A fit is "tight" when the surplus is smaller than this (headroom.py's
# default safety margin).
TIGHT_MARGIN_BYTES = 512 * MIB

# VRAM kept aside for the runtime when a fit check uses total VRAM instead of
# the free figure (a running server can hold most of the card).
VRAM_RESERVE_BYTES = TIGHT_MARGIN_BYTES

KINDS = ("current", "upgrade", "stacked", "engine")


def estimate(value, low=None, high=None):
    """One speed estimate {value, low, high}; low/high default to value.
    Validated: low <= value <= high, all finite positive numbers."""
    for name, v in (("value", value),
                    ("low", value if low is None else low),
                    ("high", value if high is None else high)):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not v == v:
            raise ValueError("estimate %s must be a number, got %r" % (name, v))
    low = float(value if low is None else low)
    high = float(value if high is None else high)
    value = float(value)
    if not (0 < low <= value <= high):
        raise ValueError("need 0 < low <= value <= high, got %r"
                         % ((low, value, high),))
    return {"value": value, "low": low, "high": high}


def as_estimate(v, where):
    """Accept an estimate dict, a number, or a profile-store {value, lower,
    upper} dict; always return the {value, low, high} form."""
    if isinstance(v, dict) and all(k in v for k in ("value", "lower", "upper")):
        return estimate(v["value"], v["lower"], v["upper"])
    if isinstance(v, dict) and all(k in v for k in ("value", "low", "high")):
        return estimate(v["value"], v["low"], v["high"])
    return estimate(v)


def from_profile_entry(entry, description=None):
    """The current-setup input for build_ladder from a profile-store entry
    (its {value, lower, upper} figures map to {value, low, high})."""
    for k in ("prompt_tps", "decode_tps"):
        if k not in entry:
            raise ValueError("profile entry is missing %r" % k)
    return {
        "description": description or "current setup (profile store)",
        "prompt_tps": entry["prompt_tps"],
        "decode_tps": entry["decode_tps"],
        "basis": BASIS_MEASURED_HERE if entry.get("rigor") in ("measured", "patient") else "measured",
        "note": ("rigor %s, %d sample(s), identity %s"
                 % (entry.get("rigor"), entry.get("samples", 0),
                    "passed" if entry.get("identity") else "failed")),
    }


def _scale(est, factor):
    """est * factor componentwise. factor is (low, mid, high)."""
    fl, fm, fh = factor
    return estimate(est["value"] * fm, est["low"] * fl, est["high"] * fh)


def _check_factor(factor, where):
    if (not isinstance(factor, (tuple, list)) or len(factor) != 3):
        raise ValueError("%s: factor must be a (low, mid, high) triple, got %r"
                         % (where, factor))
    fl, fm, fh = (float(x) for x in factor)
    if not (0 < fl <= fm <= fh):
        raise ValueError("%s: need 0 < low <= mid <= high, got %r"
                         % (where, factor))
    return (fl, fm, fh)


def _usable_vram(memory):
    """(bytes, basis note) for the VRAM a new level may use, or (None, None).

    Basis order: free VRAM plus the memory the running model server holds
    (Saint would replace that server, so its VRAM is available), then total
    VRAM minus a reserve, then the free figure alone. A free figure sampled
    while the server holds the card understates what a new level may use.
    """
    free_v = memory.get("free_vram_bytes")
    server_v = memory.get("server_vram_bytes")
    if free_v is not None and server_v:
        return (free_v + server_v,
                "%d MiB free plus %d MiB held by the model server Saint "
                "would replace" % (free_v // MIB, server_v // MIB))
    total_v = memory.get("total_vram_bytes")
    if total_v:
        return (total_v - VRAM_RESERVE_BYTES,
                "%d MiB total minus a %d MiB reserve"
                % (total_v // MIB, VRAM_RESERVE_BYTES // MIB))
    if free_v is None:
        return None, None
    return free_v, "%d MiB free" % (free_v // MIB)


def memory_fit(needs_vram_bytes=None, needs_ram_bytes=None, memory=None):
    """{"verdict": yes/no/tight/unknown, "detail": str} for one row.

    memory: {"free_vram_bytes", "free_ram_bytes"} plus optional
    "total_vram_bytes" / "server_vram_bytes" (see _usable_vram), or None. A
    row that needs nothing extra fits by definition. The detail names the
    basis the VRAM check used.
    """
    needs_vram_bytes = needs_vram_bytes or 0
    needs_ram_bytes = needs_ram_bytes or 0
    if not needs_vram_bytes and not needs_ram_bytes:
        return {"verdict": "yes", "detail": "no extra memory"}
    if memory is None:
        return {"verdict": "unknown",
                "detail": "free VRAM/RAM not supplied, fit not checked"}
    free_r = memory.get("free_ram_bytes")
    parts = []
    verdict = "yes"
    if needs_vram_bytes:
        usable_v, basis = _usable_vram(memory)
        if usable_v is None:
            return {"verdict": "unknown", "detail": "free VRAM not supplied"}
        surplus = usable_v - needs_vram_bytes
        parts.append("VRAM: needs %d MiB, %d MiB usable (%s)"
                     % (needs_vram_bytes // MIB, usable_v // MIB, basis))
        if surplus < 0:
            verdict = "no"
        elif surplus < TIGHT_MARGIN_BYTES:
            verdict = "tight"
    if needs_ram_bytes:
        if free_r is None:
            return {"verdict": "unknown", "detail": "free RAM not supplied"}
        surplus = free_r - needs_ram_bytes
        parts.append("RAM: needs %d MiB, %d MiB free"
                     % (needs_ram_bytes // MIB, free_r // MIB))
        if surplus < 0:
            verdict = "no"
        elif surplus < TIGHT_MARGIN_BYTES and verdict == "yes":
            verdict = "tight"
    return {"verdict": verdict, "detail": "; ".join(parts)}


def _row(name, kind, prompt, decode, basis, mem, changes_output, restart,
         note=None, no_estimate=None, extra=None):
    row = {
        "name": name,
        "kind": kind,
        "prompt_tps": prompt,
        "decode_tps": decode,
        "basis": basis,
        "shown_as": "measured" if basis in MEASURED_BASES else "estimate",
        "memory_fit": mem,
        "changes_output": bool(changes_output),
        "restart": bool(restart),
        "note": note,
        "no_estimate": no_estimate,
    }
    if no_estimate is not None:
        row["prompt_tps"] = None
        row["decode_tps"] = None
        row["basis"] = None
        row["shown_as"] = NO_ESTIMATE
    if extra:
        row.update(extra)
    return row


def _current_row(current):
    if current is None:
        return _row("current setup", "current", None, None, None,
                    {"verdict": "yes", "detail": "already in place"},
                    False, False,
                    no_estimate="no measured setup supplied")
    desc = current.get("description") or "current setup"
    basis = current.get("basis", BASIS_MEASURED_HERE)
    if basis not in BASES:
        raise ValueError("current basis must be one of %s, got %r"
                         % (", ".join(BASES), basis))
    return _row(desc, "current",
                as_estimate(current["prompt_tps"], "current.prompt_tps"),
                as_estimate(current["decode_tps"], "current.decode_tps"),
                basis, {"verdict": "yes", "detail": "already in place"},
                bool(current.get("changes_output", False)), False,
                note=current.get("note"))


def _upgrade_row(up, cur, memory):
    """One upgrade alone on the current engine. Absolute estimates win over
    factors; factors scale the current row; neither means no estimate."""
    for k in ("id", "title"):
        if k not in up:
            raise ValueError("upgrade is missing %r" % k)
    basis = up.get("basis")
    if basis is not None and basis not in BASES:
        raise ValueError("upgrade %s: basis must be one of %s, got %r"
                         % (up["id"], ", ".join(BASES), basis))
    mem = memory_fit(up.get("needs_vram_bytes"), up.get("needs_ram_bytes"),
                     memory)
    extra = {"upgrade_id": up["id"]}
    if up.get("output_identity"):
        extra["output_identity"] = up["output_identity"]
    kw = {"restart": up.get("restart", True),
          "changes_output": up.get("changes_output", False),
          "note": up.get("note"),
          "extra": extra}

    abs_p = up.get("prompt_tps")
    abs_d = up.get("decode_tps")
    if abs_p is not None or abs_d is not None:
        if abs_p is None or abs_d is None:
            raise ValueError("upgrade %s: give both prompt_tps and decode_tps "
                             "or neither" % up["id"])
        if basis is None:
            raise ValueError("upgrade %s: absolute numbers need a basis"
                             % up["id"])
        return _row(up["title"], "upgrade", as_estimate(abs_p, "prompt_tps"),
                    as_estimate(abs_d, "decode_tps"), basis, mem, **kw)

    fp = up.get("factor_prompt")
    fd = up.get("factor_decode")
    if fp is None and fd is None:
        return _row(up["title"], "upgrade", None, None, None, mem,
                    no_estimate=up.get("no_estimate")
                    or "no measured or estimated figure supplied for this "
                       "upgrade", **kw)
    if cur["prompt_tps"] is None:
        return _row(up["title"], "upgrade", None, None, None, mem,
                    no_estimate="the current setup has no estimate, so a "
                                "factor cannot be applied", **kw)
    if fp is None:
        fp = (1.0, 1.0, 1.0)  # factor unknown for prompt: assume unchanged
    if fd is None:
        fd = (1.0, 1.0, 1.0)
    fp = _check_factor(fp, "upgrade %s factor_prompt" % up["id"])
    fd = _check_factor(fd, "upgrade %s factor_decode" % up["id"])
    note = up.get("note")
    if (fp[0], fp[2]) == (1.0, 1.0) and up.get("factor_prompt") is None:
        note = (note + "; " if note else "") + "prompt assumed unchanged"
    if (fd[0], fd[2]) == (1.0, 1.0) and up.get("factor_decode") is None:
        note = (note + "; " if note else "") + "decode assumed unchanged"
    kw["note"] = note
    return _row(up["title"], "upgrade",
                _scale(cur["prompt_tps"], fp), _scale(cur["decode_tps"], fd),
                basis or "cost model", mem, **kw)


def _implied_factors(est, base):
    """The factor triple that takes the current-row estimate base to the
    upgrade-row estimate est, componentwise."""
    return (est["low"] / base["low"], est["value"] / base["value"],
            est["high"] / base["high"])


def _stacked_row(upgrades, rows, cur, memory, include_output_changing):
    """All stackable upgrades at once: factor rows multiply their ranges;
    rows with absolute numbers join as their implied factors against the
    current row (multiplicative on decode; prefill changes only when a
    component carries a prefill figure). The basis stays "cost model" and the
    note says the interaction is unverified."""
    parts = []
    for up, row in zip(upgrades, rows):
        if row["kind"] != "upgrade" or row["no_estimate"] is not None:
            continue
        if up.get("changes_output") and not include_output_changing:
            continue
        if not up.get("stackable", True):
            continue
        fp = up.get("factor_prompt")
        fd = up.get("factor_decode")
        if fp is None and fd is None:
            # Absolute rows stack as implied factors vs the current row.
            if cur["prompt_tps"] is None or row["prompt_tps"] is None:
                continue
            fp = _implied_factors(row["prompt_tps"], cur["prompt_tps"])
            fd = _implied_factors(row["decode_tps"], cur["decode_tps"])
        fp = _check_factor(fp or (1.0, 1.0, 1.0), "stack")
        fd = _check_factor(fd or (1.0, 1.0, 1.0), "stack")
        parts.append((up, fp, fd))
    mem = memory_fit(
        sum(u.get("needs_vram_bytes") or 0 for u, _p, _d in parts),
        sum(u.get("needs_ram_bytes") or 0 for u, _p, _d in parts),
        memory)
    if len(parts) < 2:
        return _row("stacked upgrades", "stacked", None, None, None, mem,
                    False, True,
                    no_estimate="fewer than two upgrades carry an estimate "
                                "that can stack, so there is nothing to stack")
    fp = (1.0, 1.0, 1.0)
    fd = (1.0, 1.0, 1.0)
    for _up, p, d in parts:
        fp = tuple(a * b for a, b in zip(fp, p))
        fd = tuple(a * b for a, b in zip(fd, d))
    names = " + ".join(u["id"] for u, _p, _d in parts)
    stacked_extra = None
    note = ("factors multiplied; the interaction between upgrades "
            "is unverified until the A/B speed check measures the "
            "combination")
    if any(u.get("output_identity") == "unproven" for u, _p, _d in parts):
        stacked_extra = {"output_identity": "unproven"}
        note += ("; output identity is unproven because the Dec 10 "
                 "one-repetition ngram-mod result did not repeat in the "
                 "later 3-repetition P14 and P5 runs, so this stack is "
                 "excluded from the lossless Update 2 bar")
    return _row("stacked: " + names, "stacked",
                _scale(cur["prompt_tps"], fp), _scale(cur["decode_tps"], fd),
                "cost model", mem, any(u.get("changes_output") for u, _p, _d in parts), True,
                extra=stacked_extra,
                note=note)


def _engine_row(er):
    for k in ("engine",):
        if k not in er:
            raise ValueError("engine row is missing %r" % k)
    basis = er.get("basis")
    if basis is not None and basis not in BASES:
        raise ValueError("engine %s: basis must be one of %s, got %r"
                         % (er["engine"], ", ".join(BASES), basis))
    mem = er.get("memory_fit") or {"verdict": "unknown",
                                   "detail": "fit not checked"}
    note = er.get("note")
    if er.get("installed") is False:
        note = (note + "; " if note else "") + "not installed"
    if er.get("no_estimate"):
        return _row("engine: " + er["engine"], "engine", None, None, None,
                    mem, er.get("changes_output", False), True, note=note,
                    no_estimate=er["no_estimate"],
                    extra={"engine": er["engine"]})
    if er.get("prompt_tps") is None or er.get("decode_tps") is None:
        return _row("engine: " + er["engine"], "engine", None, None, None,
                    mem, er.get("changes_output", False), True, note=note,
                    no_estimate="no measured or published numbers supplied "
                                "for this engine on this model",
                    extra={"engine": er["engine"]})
    if basis is None:
        raise ValueError("engine %s: numbers need a basis" % er["engine"])
    return _row("engine: " + er["engine"], "engine",
                as_estimate(er["prompt_tps"], "prompt_tps"),
                as_estimate(er["decode_tps"], "decode_tps"),
                basis, mem, er.get("changes_output", False), True,
                note=note, extra={"engine": er["engine"]})


def roofline_ceiling(bandwidth_bytes_per_s, bytes_per_token,
                     bandwidth_basis=None):
    """The memory-bandwidth roofline for batch-1 decode: ceiling tok/s =
    memory bandwidth (bytes/s) / active bytes read per token. Pure
    arithmetic on caller-supplied numbers; the result is an estimate and is
    labeled as one. bandwidth_basis labels where the bandwidth figure came
    from ("spec-sheet ceiling" from gpu_bandwidth, or "measured"); when
    omitted the bandwidth carries no basis label."""
    for name, v in (("bandwidth_bytes_per_s", bandwidth_bytes_per_s),
                    ("bytes_per_token", bytes_per_token)):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or \
                not v == v or v <= 0:
            raise ValueError("roofline %s must be a positive number, got %r"
                             % (name, v))
    out = {"ceiling_tps": bandwidth_bytes_per_s / bytes_per_token,
           "bandwidth_bytes_per_s": float(bandwidth_bytes_per_s),
           "bytes_per_token": float(bytes_per_token),
           "basis": "estimate"}
    if bandwidth_basis is not None:
        out["bandwidth_basis"] = str(bandwidth_basis)
    return out


def _roofline(roofline, cur):
    """The roofline dict for the ladder: the ceiling plus the fraction of it
    the current row's measured decode reaches (None when the current row
    carries no decode estimate)."""
    if not isinstance(roofline, dict):
        raise ValueError("roofline must be a dict with bandwidth_bytes_per_s "
                         "and bytes_per_token, got %r" % (roofline,))
    out = roofline_ceiling(roofline.get("bandwidth_bytes_per_s"),
                           roofline.get("bytes_per_token"),
                           bandwidth_basis=roofline.get("bandwidth_basis"))
    if roofline.get("gpu") is not None:
        out["gpu"] = str(roofline["gpu"])
    dec = cur.get("decode_tps")
    out["current_decode_tps"] = dec["value"] if dec is not None else None
    out["current_fraction_of_ceiling"] = (
        dec["value"] / out["ceiling_tps"] if dec is not None else None)
    return out


def _check_draft_guard(guard):
    """Validate a draft_policy.break_even_guard verdict dict for the ladder."""
    if not isinstance(guard, dict):
        raise ValueError("draft_guard must be a break_even_guard dict, got %r"
                         % (guard,))
    if guard.get("drafting") not in ("on", "off"):
        raise ValueError("draft_guard['drafting'] must be 'on' or 'off', got "
                         "%r" % (guard.get("drafting"),))
    if not isinstance(guard.get("reason"), str) or not guard["reason"]:
        raise ValueError("draft_guard needs a non-empty 'reason'")
    return dict(guard)


def _fallback_lay(name):
    """Return a plain-English lay dict for a row that has no hints entry."""
    return {
        "what": "There is no plain-English entry yet for " + name + " in the Saint hints table.",
        "pros": "Saint has not described the pros of " + name + " yet; check back later.",
        "cons": "Saint has not described the cons of " + name + " yet; check back later.",
        "who": "Saint has not described who " + name + " suits yet; check back later.",
    }


def _lay_for_row(row):
    """Return the lay dict for a row, falling back when no hints entry exists."""
    key = None
    if row.get("kind") in ("current", "stacked"):
        key = "ladder:" + row["kind"]
    elif row.get("upgrade_id"):
        key = "upgrade:" + row["upgrade_id"]
    elif row.get("kind") == "engine":
        name = row["name"]
        engine_name = name[len("engine: "):]
        key = "engine:" + engine_name
    if key is not None:
        result = hints.lay(key)
        if result is not None:
            return result
    return _fallback_lay(row["name"])


def _lay_lines(lay, indent="  "):
    """Return the lay explanation lines, including why it helps."""
    lines = [indent + "what: " + lay["what"]]
    why = lay.get("why")
    if isinstance(why, str) and why.strip():
        lines.append(indent + "why it helps: " + why)
    lines.extend([
        indent + "pros: " + lay["pros"],
        indent + "cons: " + lay["cons"],
        indent + "who it suits: " + lay["who"],
    ])
    return lines


def _technical_text(lay):
    """Return optional technical detail without requiring it in the hints table."""
    technical = lay.get("technical")
    if isinstance(technical, str) and technical.strip():
        return technical
    return "technical detail is not written yet"


def render_technical_text(ladder):
    """Render the optional technical explanation for each ladder row."""
    lines = ["technical detail dropdown:"]
    for row in ladder["rows"]:
        lay = row.get("lay")
        if lay is not None:
            lines.append("  %s: %s" % (row["name"], _technical_text(lay)))
    return "\n".join(lines)


def build_ladder(current=None, upgrades=(), engine_rows=(), memory=None,
                 include_output_changing=False, roofline=None,
                 draft_guard=None):
    """The full ladder for one computer + model pair.

    current: None or {"description", "prompt_tps", "decode_tps", "basis"?}
      (numbers, estimate dicts, or profile-store {value, lower, upper}).
    upgrades: Saint upgrades on the current engine, each {"id", "title",
      "factor_prompt"/"factor_decode" (low, mid, high) or absolute
      "prompt_tps"/"decode_tps" with "basis", "restart" (default True),
      "changes_output" (default False), "stackable" (default True),
      "needs_vram_bytes"/"needs_ram_bytes", "note", "no_estimate"}.
    engine_rows: rows from the step 41 recommender, each {"engine", ...}.
    memory: {"free_vram_bytes", "free_ram_bytes"} for fit verdicts, or None;
      "total_vram_bytes" / "server_vram_bytes" pick the VRAM basis (see
      memory_fit).
    roofline: None or {"bandwidth_bytes_per_s", "bytes_per_token"} (from
      gpu_bandwidth.roofline_for, so it can carry "bandwidth_basis" and
      "gpu"); when supplied the ladder carries the memory-bandwidth ceiling
      (an estimate) and the fraction of it the current measured decode
      reaches.
    draft_guard: None or a draft_policy.break_even_guard verdict dict; when
      supplied the ladder carries the drafting on/off verdict, advice only.

    "changes output" upgrades are hidden unless include_output_changing is
    True (they never join the stacked row either way unless opted in).
    """
    cur = _current_row(current)
    rows = [cur]
    up_rows = []
    for up in upgrades:
        if up.get("changes_output") and not include_output_changing:
            continue
        r = _upgrade_row(up, cur, memory)
        rows.append(r)
        up_rows.append((up, r))
    rows.append(_stacked_row([u for u, _r in up_rows],
                             [r for _u, r in up_rows], cur, memory,
                             include_output_changing))
    for er in engine_rows:
        rows.append(_engine_row(er))
    for r in rows:
        r["lay"] = _lay_for_row(r)
    out = {
        "label": ("speed ladder: estimates at every level; a row says "
                  "measured only when Saint timed it on this machine"),
        "changes_output_hidden": not include_output_changing,
        "rows": rows,
    }
    if roofline is not None:
        out["roofline"] = _roofline(roofline, cur)
    if draft_guard is not None:
        out["draft_guard"] = _check_draft_guard(draft_guard)
    return out


def _fmt_est(est, no_estimate):
    if no_estimate is not None:
        return NO_ESTIMATE
    if est is None:
        return NO_ESTIMATE
    if est["low"] == est["high"]:
        return "%.1f" % est["value"]
    return "%.1f (%.1f-%.1f)" % (est["value"], est["low"], est["high"])


def render_text(ladder, technical=False):
    """The ladder as a plain fixed-width table (ASCII only)."""
    head = ("level", "prompt tok/s", "decode tok/s", "shown as", "basis",
            "memory", "changes output", "restart")
    widths = [28, 24, 24, 12, 26, 8, 15, 7]
    lines = [ladder["label"]]
    lines.append(" ".join(h.ljust(w) for h, w in zip(head, widths)).rstrip())
    lines.append(" ".join("-" * w for w in widths))
    for r in ladder["rows"]:
        cells = (r["name"][:28],
                 _fmt_est(r["prompt_tps"], r["no_estimate"]),
                 _fmt_est(r["decode_tps"], r["no_estimate"]),
                 r["shown_as"],
                 r["basis"] or "-",
                 r["memory_fit"]["verdict"],
                 (LABEL_CHANGES if r["changes_output"]
                  else ("unproven" if r.get("output_identity") == "unproven"
                        else "no")),
                 "yes" if r["restart"] else "no")
        lines.append(" ".join(str(c).ljust(w) for c, w in zip(cells, widths)).rstrip())
        lay = r.get("lay")
        if lay is not None:
            lines.extend(_lay_lines(lay))
            if technical:
                lines.append("  technical detail: " + _technical_text(lay))
        if r["no_estimate"]:
            lines.append(("  reason: " + r["no_estimate"]).rstrip())
        if r["note"]:
            lines.append(("  note: " + r["note"]).rstrip())
        detail = r["memory_fit"]["detail"]
        # A checked row always shows its memory line, so the basis of the
        # verdict (free figure, total minus reserve, or server-held VRAM) is
        # visible even when the verdict is yes.
        if r["memory_fit"]["verdict"] != "yes" or detail.startswith(("VRAM:", "RAM:")):
            lines.append(("  memory: " + detail).rstrip())
    roof = ladder.get("roofline")
    if roof:
        gib = float(1 << 30)
        bw_basis = roof.get("bandwidth_basis")
        line = ("roofline ceiling (estimate): %.1f decode tok/s = %.1f GB/s "
                "memory bandwidth%s / %.2f GB per token"
                % (roof["ceiling_tps"],
                   roof["bandwidth_bytes_per_s"] / 1e9,
                   (" (%s)" % bw_basis) if bw_basis else "",
                   roof["bytes_per_token"] / gib))
        if roof.get("current_fraction_of_ceiling") is not None:
            line += ("; the current row reaches %.1f%% of the ceiling"
                     % (100.0 * roof["current_fraction_of_ceiling"]))
        lines.append(line)
    guard = ladder.get("draft_guard")
    if guard:
        lines.append("draft break-even guard (advice only): drafting %s (%s)"
                     % (guard["drafting"], guard["reason"]))
    if ladder.get("changes_output_hidden"):
        lines.append('("changes output" rows are hidden; pass '
                     "include_output_changing=True to show them)")
    return "\n".join(lines)


def render_json(ladder):
    """The ladder as JSON text (same data as build_ladder returns)."""
    import json
    return json.dumps(ladder, indent=1, sort_keys=False)
