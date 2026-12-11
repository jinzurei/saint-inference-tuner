"""Build candidate llama-server speculative decoding configs (build step 15).

Candidates are built from three inputs: the build's own --spec-type list
(parsed from its help text, so a build that lacks a type simply yields no
candidates for it), the available draft files (paths with sizes), and the free
VRAM in MiB after the target model and its KV cache are placed. Each draft
file is gated by headroom.check (draft weights plus a draft KV/compute buffer
plus a verify buffer, against the free VRAM); a drafter the check rejects is
dropped with headroom's reason.

Candidates: none; draft-mtp with n_max 1, 2, 3; draft-dflash2 with n_max 3, 7;
ngram-mod; and the stacked "draft-mtp,ngram-mod" and "draft-dflash2,ngram-mod"
(only when both types are in the help list). Every candidate carries its argv
(-md FILE --spec-type T --spec-draft-n-max N) and the label "output-neutral,
identity-checked": the target model verifies every drafted token, and the
sweep's identity check (draft_policy) confirms the output matches before
anything is recommended.

Every flag string here (-md, --spec-type, --spec-draft-n-max) was checked
against the two reference help files in bench/kimi-prompts/ref/ (Jin's b12977
build and the crossover-0c602eb6 build). The two files are byte-identical, so
no flag is single-build. Nothing here touches a model file.
"""
import os

from saint_observer import headroom

MIB = 1 << 20

LABEL = "output-neutral, identity-checked"

# Default buffer estimates handed to headroom.check, same shape as
# tests/test_headroom.py: a 256 MiB draft KV/compute buffer and a 512 MiB
# verify batch buffer, on top of the draft weights and the safety margin.
DRAFT_BUFFER_BYTES = 256 * MIB
VERIFY_BUFFER_BYTES = 512 * MIB

MTP_N_MAX = (1, 2, 3)
DFLASH2_N_MAX = (3, 7)

_STACKED = (("draft-mtp", "ngram-mod"), ("draft-dflash2", "ngram-mod"))


def parse_spec_types(help_text):
    """The --spec-type value list from a llama-server help text, as a tuple.

    The help line looks like:
      --spec-type none,draft-simple,draft-mtp,...,ngram-cache
    Returns () when no such line exists.
    """
    for line in help_text.splitlines():
        s = line.strip()
        if s.startswith("--spec-type"):
            rest = s[len("--spec-type"):].split()
            if rest:
                types = tuple(t for t in (x.strip() for x in rest[0].split(",")) if t)
                if types:
                    return types
    return ()


def draft_kind(path):
    """Which drafter a draft file belongs to, from its name: "mtp",
    "dflash2", or None when the name matches no known drafter."""
    base = os.path.basename(str(path)).lower()
    if "dflash2" in base:
        return "dflash2"
    if "mtp" in base:
        return "mtp"
    return None


def _candidate(name, spec_type, n_max, draft_file):
    argv = []
    if draft_file:
        argv.extend(["-md", draft_file])
    argv.extend(["--spec-type", spec_type])
    if n_max:
        argv.extend(["--spec-draft-n-max", str(n_max)])
    return {"name": name, "spec_type": spec_type, "n_max": n_max,
            "draft_file": draft_file, "argv": argv, "label": LABEL}


def build_candidates(help_text, draft_files, free_vram_mib,
                     draft_buffer_bytes=DRAFT_BUFFER_BYTES,
                     verify_buffer_bytes=VERIFY_BUFFER_BYTES):
    """Candidate spec configs for one build and one machine.

    help_text: the build's llama-server help output (its --spec-type line
      decides which types exist).
    draft_files: iterable of {"path": ..., "size_bytes": ...}.
    free_vram_mib: VRAM still free AFTER the target model and its KV cache.

    Returns {"spec_types": [...], "candidates": [...], "dropped": [...],
    "label": LABEL}. Each candidate has name, spec_type, n_max, draft_file,
    argv and label. Dropped drafters carry headroom's reason.
    """
    types = parse_spec_types(help_text)
    free_vram_bytes = free_vram_mib * MIB

    kinds = {}
    dropped = []
    for f in draft_files:
        path, size = f["path"], f["size_bytes"]
        kind = draft_kind(path)
        if kind is None:
            dropped.append({"drafter": None, "file": path,
                            "reason": "file name matches no known drafter"})
            continue
        if kind in kinds:
            dropped.append({"drafter": kind, "file": path,
                            "reason": "a %s draft file is already listed (%s)"
                                      % (kind, kinds[kind]["path"])})
            continue
        kinds[kind] = {"path": path, "size_bytes": size}

    offered = {}
    for kind, f in sorted(kinds.items()):
        r = headroom.check(free_vram_bytes=free_vram_bytes,
                           draft_weights_bytes=f["size_bytes"],
                           draft_kv_bytes=draft_buffer_bytes,
                           verify_buffer_bytes=verify_buffer_bytes)
        if r["offered"]:
            offered[kind] = f
        else:
            dropped.append({"drafter": kind, "file": f["path"],
                            "reason": r["reason"]})

    candidates = []
    if "none" in types:
        candidates.append(_candidate("none", "none", None, None))

    def draft_candidates(kind, spec_type, n_max_set):
        if spec_type not in types:
            return
        if kind not in kinds:
            dropped.append({"drafter": kind, "file": None,
                            "reason": "no %s draft file supplied" % kind})
            return
        if kind not in offered:
            return  # already in dropped with headroom's reason
        for n in n_max_set:
            candidates.append(_candidate("%s-n%d" % (spec_type, n), spec_type,
                                         n, offered[kind]["path"]))

    draft_candidates("mtp", "draft-mtp", MTP_N_MAX)
    draft_candidates("dflash2", "draft-dflash2", DFLASH2_N_MAX)

    if "ngram-mod" in types:
        candidates.append(_candidate("ngram-mod", "ngram-mod", None, None))

    for first, second in _STACKED:
        if first not in types or second not in types:
            continue
        kind = draft_kind(first)  # "draft-mtp" -> "mtp", "draft-dflash2" -> "dflash2"
        if kind not in offered:
            continue
        n_max = max(MTP_N_MAX if kind == "mtp" else DFLASH2_N_MAX)
        candidates.append(_candidate("%s,%s" % (first, second),
                                     "%s,%s" % (first, second), n_max,
                                     offered[kind]["path"]))

    return {"spec_types": list(types), "candidates": candidates,
            "dropped": dropped, "label": LABEL}
