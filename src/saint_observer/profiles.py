"""Profiles file format + loader for the v0.2.0 observer.

A profile is a measured outcome per config for a regime cell. JSON, schema_version 1:

  {"schema_version": 1,
   "profiles": [{"id": str, "config": {flag: value}, "regime": {axis: value or "*"},
                 "metrics": {name: number}, "gate": {"rule": str, "threshold": number,
                 "metric": str (optional, names the margin metric)},
                 "evidence": str, "status": "measured"|"unmeasured"}]}

Strict validation: every problem raises ValueError with a clear message.
"""
import json

SCHEMA_VERSION = 1
STATUSES = ("measured", "unmeasured")


def _is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _check(cond, msg):
    if not cond:
        raise ValueError(msg)


def validate_profile(p, i):
    w = "profiles[%d]" % i
    _check(isinstance(p, dict), "%s: must be an object" % w)
    for k in ("id", "config", "regime", "metrics", "gate", "evidence", "status"):
        _check(k in p, "%s: missing field %r" % (w, k))
    _check(isinstance(p["id"], str) and p["id"], "%s: id must be a non-empty string" % w)
    _check(isinstance(p["config"], dict), "%s: config must be an object" % w)
    for k in p["config"]:
        _check(isinstance(k, str), "%s: config key %r must be a string" % (w, k))
    _check(isinstance(p["regime"], dict), "%s: regime must be an object" % w)
    for k, v in p["regime"].items():
        _check(isinstance(k, str) and isinstance(v, str),
               "%s: regime axis %r must map to a string (use \"*\" as wildcard)" % (w, k))
    _check(isinstance(p["metrics"], dict), "%s: metrics must be an object" % w)
    for k, v in p["metrics"].items():
        _check(isinstance(k, str) and _is_num(v),
               "%s: metric %r must map to a number" % (w, k))
    g = p["gate"]
    _check(isinstance(g, dict), "%s: gate must be an object" % w)
    _check(isinstance(g.get("rule"), str) and g["rule"],
           "%s: gate.rule must be a non-empty string (pre-registered rule)" % w)
    _check(_is_num(g.get("threshold")),
           "%s: gate.threshold must be a number" % w)
    if "metric" in g:
        _check(isinstance(g["metric"], str), "%s: gate.metric must be a string" % w)
        _check(g["metric"] in p["metrics"],
               "%s: gate.metric %r not found in metrics" % (w, g["metric"]))
    _check(isinstance(p["evidence"], str), "%s: evidence must be a string" % w)
    _check(p["status"] in STATUSES,
           "%s: status must be one of %s" % (w, STATUSES))
    _check(p["status"] != "measured" or p["evidence"],
           "%s: a measured profile must name an evidence file" % w)
    return p


def load_profiles(path):
    """Load and validate a profiles file. Returns the list of profile dicts."""
    with open(path, "r") as f:
        doc = json.load(f)
    _check(isinstance(doc, dict), "profiles file: top level must be an object")
    _check("schema_version" in doc, "profiles file: missing schema_version")
    _check(doc["schema_version"] == SCHEMA_VERSION,
           "profiles file: unknown schema_version %r (supported: %d)"
           % (doc["schema_version"], SCHEMA_VERSION))
    _check(isinstance(doc.get("profiles"), list),
           "profiles file: profiles must be a list")
    return [validate_profile(p, i) for i, p in enumerate(doc["profiles"])]


def match_regime(profile_regime, observed):
    """True if the profile's regime cell matches the observed regime label.
    Each profile axis is either \"*\" (any) or must equal the observed value;
    an axis missing from the observed label does not match."""
    for axis, want in profile_regime.items():
        if want == "*":
            continue
        if observed.get(axis) != want:
            return False
    return True


def config_diff(config, observed_flags):
    """{flag: (observed_value, profile_value)} for flags where the observed
    config differs from the profile config. Empty dict = configs agree.
    An absent observed flag counts as False (profiles use false to mean
    "flag absent")."""
    return {k: (observed_flags.get(k, False), v) for k, v in config.items()
            if observed_flags.get(k, False) != v}
