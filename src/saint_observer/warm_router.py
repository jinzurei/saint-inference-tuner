"""Saint warm-pair router (checklist item 27): advice only.

Two local Saint servers are kept warm, one tuned for a SHORT draft length and
one for a LONG draft length. This module works out which of the two a request
should be sent to and explains the choice in plain English.

It is advice only. It never forwards a request, never starts or stops a
server, never changes any engine setting, and never writes anything. The only
file it ever touches is an optional JSON config file, which it opens read only.

Nothing under the project directories and nothing derived from measurements is
ever deleted here, and no scratch this module creates is cleaned up either.
"""
import copy
import json

WORKLOADS = ("auto", "code", "json", "agentic", "math", "prose", "long_prefill")

ROUTE_OS_FEATURES = ("llama_cpp_cuda", "llama_cpp_metal", "systemd_dropin_settings")

WARM_ROUTER_LAY = {
    "what": "Saint looks at what kind of answer you asked for and how long you "
            "expect it to be, then says which of the two warm local servers "
            "should handle the request: the one with a short draft length or "
            "the one with a long draft length.",
    "pros": "Long drafts speed up repetitive output such as code and json, "
            "short drafts waste less work on free-form prose, and nothing is "
            "changed silently because every decision comes with a plain "
            "English reason.",
    "cons": "You must keep two servers warm so it uses more memory, routing by "
            "workload is a guess and a wrong guess only costs speed never "
            "correctness, and draft length can change speed while the output "
            "of lossless modes is meant to stay identical; on hybrid models "
            "such as Qwen4 a longer draft has not yet been shown to give "
            "identical output, so check before relying on it.",
    "who": "People who run one model with speculative drafting and mix code "
           "and prose requests through the same warm pair.",
}

DEFAULT_CONFIG = {
    "short": {
        "name": "short-draft",
        "url": "http://127.0.0.1:8081",
        "draft_k": 2,
    },
    "long": {
        "name": "long-draft",
        "url": "http://127.0.0.1:8082",
        "draft_k": 6,
    },
    "long_workloads": ["code", "json", "agentic"],
    "min_tokens_for_long": 64,
}

_LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")


class NoBackendError(RuntimeError):
    """Raised when both warm backends are marked down and none can be used."""


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _check_url(url, label):
    if not isinstance(url, str) or not url.startswith("http://"):
        raise ValueError(
            "%s url must be a string starting with http:// (got %r)" % (label, url)
        )
    rest = url[len("http://"):]
    if not rest:
        raise ValueError("%s url has no host part: %r" % (label, url))
    slash = rest.find("/")
    authority = rest if slash == -1 else rest[:slash]
    if not authority:
        raise ValueError("%s url has an empty host: %r" % (label, url))
    if authority.startswith("["):
        close = authority.find("]")
        if close == -1:
            raise ValueError("%s url has an unterminated bracketed host: %r" % (label, url))
        host = authority[1:close]
        tail = authority[close + 1:]
        if tail and not (tail.startswith(":") and tail[1:].isdigit()):
            raise ValueError("%s url has a bad port: %r" % (label, url))
    else:
        host, colon, port = authority.partition(":")
        if colon and not port.isdigit():
            raise ValueError("%s url has a bad port: %r" % (label, url))
    if host not in _LOOPBACK_HOSTS:
        raise ValueError(
            "%s url host %r is not a loopback host (allowed: 127.0.0.1, "
            "localhost, [::1]); Saint never points at a remote machine" % (label, host)
        )
    return url


def _check_backend(backend, label):
    if not isinstance(backend, dict):
        raise ValueError("%s backend must be a dict with name, url and draft_k" % label)
    for key in ("name", "url", "draft_k"):
        if key not in backend:
            raise ValueError("%s backend is missing the %r key" % (label, key))
    name = backend["name"]
    if not isinstance(name, str) or not name.strip():
        raise ValueError("%s backend name must be a non-empty string (got %r)" % (label, name))
    _check_url(backend["url"], label)
    draft_k = backend["draft_k"]
    if not _is_int(draft_k):
        raise ValueError(
            "%s backend draft_k must be an int in 0..16 (got %r)" % (label, draft_k)
        )
    if draft_k < 0 or draft_k > 16:
        raise ValueError("%s backend draft_k must be in 0..16 (got %r)" % (label, draft_k))
    return {"name": name.strip(), "url": backend["url"], "draft_k": draft_k}


def validate_config(cfg):
    """Return a normalized deep copy of cfg, never mutating the input."""
    if not isinstance(cfg, dict):
        raise ValueError("config must be a dict (got %r)" % (type(cfg).__name__,))
    for key in ("short", "long", "long_workloads", "min_tokens_for_long"):
        if key not in cfg:
            raise ValueError("config is missing the %r key" % key)

    short = _check_backend(cfg["short"], "short")
    long_ = _check_backend(cfg["long"], "long")

    if short["name"] == long_["name"]:
        raise ValueError(
            "the two backend names must differ so a decision can be read back "
            "(both are %r)" % (short["name"],)
        )
    if short["draft_k"] >= long_["draft_k"]:
        raise ValueError(
            "short draft_k (%d) must be smaller than long draft_k (%d), otherwise "
            "there is no pair to route between" % (short["draft_k"], long_["draft_k"])
        )

    workloads = cfg["long_workloads"]
    if isinstance(workloads, str) or not isinstance(workloads, (list, tuple)):
        raise ValueError("long_workloads must be a list of workload names (got %r)" % (workloads,))
    normalized_workloads = []
    for item in workloads:
        if not isinstance(item, str):
            raise ValueError("long_workloads entries must be strings (got %r)" % (item,))
        if item == "auto":
            raise ValueError(
                "long_workloads may not contain 'auto'; auto always goes to the "
                "short server as the safe default"
            )
        if item not in WORKLOADS:
            raise ValueError(
                "long_workloads contains %r which is not a known workload; known "
                "workloads are %s" % (item, ", ".join(WORKLOADS))
            )
        if item not in normalized_workloads:
            normalized_workloads.append(item)

    min_tokens = cfg["min_tokens_for_long"]
    if not _is_int(min_tokens):
        raise ValueError(
            "min_tokens_for_long must be an int >= 1 (got %r)" % (min_tokens,)
        )
    if min_tokens < 1:
        raise ValueError("min_tokens_for_long must be >= 1 (got %r)" % (min_tokens,))

    return {
        "short": short,
        "long": long_,
        "long_workloads": normalized_workloads,
        "min_tokens_for_long": min_tokens,
    }


def load_config_file(path):
    """Read a validated warm-router config from a JSON file, read only."""
    with open(path, "r") as handle:
        text = handle.read()
    try:
        raw = json.loads(text)
    except ValueError as exc:
        raise ValueError("config file %r is not valid JSON: %s" % (path, exc))
    return validate_config(raw)


def _is_down(healthy, name):
    if healthy is None:
        return False
    return healthy.get(name, True) is False


def route(cfg, workload="auto", max_tokens=256, healthy=None):
    """Work out which warm backend should take a request, and say why."""
    cfg = validate_config(cfg)

    if not isinstance(workload, str) or workload not in WORKLOADS:
        raise ValueError(
            "unknown workload %r; known workloads are %s" % (workload, ", ".join(WORKLOADS))
        )
    if not _is_int(max_tokens) or max_tokens < 1:
        raise ValueError("max_tokens must be an int >= 1 (got %r)" % (max_tokens,))
    if healthy is not None and not isinstance(healthy, dict):
        raise ValueError("healthy must be None or a dict of name -> bool (got %r)" % (healthy,))

    short = cfg["short"]
    long_ = cfg["long"]

    if workload == "auto":
        preferred = short
        reason = (
            "workload 'auto' is not a real hint, so the short-draft server is used "
            "as the safe default"
        )
    elif workload in cfg["long_workloads"]:
        if max_tokens >= cfg["min_tokens_for_long"]:
            preferred = long_
            reason = (
                "workload %r is listed for long drafts and the answer is expected to "
                "run about %d tokens, which is at or above the %d token threshold, so "
                "the long draft pays off" % (workload, max_tokens, cfg["min_tokens_for_long"])
            )
        else:
            preferred = short
            reason = (
                "workload %r is listed for long drafts but the answer is expected to be "
                "only about %d tokens, below the %d token threshold, so the answer is too "
                "short for a long draft to pay off"
                % (workload, max_tokens, cfg["min_tokens_for_long"])
            )
    else:
        preferred = short
        reason = (
            "workload %r is free-form or short, so the short-draft server is used and "
            "no draft work is wasted" % (workload,)
        )

    other = long_ if preferred is short else short

    short_down = _is_down(healthy, short["name"])
    long_down = _is_down(healthy, long_["name"])
    if short_down and long_down:
        raise NoBackendError(
            "both warm backends are marked down (%r and %r), so there is nothing to "
            "route to; this module only advises and never starts a server"
            % (short["name"], long_["name"])
        )

    fallback = False
    chosen = preferred
    if _is_down(healthy, preferred["name"]):
        chosen = other
        fallback = True
        reason = (
            "%s; the preferred backend %r is marked down, so the other warm backend "
            "%r is used instead" % (reason, preferred["name"], other["name"])
        )

    return {
        "backend": chosen["name"],
        "url": chosen["url"],
        "draft_k": chosen["draft_k"],
        "reason": reason,
        "fallback": fallback,
        "changes_output": False,
        "advice_only": True,
        "lay": copy.deepcopy(WARM_ROUTER_LAY),
    }


def os_explanation(sensor):
    """Plain-language OS note for routing advice, or the exact unknown sentence.

    The decision is arithmetic on the warm-pair config, so it is the same on
    Linux, Windows and macOS; the only OS difference is reading the optional
    --config file.
    """
    from . import oslayer
    os_name = (sensor or {}).get("os", "unknown")
    if os_name == "unknown":
        return "OS notes: " + oslayer.UNKNOWN_PHRASE
    return (
        "OS notes: %s Routing advice is arithmetic on the warm-pair "
        "config, so it behaves the same on Linux, Windows and macOS. The only OS "
        "difference is reading a --config file: Linux uses ordinary file permissions "
        "and mount access, Windows uses drive-letter paths and ACL permissions, and "
        "macOS uses POSIX permissions that privacy controls can also block. A missing "
        "or unreadable config fails on any of them." % oslayer.detected_os_phrase(sensor)
    )


def render_text(decision):
    """Plain multi-line text version of a routing decision."""
    lay = decision.get("lay", WARM_ROUTER_LAY)
    lines = [
        "backend: %s" % decision["backend"],
        "url: %s" % decision["url"],
        "draft length: %s tokens drafted per step" % decision["draft_k"],
        "reason: %s" % decision["reason"],
        "fallback: %s" % ("yes" if decision["fallback"] else "no"),
        "what: %s" % lay["what"],
        "pros: %s" % lay["pros"],
        "cons: %s" % lay["cons"],
        "who: %s" % lay["who"],
        "advice only: this never forwards a request or changes a server",
    ]
    return "\n".join(lines)


def render_json(decision):
    """Stable JSON text version of a routing decision."""
    return json.dumps(decision, indent=2, sort_keys=True)

