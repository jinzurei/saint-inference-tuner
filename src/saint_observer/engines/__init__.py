"""Engine registry (build step 40).

The known engines as EngineSpec data plus detection helpers. Detection is a
PATH / installed-package lookup only: nothing is installed, started, or
contacted. Saint never switches engines; this package feeds the step 41
recommender, which is advice only.
"""
from saint_observer.engines import base, basalt, buckwell, llama_cpp, qwengine, sglang, vllm
from saint_observer.engines.base import EngineSpec, detect, endpoints, parse_speed

SPECS = (llama_cpp.SPEC, llama_cpp.CROSSOVER, qwengine.SPEC, basalt.SPEC,
         buckwell.SPEC, vllm.SPEC, sglang.SPEC)

_BY_NAME = dict((s.name, s) for s in SPECS)

_SUPPORTS = {
    "llama.cpp": llama_cpp.supports,
    "llama.cpp-crossover": llama_cpp.supports,
    "qwengine": qwengine.supports,
    "basalt": basalt.supports,
    "buckwell": buckwell.supports,
    "vllm": vllm.supports,
    "sglang": sglang.supports,
}

def _crossover_argv(model_path, port=None, **kw):
    kw.setdefault("spec", llama_cpp.CROSSOVER)
    return llama_cpp.build_argv(model_path, port=port, **kw)


_BUILDERS = {
    "llama.cpp": llama_cpp.build_argv,
    "llama.cpp-crossover": _crossover_argv,
    "qwengine": qwengine.build_argv,
    "basalt": basalt.build_argv,
    "buckwell": buckwell.build_argv,
    "vllm": vllm.build_argv,
    "sglang": sglang.build_argv,
}


def by_name(name):
    """The EngineSpec for name, or ValueError for an unknown engine."""
    try:
        return _BY_NAME[name]
    except KeyError:
        raise ValueError("unknown engine %r (known: %s)"
                         % (name, ", ".join(sorted(_BY_NAME))))


def detect_all(which=None, find_spec=None):
    """detect() every known engine. Read-only; no installs, no processes.

    Basalt additionally scans its build dirs ($SAINT_BASALT_DIRS); every
    other engine is a PATH / package lookup via base.detect."""
    out = []
    for s in SPECS:
        if s.name == "basalt":
            out.append(basalt.detect(which=which, find_spec=find_spec))
        elif s.name == "buckwell":
            out.append(buckwell.detect())
        else:
            out.append(base.detect(s, which=which, find_spec=find_spec))
    return out


def supports(name, model_facts, machine=None):
    """(verdict, reason) for engine name on this model and machine.
    verdict is "yes", "no" or "unknown"."""
    by_name(name)  # reject unknown names first
    return _SUPPORTS[name](model_facts, machine)


def build_argv(name, model_path, port=None, **kw):
    """The launch command line for engine name, as data (or None with a
    reason when the CLI is unverified). Never executed by Saint."""
    by_name(name)
    return _BUILDERS[name](model_path, port=port, **kw)
