"""Read-only CLI entry point for engine recommendations and the speed ladder."""
import json
import sys

from saint_observer import engine_recommender, find_models, oslayer
from saint_observer import guided_start


def add_arguments(parser):
    parser.add_argument("model", metavar="GGUF",
                        help="local GGUF model file to inspect read-only")
    parser.add_argument("--json", action="store_true",
                        help="print recommendation data as JSON")
    parser.add_argument("--technical", action="store_true",
                        help="show optional technical detail inline")


def cmd_engine_recommender(args, out=None, err=None, sensor=None,
                           hardware=None):
    """Print advice for one local model; never starts or installs an engine."""
    out = out if out is not None else sys.stdout
    err = err if err is not None else sys.stderr
    sensor = oslayer.detect() if sensor is None else sensor
    try:
        hw = hardware if hardware is not None else find_models.detect_hardware()
        machine = guided_start._machine_from_hardware(hw)
        facts = engine_recommender.model_facts_from_gguf(args.model)
        result = engine_recommender.recommend(
            machine, facts, os_sensor=sensor)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print("error: could not build the engine recommendation: %s" % exc,
              file=err)
        print("\n".join(oslayer.engine_notes(sensor)), file=err)
        return 2
    if args.json:
        print(json.dumps(result, indent=2), file=out)
    else:
        print(engine_recommender.render_text(
            result, technical=args.technical), file=out)
    return 0
