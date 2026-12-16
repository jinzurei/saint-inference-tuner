"""Read-only CLI entry point for engine recommendations and the speed ladder."""
import json
import sys

from saint_observer import engine_recommender, find_models, oslayer
from saint_observer import guided_start


def add_arguments(parser):
    parser.add_argument("model", metavar="GGUF",
                        help="local GGUF model file to inspect read-only")
    parser.add_argument("--recorded-results", metavar="JSON",
                        help=("read recorded measured_current, upgrades, "
                              "stacked runs (upgrade_ids, prompt_tps, "
                              "decode_tps, basis) and engine priors from a "
                              "local JSON file"))
    parser.add_argument("--json", action="store_true",
                        help="print recommendation data as JSON")
    parser.add_argument("--technical", action="store_true",
                        help="show optional technical detail inline")
    parser.add_argument("--include-output-changing", action="store_true",
                        help=("show recorded stacks that change output; "
                              "these remain opt-in"))


def _read_recorded_results(path):
    """Read caller-supplied ladder records without changing the source file."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("recorded results must be a JSON object")
    allowed = {"measured_current", "upgrades", "stacked", "priors"}
    unknown = set(data) - allowed
    if unknown:
        raise ValueError("recorded results have unknown field(s): %s"
                         % ", ".join(sorted(unknown)))
    if not data:
        raise ValueError("recorded results must include at least one data field")
    if ("measured_current" in data
            and not isinstance(data["measured_current"], dict)):
        raise ValueError("recorded measured_current must be an object")
    if "upgrades" in data and not isinstance(data["upgrades"], list):
        raise ValueError("recorded upgrades must be an array")
    if "priors" in data and not isinstance(data["priors"], dict):
        raise ValueError("recorded priors must be an object")
    if "stacked" in data and not isinstance(data["stacked"], dict):
        raise ValueError("recorded stacked must be an object")
    return data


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
        records = (_read_recorded_results(args.recorded_results)
                   if args.recorded_results else {})
        result = engine_recommender.recommend(
            machine, facts, os_sensor=sensor,
            include_output_changing=bool(
                getattr(args, "include_output_changing", False)),
            **records)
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
