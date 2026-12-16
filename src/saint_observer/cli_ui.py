"""Interactive terminal CLI UI for Saint (Update 2), Python standard library only.

Opens with a simple view: detected hardware and local models, the guided
plan in short plain words, plain "what to try" advice when a model does
not fit, and a numbered choice to open expert settings. Expert settings
expose the same features as the local web UI through numbered prompts:
operating system notes, the memory size setting, Basalt knobs, measured
base vs update 1 vs update 2 benchmarks, the existing slow-spot review,
the semi-trusted engine catalog, roofline and drafting break-even,
offline cliff log replay, the opt-in GPU unlock command printer, idle
hardware advice, and a sanitize-and-preview results export.

Everything is advice only by default. Saint never starts, stops or
reconfigures an engine. Saves (memory size, Basalt knobs, guided profile,
export bundle) go through the existing helpers and need the existing
explicit approval. When stdin is not a terminal, the simple plan or a
clear message is printed and the process exits without waiting for input.

Delete-nothing rule (verbatim): "nothing under the project directories
and nothing derived from measurements is ever deleted, and self-created
scratch is not deleted either. Leave it in place and let /tmp reap itself
on reboot. The rule stays absolute with zero cleanup actions."
"""
import contextlib
import io
import json
import os
import re
import sys
import types

from . import apply as _apply
from . import oslayer

UNKNOWN_PHRASE = oslayer.UNKNOWN_PHRASE

GPU_WARNING_PLAIN = (
    "WARNING: Changing GPU power limits and clock speeds can crash your "
    "system, cause overheating, void your warranty, and may result in "
    "hardware damage. You must be able to undo changes with the rollback "
    "commands listed. Proceed only if you fully understand the risks."
)

EXPERT_FEATURES = (
    ("os", "Operating system notes"),
    ("memory", "Memory setting"),
    ("basalt", "Basalt knobs"),
    ("benchmarks", "Benchmarks: base vs update 1 vs update 2"),
    ("profile-slow", "Slow-spot review (existing measurements only)"),
    ("engine-catalog", "Semi-trusted engine catalog (advice only)"),
    ("roofline", "Roofline and drafting break-even (advice only)"),
    ("cliff-replay", "Cliff log replay (report only)"),
    ("gpu-unlock", "GPU unlock (opt-in, at your own risk, prints commands only)"),
    ("idle-hardware", "Idle hardware (advice only)"),
    ("export", "Export a result (sanitize and preview, no upload)"),
)

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _plain(text):
    return ANSI_RE.sub("", str(text))


def _number(text):
    """Parse a float from a prompt answer, or None for blank/invalid."""
    if text is None or not str(text).strip():
        return None
    try:
        return float(str(text).strip())
    except ValueError:
        return None


class CliUiDeps:
    """Injectable seams for the CLI UI. Defaults call the same read-only
    hardware probes, plan builder and command modules as saint-tuner."""

    def __init__(self, dirs=None, model=None, state_dir=None, hardware=None,
                 scan_fn=None, plan_fn=None, os_sensor=None, gpu_run=None,
                 export_fn=None):
        self.dirs = dirs
        self.model = model
        self.state_dir = state_dir
        self.hardware = hardware
        self.scan_fn = scan_fn
        self.plan_fn = plan_fn
        self.os_sensor = os_sensor
        self.gpu_run = gpu_run
        self.export_fn = export_fn
        self._sensor = None

    def sensor(self):
        if self._sensor is None:
            self._sensor = self.os_sensor if self.os_sensor is not None \
                else oslayer.detect()
        return self._sensor

    def scan(self):
        from . import find_models
        if self.scan_fn is not None:
            return self.scan_fn(self.dirs)
        return find_models.scan(dirs=self.dirs)

    def plan(self):
        from . import guided_start
        if self.plan_fn is not None:
            return self.plan_fn()
        deps = guided_start.Deps(hardware=self.hardware) \
            if self.hardware is not None else None
        return guided_start.build_plan(dirs=self.dirs, model=self.model,
                                       deps=deps, os_sensor=self.sensor())

    def stamps(self):
        return _apply.utc_stamp(), _apply.utc_iso()


class CliUi:
    """Numbered terminal menu. Streams and dependencies are injectable."""

    def __init__(self, stdin=None, stdout=None, stderr=None, deps=None,
                 is_tty=None):
        self.stdin = stdin if stdin is not None else sys.stdin
        self.out = stdout if stdout is not None else sys.stdout
        self.err = stderr if stderr is not None else sys.stderr
        self.deps = deps or CliUiDeps()
        self._is_tty = is_tty
        self.current_plan = None

    def tty_present(self):
        if self._is_tty is not None:
            return bool(self._is_tty() if callable(self._is_tty)
                        else self._is_tty)
        try:
            return bool(self.stdin.isatty())
        except (AttributeError, ValueError, OSError):
            return False

    def write(self, text=""):
        print(text, file=self.out)

    def ask(self, prompt):
        if not self.tty_present():
            return None
        self.out.write(prompt)
        self.out.flush()
        try:
            line = self.stdin.readline()
        except (EOFError, OSError):
            return None
        if not line:
            return None
        return line.strip()

    def ask_choice(self, prompt, low, high):
        raw = self.ask(prompt)
        if raw is None:
            return None
        raw = raw.strip()
        if not raw:
            return None
        if not raw.isdigit():
            self.write("Please enter a number from %d to %d." % (low, high))
            return None
        value = int(raw)
        if not (low <= value <= high):
            self.write("Please enter a number from %d to %d." % (low, high))
            return None
        return value

    def build_plan(self):
        if self.current_plan is None:
            self.current_plan = self.deps.plan()
        return self.current_plan

    def render_simple(self, plan):
        from . import find_models, guided_start, memory_cap
        lines = ["Saint CLI UI - Simple view", ""]
        d = plan.to_dict() if hasattr(plan, "to_dict") else dict(plan)
        lines.append("Your hardware:")
        hw = d.get("hardware") or {}
        for line in find_models.hardware_lines(hw):
            lines.append("  " + line)
        cpu = d.get("cpu") or {}
        if cpu.get("physical_cores"):
            bits = [b for b in (cpu.get("model_name"),
                                "%d performance cores (%d threads)" % (
                                    cpu.get("p_cores", 0),
                                    cpu.get("logical_cpus", 0)),
                                "%d efficiency cores" % cpu.get("e_cores", 0))
                    if b]
            lines.append("  CPU: " + ", ".join(bits))
        mem = d.get("memory") or {}
        if mem:
            lines.append("  Memory for Saint: %s GiB (recommended %s GiB, "
                         "safe max %.1f GiB, hard ceiling %.1f GiB)" % (
                             memory_cap._fmt_gib(mem["cap_gib"]),
                             memory_cap._fmt_gib(mem["recommended_gib"]),
                             mem["safe_max_gib"], mem["hard_ceiling_gib"]))
            if mem.get("warning"):
                lines.append("  warning: %s" % mem["warning"])
        lines.append("")
        lines.append("Your models (%d found):" % d.get("models_found", 0))
        chosen = d.get("chosen_model") or {}
        if chosen:
            fit = chosen.get("fit") or {}
            lines.append("  Chosen: %s (%s, %s)" % (
                chosen.get("label"), chosen.get("size_human"),
                fit.get("verdict")))
            lines.append("  path: %s" % chosen.get("path"))
        else:
            lines.append("  No local model was found in the usual folders.")
        lines.append("")
        lines.append("Your guided plan (advice only):")
        for a in d.get("actions", []):
            title = a.get("title", "")
            if a.get("label"):
                title += " [%s]" % a["label"]
            if a.get("changes_output"):
                title += " (changes output)"
            lines.append("  %d. %s" % (a.get("step", 0), title))
            if a.get("command"):
                lines.append("     command (you run it; Saint never does): %s"
                             % a["command"])
            if a.get("plain"):
                lines.append("     what to try if it does not fit:")
                for sub in str(a["plain"]).splitlines():
                    lines.append("       " + sub)
        if not d.get("actions"):
            lines.append("  No model plan yet. Try a smaller GGUF model or "
                         "run saint-tuner find-models for details.")
        notes = d.get("notes") or []
        if notes:
            lines.append("")
            lines.append("Notes:")
            lines.extend("  - " + n for n in notes)
        lines.append("")
        lines.append("Advice only: nothing was started, stopped or changed.")
        return "\n".join(lines)

    def simple_menu(self):
        self.write("1. Open expert settings")
        self.write("2. Save this plan as a profile (asks for your approval)")
        self.write("3. Refresh hardware and models")
        self.write("4. Quit")

    def expert_menu(self):
        self.write("Expert settings (advice only unless you approve a save):")
        for i, (_fid, title) in enumerate(EXPERT_FEATURES, 1):
            self.write("  %d. %s" % (i, title))
        self.write("  %d. Back to simple view" % (len(EXPERT_FEATURES) + 1))
        self.write("  %d. Quit" % (len(EXPERT_FEATURES) + 2))

    def save_profile(self):
        from . import guided_start
        plan = self.build_plan()
        self.write("Save this plan as a Saint profile JSON in the state "
                   "directory? No model file is touched and no service is "
                   "started or stopped.")
        answer = self.ask("Save this plan? [y/N] ")
        if not _apply.approved(answer):
            self.write("Not saved. Nothing was written.")
            return 2
        state_dir = self.deps.state_dir or guided_start.statelog.state_dir()
        stamp, iso = self.deps.stamps()
        try:
            profile_path, backup_path = guided_start._apply_writes(
                plan, state_dir, stamp, iso)
        except OSError as e:
            self.write("error: could not write the profile (%s)" % e)
            return 2
        self.write("Saved the plan as %s" % profile_path)
        self.write("Backup record: %s" % backup_path)
        self.write("Undo (never overwrites): mv -n %s %s.rolled-back-%s"
                   % (profile_path, profile_path, stamp))
        return 0

    def run(self):
        if not self.tty_present():
            try:
                plan = self.build_plan()
                self.write(guided_start_text(plan))
            except (ValueError, OSError) as e:
                self.write("Could not build the guided plan (%s)." % e)
            self.write("Standard input is not a terminal, so the interactive "
                       "menu was not started. Run 'saint-tuner cli-ui' in a "
                       "terminal to use the menus.")
            return 0
        self.write("Saint CLI UI (standard library only)")
        while True:
            try:
                plan = self.build_plan()
            except (ValueError, OSError) as e:
                self.write("Could not build the guided plan: %s" % e)
                return 2
            self.write(self.render_simple(plan))
            self.simple_menu()
            choice = self.ask_choice("Enter a number [1-4]: ", 1, 4)
            if choice is None:
                self.write("No selection made. Exiting.")
                return 0
            if choice == 1:
                if self.run_expert() == "quit":
                    return 0
            elif choice == 2:
                self.save_profile()
            elif choice == 3:
                self.current_plan = None
            elif choice == 4:
                self.write("Goodbye. Advice only; no engine was started, "
                           "stopped or changed.")
                return 0

    def run_expert(self):
        back = len(EXPERT_FEATURES) + 1
        quit_ = len(EXPERT_FEATURES) + 2
        while True:
            self.expert_menu()
            choice = self.ask_choice(
                "Enter a number [1-%d]: " % quit_, 1, quit_)
            if choice is None or choice == quit_:
                self.write("Goodbye. Advice only; no engine was started, "
                           "stopped or changed.")
                return "quit"
            if choice == back:
                return
            fid = EXPERT_FEATURES[choice - 1][0]
            handler = getattr(self, "show_" + fid.replace("-", "_"))
            try:
                handler()
            except (ValueError, OSError) as e:
                self.write("error: %s" % e)
            self.write("")

    def show_os(self):
        sensor = self.deps.sensor()
        report = oslayer.render_os_report(sensor)
        self.write(report)
        if sensor.get("os") == "unknown" and UNKNOWN_PHRASE not in report:
            self.write(UNKNOWN_PHRASE)

    def _memory_io(self):
        from . import memory_cap
        return memory_cap.MemoryIo(state_dir=self.deps.state_dir,
                                   has_tty=self.tty_present,
                                   ask=self.ask)

    def show_memory(self):
        from . import memory_cap
        io_ = self._memory_io()
        view_args = types.SimpleNamespace(set_gib=None, reset=False,
                                          model=None, json=False)
        if memory_cap.cmd_memory(view_args, out=self.out, err=self.err,
                                 io=io_) != 0:
            return
        action = self.ask_choice(
            "Memory options: 1. Set size in GiB, 2. Reset to recommended, "
            "3. Back [1-3]: ", 1, 3)
        if action in (1, 2):
            set_gib = None
            if action == 1:
                raw = self.ask("New memory size in GiB (for example 13.5): ")
                if raw is None or not raw.strip():
                    self.write("Cancelled. Nothing was written.")
                    return
                set_gib = raw.strip()
            args = types.SimpleNamespace(set_gib=set_gib,
                                         reset=(action == 2),
                                         model=None, json=False)
            memory_cap.cmd_memory(args, out=self.out, err=self.err, io=io_)

    def _basalt_io(self):
        from . import basalt_tune
        return basalt_tune.TuneIo(state_dir=self.deps.state_dir,
                                  has_tty=self.tty_present,
                                  ask=self.ask)

    def show_basalt(self):
        from . import basalt_tune
        io_ = self._basalt_io()
        args = types.SimpleNamespace(basalt_action="show", name=None,
                                     value=None, yes=False, json=False)
        if basalt_tune.cmd_basalt(args, out=self.out, err=self.err,
                                  io=io_) != 0:
            return
        action = self.ask_choice(
            "Basalt options: 1. Set a knob, 2. Reset a knob to auto, "
            "3. Back [1-3]: ", 1, 3)
        if action not in (1, 2):
            return
        name = self.ask("Knob name (for example adapt-swaps): ")
        if not name:
            self.write("Cancelled. Nothing was written.")
            return
        value = None
        if action == 1:
            value = self.ask("New value: ")
            if value is None or not value.strip():
                self.write("Cancelled. Nothing was written.")
                return
            value = value.strip()
        args = types.SimpleNamespace(
            basalt_action="set" if action == 1 else "reset",
            name=name, value=value, yes=False, json=False)
        basalt_tune.cmd_basalt(args, out=self.out, err=self.err, io=io_)

    def show_benchmarks(self):
        from . import update2_findings
        self.write(update2_findings.render_text(os_sensor=self.deps.sensor()))

    def show_profile_slow(self):
        from . import profile_slow
        report = profile_slow.build_report()
        self.write(profile_slow.render_text(report))

    def show_engine_catalog(self):
        from . import engine_recommender
        result = engine_recommender.semi_trusted_catalog(self.deps.sensor())
        self.write(result["text"])

    def show_roofline(self):
        from . import roofline_cmd
        active = _number(self.ask("Weight bytes read per token in GiB "
                                  "(blank to cancel): "))
        if active is None:
            self.write("Cancelled.")
            return
        bw = _number(self.ask("Memory bandwidth in GB/s (blank to use a "
                              "GPU spec sheet): "))
        gpu = None
        if bw is None:
            gpu = self.ask("GPU name for the spec-sheet table (for example "
                           "NVIDIA GeForce RTX 5060 Ti): ") or None
        tps = _number(self.ask("Your measured decode tok/s (optional): "))
        acc = _number(self.ask("Measured draft acceptance, 0 to 1 "
                               "(optional): "))
        cost = _number(self.ask("Cost of one drafted token, as a fraction "
                                "of a decode step (optional): "))
        sensor = self.deps.sensor()
        res = roofline_cmd.analyze(
            active_gib=active, bandwidth_gbs=bw, gpu=gpu, measured_tps=tps,
            acceptance=acc, draft_cost=cost, os_sensor=sensor)
        text = roofline_cmd.render_text(res)
        self.write(text)
        notes = oslayer.engine_notes(
            sensor, ("llama_cpp_cuda", "llama_cpp_metal", "mlx"))
        if notes:
            self.write("OS notes:\n" + "\n".join(notes))

    def show_cliff_replay(self):
        from . import cliff_warning
        path = self.ask("Path to a measurement log to replay offline "
                        "(blank to cancel): ")
        if not path:
            self.write("Cancelled.")
            return
        args = types.SimpleNamespace(logfile=path, json=False,
                                     experimental_latched=False)
        buf = io.StringIO()
        err_buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err_buf):
            rc = cliff_warning.cmd_cliff_replay(args)
        if buf.getvalue():
            self.write(buf.getvalue().rstrip("\n"))
        if err_buf.getvalue():
            self.write(err_buf.getvalue().rstrip("\n"))
        if rc == 0:
            self.write("Report only: offline replay reads a file and works "
                       "on Linux, Windows and macOS; live zram sampling is "
                       "Linux-only.")
            for line in oslayer.engine_notes(self.deps.sensor(), ("zram",)):
                self.write(line)

    def show_gpu_unlock(self):
        from . import gpu_unlock
        sensor = self.deps.sensor()
        gate = gpu_unlock.os_gate(sensor)
        if gate["status"] != "available":
            head = ("gpu-unlock is not available here."
                    if gate["status"] == "unavailable" else UNKNOWN_PHRASE)
            self.write(head)
            for line in gate["lines"]:
                self.write(line)
            self.write("No commands are shown. Nothing was changed.")
            return
        self.write(GPU_WARNING_PLAIN)
        self.write(gpu_unlock.NO_MEASURED_SPEEDUP)
        answer = self.ask("Type y to confirm you accept the risk and view "
                          "the commands (Saint only prints them and never "
                          "runs them) [y/N]: ")
        if not _apply.approved(answer):
            self.write("Not confirmed. No commands were shown. Nothing was "
                       "changed.")
            return
        info = gpu_unlock.preflight(run=self.deps.gpu_run)
        if not info.get("ok"):
            self.write(_plain(gpu_unlock.main_flow(True, info, sensor=sensor)))
            return
        watts = _number(self.ask(
            "Power limit in watts (blank to suggest the card maximum of "
            "%.0f W): " % info["power_max_limit_w"]))
        clock = _number(self.ask(
            "Lock SM clock in MHz (blank for no clock lock): "))
        if watts is None and clock is None:
            suggested = gpu_unlock.suggest(info)
            if suggested.get("ok") and suggested.get("apply"):
                text = _plain(gpu_unlock.main_flow(
                    True, info, sensor=sensor,
                    power_limit_w=info["power_max_limit_w"]))
            else:
                text = (_plain(gpu_unlock.main_flow(True, info, sensor=sensor))
                        + "\nNo power or clock change suggested.")
        else:
            text = _plain(gpu_unlock.main_flow(
                True, info, sensor=sensor,
                power_limit_w=watts, lock_sm_mhz=clock))
        self.write(text)

    def show_idle_hardware(self):
        from . import idle_hardware
        rep = idle_hardware.report()
        self.write(idle_hardware.render_text(rep))

    def show_export(self):
        from . import results_export
        path = self.ask("Path to one measurement JSON file (blank to "
                        "cancel): ")
        if not path:
            self.write("Cancelled.")
            return
        with open(path, "r", encoding="utf-8") as f:
            measurement = json.load(f)
        extra = self.ask("Extra text to redact, such as your hostname or "
                         "user name (optional): ")
        private = tuple(x.strip() for x in (extra or "").split(",")
                        if x.strip())
        if self.deps.export_fn is not None:
            bundle = self.deps.export_fn(measurement, private=private)
        else:
            bundle = results_export.build_bundle(measurement, private=private)
        text = results_export.to_markdown(bundle)
        self.write(text)
        self.write("preview only: nothing was written or uploaded.")
        out_path = self.ask("Save this bundle to a NEW file? Enter a path, "
                            "or leave blank to keep preview only: ")
        if not out_path:
            return
        answer = self.ask("Write the sanitized bundle to %s? [y/N] " % out_path)
        if not _apply.approved(answer):
            self.write("Not written.")
            return
        results_export.write_new_file(out_path, text)
        self.write("wrote %s. Nothing was uploaded." % out_path)


def guided_start_text(plan):
    from . import guided_start
    return guided_start.render_text(plan, expert=False)


def cmd_cli_ui(args, stdin=None, stdout=None, stderr=None, deps=None,
               is_tty=None):
    """Entry point for `saint-tuner cli-ui`."""
    deps = deps or CliUiDeps(
        dirs=getattr(args, "dirs", None),
        model=getattr(args, "model", None),
        state_dir=getattr(args, "state_dir", None))
    ui = CliUi(stdin=stdin, stdout=stdout, stderr=stderr, deps=deps,
               is_tty=is_tty)
    return ui.run()


def main(argv=None):
    from . import cli
    ap = cli.build_parser()
    ns = ap.parse_args(["cli-ui"] + list(sys.argv[1:] if argv is None else argv))
    return cmd_cli_ui(ns)


if __name__ == "__main__":
    sys.exit(main())
