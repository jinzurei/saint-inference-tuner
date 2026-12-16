"""apply and rollback on Windows and macOS: the "setting file" path.

There is no systemd on these systems, so the approved setting LLAMA_MOE_CACHE_DIRECT_IO=1 is kept in Saint's own
state folder (engine-settings/saint-direct-io.env, plus a one line launcher snippet next to it) instead of a systemd
drop-in. Saint cannot restart the engine here, so the user restarts it from a shell that loaded the file and Saint
waits, like the "process" restart style on Linux. Everything else is the Linux apply: the enabled gate, health 200,
idle slots, eligibility from the engine log line, the exact diff, "Apply? [y/N]" every time, the baseline greedy hash
twice, the rollback file, the apply log, the quality gate after the restart, automatic rollback on failure or
interrupt, and rollback with its own approval. Nothing is deleted: a prior file is renamed aside to a dated name and
never overwritten. No systemctl, launchctl or taskkill is ever run. fcntl and msvcrt are imported only inside
functions, never at import time, and the typed-ahead clearing for this console is typed_ahead.clear: termios on
macOS, the console input buffer of the opened CONIN$ handle on Windows, where it is best effort.

Simulated platforms only: tested with injected sensors, consoles and a fake engine, not yet run on a real Windows or
macOS machine.
"""
import os
import time

from . import apply as ap
from . import osport
from . import typed_ahead

SETTING_DIR = "engine-settings"
SETTING_NAME = "saint-direct-io.env"
LAUNCHERS = {
    "windows": ("saint-direct-io.ps1", f"$env:{ap.CHANGE_VAR} = '{ap.CHANGE_VALUE}'"),
    "macos": ("saint-direct-io.sh", f"export {ap.CHANGE_VAR}={ap.CHANGE_VALUE}"),
}
CONSOLE_PATHS = {"windows": ("CONIN$", "CONOUT$"), "macos": ("/dev/tty", "/dev/tty")}
NO_PRECEDENCE = "no systemd precedence on this OS; the engine must be started from a shell that loaded the file"
PLATFORMS = tuple(LAUNCHERS)


def setting_text(apply_id):
    return (f"# Written by saint-tuner apply, id {apply_id}. Undo with: saint-tuner rollback\n"
            f"{ap.CHANGE_VAR}={ap.CHANGE_VALUE}\n")


def launcher_text(platform, apply_id):
    return f"# Written by saint-tuner apply, id {apply_id}. Undo with: saint-tuner rollback\n{LAUNCHERS[platform][1]}\n"


# ---------------- the console ----------------
class Console:
    """The interactive console: CONIN$ and CONOUT$ on Windows, /dev/tty on macOS. Answers come only from the console,
    never from stdin, a flag, an environment variable or a config file."""
    def __init__(self, platform):
        self.platform = platform
        self.inp, self.outp = CONSOLE_PATHS[platform]
        self.last_clear = None
        with open(self.inp, "r", encoding="utf-8"):     # OSError when there is no console
            pass

    def _flush_typed_ahead(self, inp):
        """Discard input typed before the prompt is drawn, on this platform. The result carries the
        detected OS in plain language when clearing did not happen, and on Windows it always carries
        the note that this is best effort, which Console.ask draws above the prompt."""
        return typed_ahead.clear(self.platform, inp)

    def ask(self, text):
        try:
            with open(self.inp, "r", encoding="utf-8") as inp:
                result = self._flush_typed_ahead(inp)
                self.last_clear = result
                if result.note:
                    text = result.note + "\n" + text
                with open(self.outp, "w", encoding="utf-8") as out:
                    out.write(text)
                    out.flush()
                line = inp.readline()
        except (OSError, ValueError):
            return None
        return None if line == "" else line

    def wait(self, text):
        return self.ask(text)


def open_console(platform):
    try:
        return Console(platform)
    except (OSError, KeyError):
        return None


# ---------------- the lock ----------------
def _try_lock(fd):
    try:
        import fcntl
    except ImportError:
        import msvcrt
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        return
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _unlock(fd):
    try:
        import fcntl
    except ImportError:
        import msvcrt
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        return
    fcntl.flock(fd, fcntl.LOCK_UN)


class PortableLock:
    """The state lock through osport.FileLock, non-blocking: a second apply or rollback refuses instead of waiting.
    The lock file stays (it is empty and is never deleted)."""
    def __init__(self):
        self.path = os.path.join(ap.state_dir(), ap.LOCK_NAME)
        self.lock = osport.FileLock(self.path, lock_fn=_try_lock, unlock_fn=_unlock)

    def __enter__(self):
        try:
            self.lock.__enter__()
        except OSError:
            if self.lock._fd is not None:
                os.close(self.lock._fd)
                self.lock._fd = None
            raise ap.Refused(f"another saint-tuner apply or rollback is running (lock: {self.path})") from None
        return self

    def __exit__(self, *exc):
        return self.lock.__exit__(*exc)


class NoSystemctl:
    """Stands where systemctl stands on Linux. Saint never runs systemctl, launchctl or taskkill on this path."""
    unit = None

    def _never(self, *a, **k):
        raise RuntimeError("Saint runs no service manager command on this OS")

    show = show_precedence = daemon_reload = restart = _never


def move_aside(path, base, platform=None, rename_fn=None):
    """Rename path to base, or base-1, base-2, ...: the first free name. Never overwrites, never deletes."""
    for n in range(1000):
        name = base if n == 0 else f"{base}-{n}"
        if os.path.lexists(name):
            continue
        try:
            osport.move_noreplace(path, name, platform=platform, rename_fn=rename_fn)
            return name
        except FileExistsError:
            continue
    raise OSError(17, "no free name to rename aside to", base)


# ---------------- apply and rollback ----------------
class PortableRun(ap.Run):
    """apply and rollback with the setting file in the state folder. platform: 'windows' or 'macos'."""
    def __init__(self, ad, console, platform, rename_fn=None, **kw):
        if platform not in PLATFORMS:
            raise ValueError(f"no setting file path for platform {platform!r}")
        super().__init__(ad, console, systemctl=NoSystemctl(), **kw)
        self.platform = platform
        self.rename_fn = rename_fn
        self.mode = "process"
        self.restore_asides = []
        self.restore_target = None

    # -- paths and words --
    def setting_dir(self):
        return os.path.join(osport.state_dir(self.platform), SETTING_DIR)

    def setting_path(self):
        return os.path.join(self.setting_dir(), SETTING_NAME)

    def launcher_path(self):
        return os.path.join(self.setting_dir(), LAUNCHERS[self.platform][0])

    def launch_lines(self):
        launcher = self.launcher_path()
        if self.platform == "windows":
            return [f"Launch line (Windows PowerShell): . '{launcher}'  then start the engine from that same window."]
        return [f"Launch line (macOS): source '{launcher}'  then start the engine from that same shell.",
                (f"If launchd starts your engine, add {ap.CHANGE_VAR} with the value {ap.CHANGE_VALUE} to "
                 "EnvironmentVariables in its plist instead, then restart it.")]

    def approval_prompt(self, text):
        from . import oslayer
        features = {"systemd_dropin_settings": False,
                    "typed_ahead_clear": self.platform == "macos"}
        notes = oslayer.engine_notes({"os": self.platform, "features": features},
                                     ("systemd_dropin_settings", "typed_ahead_clear"))
        return "\n".join(notes) + "\n" + text

    def restart_hint(self):
        if self.platform == "windows":
            return (f"close the engine and start it again from a new PowerShell window that has not loaded "
                    f"{LAUNCHERS['windows'][0]}")
        return (f"stop the engine and start it again from a new shell that has not sourced {LAUNCHERS['macos'][0]} "
                f"(launchd users: take {ap.CHANGE_VAR} out of the plist EnvironmentVariables)")

    def check_unit(self):
        return

    def precedence_notes(self):
        return [NO_PRECEDENCE]

    def lock(self):
        return PortableLock()

    def require_file_log(self):
        spec = self.ad.log_source or ""
        if not (spec.startswith("file:") and spec[5:]):
            raise ap.Refused("there is no systemd journal on this OS, so Saint reads the engine log from a file. "
                             "Set log_source = file:PATH in the adapter config ([adapter] section), where PATH is the "
                             "file your engine writes its log to")

    def restart_step(self, wanted):
        if wanted == "with":
            self.say("Now restart your engine with the setting loaded. Saint cannot restart it on this OS.")
            for line in self.launch_lines():
                self.say("  " + line)
        else:
            self.say(f"Now {self.restart_hint()}.")
        ans = self.tty.wait("Press Enter when the engine has restarted (type abort to stop): ")
        if ans is None or ans.strip().lower() == "abort":
            raise ap.GateFailed("the restart was not confirmed")

    # -- apply --
    def _apply(self):
        ad = self.ad
        if not ad.apply_enabled:
            raise ap.Refused("apply is off. It runs only when the adapter config file has 'apply = enabled' in "
                             "[adapter]")
        if self.tty is None:
            raise ap.Refused("needs an interactive console")
        self.require_file_log()
        self.warn_unfinished()
        if not ap.health_ok(ad):
            raise ap.Refused(f"the engine at {ad.backend} does not answer health 200; Saint never starts an engine")
        text = ap.read_engine_log(ad, ad.unit)
        if text is None:
            raise ap.Refused("cannot read the engine log file, so eligibility cannot be shown")
        line = ap.parse_log_line(text)
        if line is None:
            self.say(f"{ap.NO_CHANGE}: the engine log has no MoE cache direct I/O line. apply needs the expert cache "
                     "already configured (--moe-cache-mib N with experts kept in host memory) on a build that reads "
                     f"{ap.CHANGE_VAR}; Saint never changes the cache size.")
            return ap.EXIT_OK
        if line["direct_io"] == "on":
            self.say(f"{ap.NO_CHANGE}: direct I/O is already on (ratio {line['ratio']}).")
            return ap.EXIT_OK
        if line["ratio"] is None or line["ratio"] < ap.MIN_RATIO:
            self.say(f"{ap.NO_CHANGE}: ratio {line['ratio']} is below {ap.MIN_RATIO:.2f}, the lowest ratio the "
                     "measured data covers.")
            return ap.EXIT_OK
        if ap.slots_idle(ad) is not True:
            raise ap.Refused("a slot is busy or the slots path cannot be read; run apply while the engine is idle")
        base_id = f"{ap.utc_stamp()}-{self.platform}"
        apply_id, n = base_id, 0
        while os.path.lexists(os.path.join(ap.state_dir(), f"rollback-{apply_id}.json")):
            n += 1
            apply_id = f"{base_id}-{n}"
        rb_path = os.path.join(ap.state_dir(), f"rollback-{apply_id}.json")
        path, launcher = self.setting_path(), self.launcher_path()
        prior, prior_launcher = ap.read_text(path), ap.read_text(launcher)
        new, new_launcher = setting_text(apply_id), launcher_text(self.platform, apply_id)
        lines = ["saint-tuner apply: change 1 of 1 (direct I/O)",
                 (f"Evidence: engine logs {line['mapped_gib']:g} GiB mapped vs {line['avail_gib']:g} GiB available "
                  f"(ratio {line['ratio']}), direct I/O off."),
                 (f"          Measured rows at ratio {ap.MIN_RATIO:.2f} to {ap.MAX_MEASURED_RATIO:.2f}: direct I/O "
                  "faster in every pair."),
                 "There is no systemd here, so the setting is kept in Saint's state folder:"]
        if prior is not None:
            lines.append(f"An existing {SETTING_NAME} will be renamed aside to a dated name (kept) and replaced:")
        lines.append(ap._diff(prior, new, path))
        lines.append(f"Launcher written next to it: {launcher} (line: {LAUNCHERS[self.platform][1]})"
                     + ("; the existing one is renamed aside to a dated name (kept)." if prior_launcher is not None
                        else "."))
        lines += self.launch_lines()
        lines += self.precedence_notes()
        lines += ["Then: you restart your engine with the file loaded; Saint cannot restart it on this OS and waits.",
                  "After y, Saint sends its fixed test prompt twice before the change and twice after it",
                  "(greedy, 64 tokens; only hashes are kept, never the text).",
                  "If output differs or the setting does not take effect, Saint reverts automatically.",
                  f"Rollback file: {rb_path}",
                  "Apply? [y/N] "]
        if not ap.approved(self.tty.ask(self.approval_prompt("\n".join(lines)))):
            self.say("Not applied. Nothing was written.")
            return ap.EXIT_DECLINED
        try:
            h1, h2 = ap.gate_twice(ad.backend)
        except ap.GateFailed as e:
            raise ap.Refused(f"baseline: {e}") from None
        if h1 != h2:
            raise ap.Refused("the engine gave two different outputs for the same greedy prompt, so a quality proof "
                             "is not possible on this backend")
        self.apply_id = apply_id
        with self.lock():                       # from here on Saint writes; a second apply or rollback refuses
            if ap.read_text(path) != prior or ap.read_text(launcher) != prior_launcher:
                raise ap.Refused("the setting file changed while the question was open, so the diff you approved is "
                                 "stale", ap.STALE_NOTE)
            os.makedirs(ap.state_dir(), exist_ok=True)
            os.makedirs(self.setting_dir(), exist_ok=True)
            stamp = ap.utc_stamp()
            moved = ap.unused_name(f"{path}.replaced-{stamp}") if prior is not None else None
            moved_l = ap.unused_name(f"{launcher}.replaced-{stamp}") if prior_launcher is not None else None
            rec = {"schema": ap.SCHEMA_VERSION, "id": apply_id, "created": ap.utc_iso(), "unit": ad.unit,
                   "mode": self.mode, "backend": ad.backend,
                   "change": {"var": ap.CHANGE_VAR, "value": ap.CHANGE_VALUE},
                   "dropin_path": path, "prior": {"existed": prior is not None, "text": prior, "sha256": ap.sha(prior),
                                                  "moved_to": moved},
                   "applied": {"text": new, "sha256": ap.sha(new)},
                   "baseline_sha256": h1, "evidence": line,
                   "platform": self.platform, "setting_file": path,
                   "launcher": {"path": launcher,
                                "prior": {"existed": prior_launcher is not None, "text": prior_launcher,
                                          "sha256": ap.sha(prior_launcher), "moved_to": moved_l},
                                "applied": {"text": new_launcher, "sha256": ap.sha(new_launcher)}}}
            try:
                ap.write_new(rb_path, ap.json.dumps(rec, indent=2, sort_keys=True) + "\n", 0o600)
                ap.append_log("approved", apply_id, rollback_file=rb_path, baseline_sha256=h1, evidence=line,
                              platform=self.platform)
                if moved:
                    osport.move_noreplace(path, moved, platform=self.platform, rename_fn=self.rename_fn)
                osport.atomic_write_new(path, new)
                if moved_l:
                    osport.move_noreplace(launcher, moved_l, platform=self.platform, rename_fn=self.rename_fn)
                osport.atomic_write_new(launcher, new_launcher)
                ap.append_log("written", apply_id, path=path, sha256=ap.sha(new), moved_prior_to=moved,
                              launcher=launcher, moved_prior_launcher_to=moved_l)
                since = time.time()
                self.restart_step("with")
                ap.append_log("restarted", apply_id, mode=self.mode, platform=self.platform)
                after = self.verify(h1, since)
                ap.append_log("verified", apply_id, sha256=h1, evidence=after)
            except BaseException as e:
                code = self.fail(rec, rb_path, ap.describe_exit(e))
                if isinstance(e, (ap.GateFailed, OSError)):
                    return code
                raise
        self.say(f"Applied and verified: {ap.CHANGE_VAR}={ap.CHANGE_VALUE}; output identical to the baseline "
                 f"({h1[:12]}). Setting file: {path}. Start the engine from a shell that loaded {launcher} from now "
                 f"on. Undo with: saint-tuner rollback --id {apply_id}")
        return ap.EXIT_OK

    # -- rollback --
    def _restore_one(self, path, prior):
        if not path:
            return None
        self.restore_target = path
        want = prior.get("text") if prior.get("existed") else None
        current = ap.read_text(path)
        aside = None
        if current != want:
            if current is not None:
                aside = move_aside(path, f"{path}.rolled-back-{ap.utc_stamp()}",
                                   platform=self.platform, rename_fn=self.rename_fn)
                self.restore_asides.append(aside)
            if want is not None:
                osport.atomic_write_new(path, want)
        return aside

    def restore(self, rec):
        """Return the setting file and the launcher to the snapshot: the current file is renamed aside (never over
        another file) and the prior text, if there was one, is written back exclusively. Nothing is deleted."""
        self.restore_asides = []
        self.restore_target = None
        prior = rec.get("prior") or {}
        aside = self._restore_one(rec.get("dropin_path"), prior)
        lrec = rec.get("launcher") or {}
        aside_l = self._restore_one(lrec.get("path"), lrec.get("prior") or {})
        ap.append_log("rolled_back", rec["id"], moved_to=aside, restored_prior=bool(prior.get("existed")),
                      launcher_moved_to=aside_l)
        return aside

    def _partial_restore_note(self, rec, err):
        state_dir = osport.state_dir(self.platform)
        setting = os.path.join(state_dir, SETTING_DIR, SETTING_NAME)
        known_asides = [
            (rec.get("prior") or {}).get("moved_to"),
            ((rec.get("launcher") or {}).get("prior") or {}).get("moved_to"),
            *self.restore_asides,
        ]
        kept = list(dict.fromkeys(path for path in known_asides if path and os.path.lexists(path)))
        kept_text = "\n".join(f"  {path}" for path in kept) if kept else "  (none recorded as present)"
        prior_setting = (rec.get("prior") or {}).get("moved_to")
        launcher_record = rec.get("launcher") or {}
        prior_launcher = (launcher_record.get("prior") or {}).get("moved_to")
        launcher = launcher_record.get("path")
        if self.platform == "windows":
            def ps_quote(value):
                return "'" + value.replace("'", "''") + "'"

            commands = []
            for name, target, prior in (
                ("setting", setting, prior_setting),
                ("launcher", launcher, prior_launcher),
            ):
                if not target:
                    continue
                commands.append(f"${name} = {ps_quote(target)}")
                if prior:
                    commands.append(f"$prior_{name} = {ps_quote(prior)}")
                commands.append(
                    f"if (Test-Path -LiteralPath ${name}) {{ Move-Item -LiteralPath ${name} "
                    f"-Destination (${name} + '.manual-undo-{rec['id']}') -NoClobber -ErrorAction Stop }}"
                )
                if prior:
                    commands.append(
                        f"Copy-Item -LiteralPath $prior_{name} -Destination ${name} "
                        "-NoClobber -ErrorAction Stop"
                    )
            commands.append(
                "# Start the engine from a fresh PowerShell window without dot-sourcing saint-direct-io.ps1."
            )
        else:
            import shlex

            commands = []
            for name, target, prior in (
                ("setting", setting, prior_setting),
                ("launcher", launcher, prior_launcher),
            ):
                if not target:
                    continue
                commands.append(f"{name}={shlex.quote(target)}")
                if prior:
                    commands.append(f"prior_{name}={shlex.quote(prior)}")
                commands.append(
                    f"if [ -e \"${name}\" ]; then mv -n \"${name}\" "
                    f"\"${name}.manual-undo-{rec['id']}\"; fi"
                )
                if prior:
                    commands.append(f'cp -n "$prior_{name}" "${name}"')
            commands.append("# Start the engine from a fresh shell without sourcing saint-direct-io.sh.")
        command_text = "\n".join(f"  {line}" for line in commands if line)
        note = (
            f"Partial rollback on detected {self.platform}: a file operation failed ({err}). "
            "Linux uses a systemd drop-in; Windows and macOS use the setting file and a shell launcher. "
            "This step may fail when the filesystem or file permissions prevent a no-overwrite rename or create. "
            "Stop the engine before recovering. The setting file is "
            f"{setting} (relative to the Saint state dir: engine-settings/{SETTING_NAME}). "
            "Keep every renamed-aside file; do not delete or overwrite any file. "
            f"Kept renamed-aside files:\n{kept_text}\n"
            "Undo by hand with these detected-OS commands. The no-clobber options preserve existing files; if no "
            "prior file existed, its current file is retained under a manual-undo name and the target remains "
            "absent. Use the normal engine start command for this OS:\n"
            f"{command_text}\n"
            "The apply log records completed steps."
        )
        return note

    def _rollback(self, apply_id):
        if self.tty is None:
            raise ap.Refused("needs an interactive console")
        self.warn_unfinished()
        recs = [r for r in ap.rollback_records() if "approved" in r["_events"]]
        if apply_id:
            recs = [r for r in recs if r["id"] == apply_id]
            if not recs:
                raise ap.Refused(f"no applied change with id {apply_id}")
        else:
            recs = [r for r in recs if "rolled_back" not in r["_events"]]
            if not recs:
                self.say("Nothing to roll back.")
                return ap.EXIT_OK
        rec = recs[-1]
        if "rolled_back" in rec["_events"]:
            self.say(f"{rec['id']} is already rolled back.")
            return ap.EXIT_OK
        if not rec.get("setting_file") and rec.get("dropin_path"):
            raise ap.Refused(f"{rec['id']} was applied as a systemd drop-in on Linux; roll it back on that machine")
        self.mode = "process"
        path = rec.get("dropin_path")
        lrec = rec.get("launcher") or {}
        lpath = lrec.get("path")
        current = ap.read_text(path) if path else None
        current_l = ap.read_text(lpath) if lpath else None
        target = rec["prior"]["text"] if rec["prior"]["existed"] else None
        lines = [f"saint-tuner rollback: {rec['id']}"]
        if path:
            if current is not None and ap.sha(current) != rec["applied"]["sha256"]:
                lines.append("Note: the setting file was changed after apply; the current text is kept in the "
                             "renamed copy.")
            lines.append(ap._diff(current, target, path))
            if current is not None:
                lines.append(f"The current file is renamed to {path}.rolled-back-<UTC> (kept).")
        if lpath and current_l is not None:
            lines.append(f"The launcher {lpath} is renamed to a dated name the same way (kept)"
                         + (" and the earlier launcher is put back." if lrec.get("prior", {}).get("existed") else "."))
        lines.append(f"Then: {self.restart_hint()}. Saint cannot restart the engine on this OS.")
        lines.append("Roll back? [y/N] ")
        if not ap.approved(self.tty.ask(self.approval_prompt("\n".join(lines)))):
            self.say("Not rolled back. Nothing was written.")
            return ap.EXIT_DECLINED
        with self.lock():
            if (path and ap.read_text(path) != current) or (lpath and ap.read_text(lpath) != current_l):
                raise ap.Refused("the setting file changed while the question was open, so the diff you approved is "
                                 "stale", ap.STALE_NOTE)
            with self.signals.holding():
                try:
                    aside = self.restore(rec)
                except OSError as e:
                    failed_path = self.restore_target or path
                    raise ap.Refused(
                        f"rollback file step failed for {failed_path}: {e}",
                        self._partial_restore_note(rec, e),
                    ) from None
        code = self.rollback_restart()
        self.say("Rolled back." + (f" The applied setting file is kept as {aside}." if aside else ""))
        return code
