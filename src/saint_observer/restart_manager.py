"""Restart manager (build step 13, speculation route R2 and every restart-only knob).

Starts and stops ONLY llama-server processes that Saint started itself in this session, and every start or
restart is behind an explicit approval. It never touches systemd units, the user's own server, or any process
it did not start: a stop checks both the pid and the kernel start time recorded at launch, so a reused pid is
refused. Logs go to a fresh run directory; the journal is append-only. Nothing is ever deleted.
"""
import json
import math
import os
import signal
import subprocess
import time
import urllib.request

from . import guardrails


class NotOurs(RuntimeError):
    pass


class NotApproved(RuntimeError):
    pass


def proc_start_time(pid):
    """Kernel start time (clock ticks since boot) of pid from /proc, or None when it is gone."""
    try:
        with open("/proc/%d/stat" % pid) as f:
            stat = f.read()
    except OSError:
        return None
    return int(stat.rsplit(")", 1)[1].split()[19])


def http_healthy(url, timeout=3):
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/health", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


class Handle(object):
    def __init__(self, proc, argv, env_extra, port, label, log_path, start_time, started_at):
        self.proc, self.argv, self.env_extra, self.port = proc, list(argv), dict(env_extra), port
        self.label, self.log_path, self.start_time, self.started_at = label, log_path, start_time, started_at

    @property
    def pid(self):
        return self.proc.pid

    @property
    def url(self):
        return "http://127.0.0.1:%d" % self.port


def describe(argv, env_extra):
    env = " ".join("%s=%s" % kv for kv in sorted(env_extra.items()))
    return (env + " " if env else "") + " ".join(argv)


class RestartManager(object):
    def __init__(self, run_dir, approve, popen=None, start_time=None, kill=None, healthy=None,
                 clock=None, sleep=None, geteuid=None, environ=None):
        guardrails.refuse_root(geteuid)
        os.makedirs(run_dir)  # must be a fresh directory
        self.run_dir = run_dir
        self.approve = approve
        self.popen = popen or subprocess.Popen
        self.start_time = start_time or proc_start_time
        self.kill = kill or os.kill
        self.healthy = healthy or http_healthy
        self.clock = clock or time.time
        self.sleep = sleep or time.sleep
        self.environ = dict(os.environ if environ is None else environ)
        self.journal = os.path.join(run_dir, "restarts.jsonl")
        self._started = {}
        self._n = 0

    def _log(self, event, **fields):
        fields.update(event=event, ts=self.clock())
        with open(self.journal, "a", encoding="utf-8") as f:
            f.write(json.dumps(fields, sort_keys=True) + "\n")

    def record_acceptance(self, acceptance_rate, source, server_log=None,
                          accepted_tokens=None, draft_tokens=None):
        """Append a measured speculative acceptance rate to the managed journal."""
        self._log("draft_acceptance", acceptance_rate=acceptance_rate, source=source,
                  server_log=server_log, accepted_tokens=accepted_tokens,
                  draft_tokens=draft_tokens)

    def latest_acceptance(self):
        """Return the latest valid recorded acceptance rate, if one exists."""
        try:
            handle = open(self.journal, "r", encoding="utf-8")
        except FileNotFoundError:
            return None
        latest = None
        with handle:
            for line_number, raw in enumerate(handle, 1):
                if not raw.strip():
                    continue
                try:
                    row = json.loads(raw)
                except ValueError as error:
                    raise ValueError("journal line %d is not JSON: %s"
                                     % (line_number, error))
                if not isinstance(row, dict) or row.get("event") != "draft_acceptance":
                    continue
                rate = row.get("acceptance_rate")
                if isinstance(rate, bool) or not isinstance(rate, (int, float)) or \
                        not math.isfinite(rate) or not 0.0 <= rate <= 1.0:
                    raise ValueError("journal line %d has an invalid draft acceptance rate"
                                     % line_number)
                latest = {"acceptance_rate": float(rate), "source": "journal",
                          "measurement_source": row.get("source"),
                          "accepted_tokens": row.get("accepted_tokens"),
                          "draft_tokens": row.get("draft_tokens")}
        return latest

    def start(self, argv, env_extra, port, label, reason, health_timeout=900):
        text = "Saint wants to START its own server (%s): %s\n  reason: %s" % (label, describe(argv, env_extra), reason)
        if not self.approve(text):
            self._log("start_declined", label=label, argv=list(argv), env=dict(env_extra), reason=reason)
            raise NotApproved("start not approved; nothing was started")
        self._n += 1
        log_path = os.path.join(self.run_dir, "%s-%d.server.log" % (label, self._n))
        env = dict(self.environ)
        env.update(env_extra)
        with open(log_path, "xb") as log:
            proc = self.popen(list(argv), env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        h = Handle(proc, argv, env_extra, port, label, log_path, self.start_time(proc.pid), self.clock())
        self._started[proc.pid] = h
        self._log("started", label=label, pid=proc.pid, argv=list(argv), env=dict(env_extra), reason=reason,
                  log=log_path)
        t0 = self.clock()
        while self.clock() - t0 < health_timeout:
            if proc.poll() is not None:
                self._log("exited_during_load", label=label, pid=proc.pid, code=proc.poll())
                return h
            if self.healthy(h.url):
                h.load_seconds = self.clock() - t0
                self._log("healthy", label=label, pid=proc.pid, load_seconds=h.load_seconds)
                return h
            self.sleep(2)
        self._log("health_timeout", label=label, pid=proc.pid)
        return h

    def owns(self, h):
        return self._started.get(h.pid) is h and h.start_time is not None and self.start_time(h.pid) == h.start_time

    def stop(self, h, grace=30):
        if not self.owns(h):
            raise NotOurs("pid %s was not started by Saint in this session (or the pid was reused); refusing" % h.pid)
        self.kill(h.pid, signal.SIGTERM)
        t0 = self.clock()
        while self.clock() - t0 < grace and h.proc.poll() is None:
            self.sleep(0.5)
        forced = False
        if h.proc.poll() is None and self.owns(h):
            self.kill(h.pid, signal.SIGKILL)
            forced = True
        self._started.pop(h.pid, None)
        self._log("stopped", label=h.label, pid=h.pid, forced=forced)

    def restart(self, h, argv, env_extra, reason, predicted_gain_s=None, restart_cost_s=None):
        """Restart Saint's own server with new flags, only when worth it and only on approval."""
        if predicted_gain_s is not None and restart_cost_s is not None and predicted_gain_s <= restart_cost_s:
            self._log("restart_skipped", label=h.label, gain=predicted_gain_s, cost=restart_cost_s)
            return None
        if not self.owns(h):
            raise NotOurs("refusing to restart a server Saint did not start")
        text = ("Saint wants to RESTART its own server (%s)\n  from: %s\n  to:   %s\n  reason: %s"
                % (h.label, describe(h.argv, h.env_extra), describe(argv, env_extra), reason))
        if not self.approve(text):
            self._log("restart_declined", label=h.label, reason=reason)
            raise NotApproved("restart not approved; the running server was left as it is")
        self.stop(h)
        return self.start(argv, env_extra, h.port, h.label, reason)
