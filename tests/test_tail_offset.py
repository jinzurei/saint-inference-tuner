"""Tests for the file log tailer: first run starts at the end of the file, later runs resume from the saved offset
(only trusted when the saved state is valid and the log still has the same head), rotation and truncation read the
current file from the beginning, partial lines and chunk boundaries never lose or cut a line, and an unusable state
never makes the tailer re-read the whole history."""
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from saint_observer import adapters, observer

L1 = "prompt eval time =     100.00 ms /    10 tokens (   10.00 ms per token,   100.00 tokens per second)\n"
L2 = "       eval time =     200.00 ms /    20 tokens (   10.00 ms per token,   100.00 tokens per second)\n"
L3 = "      total time =     300.00 ms /    30 tokens\n"


def lines(recs):
    return [r["line"] for r in recs if r["type"] == "logline"]


def notes(recs):
    return [r["msg"] for r in recs if r["type"] == "note"]


def bare(text):
    return text.rstrip("\n")


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.log = os.path.join(self.tmp.name, "engine.log")
        self.state = os.path.join(self.tmp.name, "data", "logtail-state.json")
        self.ad = adapters.default_adapter()

    def tearDown(self):
        self.tmp.cleanup()

    def tail(self, log=None):
        return observer.LogTail(log or self.log, self.ad, state_path=self.state)

    def append(self, text, log=None):
        with open(log or self.log, "a") as f:
            f.write(text)

    def run_once(self, tail):
        """One poll and one commit, as the run loop does. Returns the records."""
        recs = tail.poll()
        recs += tail.commit()
        return recs

    def write_state(self, obj):
        os.makedirs(os.path.dirname(self.state), exist_ok=True)
        with open(self.state, "w") as f:
            f.write(obj if isinstance(obj, str) else json.dumps(obj))

    def read_state(self):
        with open(self.state) as f:
            return json.load(f)


class OffsetTests(Base):
    def test_first_run_starts_at_end_of_file(self):
        self.append(L1 + L2)
        t = self.tail()
        recs = t.poll()
        self.assertEqual(lines(recs), [])
        self.assertIn("log tail started at end of file (no saved offset)", notes(recs))
        self.append(L3)
        self.assertEqual(lines(t.poll()), [bare(L3)])

    def test_first_run_starts_after_the_last_complete_line(self):
        self.append(L1 + L2[:30])                       # the engine is in the middle of writing a line
        t = self.tail()
        self.assertEqual(lines(t.poll()), [])
        self.append(L2[30:] + L3)
        self.assertEqual(lines(t.poll()), [bare(L2), bare(L3)])

    def test_later_run_resumes_from_saved_offset(self):
        self.append(L1)
        self.run_once(self.tail())                      # first run: starts at end
        self.append(L2)                                 # written while the observer is stopped
        t2 = self.tail()                                # new process
        recs = self.run_once(t2)
        self.assertEqual(lines(recs), [bare(L2)])
        self.assertIn("log tail resumed from saved offset", notes(recs))
        self.assertEqual(lines(t2.poll()), [])          # not delivered twice
        self.assertEqual(self.read_state()["pos"], os.path.getsize(self.log))

    def test_state_is_saved_only_by_commit_after_the_records_are_written(self):
        self.append(L1)
        t = self.tail()
        t.poll()
        self.assertFalse(os.path.exists(self.state))    # a crash before the records are written saves nothing
        self.append(L2)
        t.poll()
        t.commit()
        self.assertEqual(self.read_state()["pos"], os.path.getsize(self.log))

    def test_lines_polled_but_not_committed_are_read_again_by_the_next_run(self):
        self.append(L1)
        self.run_once(self.tail())
        self.append(L2)
        crashed = self.tail()
        self.assertEqual(lines(crashed.poll()), [bare(L2)])   # polled, but the process dies before commit
        self.assertEqual(lines(self.run_once(self.tail())), [bare(L2)])

    def test_truncation_reads_from_beginning(self):
        self.append(L1 + L2 + L3)
        t = self.tail()
        self.run_once(t)
        with open(self.log, "w") as f:                  # truncated in place, same inode
            f.write(L1)
        self.assertEqual(lines(self.run_once(t)), [bare(L1)])
        with open(self.log, "w") as f:                  # truncated while stopped, to a shorter file
            f.write(L3)
        self.assertEqual(lines(self.run_once(self.tail())), [bare(L3)])

    def test_truncate_and_regrow_while_stopped_reads_from_beginning(self):
        self.append(L1 + L2)
        self.run_once(self.tail())
        with open(self.log, "w") as f:                  # same inode, longer than before, different head
            f.write(L3 + L3 + L3 + L3)
        recs = self.run_once(self.tail())
        self.assertEqual(lines(recs), [bare(L3)] * 4)
        self.assertIn("log file (re)opened", notes(recs))

    def test_rotation_reads_new_file_from_beginning(self):
        self.append(L1 + L2)
        t = self.tail()
        self.run_once(t)
        os.rename(self.log, self.log + ".1.prev")       # archive rotation renames; a new file appears
        self.append(L3)
        self.assertEqual(lines(self.run_once(t)), [bare(L3)])
        os.rename(self.log, self.log + ".2.prev")       # rotation while stopped, seen by the next run
        self.append(L1)
        self.assertEqual(lines(self.run_once(self.tail())), [bare(L1)])

    def test_file_created_after_start_is_read_from_beginning(self):
        t = self.tail()
        self.assertEqual(t.poll(), [])
        self.append(L1)
        self.assertEqual(lines(t.poll()), [bare(L1)])

    def test_without_state_path_behaviour_is_unchanged(self):
        self.append(L1)
        t = observer.LogTail(self.log, self.ad)
        self.assertEqual(lines(t.poll()), [bare(L1)])
        self.assertEqual(t.commit(), [])
        self.assertFalse(os.path.exists(self.state))


class SavedStateValidityTests(Base):
    def seed(self):
        """A valid saved state for the current log, then more lines in the log."""
        self.append(L1)
        self.run_once(self.tail())
        self.append(L2)

    def assert_starts_at_end_not_from_zero(self):
        t = self.tail()
        recs = t.poll()
        self.assertEqual(lines(recs), [])
        self.assertIn("log tail started at end of file (no saved offset)", notes(recs))
        self.assertEqual(lines(t.poll()), [])           # and the next poll does not re-read the history
        self.append(L3)
        self.assertEqual(lines(t.poll()), [bare(L3)])

    def test_corrupt_state_is_treated_as_no_state(self):
        self.append(L1)
        for text in ("", "not json", "{", "\x00\x01"):
            with self.subTest(text=text):
                self.write_state(text)
                t = self.tail()
                self.assertEqual(lines(t.poll()), [])

    def test_valid_json_that_is_not_an_object_is_treated_as_no_state(self):
        self.append(L1 + L2)
        for text in ("[]", "null", "1", '"x"', "true", "[1, 2]"):
            with self.subTest(text=text):
                self.write_state(text)
                self.assert_starts_at_end_not_from_zero()

    def test_invalid_fields_are_treated_as_no_state(self):
        self.seed()
        good = self.read_state()
        bad_values = {"pos": [-1, 1.5, "7", None, True], "ino": [-1, "1", None], "dev": [-1, None],
                      "head_len": [-1, "4", None, 10 ** 6], "head_sha256": [None, 5]}
        for key, values in bad_values.items():
            for v in values:
                with self.subTest(key=key, value=v):
                    self.write_state(dict(good, **{key: v}))
                    t = self.tail()
                    self.assertEqual(lines(t.poll()), [])
        missing = dict(good)
        del missing["head_sha256"]
        self.write_state(missing)
        self.assertEqual(lines(self.tail().poll()), [])

    def test_an_offset_past_the_end_of_the_file_means_it_was_truncated(self):
        self.seed()
        self.write_state(dict(self.read_state(), pos=10 ** 12))
        self.assertEqual(lines(self.tail().poll()), [bare(L1), bare(L2)])

    def test_a_negative_offset_does_not_break_polling(self):
        self.seed()
        self.write_state(dict(self.read_state(), pos=-5))
        t = self.tail()
        t.poll()
        self.append(L3)
        self.assertEqual(lines(t.poll()), [bare(L3)])   # seek never fails, the tailer keeps working

    def test_state_for_another_log_path_is_ignored(self):
        self.seed()
        other = os.path.join(self.tmp.name, "other.log")
        self.append(L1 + L2 + L3, log=other)
        recs = self.tail(other).poll()
        self.assertEqual(lines(recs), [])
        self.assertIn("log tail started at end of file (no saved offset)", notes(recs))

    def test_state_for_another_device_is_not_resumed(self):
        self.seed()
        self.write_state(dict(self.read_state(), dev=self.read_state()["dev"] + 1))
        recs = self.tail().poll()
        self.assertIn("log file (re)opened", notes(recs))
        self.assertEqual(lines(recs), [bare(L1), bare(L2)])

    def test_state_for_another_inode_is_not_resumed(self):
        self.seed()
        self.write_state(dict(self.read_state(), ino=self.read_state()["ino"] + 1))
        recs = self.tail().poll()
        self.assertEqual(lines(recs), [bare(L1), bare(L2)])

    def test_state_is_not_resumed_when_the_head_of_the_log_changed(self):
        self.seed()
        self.write_state(dict(self.read_state(), head_sha256="0" * 64))
        self.assertEqual(lines(self.tail().poll()), [bare(L1), bare(L2)])

    def test_a_started_tailer_is_not_marked_started_when_start_fails(self):
        self.append(L1)
        t = self.tail()
        with mock.patch.object(observer.LogTail, "_eof_start", side_effect=OSError("boom")), self.assertRaises(OSError):
            t.poll()
        self.assertFalse(t.started)
        self.assertEqual(lines(t.poll()), [])           # the retry starts at the end, not at 0
        self.assertTrue(t.started)


class SaveTests(Base):
    def test_state_holds_path_identity_offset_and_head_fingerprint(self):
        self.append(L1 + L2)
        self.run_once(self.tail())
        st, d = os.stat(self.log), self.read_state()
        self.assertEqual((d["path"], d["dev"], d["ino"], d["pos"]), (os.path.abspath(self.log), st.st_dev, st.st_ino, st.st_size))
        self.assertEqual(d["head_len"], min(st.st_size, observer.STATE_HEAD_BYTES))
        self.assertEqual(len(d["head_sha256"]), 64)

    def test_save_is_atomic_when_the_rename_fails(self):
        self.append(L1)
        self.run_once(self.tail())
        before = self.read_state()
        self.append(L2)
        t = self.tail()
        t.poll()
        with mock.patch("saint_observer.observer.os.replace", side_effect=OSError("no")):
            recs = t.commit()
        self.assertEqual(notes(recs), ["log tail state saving disabled for this run (state file not writable)"])
        self.assertEqual(self.read_state(), before)     # the old state is intact, never half written

    def test_temp_name_is_fixed_per_process_and_leaves_no_temp_files(self):
        self.append(L1)
        names = []
        real = observer.os.replace
        def spy(src, dst):
            names.append(src)
            return real(src, dst)
        t = self.tail()
        with mock.patch("saint_observer.observer.os.replace", side_effect=spy):
            t.poll(); t.commit()
            self.append(L2)
            t.poll(); t.commit()
        self.assertEqual(len(names), 2)
        self.assertEqual(len(set(names)), 1)            # one fixed temp name per process, overwritten on each save
        for n in names:
            self.assertIn(str(os.getpid()), os.path.basename(n))
            self.assertTrue(n.endswith(".writing"))
        self.assertEqual(os.listdir(os.path.dirname(self.state)), ["logtail-state.json"])

    def test_unchanged_offset_is_not_written_again(self):
        self.append(L1)
        t = self.tail()
        t.poll(); t.commit()
        with mock.patch("saint_observer.observer.os.replace") as rep:
            t.poll(); t.commit()
        rep.assert_not_called()

    def test_unwritable_state_directory_does_not_break_the_tailer(self):
        blocker = os.path.join(self.tmp.name, "afile")
        with open(blocker, "w") as f:
            f.write("x")
        self.state = os.path.join(blocker, "sub", "logtail-state.json")   # its parent is a regular file
        self.append(L1)
        t = self.tail()
        first = t.poll() + t.commit()
        self.assertEqual(notes(first).count("log tail state saving disabled for this run (state file not writable)"), 1)
        self.append(L2)
        recs = t.poll() + t.commit()
        self.assertEqual(lines(recs), [bare(L2)])
        self.assertEqual(notes(recs), [])               # the warning is given once


class PartialLineTests(Base):
    def test_partial_last_line_is_held_until_it_is_complete(self):
        t = self.tail()
        t.poll()                                        # file does not exist yet
        self.append(L1 + L2[:40])
        self.assertEqual(lines(t.poll()), [bare(L1)])
        pos = t.pos
        self.assertEqual(pos, len(L1))
        self.assertEqual(lines(t.poll()), [])           # still partial, nothing cut or lost
        self.append(L2[40:])
        self.assertEqual(lines(t.poll()), [bare(L2)])

    def test_partial_line_survives_a_restart(self):
        self.append(L1)
        self.run_once(self.tail())
        self.append(L2[:50])
        self.run_once(self.tail())
        self.append(L2[50:] + L3)
        self.assertEqual(lines(self.run_once(self.tail())), [bare(L2), bare(L3)])

    def test_chunk_boundaries_never_cut_or_lose_a_line(self):
        text = (L1 + L2 + L3) * 6
        self.append(text)
        t = observer.LogTail(self.log, self.ad)           # no state: reads from 0
        got = []
        with mock.patch.object(observer, "LOG_CHUNK_BYTES", 250):
            for _ in range(40):
                got += lines(t.poll())
        self.assertEqual(got, [bare(x) for x in (L1 + L2 + L3).splitlines(True)] * 6)
        self.assertEqual(t.pos, len(text))

    def test_one_line_longer_than_a_chunk_does_not_stall_the_tailer(self):
        t = observer.LogTail(self.log, self.ad)
        self.append("x" * 1000 + "\n" + L1)
        got = []
        with mock.patch.object(observer, "LOG_CHUNK_BYTES", 300):
            for _ in range(20):
                got += lines(t.poll())
        self.assertEqual(got, [bare(L1)])


class WiringTests(Base):
    def test_state_file_env_var_sets_the_state_path(self):
        p = os.path.join(self.tmp.name, "elsewhere", "state.json")
        with mock.patch.dict(os.environ, {"SAINT_TAIL_STATE_FILE": p}):
            self.assertEqual(observer.tail_state_file(), p)
            tail, kind, _ = observer.make_tail(self.ad)
        self.assertEqual(kind, "file")
        self.assertEqual(tail.state_path, p)

    def test_default_state_file_is_in_the_data_directory(self):
        env = {k: v for k, v in os.environ.items() if k != "SAINT_TAIL_STATE_FILE"}
        with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(observer, "DATA", self.tmp.name):
            self.assertEqual(observer.tail_state_file(), os.path.join(self.tmp.name, "logtail-state.json"))

    def test_run_loop_commits_after_emitting(self):
        import inspect
        src = inspect.getsource(observer.run)
        self.assertLess(src.index("polled = tail.poll()"), src.index("for r in polled:"))
        self.assertLess(src.index("for r in polled:"), src.index('getattr(tail, "commit"'))
        self.assertIn("finally:", src)                  # commit() also runs when writing the records raised

    def test_documented_in_describe_and_readme(self):
        from saint_observer import describe
        self.assertIn("SAINT_TAIL_STATE_FILE", [e["name"] for e in describe.ENVIRONMENT])
        self.assertTrue(any("logtail-state.json" in f["path_pattern"] for f in describe.FILES_WRITTEN))
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(root, "README.md"), encoding="utf-8") as f:
            readme = f.read()
        with open(os.path.join(root, "docs", "CONFIGURATION.md"), encoding="utf-8") as f:
            config = f.read()                           # rc14: the environment variable reference moved to this page
        self.assertIn("SAINT_TAIL_STATE_FILE", config)
        self.assertIn("logtail-state.json", config)
        self.assertIn("logtail-state.json", readme)


class NoTempFileLeakTests(Base):
    def writing_files(self):
        d = os.path.dirname(self.state)
        return [n for n in os.listdir(d) if n.endswith(".writing")]

    def test_ten_failing_polls_leave_at_most_one_temp_file(self):
        self.append(L1)
        self.run_once(self.tail())
        t = self.tail()
        all_notes = []
        with mock.patch("saint_observer.observer.os.replace", side_effect=OSError("no")):
            for i in range(10):
                self.append(L2)
                all_notes += notes(t.poll()) + notes(t.commit())
        self.assertLessEqual(len(self.writing_files()), 1)
        self.assertEqual(all_notes.count("log tail state saving disabled for this run (state file not writable)"), 1)
        self.append(L3)
        self.assertEqual(lines(t.poll()), [bare(L3)])       # the tailer itself keeps working

    def test_no_save_is_attempted_after_the_first_failure(self):
        self.append(L1)
        t = self.tail()
        with mock.patch("saint_observer.observer.os.replace", side_effect=OSError("no")) as rep_:
            for i in range(5):
                self.append(L2)
                t.poll(); t.commit()
        self.assertEqual(rep_.call_count, 1)


class FingerprintContentTests(Base):
    def build(self, fill, tail_lines):
        return fill * 6000 + "\n" + tail_lines

    def regrow(self, old_fill, new_fill):
        # Save a state for a log that starts with 6 KiB of old_fill, then rewrite the log in place (same inode) with
        # new_fill and one more timing line, so the file is longer than the saved offset. The bytes after the first
        # 4 KiB and up to the saved offset are unchanged.
        self.append(self.build(old_fill, L1))
        self.run_once(self.tail())
        ino = os.stat(self.log).st_ino
        with open(self.log, "w") as f:
            f.write(self.build(new_fill, L1 + L2))
        self.assertEqual(os.stat(self.log).st_ino, ino)

    def test_regrown_log_with_a_different_first_4_kib_is_read_from_the_beginning(self):
        self.regrow("a", "b")
        recs = self.run_once(self.tail())
        self.assertEqual(lines(recs), [bare(L1), bare(L2)])
        self.assertIn("log file (re)opened", notes(recs))

    def test_regrown_log_that_differs_only_after_the_first_byte_is_read_from_the_beginning(self):
        # Same first byte, different bytes inside the first 4 KiB: only a fingerprint of more than one byte sees it.
        self.regrow("a", "a")
        with open(self.log, "r+") as f:
            f.seek(100)
            f.write("Z" * 50)
        recs = self.run_once(self.tail())
        self.assertEqual(lines(recs), [bare(L1), bare(L2)])
        self.assertIn("log file (re)opened", notes(recs))

    def test_regrown_log_with_the_same_first_4_kib_resumes_from_the_saved_offset(self):
        self.regrow("a", "a")
        recs = self.run_once(self.tail())
        self.assertIn("log tail resumed from saved offset", notes(recs))
        self.assertEqual(lines(recs), [bare(L2)])

    def test_head_len_zero_with_a_positive_offset_is_treated_as_no_state(self):
        self.append(L1)
        self.run_once(self.tail())
        self.append(L2)
        self.write_state(dict(self.read_state(), head_len=0))
        recs = self.tail().poll()
        self.assertEqual(lines(recs), [])
        self.assertIn("log tail started at end of file (no saved offset)", notes(recs))

    def test_head_len_shorter_than_expected_is_treated_as_no_state(self):
        self.append(L1 + L2)
        self.run_once(self.tail())
        good = self.read_state()
        self.assertEqual(good["head_len"], os.path.getsize(self.log))
        self.write_state(dict(good, head_len=good["head_len"] - 1))
        recs = self.tail().poll()
        self.assertEqual(lines(recs), [])
        self.assertIn("log tail started at end of file (no saved offset)", notes(recs))

    def test_head_len_longer_than_expected_is_treated_as_no_state(self):
        self.append(L1 + L2)
        self.run_once(self.tail())
        good = self.read_state()
        self.write_state(dict(good, head_len=good["head_len"] + 1))
        recs = self.tail().poll()
        self.assertEqual(lines(recs), [])
        self.assertIn("log tail started at end of file (no saved offset)", notes(recs))


class CommitAdvancesOffsetTests(Base):
    def test_records_not_written_are_read_again_by_the_next_poll_in_the_same_process(self):
        self.append(L1)
        self.run_once(self.tail())
        self.append(L2)
        t = self.tail()
        self.assertEqual(lines(t.poll()), [bare(L2)])
        self.assertEqual(t.commit(delivered=False), [])     # writing the records raised
        self.assertEqual(lines(t.poll()), [bare(L2)])       # same process: read again, not lost
        t.commit()
        self.assertEqual(lines(t.poll()), [])

    def test_state_is_not_saved_when_the_records_were_not_written(self):
        self.append(L1)
        self.run_once(self.tail())
        before = self.read_state()
        self.append(L2)
        t = self.tail()
        t.poll()
        t.commit(delivered=False)
        self.assertEqual(self.read_state(), before)

    def test_run_loop_reads_the_lines_again_when_emit_raises(self):
        import types
        written, sleeps, loglines_seen = [], {"n": 0}, {"n": 0}

        def fake_emit(rec, *a, **k):
            if rec.get("type") == "logline":
                loglines_seen["n"] += 1
                if loglines_seen["n"] == 1:          # the first attempt to write L2 fails
                    raise OSError("disk hiccup")
            written.append(rec)

        def fake_sleep(_):
            sleeps["n"] += 1
            if sleeps["n"] == 1:
                self.append(L2)                      # a new line arrives before the second loop iteration
            if loglines_seen["n"] >= 2 or sleeps["n"] >= 200:     # the retry happened (or it never will: fail below)
                raise KeyboardInterrupt

        # The loop samples the machine each round (unit state, /proc, the engine). Fixed answers make every round
        # reach the tail poll, so the test does not depend on the machine's load or on how long a sample takes.
        ident = ({"identity_hash": "h", "unit_active": "inactive"}, [], 0)

        args = types.SimpleNamespace(interval=0.2, duration=0, gpu=False)
        with mock.patch.object(observer, "LOG_FILE", self.log), \
                mock.patch.object(observer, "tail_state_file", lambda: self.state), \
                mock.patch.object(observer, "DATA", os.path.join(self.tmp.name, "obs")), \
                mock.patch.object(observer, "emit", fake_emit), \
                mock.patch.object(observer, "identity", lambda: ident), \
                mock.patch.object(observer, "os_sample", lambda *a, **k: {}), \
                mock.patch.object(observer, "game_running", lambda: False), \
                mock.patch.object(observer, "session_source", lambda: "none"), \
                mock.patch.object(observer, "lab_flag", lambda: 0), \
                mock.patch.object(observer.time, "sleep", fake_sleep), \
                mock.patch.object(observer.signal, "signal", lambda *a: None), \
                self.assertRaises(KeyboardInterrupt):
            observer.run(args)
        got = [r["line"] for r in written if r.get("type") == "logline"]
        self.assertEqual(got, [bare(L2)])             # L2 was attempted twice, the failed attempt wrote nothing
        self.assertEqual(loglines_seen["n"], 2)

class RotationAndFailedEmitTests(Base):
    def test_rotation_then_failed_emit_before_commit_rereads_the_new_file_from_its_start(self):
        # Old file: several lines, all committed, so committed_pos is well above 0.
        self.append(L1 + L2 + L3 + L1 + L2)
        t = self.tail()
        self.run_once(t)
        old_committed = t.committed_pos
        self.assertGreater(old_committed, len(L3))
        # Rotation: the old file is renamed and a new, longer file appears at the same path.
        os.rename(self.log, self.log + ".1.prev")
        self.append(L3 + L2 + L1 + L3 + L2 + L1)
        self.assertGreater(os.path.getsize(self.log), old_committed)
        recs = t.poll()                                   # sees the rotation, reads the new file from 0
        self.assertIn("log file (re)opened", notes(recs))
        self.assertEqual(lines(recs), [bare(L3), bare(L2), bare(L1), bare(L3), bare(L2), bare(L1)])
        t.commit(delivered=False)                         # writing those records raised, before any commit
        again = t.poll()
        self.assertEqual(lines(again), [bare(L3), bare(L2), bare(L1), bare(L3), bare(L2), bare(L1)])
        t.commit()
        self.assertEqual(lines(t.poll()), [])

    def test_truncation_then_failed_emit_before_commit_rereads_from_the_start(self):
        self.append(L1 + L2 + L3 + L1 + L2)
        t = self.tail()
        self.run_once(t)
        with open(self.log, "w") as f:                    # truncated in place, same inode, shorter
            f.write(L2 + L3)
        recs = t.poll()
        self.assertEqual(lines(recs), [bare(L2), bare(L3)])
        t.commit(delivered=False)
        self.assertEqual(lines(t.poll()), [bare(L2), bare(L3)])


class TruncatedStateHeadLenTests(Base):
    def test_truncated_file_with_head_len_zero_and_positive_offset_is_treated_as_no_state(self):
        self.append(L1 + L2 + L3)
        self.run_once(self.tail())
        good = self.read_state()
        with open(self.log, "w") as f:                    # now shorter than the saved offset
            f.write(L3)
        self.assertLess(os.path.getsize(self.log), good["pos"])
        self.write_state(dict(good, head_len=0))
        recs = self.tail().poll()
        self.assertEqual(lines(recs), [])                 # invalid state: start at the end, not from 0
        self.assertIn("log tail started at end of file (no saved offset)", notes(recs))

    def test_truncated_file_with_a_valid_head_len_is_read_from_the_beginning(self):
        self.append(L1 + L2 + L3)
        self.run_once(self.tail())
        good = self.read_state()
        with open(self.log, "w") as f:
            f.write(L3)
        self.write_state(good)
        recs = self.tail().poll()
        self.assertEqual(lines(recs), [bare(L3)])



if __name__ == "__main__":
    unittest.main()
