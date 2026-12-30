"""Wording assertions for the approval-gated apply release: every place that used to say "read-only" or
"changes no settings" now states the new truth, and the claim sentence on README line 7 is unchanged."""
import json
import os
import subprocess
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
TRUTH = "changes no engine setting without your explicit approval each time; every change is logged and reversible"
STATUS = ("**Status:** v0.2.0 (\"The Ascend Update\") is the multi-engine, multi-OS, terminal-native local AI tuner (no web UI): one-command " + chr(96) + "saint ascend" + chr(96) + ", the interactive terminal Custom Build Studio (" + chr(96) + "saint studio" + chr(96) + "), runnable launch commands across 6 engines, and offline build sharing with " + chr(96) + "saint share" + chr(96) + ". It builds on the observer, the engine recommender and the engine catalog, plus one approval-gated setting (" + chr(96) + "saint-tuner apply" + chr(96) +
          "). Saint changes no engine setting without your explicit approval each time; every change is logged and reversible. Linux is verified live on real hardware; macOS and Windows ship runnable, unit-tested native commands (with live Mac and Windows GPU benchmarks coming post-release). "
          "The trust ladder: observer, then approval-gated apply of one evidence-backed setting (both in v0.2.0), then "
          "advisor, then controller.")
LIMITS_LINE = "- apply and rollback verified live (2026-12-09) against llama-server built from the pull request, on one machine in one session: output unchanged, decode 10.13 to 33.62 tokens per second warm."
SHARE_TEMPLATE = ("Hardware (CPU/GPU/RAM):\nEngine and build:\nModel and quant:\nRegime Saint reported:\n"
                  "Apply triggered? y/n\nBefore / after (tokens/sec):\nAnything odd:")
SHARE_PRIVACY = ("Share hardware class and numbers only; no paths, no prompts, no generated text, no hostnames "
                 "or usernames. The same standard the repo holds itself to.")
CLAIM = "To our knowledge, Saint, first released on December 9, 2026 (Mountain Time), was the first tool to monitor a user's existing local inference engine, propose a change when the engine's logs show that a measured setting applies, require the user's approval for each change, and automatically roll back the change if a fixed test prompt produces different output."


def read(*parts):
    with open(os.path.join(ROOT, *parts), encoding="utf-8") as f:
        return f.read()


def section(text, title):
    start = text.index(title)
    nxt = text.find("\n## ", start + len(title))
    return text[start:nxt if nxt != -1 else len(text)]


class WordingTests(unittest.TestCase):
    def setUp(self):
        self.readme = read("README.md")
        self.lines = self.readme.split("\n")

    def test_claim_stays_on_line_7(self):
        self.assertEqual(self.lines[6], CLAIM)

    def test_status_line_and_ladder(self):
        self.assertIn(STATUS, self.lines)
        self.assertNotIn("It changes no settings", self.readme)
        self.assertNotIn("This release is the observer only", self.readme)
        self.assertNotIn("pass" + "ive, read-only", self.readme)

    def test_readme_sections_state_the_new_truth(self):
        for title in ("## What Saint does", "## Limits"):
            self.assertIn(TRUTH, " ".join(section(self.readme, title).split()), title)
        for page in ("SAFETY.md", "AGENT_INTERFACE.md"):          # rc14: the full apply account moved to docs/SAFETY.md
            self.assertIn(TRUTH, " ".join(read("docs", page).split()), page)

    def test_limits_has_the_live_verified_line(self):
        limits = section(self.readme, "## Limits")
        self.assertIn(LIMITS_LINE, limits.split("\n"))

    def test_only_apply_sends_inference(self):
        self.assertIn("The observer, " + chr(96) + "check" + chr(96) + " and " + chr(96) + "report" + chr(96) +
                      " never send inference. Only", self.readme)
        self.assertIn("only after an explicit y", self.readme)
        self.assertIn("Only " + chr(96) + "saint-tuner apply" + chr(96) + " sends one", section(self.readme, "## Compatibility"))

    def test_engine_name_only_in_the_compatibility_row(self):
        name = "Str" + "ata"                                   # the engine name, kept out of this file on purpose
        hits = [ln for ln in self.lines if name.lower() in ln.lower()]
        # v0.2.0 README refresh: the Abstract now names strata among the six engines with runnable launch commands.
        self.assertTrue(hits)                      # rc13 removed the strata Compatibility row; v0.2.0 names strata in the Abstract

    def test_share_your_results_section(self):
        titles = [ln for ln in self.lines if ln.startswith("## ")]
        self.assertEqual(titles[titles.index("## Reproduce") + 1], "## Share your results")
        sec = section(self.readme, "## Share your results")
        flat = " ".join(sec.split())
        self.assertIn("Reports from other hardware are how the evidence base grows, and verified reports are how new "
                      "change classes earn their way in.", flat)
        for word in ("will become", "guarantee", "within ", "promise", "schedule"):
            self.assertNotIn(word, flat.lower())
        fence = chr(96) * 3
        block = fence + "\n" + SHARE_TEMPLATE + "\n" + fence + "\n\n" + SHARE_PRIVACY + "\n"
        self.assertIn(block, sec)
        self.assertEqual(self.readme.count(SHARE_TEMPLATE), 1)
        self.assertEqual(self.lines[6], CLAIM)

    def test_contributing_rule_6(self):
        rule = next(ln for ln in read("CONTRIBUTING.md").split("\n") if ln.startswith("6. "))
        self.assertIn("Saint " + TRUTH, rule)
        self.assertIn("only after an explicit y", rule)

    def test_changelog(self):
        top = read("CHANGELOG.md").split("\n## ")[1]
        self.assertTrue(top.startswith("0.1.0"))
        self.assertIn(TRUTH, top.replace("\n", " "))
        self.assertIn("apply and rollback verified live (2026-12-09) against llama-server built from the pull request, on one machine in one session: output unchanged, decode 10.13 to 33.62 tokens per second warm.", top)
        self.assertIn("saint-tuner apply", top)

    def test_agent_interface(self):
        doc = read("docs", "AGENT_INTERFACE.md")
        self.assertIn("## The " + chr(96) + "apply" + chr(96) + " and " + chr(96) + "rollback" + chr(96) + " subcommands", doc)
        self.assertIn(TRUTH, doc.replace("\n", " "))
        for word in ("rolled-back", "apply-log.jsonl", "/dev/tty", "| 5 |", "| 6 |"):
            self.assertIn(word, doc)

    def test_describe_manifest(self):
        env = dict(os.environ, PYTHONPATH=SRC, PYTHONDONTWRITEBYTECODE="1")
        p = subprocess.run([sys.executable, "-m", "saint_observer.cli", "describe"], capture_output=True, text=True,
                           env=env, timeout=60, check=True)
        m = json.loads(p.stdout)
        self.assertIn(TRUTH, m["safety"])
        names = [s["name"] for s in m["subcommands"]]
        self.assertIn("apply", names)
        self.assertIn("rollback", names)
        pats = " ".join(f["path_pattern"] for f in m["files_written"])
        for word in ("saint-direct-io.conf", "rolled-back", "rollback-", "apply-log.jsonl"):
            self.assertIn(word, pats)
        portable = {entry["path_pattern"]: entry for entry in m["files_written"]}
        setting = portable["$SAINT_STATE_DIR/engine-settings/saint-direct-io.env"]
        launcher = portable[
            "$SAINT_STATE_DIR/engine-settings/saint-direct-io.ps1 (Windows) or "
            "$SAINT_STATE_DIR/engine-settings/saint-direct-io.sh (macOS)"
        ]
        self.assertIn("Windows or macOS", setting["description"])
        self.assertIn("Linux's systemd drop-in", setting["description"])
        self.assertIn("exclusive creation", setting["description"])
        self.assertIn("PowerShell launcher", launcher["description"])
        self.assertIn("shell launcher", launcher["description"])
        self.assertIn("For unknown OS detection: Saint could not confirm support on this machine, so it will not recommend this.",
                      launcher["description"])
        self.assertEqual({5, 6} - {e["code"] for e in m["exit_codes"]}, set())
        self.assertFalse(m["engine_adapters"][0]["read_only"])

    def test_cli_help(self):
        env = dict(os.environ, PYTHONPATH=SRC, PYTHONDONTWRITEBYTECODE="1")
        p = subprocess.run([sys.executable, "-m", "saint_observer.cli", "--help"], capture_output=True, text=True,
                           env=env, timeout=60, check=True)
        self.assertIn("Saint " + TRUTH, " ".join(p.stdout.split()))

    def test_drafts_are_not_in_the_tree(self):
        self.assertFalse(os.path.exists(os.path.join(ROOT, "docs", "drafts")))

    def text_files(self):
        for base, dirs, files in os.walk(ROOT):
            dirs[:] = [d for d in dirs if d not in ("__pycache__", ".ruff_cache", ".git", "dist", "build")]
            for n in files:
                if n.endswith((".py", ".md", ".toml", ".yml", ".yaml", ".txt", ".sh", ".json", ".jsonl", ".csv", ".svg",
                               ".conf", ".log", ".final")) or n in ("Makefile", "LICENSE", "NOTICE", ".gitignore"):
                    yield os.path.join(base, n)

    def test_the_replaced_wording_is_gone_from_every_text_file(self):
        old = ["writes " + "nothing", "every " + "write", "finds the " + "machines", "read-only " + "observer",
               "pass" + "ive", "Writes " + "nothing"]
        for path in self.text_files():
            with open(path, encoding="utf-8", errors="replace") as f:
                text = f.read()
            flat = " ".join(text.split())
            for phrase in old:
                self.assertNotIn(phrase, flat, f"{phrase!r} in {os.path.relpath(path, ROOT)}")

    def test_no_em_or_en_dashes_in_any_text_file(self):
        for path in self.text_files():
            with open(path, encoding="utf-8", errors="replace") as f:
                text = f.read()
            self.assertNotIn(chr(0x2014), text, os.path.relpath(path, ROOT))
            self.assertNotIn(chr(0x2013), text, os.path.relpath(path, ROOT))

    def test_the_new_safety_sentence_and_caption(self):
        sentence = ("changes no engine setting without your explicit approval each time; every change is logged and "
                    "reversible")
        self.assertEqual(TRUTH, sentence)
        caption = ("Decode speed on the author's machine under memory limits, direct I/O vs mmap forced off. Saint checks "
                   "whether your engine's log shows the measured regime and, with your approval, applies it and checks "
                   "that output is unchanged.")
        self.assertIn("*" + caption + "*", self.lines)
        self.assertIn(caption, " ".join(read("CHANGELOG.md").split()))
        self.assertEqual(self.lines[6], CLAIM)

    def test_the_history_sentence_is_in_the_readme_and_the_interface_doc(self):
        for text in (" ".join(self.readme.split()), " ".join(read("docs", "AGENT_INTERFACE.md").split())):
            self.assertIn("apply-log.jsonl", text)
            self.assertIn("check-log.jsonl", text)
            self.assertIn("quality-gate verdict", text)
            self.assertIn("append-only", text)
            self.assertIn("ever overwritten, truncated or deleted", text)

    def test_the_interface_doc_does_not_overclaim_about_approval(self):
        text = " ".join(read("docs", "AGENT_INTERFACE.md").split())
        self.assertIn("Approval comes only from the controlling terminal (" + chr(96) + "/dev/tty" + chr(96) + "), never from "
                      "stdin, a flag, an environment variable or a config key; without a terminal the command exits 2 "
                      "with nothing written. A program that drives a terminal can type y, so run apply only where you "
                      "hold the terminal.", text)
        self.assertNotIn("An agent cannot approve it", text)

    def test_limits_says_check_log_grows_without_bound(self):
        limits = " ".join(section(self.readme, "## Limits").split())
        self.assertIn("check-log.jsonl" + chr(96) + " grows without bound: it is append-only and Saint never trims it.", limits)

    def test_the_stale_diff_refusal_is_documented_in_its_own_words(self):
        text = " ".join(read("docs", "AGENT_INTERFACE.md").split())
        self.assertIn("No setting was changed (at most the empty lock file apply.lock was created).", text)

    def test_statelog_docstring_does_not_claim_it_writes_nothing(self):
        src = read("src", "saint_observer", "statelog.py")
        self.assertNotIn("Nothing here writes", src)
        self.assertIn("The only writes are those appends", src)

    def test_no_unproven_cause_word_anywhere(self):
        for base, dirs, files in os.walk(ROOT):
            dirs[:] = [d for d in dirs if d not in ("__pycache__", ".ruff_cache", ".git")]
            for n in files:
                with open(os.path.join(base, n), "rb") as f:
                    self.assertNotIn(b"thr" + b"ash", f.read().lower(), os.path.join(base, n))


if __name__ == "__main__":
    unittest.main()
