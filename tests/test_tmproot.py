"""One parent temporary folder per test run. Importing this module (the test loader imports every test module
before any test runs) creates saint-tests-XXXX under $TMPDIR (else the system default) and makes it the temporary
directory of this process and of the programs it starts. Every test's temporary folders land inside it, so a run
leaves one folder instead of thousands. Nothing is deleted: the folder stays until the system clears its temporary
area."""
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PREFIX = "saint-tests-"
_root = None


def ensure_root():
    global _root
    if _root is None:
        _root = tempfile.mkdtemp(prefix=PREFIX)         # honours $TMPDIR
        tempfile.tempdir = _root
        os.environ["TMPDIR"] = _root
        print("PERSISTENT_TEST_TEMP_ROOT=%s" % _root, file=sys.stderr, flush=True)
    return _root


ensure_root()


class TmpRootTests(unittest.TestCase):
    def test_every_temporary_folder_of_the_run_is_under_one_parent(self):
        root = ensure_root()
        self.assertEqual(tempfile.gettempdir(), root)
        child = tempfile.mkdtemp(prefix="x-")
        self.assertEqual(os.path.dirname(child), root)
        self.assertEqual(os.environ["TMPDIR"], root)
        out = subprocess.run([sys.executable, "-c", "import tempfile; print(tempfile.mkdtemp())"],
                             capture_output=True, text=True, check=True).stdout.strip()
        self.assertEqual(os.path.dirname(out), root)                    # programs the tests start inherit it

    def test_the_parent_is_made_under_TMPDIR_when_it_is_set(self):
        base = tempfile.mkdtemp(prefix="saint-tmpbase-")
        code = f"import sys; sys.path.insert(0, {HERE!r}); import test_tmproot; print(test_tmproot._root)"
        out = subprocess.run([sys.executable, "-c", code], env=dict(os.environ, TMPDIR=base),
                             capture_output=True, text=True, check=True).stdout.strip()
        self.assertEqual(os.path.dirname(out), base)
        self.assertTrue(os.path.basename(out).startswith(PREFIX))
        self.assertTrue(os.path.isdir(out))

    def test_two_runs_get_two_parents(self):
        code = f"import sys; sys.path.insert(0, {HERE!r}); import test_tmproot; print(test_tmproot._root)"
        a, b = (subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
                for _ in range(2))
        self.assertNotEqual(a, b)


if __name__ == "__main__":
    unittest.main()
