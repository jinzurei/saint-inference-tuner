"""Standard-library stand-in for the pytest APIs used by this test suite.

CI and CONTRIBUTING run ``python3 -m unittest discover -s tests`` with no
third-party packages. Many modules still use pytest-style functions, fixtures
and marks. This module lets those tests import ``pytest`` and be collected by
unittest. Temporary folders created for ``tmp_path`` are left in place.
"""
from __future__ import annotations

import inspect
import io
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path


class Failed(AssertionError):
    """Raised by pytest.fail."""


class Skipped(unittest.SkipTest):
    """Raised by pytest.skip."""


def fail(reason=""):
    raise Failed(reason)


def skip(reason=""):
    raise Skipped(reason)


class _Approx:
    def __init__(self, expected, rel=None, abs=None):
        self.expected = expected
        self.rel = 1e-6 if rel is None else rel
        self.abs = 1e-12 if abs is None else abs

    def __eq__(self, actual):
        try:
            expected = float(self.expected)
            actual = float(actual)
        except (TypeError, ValueError):
            return actual == self.expected
        diff = abs(actual - expected)
        return diff <= max(self.abs, self.rel * abs(expected))

    def __repr__(self):
        return "approx(%r)" % (self.expected,)


def approx(expected, rel=None, abs=None):
    return _Approx(expected, rel=rel, abs=abs)


class _Raises:
    def __init__(self, expected, match=None):
        self.expected = expected
        self.match = match
        self.value = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            raise Failed("DID NOT RAISE %r" % (self.expected,))
        if not issubclass(exc_type, self.expected):
            return False
        self.value = exc
        if self.match is not None and re.search(self.match, str(exc)) is None:
            raise Failed("Pattern %r did not match %r" % (self.match, str(exc)))
        return True


def raises(expected, match=None):
    return _Raises(expected, match=match)


class MonkeyPatch:
    def __init__(self):
        self._undo = []

    def setattr(self, target, name, value=None, raising=True):
        if isinstance(target, str):
            value = name
            module_name, _, attr = target.rpartition(".")
            if not module_name:
                raise TypeError("setattr target must be module.attr when given as a string")
            module = __import__(module_name, fromlist=[attr])
            target = module
            name = attr
        missing = object()
        old = getattr(target, name, missing)
        if old is missing and raising:
            raise AttributeError("%r has no attribute %r" % (target, name))
        setattr(target, name, value)

        def undo():
            if old is missing:
                try:
                    delattr(target, name)
                except AttributeError:
                    pass
            else:
                setattr(target, name, old)

        self._undo.append(undo)

    def setenv(self, name, value, prepend=None):
        name = str(name)
        value = str(value)
        missing = object()
        old = os.environ.get(name, missing)
        if prepend is not None and old is not missing:
            value = value + str(prepend) + old
        os.environ[name] = value

        def undo():
            if old is missing:
                os.environ.pop(name, None)
            else:
                os.environ[name] = old

        self._undo.append(undo)

    def delenv(self, name, raising=True):
        name = str(name)
        missing = object()
        old = os.environ.get(name, missing)
        if old is missing:
            if raising:
                raise KeyError(name)
            return
        del os.environ[name]

        def undo():
            os.environ[name] = old

        self._undo.append(undo)

    def chdir(self, path):
        old = os.getcwd()
        os.chdir(path)

        def undo():
            os.chdir(old)

        self._undo.append(undo)

    def undo(self):
        while self._undo:
            self._undo.pop()()

    def context(self):
        return _MonkeyPatchContext()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.undo()
        return False


class _MonkeyPatchContext:
    def __enter__(self):
        self._patch = MonkeyPatch()
        return self._patch

    def __exit__(self, exc_type, exc, tb):
        self._patch.undo()
        return False


MonkeyPatch.context = staticmethod(lambda: _MonkeyPatchContext())


class _CaptureResult:
    def __init__(self, out, err):
        self.out = out
        self.err = err


class CaptureFixture:
    def __init__(self):
        self._out = io.StringIO()
        self._err = io.StringIO()
        self._old_out = sys.stdout
        self._old_err = sys.stderr
        sys.stdout = self._out
        sys.stderr = self._err

    def readouterr(self):
        out = self._out.getvalue()
        err = self._err.getvalue()
        self._out.seek(0)
        self._out.truncate(0)
        self._err.seek(0)
        self._err.truncate(0)
        return _CaptureResult(out, err)

    def close(self):
        sys.stdout = self._old_out
        sys.stderr = self._old_err


class _Fixture:
    def __init__(self, func, autouse=False):
        self.func = func
        self.autouse = autouse
        self.name = func.__name__


def fixture(func=None, autouse=False):
    def wrap(fn):
        fn._pytest_fixture = _Fixture(fn, autouse=autouse)
        return fn

    if func is None:
        return wrap
    return wrap(func)


class _Mark:
    def parametrize(self, argnames, argvalues, ids=None):
        if isinstance(argnames, str):
            names = [part.strip() for part in argnames.split(",") if part.strip()]
        else:
            names = list(argnames)

        def decorator(func):
            marks = list(getattr(func, "_pytest_parametrizes", []))
            marks.append((names, list(argvalues), ids))
            func._pytest_parametrizes = marks
            return func

        return decorator

    def skipif(self, condition, reason=""):
        def decorator(func):
            skips = list(getattr(func, "_pytest_skipif", []))
            skips.append((condition, reason))
            func._pytest_skipif = skips
            return func

        return decorator


mark = _Mark()


def _fixture_map(module):
    found = {}
    for name, obj in inspect.getmembers(module):
        marker = getattr(obj, "_pytest_fixture", None)
        if marker is not None:
            found[marker.name] = marker
    return found


def _call_fixture(marker, fixtures, module_fixtures, stack):
    kwargs = _resolve_args(marker.func, fixtures, module_fixtures, stack, skip_self=False)
    result = marker.func(**kwargs)
    if inspect.isgenerator(result):
        value = next(result)
        stack.append(result)
        return value
    return result


def _resolve_args(func, fixtures, module_fixtures, stack, skip_self):
    signature = inspect.signature(func)
    kwargs = {}
    for index, (name, param) in enumerate(signature.parameters.items()):
        if skip_self and index == 0 and name in ("self", "cls"):
            continue
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue
        if name in fixtures:
            kwargs[name] = fixtures[name]
            continue
        if name in module_fixtures:
            fixtures[name] = _call_fixture(module_fixtures[name], fixtures, module_fixtures, stack)
            kwargs[name] = fixtures[name]
            continue
        if param.default is not param.empty:
            continue
        raise Failed("fixture %r not found for %s" % (name, func.__name__))
    return kwargs


def _param_sets(func):
    marks = list(getattr(func, "_pytest_parametrizes", []))
    if not marks:
        return [({}, "")]
    combos = [({}, "")]
    for names, values, ids in reversed(marks):
        next_combos = []
        for base, base_id in combos:
            for index, raw in enumerate(values):
                current = dict(base)
                if len(names) == 1:
                    current[names[0]] = raw
                    piece = str(raw)
                else:
                    if not isinstance(raw, (tuple, list)) or len(raw) != len(names):
                        raise Failed("parametrize value %r does not match %r" % (raw, names))
                    for name, item in zip(names, raw):
                        current[name] = item
                    piece = "-".join(str(item) for item in raw)
                if ids is not None:
                    piece = str(ids[index])
                joined = piece if not base_id else piece + "-" + base_id
                next_combos.append((current, joined))
        combos = next_combos
    return combos


def _skip_reason(func):
    for condition, reason in getattr(func, "_pytest_skipif", []):
        if condition:
            return reason or "skipif"
    return None


class FunctionCase(unittest.TestCase):
    def __init__(self, module, func, instance, param_values, test_id, fixtures_map, autouse):
        super(FunctionCase, self).__init__("runTest")
        self._module = module
        self._func = func
        self._instance = instance
        self._param_values = param_values
        self._test_id = test_id
        self._fixtures_map = fixtures_map
        self._autouse = autouse

    def id(self):
        return self._test_id

    def __str__(self):
        return self._test_id

    def shortDescription(self):
        return self._test_id

    def runTest(self):
        reason = _skip_reason(self._func)
        if reason:
            raise unittest.SkipTest(reason)
        monkeypatch = MonkeyPatch()
        capture = None
        generators = []
        fixtures = {"monkeypatch": monkeypatch}
        tmp = None
        try:
            needed = set(inspect.signature(self._func).parameters)
            if self._instance is not None:
                needed.discard("self")
            autouse_needed = False
            for marker in self._autouse:
                autouse_needed = True
                needed.update(inspect.signature(marker.func).parameters)
            if "tmp_path" in needed or autouse_needed:
                tmp = Path(tempfile.mkdtemp(prefix="pytest-tmp-"))
                fixtures["tmp_path"] = tmp
            if "capsys" in needed:
                capture = CaptureFixture()
                fixtures["capsys"] = capture
            fixtures.update(self._param_values)
            for marker in self._autouse:
                _call_fixture(marker, fixtures, self._fixtures_map, generators)
            kwargs = _resolve_args(
                self._func, fixtures, self._fixtures_map, generators,
                skip_self=self._instance is not None)
            if self._instance is None:
                self._func(**kwargs)
            else:
                self._func(self._instance, **kwargs)
        finally:
            for gen in reversed(generators):
                try:
                    next(gen)
                except StopIteration:
                    pass
            if capture is not None:
                capture.close()
            monkeypatch.undo()


def _is_testcase(cls):
    try:
        return isinstance(cls, type) and issubclass(cls, unittest.TestCase)
    except TypeError:
        return False


def collect_from_module(module, existing_suite):
    fixtures_map = _fixture_map(module)
    autouse = [marker for marker in fixtures_map.values() if marker.autouse]
    extra = []
    module_name = module.__name__

    for name, obj in inspect.getmembers(module, inspect.isfunction):
        if not name.startswith("test"):
            continue
        if obj.__module__ != module_name:
            continue
        for params, suffix in _param_sets(obj):
            test_id = "%s.%s" % (module_name, name)
            if suffix:
                test_id = "%s[%s]" % (test_id, suffix)
            extra.append(FunctionCase(
                module, obj, None, params, test_id, fixtures_map, autouse))

    for name, cls in inspect.getmembers(module, inspect.isclass):
        if not name.startswith("Test"):
            continue
        if cls.__module__ != module_name:
            continue
        if _is_testcase(cls):
            continue
        instance = cls()
        for meth_name, meth in inspect.getmembers(cls, predicate=inspect.isfunction):
            if not meth_name.startswith("test"):
                continue
            for params, suffix in _param_sets(meth):
                test_id = "%s.%s.%s" % (module_name, name, meth_name)
                if suffix:
                    test_id = "%s[%s]" % (test_id, suffix)
                extra.append(FunctionCase(
                    module, meth, instance, params, test_id, fixtures_map, autouse))

    if extra:
        existing_suite.addTests(extra)
    return existing_suite


_ORIGINAL_LOAD = unittest.TestLoader.loadTestsFromModule


def _load_tests_from_module(self, module, *args, **kwargs):
    suite = _ORIGINAL_LOAD(self, module, *args, **kwargs)
    return collect_from_module(module, suite)


def install_unittest_collection():
    if getattr(unittest.TestLoader.loadTestsFromModule, "_saint_pytest_compat", False):
        return
    _load_tests_from_module._saint_pytest_compat = True
    unittest.TestLoader.loadTestsFromModule = _load_tests_from_module


install_unittest_collection()
