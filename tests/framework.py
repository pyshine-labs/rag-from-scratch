"""
Test framework — minimal, dependency-free.
"""

import traceback
from typing import Callable, List


_tests: List[dict] = []
_failures: List[str] = []
_passed = 0


def test(func: Callable) -> Callable:
    """Register a test function."""
    _tests.append({"name": func.__name__, "func": func})
    return func

test.__test__ = False


def run() -> None:
    """Run all registered tests."""
    global _passed
    _passed = 0
    _failures.clear()

    for t in _tests:
        try:
            t["func"]()
            _passed += 1
        except Exception as e:
            tb = traceback.format_exc()
            _failures.append(f"{t['name']}: {type(e).__name__}: {e}\n{tb}")

    print(f"\n{'='*60}")
    print(f"Results: {_passed}/{len(_tests)} passed")
    if _failures:
        print(f"\nFailures ({len(_failures)}):")
        for f in _failures:
            print(f"  - {f.splitlines()[0]}")
    print(f"{'='*60}")

    if _failures:
        raise SystemExit(1)


def assert_equal(a, b, msg=""):
    if a != b:
        raise AssertionError(f"{a!r} != {b!r} {msg}")


def assert_true(x, msg=""):
    if not x:
        raise AssertionError(f"Expected truthy, got {x!r} {msg}")


def assert_false(x, msg=""):
    if x:
        raise AssertionError(f"Expected falsy, got {x!r} {msg}")


def assert_in(item, container, msg=""):
    if item not in container:
        raise AssertionError(f"{item!r} not in {container!r} {msg}")


def assert_raises(exc_type, func, *args, **kwargs):
    try:
        func(*args, **kwargs)
    except exc_type:
        return
    raise AssertionError(f"Expected {exc_type.__name__} to be raised")
