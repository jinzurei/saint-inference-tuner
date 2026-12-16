import importlib.util
from pathlib import Path


RUNNER = Path(__file__).parents[1] / "bench" / "ab_step33" / "run_ab.py"
SPEC = importlib.util.spec_from_file_location("ab_step33_runner", RUNNER)
RUNNER_MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER_MODULE)


def test_memory_guard_allows_limits_and_swap_recovery():
    snapshot = {
        "available_kb": RUNNER_MODULE.MIN_AVAILABLE_KB,
        "swap_used_kb": 8 * 1024 * 1024,
    }

    assert RUNNER_MODULE.memory_abort_reason(
        snapshot, snapshot["swap_used_kb"]
    ) is None


def test_memory_guard_aborts_below_available_ram_limit():
    snapshot = {
        "available_kb": RUNNER_MODULE.MIN_AVAILABLE_KB - 1,
        "swap_used_kb": 8 * 1024 * 1024,
    }

    assert "available RAM below 3 GiB" in RUNNER_MODULE.memory_abort_reason(
        snapshot, snapshot["swap_used_kb"]
    )


def test_memory_guard_aborts_only_when_swap_growth_exceeds_limit():
    baseline = 8 * 1024 * 1024
    at_limit = {
        "available_kb": 4 * 1024 * 1024,
        "swap_used_kb": baseline + RUNNER_MODULE.MAX_SWAP_GROWTH_KB,
    }
    over_limit = {
        "available_kb": 4 * 1024 * 1024,
        "swap_used_kb": baseline + RUNNER_MODULE.MAX_SWAP_GROWTH_KB + 1,
    }

    assert RUNNER_MODULE.memory_abort_reason(at_limit, baseline) is None
    assert "swap grew by more than 2 GiB" in RUNNER_MODULE.memory_abort_reason(
        over_limit, baseline
    )


def test_output_identity_is_not_assessed_without_both_arms():
    runs = [{
        "arm": "A",
        "status": "complete",
        "prompt_token_md5": {"code": ["a"]},
    }]

    assert RUNNER_MODULE.compare_output_identity(runs) == (None, {})


def test_output_identity_compares_hashes_for_each_arm_and_prompt():
    matching = [
        {"arm": "A", "status": "complete",
         "prompt_token_md5": {"code": ["a"], "math": ["b"]}},
        {"arm": "B", "status": "complete",
         "prompt_token_md5": {"code": ["a"], "math": ["b"]}},
    ]
    different = [
        {"arm": "A", "status": "complete",
         "prompt_token_md5": {"code": ["a"]}},
        {"arm": "B", "status": "complete",
         "prompt_token_md5": {"code": ["c"]}},
    ]

    assert RUNNER_MODULE.compare_output_identity(matching)[0] is True
    assert RUNNER_MODULE.compare_output_identity(different)[0] is False
