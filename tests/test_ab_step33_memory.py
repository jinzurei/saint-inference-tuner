import importlib.util
from pathlib import Path


RUNNER = Path(__file__).parents[1] / "bench" / "ab_step33" / "run_ab.py"
SPEC = importlib.util.spec_from_file_location("ab_step33_runner", RUNNER)
RUNNER_MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER_MODULE)

PROMPT_IDS = ("code", "math", "json", "prose", "agentic", "long")


def identity_run(arm, changed=None, prompt_ids=PROMPT_IDS):
    return {
        "arm": arm,
        "status": "complete",
        "prompt_token_md5": {
            prompt_id: ["different" if prompt_id == changed else "same"]
            for prompt_id in prompt_ids
        },
    }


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
        identity_run("A"),
        identity_run("B"),
    ]
    different = [
        identity_run("A"),
        identity_run("B", changed="code"),
    ]

    assert RUNNER_MODULE.compare_output_identity(matching)[0] is True
    assert RUNNER_MODULE.compare_output_identity(different)[0] is False


def test_output_identity_is_not_assessed_when_protocol_prompt_is_missing():
    incomplete = [
        identity_run("A", prompt_ids=PROMPT_IDS[:-1]),
        identity_run("B", prompt_ids=PROMPT_IDS[:-1]),
    ]

    assert RUNNER_MODULE.compare_output_identity(incomplete) == (None, {})


def test_output_identity_requires_every_prompt_in_each_completed_run():
    runs = [
        identity_run("A"),
        identity_run("A", prompt_ids=PROMPT_IDS[:-1]),
        identity_run("B"),
        identity_run("B"),
    ]

    assert RUNNER_MODULE.compare_output_identity(runs) == (None, {})


def test_output_identity_is_not_assessed_when_a_digest_is_missing():
    runs = [identity_run("A"), identity_run("B")]
    runs[0]["prompt_token_md5"]["long"] = []

    assert RUNNER_MODULE.compare_output_identity(runs) == (None, {})


def test_output_identity_is_not_assessed_with_multiple_hashes_in_a_run():
    runs = [identity_run("A"), identity_run("B")]
    runs[0]["prompt_token_md5"]["long"] = ["same", "other"]

    assert RUNNER_MODULE.compare_output_identity(runs) == (None, {})
