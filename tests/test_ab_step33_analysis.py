import importlib.util
import json
from pathlib import Path

import pytest

RUNNER = Path(__file__).parents[1] / "bench" / "ab_step33" / "run_ab.py"
SPEC = importlib.util.spec_from_file_location("ab33_runner", RUNNER)
RUNNER_MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER_MODULE)


def make_ab(verdict, prompt_upper=0.1, prompt_n=4):
    return {
        "verdict": verdict,
        "intervals": {
            "prompt_tps": {"lower": -0.1, "upper": prompt_upper, "n": prompt_n},
            "decode_tps": {"lower": -0.1, "upper": 0.1, "n": 4},
        },
    }


def make_run(arm, decode_tps, prompt_tps, run_id):
    return {"arm": arm, "status": "complete", "run_id": run_id,
            "result": {"decode_tps": decode_tps, "prompt_tps": prompt_tps}}


def recorded_run(arm, decode_tps, prompt_tps, run_id, status="complete"):
    run = make_run(arm, decode_tps, prompt_tps, run_id)
    run["prompt_token_md5"] = {
        prompt_id: "same-%s" % prompt_id
        for prompt_id in ("code", "math", "json", "prose", "agentic", "long")
    }
    if status == "aborted":
        run.pop("result")
        run["status"] = status
        run["abort_reason"] = "available RAM below 3 GiB"
    return run


def test_decide_identity_differs_means_stay_on_mmap():
    ab = make_ab("B faster")

    decision, reason = RUNNER_MODULE.decide(ab, False)

    assert decision == "no change"
    assert "stay on mmap" in reason


def test_decide_identity_not_assessed_stays_inconclusive():
    decision, _ = RUNNER_MODULE.decide(make_ab("B faster"), None)

    assert decision == "inconclusive"


def test_decide_keep_requires_decode_win_prompt_not_worse_and_identity():
    assert RUNNER_MODULE.decide(make_ab("B faster"), True)[0] == "keep"
    worse_prompt = make_ab("B faster", prompt_upper=-0.05)
    decision, _ = RUNNER_MODULE.decide(worse_prompt, True)
    assert decision == "inconclusive"


def test_decide_revert_when_a_faster_and_no_change_when_no_difference():
    assert RUNNER_MODULE.decide(make_ab("A faster"), True)[0] == "revert"
    assert RUNNER_MODULE.decide(
        make_ab("no meaningful difference"), True)[0] == "no change"
    inconclusive, _ = RUNNER_MODULE.decide(make_ab("inconclusive"), True)
    assert inconclusive == "inconclusive"


def test_sample_sd_needs_two_values():
    assert RUNNER_MODULE.sample_sd([1.0]) is None
    assert RUNNER_MODULE.sample_sd([]) is None
    assert RUNNER_MODULE.sample_sd([1.0, 1.0]) == 0.0
    assert RUNNER_MODULE.sample_sd([1.0, 2.0, 3.0]) == pytest.approx(1.0)


def test_pairs_needed_reports_pairs_and_verdict():
    needed = RUNNER_MODULE.pairs_needed(0.01, effect_sizes=[0.02])

    info = needed[0.02]
    assert info["pairs"] is not None and info["pairs"] >= 3
    assert info["verdict"] in ("B faster", "A faster", "no meaningful difference")


def test_pairs_needed_is_none_without_noise():
    needed = RUNNER_MODULE.pairs_needed(None)

    assert all(info["pairs"] is None and info["verdict"] is None
               for info in needed.values())


def test_pairs_needed_decreases_for_larger_effects_above_min_effect():
    needed = RUNNER_MODULE.pairs_needed(0.01, effect_sizes=[0.05, 0.02, 0.01])

    assert needed[0.05]["pairs"] < needed[0.02]["pairs"] < needed[0.01]["pairs"]


def test_pairs_needed_small_effects_can_only_be_no_meaningful_difference():
    needed = RUNNER_MODULE.pairs_needed(0.01, effect_sizes=[0.005])

    info = needed[0.005]
    assert info["pairs"] is not None
    assert info["verdict"] == "no meaningful difference"


def test_pairs_needed_deterministic():
    first = RUNNER_MODULE.pairs_needed(0.01, effect_sizes=[0.02])
    second = RUNNER_MODULE.pairs_needed(0.01, effect_sizes=[0.02])

    assert first == second


def test_pairs_needed_matches_calibration_point():
    # With sd 0.0117 (the retained four-pair decode noise), a 2% effect
    # reaches a directional verdict in well under 150 pairs, while a 0.5%
    # effect can only ever be reported as "no meaningful difference". This
    # pins the calibration against the documented retained-run analysis.
    needed = RUNNER_MODULE.pairs_needed(
        0.0117, effect_sizes=[0.02, 0.005], reps=40)

    assert needed[0.02]["pairs"] < 150
    assert needed[0.02]["verdict"] == "B faster"
    assert needed[0.005]["verdict"] == "no meaningful difference"


def test_arm_abort_exit_status_is_not_success():
    assert RUNNER_MODULE._failure_exit_code(None) == 0
    assert RUNNER_MODULE._failure_exit_code("server exited during load") == 7
    assert RUNNER_MODULE._failure_exit_code("GPU busy before arm") == 8


def test_analyze_runs_reports_pair_sd_and_power_context():
    runs = [
        make_run("A", 50.0, 800.0, "run-001-A"),
        make_run("B", 50.5, 810.0, "run-001-B"),
        make_run("B", 50.4, 805.0, "run-002-B"),
        make_run("A", 49.5, 795.0, "run-002-A"),
    ]

    ab = RUNNER_MODULE.analyze_runs(runs)

    assert ab["verdict"] == "inconclusive"
    assert ab["pair_sd"]["decode_tps"] is not None
    assert set(ab["pairs_needed"]) == {"prompt_tps", "decode_tps"}
    for needed in ab["pairs_needed"].values():
        assert set(needed) == {0.05, 0.02, 0.01}


def test_analyze_runs_power_context_for_single_pair_is_not_assessable():
    runs = [make_run("A", 50.0, 800.0, "run-001-A"),
            make_run("B", 50.5, 810.0, "run-001-B")]

    ab = RUNNER_MODULE.analyze_runs(runs)

    assert ab["pair_sd"]["decode_tps"] is None
    assert all(info["pairs"] is None
               for info in ab["pairs_needed"]["decode_tps"].values())


def test_recorded_result_replay_reports_identity_and_cross_zero_intervals():
    runs = []
    for pair_index, b_decode in enumerate((110.0, 90.0, 110.0, 90.0)):
        order = ("A", "B") if pair_index % 2 == 0 else ("B", "A")
        for arm in order:
            decode = 100.0 if arm == "A" else b_decode
            prompt = 1000.0 if arm == "A" else b_decode * 10
            runs.append(recorded_run(
                arm, decode, prompt, "run-%03d-%s" % (pair_index + 1, arm)))

    result = RUNNER_MODULE.analyze_recorded_result({"runs": runs})

    assert result["identity_ok"] is True
    assert result["completed_pairs"] == 4
    assert result["storage_decision"] == "inconclusive"
    assert result["ab"]["intervals"]["decode_tps"]["lower"] < 0
    assert result["ab"]["intervals"]["decode_tps"]["upper"] > 0
    assert result["measurement_verdict"] == "inconclusive"
    assert result["verdict"] == "inconclusive"
    report = RUNNER_MODULE.render_report(result, runs)
    assert "output identity across arms: identical" in report
    assert "code: identical" in report
    assert "storage decision: inconclusive" in report
    assert "speed measurement verdict: inconclusive" in report


def test_recorded_result_replay_keeps_partial_analysis_and_abort_reason():
    runs = [
        recorded_run("A", 50.0, 800.0, "run-001-A"),
        recorded_run("B", 50.5, 810.0, "run-001-B"),
        recorded_run("A", 50.0, 800.0, "run-002-A", status="aborted"),
    ]

    result = RUNNER_MODULE.analyze_recorded_result({"runs": runs})
    report = RUNNER_MODULE.render_report(result, runs)

    assert result["verdict"] == "inconclusive"
    assert result["completed_pairs"] == 1
    assert "available RAM below 3 GiB" in report
    assert "95% anytime-valid intervals:" in report
    assert "decode: " in report
    assert "storage decision: inconclusive" in report
    assert "speed measurement verdict:" in report


def test_recorded_result_replay_does_not_decide_from_truncated_pair():
    runs = [
        recorded_run("A", 50.0, 800.0, "run-001-A"),
        recorded_run("B", 50.5, 810.0, "run-001-B"),
        recorded_run("A", 50.0, 800.0, "run-002-A"),
    ]

    result = RUNNER_MODULE.analyze_recorded_result({"runs": runs})

    assert result["completed_pairs"] == 1
    assert result["storage_decision"] == "inconclusive"
    assert "trailing A/B run is incomplete" in result["reason"]


def test_legacy_recorded_pairs_are_recomputed_without_fabricating_hashes():
    pairs = []
    for pair_index, b_decode in enumerate((11.0, 9.0)):
        pairs.append({
            "pair": pair_index,
            "order": "AB" if pair_index == 0 else "BA",
            "A": {"decode_tps": 10.0, "prompt_tps": 100.0},
            "B": {"decode_tps": b_decode, "prompt_tps": b_decode * 10},
        })
    recorded = {"identity_ok": True, "ab": {"pairs": pairs}}

    result = RUNNER_MODULE.analyze_recorded_result(recorded)
    report = RUNNER_MODULE.render_report(result, result["runs"])

    assert result["completed_pairs"] == 2
    assert result["identity_ok"] is True
    assert result["identity_by_prompt"] == {}
    assert result["measurement_verdict"] == "inconclusive"
    assert "stored legacy summary" in report


def test_collection_pools_only_matching_config_and_prompt_identity():
    recordings = [
        {"source": "/records/one/ab_result.json",
         "recorded": {"runs": [
             recorded_run("A", 50.0, 800.0, "run-001-A"),
             recorded_run("B", 50.5, 810.0, "run-001-B"),
         ]},
         "configuration": ("llama-server", "-m", "model", "-n-cpu-moe", "6")},
        {"source": "/records/two/ab_result.json",
         "recorded": {"runs": [
             recorded_run("A", 50.0, 800.0, "run-001-A"),
             recorded_run("B", 50.5, 810.0, "run-001-B"),
         ]},
         "configuration": ("llama-server", "-m", "model", "-n-cpu-moe", "6")},
    ]

    groups = RUNNER_MODULE.analyze_recorded_collection(recordings)

    assert len(groups) == 1
    assert len(groups[0]["sources"]) == 2
    assert groups[0]["result"]["completed_pairs"] == 2


def test_collection_refuses_to_pool_different_config_or_identity():
    first = {
        "source": "/records/one/ab_result.json",
        "recorded": {"runs": [
            recorded_run("A", 50.0, 800.0, "run-001-A"),
            recorded_run("B", 50.5, 810.0, "run-001-B"),
        ]},
        "configuration": ("llama-server", "-n-cpu-moe", "6"),
    }
    other_config = {
        "source": "/records/two/ab_result.json",
        "recorded": {"runs": [
            recorded_run("A", 50.0, 800.0, "run-001-A"),
            recorded_run("B", 50.5, 810.0, "run-001-B"),
        ]},
        "configuration": ("llama-server", "-n-cpu-moe", "4"),
    }
    other_identity = {
        "source": "/records/three/ab_result.json",
        "recorded": {"runs": [
            recorded_run("A", 50.0, 800.0, "run-001-A"),
            recorded_run("B", 50.5, 810.0, "run-001-B"),
        ]},
        "configuration": first["configuration"],
    }
    other_identity["recorded"]["runs"][1]["prompt_token_md5"]["code"] = [
        "different"]

    groups = RUNNER_MODULE.analyze_recorded_collection(
        [first, other_config, other_identity])

    assert len(groups) == 3
    assert all(len(group["sources"]) == 1 for group in groups)
    assert all(group.get("not_pooled_reason") for group in groups)


def test_collection_reports_completed_or_aborted_arms_without_pair():
    runs = [
        recorded_run("A", 50.0, 800.0, "run-001-A"),
        recorded_run("B", 50.5, 810.0, "run-001-B"),
        recorded_run("A", 50.0, 800.0, "run-002-A"),
        recorded_run("B", 0.0, 0.0, "run-002-B", status="aborted"),
    ]
    recordings = [{
        "source": "/records/partial/ab_result.json",
        "recorded": {"runs": runs},
        "configuration": ("llama-server", "-n-cpu-moe", "6"),
    }]

    report = RUNNER_MODULE.render_recorded_collection(
        RUNNER_MODULE.analyze_recorded_collection(recordings))

    assert "run-002-A completed but has no matching arm; excluded" in report
    assert "run-002-B aborted:" in report


def test_analyze_recorded_cli_does_not_run_benchmark(tmp_path, capsys):
    source = tmp_path / "ab_result.json"
    source_data = json.dumps({
        "runs": [
            recorded_run("A", 50.0, 800.0, "run-001-A"),
            recorded_run("B", 50.5, 810.0, "run-001-B"),
        ],
    })
    source.write_text(source_data)

    exit_code = RUNNER_MODULE.main(["--analyze-recorded", str(source)])
    output = capsys.readouterr().out

    assert exit_code == 0
    assert "output identity across arms: identical" in output
    assert "95% anytime-valid intervals:" in output
    assert "GPU busy" not in output
    assert source.read_text() == source_data


def test_analyze_recorded_cli_pools_matching_files_and_reports_config(
        tmp_path, capsys):
    source_paths = []
    config = (
        "/home/jin/llama.cpp/opt/llama-b12977/llama-server",
        "-m", "/models/test.gguf", "-c", "8192", "-n-cpu-moe", "6",
        "-lm",
    )
    for folder in ("one", "two"):
        output = tmp_path / folder
        output.mkdir()
        source = output / "ab_result.json"
        source.write_text(json.dumps({"runs": [
            recorded_run("A", 50.0, 800.0, "run-001-A"),
            recorded_run("B", 50.5, 810.0, "run-001-B"),
        ]}), encoding="utf-8")
        command_a = " ".join(config + ("mmap",))
        command_b = " ".join(config + ("dio",))
        (output / "launch.log").write_text(
            "run-001-A: %s\nrun-001-B: %s\n" % (command_a, command_b),
            encoding="utf-8")
        source_paths.append(str(source))

    exit_code = RUNNER_MODULE.main(["--analyze-recorded"] + source_paths)
    output = capsys.readouterr().out

    assert exit_code == 0
    assert "Pooled complete pairs: 2 from 2 records" in output
    assert "pairs completed: 2" in output


def test_write_result_includes_power_context(tmp_path):
    runs = [make_run("A", 50.0, 800.0, "run-001-A"),
            make_run("B", 50.5, 810.0, "run-001-B")]
    ab = RUNNER_MODULE.analyze_runs(runs)
    result = {"verdict": ab["verdict"],
              "measurement_verdict": ab["verdict"],
              "reason": "decode interval does not support a verdict",
              "completed_pairs": 1, "identity_ok": True, "ab": ab}
    log_path = tmp_path / "launch.log"

    with open(log_path, "w") as log:
        RUNNER_MODULE.write_result(str(tmp_path), result, runs, log)

    report = (tmp_path / "report.md").read_text()
    assert "per-pair sd" in report
    assert "pairs until a decision" in report
    assert "Paired per-pair relative differences" in report
    assert "not estimated (too few valid pairs for sd)" in report
    assert "no decision within 1500 pairs" not in report


def test_write_result_explains_power_when_no_complete_pair_exists(tmp_path):
    result = {
        "verdict": "inconclusive",
        "measurement_verdict": "not assessed",
        "decision": "inconclusive",
        "reason": "GPU state unknown before arm",
        "completed_pairs": 0,
        "identity_ok": None,
        "ab": None,
    }

    with open(tmp_path / "launch.log", "w") as log:
        RUNNER_MODULE.write_result(str(tmp_path), result, [], log)

    report = (tmp_path / "report.md").read_text()
    assert "storage decision: inconclusive" in report
    assert "speed measurement verdict: not assessed" in report
    assert "no complete A/B pair was available" in report
    assert "per-pair noise and pairs-to-decision cannot be estimated" in report
    assert "B faster" not in report


def test_write_result_separates_storage_decision_from_speed_signal(tmp_path):
    result = {
        "verdict": "no change",
        "measurement_verdict": "B faster",
        "reason": "output identity differs between arms; stay on mmap",
        "completed_pairs": 4,
        "identity_ok": False,
        "ab": None,
    }

    with open(tmp_path / "launch.log", "w") as log:
        RUNNER_MODULE.write_result(str(tmp_path), result, [], log)

    report = (tmp_path / "report.md").read_text()
    assert "storage decision: no change" in report
    assert "speed measurement verdict: B faster" in report
