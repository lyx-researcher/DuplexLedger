from __future__ import annotations

from evaluation.duplexledger_eval.scoring import score_duplexledger, score_memory_qa
from evaluation.scripts.evaluate_results import aggregate, percentile_bootstrap_ci


def test_interruption_threshold_comes_from_metrics_config() -> None:
    runtime = [
        {
            "event_type": "challenge_trigger_wait",
            "trigger_satisfied": True,
            "timeout": False,
        },
        {
            "event_type": "inject_interruption",
            "challenge_realized": True,
            "wall_start": 1.0,
            "wall_end": 2.0,
            "adapter_metadata": {"stop_latency_s": 0.9},
        },
    ]
    strict = score_duplexledger(runtime, "user_interruption", [], [], metrics_config={"interruption": {"stop_latency_success_ms": 800}})
    relaxed = score_duplexledger(runtime, "user_interruption", [], [], metrics_config={"interruption": {"stop_latency_success_ms": 1000}})
    assert strict["CFD"] == 0.0
    assert relaxed["CFD"] == 1.0


def test_non_adaptive_scenarios_do_not_receive_default_rir_rcr() -> None:
    runtime = [
        {
            "event_type": "wait",
            "phase": "challenge",
            "adapter_metadata": {"assistant_speech_overlap_s": 0.0},
        }
    ]
    metrics = score_duplexledger(runtime, "pause_handling", [], [])
    assert metrics["RIR"] is None
    assert metrics["RCR"] is None
    assert metrics["AdaptiveFD"] is None
    assert metrics["trigger_timeout_rate"] is None


def test_pause_tolerance_uses_speech_overlap_duration() -> None:
    short_blip = [{"event_type": "wait", "phase": "challenge", "adapter_metadata": {"assistant_speech_overlap_s": 0.08}}]
    long_response = [{"event_type": "wait", "phase": "challenge", "adapter_metadata": {"assistant_speech_overlap_s": 0.2}}]
    config = {"pause": {"premature_response_tolerance_ms": 100}}
    assert score_duplexledger(short_blip, "pause_handling", [], [], metrics_config=config)["CFD"] == 1.0
    assert score_duplexledger(long_response, "pause_handling", [], [], metrics_config=config)["CFD"] == 0.0


def test_asr_failure_marks_primary_memory_score_incomplete() -> None:
    questions = [
        {"question_id": "q1", "expected_answer": "alpha", "type": "latest_value_qa"},
        {"question_id": "q2", "expected_answer": "beta", "type": "latest_value_qa"},
    ]
    answers = [
        {"question_id": "q1", "answer": "alpha", "no_response": False, "transcript_source": "external_asr"},
        {"question_id": "q2", "answer": "", "no_response": False, "transcript_source": "external_asr_failed"},
    ]
    memory = score_memory_qa(answers, questions)
    assert memory["primary_score_complete"] is False
    assert memory["normalized_exact_match"] is None
    assert memory["token_f1"] is None
    assert memory["asr_failure_count"] == 1
    assert memory["response_rate"] == 1.0


def test_aggregate_reports_denominators_and_deterministic_ci() -> None:
    rows = []
    for index, value in enumerate((0.0, 1.0)):
        rows.append(
            {
                "metrics": {
                    "RIR": value,
                    "RCR": value,
                    "CFD": value,
                    "AdaptiveFD": value,
                    "trigger_timeout_rate": 1.0 - value,
                    "memory": {
                        "question_count": 2,
                        "scored_question_count": 2,
                        "primary_score_complete": True,
                        "normalized_exact_match": value,
                    },
                },
                "metadata": {
                    "total_session_duration": index + 1,
                    "user_audio_duration": 1,
                    "assistant_speech_duration": 1,
                    "scheduler_wait_duration": 1,
                    "timeout_duration": 0,
                },
            }
        )
    first = aggregate(rows, group="test", bootstrap_replicates=200, bootstrap_seed=7)
    second = aggregate(rows, group="test", bootstrap_replicates=200, bootstrap_seed=7)
    assert first["RIR"] == 0.5
    assert first["question_count"] == 4
    assert first["metric_denominators"]["RIR"] == 2
    assert first["metric_denominators"]["memory_normalized_exact_match"] == 2
    assert first["confidence_intervals_95"] == second["confidence_intervals_95"]
    assert percentile_bootstrap_ci([], replicates=10, seed=1) is None
