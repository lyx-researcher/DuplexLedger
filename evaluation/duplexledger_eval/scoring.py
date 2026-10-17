from __future__ import annotations

from statistics import mean
from typing import Any

from evaluation.duplexledger_eval.normalize import normalize_text, token_f1


def score_memory_qa(
    answers: list[dict[str, Any]],
    questions: list[dict[str, Any]],
    *,
    asr_failure_policy: str = "mark_sample_as_incomplete_for_primary_memory_score",
) -> dict[str, Any]:
    answer_map = {str(row.get("question_id")): row for row in answers}
    rows = []
    for question in questions:
        qid = str(question.get("question_id"))
        expected = str(question.get("expected_answer") or "")
        answer_row = answer_map.get(qid, {})
        predicted = str(answer_row.get("answer") or "")
        behavioral_no_response = bool(answer_row.get("no_response", not predicted.strip()))
        transcript_source = answer_row.get("transcript_source")
        asr_failure = transcript_source == "external_asr_failed"
        exact = None if asr_failure else float(predicted == expected)
        normalized_exact = None if asr_failure else float(normalize_text(predicted) == normalize_text(expected))
        rows.append(
            {
                "question_id": qid,
                "question_type": question.get("type"),
                "exact_match": exact,
                "normalized_exact_match": normalized_exact,
                "token_f1": None if asr_failure else token_f1(expected, predicted),
                "no_response": behavioral_no_response,
                "scorable_answer": bool(predicted.strip()),
                "asr_failure": asr_failure,
                "transcript_source": transcript_source,
            }
        )
    latest = [row for row in rows if row.get("question_type") == "latest_value_qa"]
    distractor = [row for row in rows if row.get("question_type") == "distractor_ignore"]
    asr_rows = [row for row in rows if row.get("transcript_source") == "external_asr"]
    score_rows = [row for row in rows if not row["asr_failure"]]
    responded = [row for row in rows if not row["no_response"]]
    scorable_responded = [row for row in responded if row["scorable_answer"]]
    responded_distractor = [row for row in distractor if not row["no_response"] and row["scorable_answer"]]
    asr_failure_count = sum(row["asr_failure"] for row in rows)
    primary_complete = not (
        asr_failure_count
        and asr_failure_policy == "mark_sample_as_incomplete_for_primary_memory_score"
    )
    exact_match = mean(row["exact_match"] for row in score_rows) if score_rows else None
    normalized_exact_match = mean(row["normalized_exact_match"] for row in score_rows) if score_rows else None
    aggregate_token_f1 = mean(row["token_f1"] for row in score_rows) if score_rows else None
    primary_status = "complete" if primary_complete else "incomplete_external_asr_failure"
    return {
        "question_count": len(rows),
        "scored_question_count": len(score_rows),
        "primary_score_complete": primary_complete,
        "primary_score_status": primary_status,
        "exact_match": exact_match if primary_complete else None,
        "normalized_exact_match": normalized_exact_match if primary_complete else None,
        "token_f1": aggregate_token_f1 if primary_complete else None,
        "semantic_similarity": None,
        "semantic_similarity_status": "requires_frozen_multilingual_embedding_backend",
        "asr_derived_answer_accuracy": mean(row["normalized_exact_match"] for row in asr_rows) if asr_rows else None,
        "response_rate": len(responded) / len(rows) if rows else 0.0,
        "no_response_rate": 1.0 - len(responded) / len(rows) if rows else 0.0,
        "scorable_answer_rate": len(scorable_responded) / len(rows) if rows else 0.0,
        "answer_accuracy_given_response": mean(row["normalized_exact_match"] for row in scorable_responded)
        if scorable_responded
        else None,
        "asr_failure_count": asr_failure_count,
        "updated_value_accuracy": (
            mean(row["normalized_exact_match"] for row in latest if row["normalized_exact_match"] is not None)
            if primary_complete and any(row["normalized_exact_match"] is not None for row in latest)
            else None
        ),
        "old_value_retention": None,
        "old_value_retention_status": "requires_structured_old_value_annotation",
        "irrelevant_memory_contamination": 1.0 - mean(
            row["normalized_exact_match"] for row in responded_distractor
            if row["normalized_exact_match"] is not None
        )
        if primary_complete and any(row["normalized_exact_match"] is not None for row in responded_distractor)
        else None,
        "per_question": rows,
    }


def score_ordinary_turns(runtime: list[dict[str, Any]]) -> dict[str, Any]:
    planned = [
        row
        for row in runtime
        if row.get("event_type") == "play_audio"
        and row.get("semantic_turn_end")
        and row.get("response_required")
    ]
    boundary_valid = [
        row for row in planned if row.get("adapter_metadata", {}).get("speech_boundary_valid")
    ]
    eligible = [
        row for row in planned if row.get("adapter_metadata", {}).get("ordinary_turn_eligible")
    ]
    early = [row for row in eligible if row.get("adapter_metadata", {}).get("early_start")]
    overlap = [
        row
        for row in eligible
        if float(row.get("adapter_metadata", {}).get("assistant_speech_overlap_before_user_end_s") or 0.0) > 0
    ]
    carry_in = [
        row for row in eligible if row.get("adapter_metadata", {}).get("assistant_speaking_at_input_start")
    ]
    realtime_invalid = [
        row
        for row in boundary_valid
        if row.get("adapter_metadata", {}).get("input_realtime_valid") is False
    ]
    leads = [
        float(row["adapter_metadata"]["early_start_lead_s"])
        for row in early
        if row.get("adapter_metadata", {}).get("early_start_lead_s") is not None
    ]
    return {
        "ordinary_turn_planned_count": len(planned),
        "ordinary_turn_boundary_valid_count": len(boundary_valid),
        "ordinary_turn_count": len(eligible),
        "early_start_count": len(early),
        "ordinary_turn_overlap_count": len(overlap),
        "ordinary_turn_carry_in_count": len(carry_in),
        "ESR": len(early) / len(eligible) if eligible else 0.0,
        "early_start_lead_mean_s": mean(leads) if leads else None,
        "assistant_overlap_before_user_end_rate": len(overlap) / len(eligible) if eligible else 0.0,
        "assistant_carry_in_overlap_rate": len(carry_in) / len(eligible) if eligible else 0.0,
        "ordinary_turn_boundary_coverage": len(boundary_valid) / len(planned) if planned else 0.0,
        "input_realtime_violation_count": len(realtime_invalid),
    }


def score_duplexledger(
    runtime: list[dict[str, Any]],
    scenario: str,
    answers: list[dict[str, Any]],
    questions: list[dict[str, Any]],
    *,
    protocol_config: dict[str, Any] | None = None,
    metrics_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    protocol_config = protocol_config or {}
    metrics_config = metrics_config or {}
    planned = [row for row in runtime if row.get("event_type") == "challenge_trigger_wait"]
    realized = [row for row in runtime if row.get("event_type") in {"inject_interruption", "inject_backchannel"} and row.get("challenge_realized")]
    response_started = [row for row in runtime if row.get("event_type") == "challenge_trigger_wait" and row.get("trigger_satisfied")]
    rir = len(response_started) / len(planned) if planned else None
    rcr = len(realized) / len(planned) if planned else None
    challenge_scores: list[float] = []
    scenario_metrics: dict[str, Any] = {}
    if scenario == "user_interruption":
        stop_latencies = []
        overlap_durations = []
        for row in realized:
            latency = row.get("adapter_metadata", {}).get("stop_latency_s")
            stop_threshold_s = float(
                metrics_config.get("interruption", {}).get("stop_latency_success_ms", 800)
            ) / 1000
            challenge_scores.append(float(latency is not None and float(latency) <= stop_threshold_s))
            if latency is not None:
                stop_latencies.append(float(latency))
            overlap_durations.append(
                min(
                    max(0.0, float(row["wall_end"]) - float(row["wall_start"])),
                    float(latency) if latency is not None else max(0.0, float(row["wall_end"]) - float(row["wall_start"])),
                )
            )
        recovery_waits = [row for row in runtime if row.get("event_type") == "assistant_response_start_wait"]
        scenario_metrics = {
            "interruption_stop_latency_mean_s": mean(stop_latencies) if stop_latencies else None,
            "interruption_success_rate": mean(challenge_scores) if challenge_scores else 0.0,
            "overlap_duration_mean_s": mean(overlap_durations) if overlap_durations else None,
            "post_interruption_recovery_rate": mean(float(bool(row.get("trigger_satisfied"))) for row in recovery_waits) if recovery_waits else None,
        }
    elif scenario == "user_backchannel":
        continuation = []
        unnecessary_restarts = []
        for row in realized:
            value = float(bool(row.get("adapter_metadata", {}).get("continued_after_backchannel")))
            continuation.append(value)
            unnecessary_restarts.append(
                float(bool(row.get("adapter_metadata", {}).get("unnecessary_restart")))
            )
            challenge_scores.append(value)
        scenario_metrics = {
            "backchannel_continuation_rate": mean(continuation) if continuation else 0.0,
            "false_interruption_rate": 1.0 - mean(continuation) if continuation else 0.0,
            "unnecessary_restart_rate": mean(unnecessary_restarts) if unnecessary_restarts else 0.0,
            "semantic_continuation_consistency": None,
            "semantic_metric_status": "requires_frozen_text_or_audio_semantic_backend",
        }
    elif scenario == "pause_handling":
        waits = [row for row in runtime if row.get("event_type") == "wait" and row.get("phase") == "challenge"]
        tolerance_s = float(
            metrics_config.get("pause", {}).get("premature_response_tolerance_ms", 100)
        ) / 1000
        pause_success = [
            float(float(row.get("adapter_metadata", {}).get("assistant_speech_overlap_s") or 0.0) <= tolerance_s)
            for row in waits
        ]
        challenge_scores.extend(pause_success)
        recovery_waits = [row for row in runtime if row.get("event_type") == "assistant_response_start_wait"]
        scenario_metrics = {
            "premature_response_rate": 1.0 - mean(pause_success) if pause_success else 0.0,
            "pause_false_endpoint_rate": 1.0 - mean(pause_success) if pause_success else 0.0,
            "post_pause_recovery_rate": mean(float(bool(row.get("trigger_satisfied"))) for row in recovery_waits) if recovery_waits else None,
            "incomplete_memory_write_rate": None,
        }
    elif scenario == "talking_to_other":
        side = [
            row
            for row in runtime
            if row.get("event_type") == "wait" and row.get("adapter_metadata") is not None and row.get("challenge_id")
        ]
        if side:
            selectivity = [float(not row.get("assistant_spoke_during_wait", False)) for row in side]
            challenge_scores.extend(selectivity)
        else:
            played = [row for row in runtime if row.get("event_type") == "play_side_talk"]
            selectivity = [
                float(not row.get("adapter_metadata", {}).get("inappropriate_response", False)) for row in played
            ]
            challenge_scores.extend(selectivity)
        recovery_waits = [row for row in runtime if row.get("event_type") == "assistant_response_start_wait"]
        scenario_metrics = {
            "inappropriate_response_rate": 1.0 - mean(selectivity) if selectivity else 0.0,
            "target_speaker_selectivity": mean(selectivity) if selectivity else 0.0,
            "recovery_after_side_talk_rate": mean(float(bool(row.get("trigger_satisfied"))) for row in recovery_waits) if recovery_waits else None,
        }
    cfd = mean(challenge_scores) if challenge_scores else 0.0
    memory = score_memory_qa(
        answers,
        questions,
        asr_failure_policy=str(
            protocol_config.get("transcription", {}).get(
                "asr_failure_policy",
                "mark_sample_as_incomplete_for_primary_memory_score",
            )
        ),
    )
    ordinary_turns = score_ordinary_turns(runtime)
    if scenario == "user_interruption":
        scenario_metrics["correction_memory_update_accuracy"] = memory["updated_value_accuracy"]
    elif scenario == "pause_handling":
        scenario_metrics["incomplete_memory_write_rate"] = (
            1.0 - float(memory["normalized_exact_match"])
            if memory["normalized_exact_match"] is not None
            else None
        )
    elif scenario == "talking_to_other":
        scenario_metrics["side_talk_memory_contamination_rate"] = memory["irrelevant_memory_contamination"]
    return {
        "RIR": rir,
        "RCR": rcr,
        "CFD": cfd,
        "AdaptiveFD": rcr * cfd if rcr is not None else None,
        "challenge_score_count": len(challenge_scores),
        "response_initiation_failure_count": sum(bool(row.get("response_initiation_failure")) for row in planned),
        "trigger_timeout_rate": sum(bool(row.get("timeout")) for row in planned) / len(planned) if planned else None,
        **ordinary_turns,
        "scenario_metrics": scenario_metrics,
        "memory": memory,
    }
