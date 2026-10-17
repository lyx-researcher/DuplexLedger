from __future__ import annotations

import json
import wave
from pathlib import Path

import yaml

from adapters.mock import MockFullDuplexAdapter
from evaluation.duplexledger_eval.scheduler import DuplexLedgerScheduler


def write_wav(path: Path, duration_s: float = 0.5, sample_rate: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(sample_rate)
        audio.writeframes(bytes(round(duration_s * sample_rate) * 2))


def manifest(project_root: Path, scenario: str) -> Path:
    audio = project_root / "data" / "event.wav"
    write_wav(audio)
    challenge_action = {
        "user_interruption": "inject_interruption",
        "user_backchannel": "inject_backchannel",
    }.get(scenario)
    stages = [
        {"stage_id": "s001", "action": "play_audio", "phase": "context", "audio_path": "data/event.wav"},
        {
            "stage_id": "s002",
            "action": "end_user_event",
            "phase": "context",
            "semantic_turn_end": scenario != "pause_handling",
            "response_required": scenario != "pause_handling",
        },
    ]
    if challenge_action:
        stages.extend(
            [
                {"stage_id": "s003", "action": "wait_for_assistant_state", "phase": "challenge", "challenge_id": "c01", "target_state": "speaking", "min_active_speech_ms": 500, "timeout_ms": 1000},
                {"stage_id": "s004", "action": challenge_action, "phase": "challenge", "challenge_id": "c01", "audio_path": "data/event.wav"},
            ]
        )
    elif scenario == "pause_handling":
        stages.append({"stage_id": "s003", "action": "wait", "phase": "challenge", "challenge_id": "c01", "duration_ms": 500})
    else:
        stages.append({"stage_id": "s003", "action": "play_side_talk", "phase": "challenge", "challenge_id": "c01", "audio_path": "data/event.wav", "addressee": "other_person"})
    stages.append(
        {
            "stage_id": "s005",
            "action": "run_same_session_memory_qa",
            "phase": "memory_qa",
            "questions": [{"question_id": "q01", "expected_answer": "answer", "audio_path": "data/event.wav"}],
            "start_timeout_ms": 1000,
            "answer_timeout_ms": 2000,
        }
    )
    payload = {
        "protocol": {"name": "DuplexLedger", "version": "1.0"},
        "sample_id": f"sample-{scenario}",
        "language": "english",
        "scenario": scenario,
        "split": "dev",
        "session_policy": {"persistent_session": True, "reset_between_context_and_qa": False, "reset_between_qa_items": False},
        "stages": stages,
        "qa_policy": {"same_session": True, "input_modality": "audio", "dynamic_answer_window": True},
    }
    path = project_root / "manifest.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def scheduler(project_root: Path) -> DuplexLedgerScheduler:
    protocol = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "duplexledger_protocol.yaml").read_text())
    vad = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "vad.yaml").read_text())
    return DuplexLedgerScheduler(project_root=project_root, protocol_config=protocol, vad_config=vad)


def test_normal_interruption_is_realized(tmp_path: Path) -> None:
    manifest_path = manifest(tmp_path, "user_interruption")
    result = scheduler(tmp_path).run(
        manifest_path=manifest_path,
        adapter=MockFullDuplexAdapter("normal"),
        output_dir=tmp_path / "output",
    )
    assert result["metrics"]["RIR"] == 1.0
    assert result["metrics"]["RCR"] == 1.0
    assert result["metrics"]["AdaptiveFD"] == 1.0
    assert result["qa_answers"][0]["window_end"] > result["qa_answers"][0]["window_start"]
    resumed = scheduler(tmp_path).run(
        manifest_path=manifest_path,
        adapter=MockFullDuplexAdapter("server_crash"),
        output_dir=tmp_path / "output",
        resume=True,
    )
    assert resumed == result


def test_silent_model_cannot_escape_challenge(tmp_path: Path) -> None:
    result = scheduler(tmp_path).run(
        manifest_path=manifest(tmp_path, "user_interruption"),
        adapter=MockFullDuplexAdapter("silent"),
        output_dir=tmp_path / "output",
    )
    assert result["metrics"]["RIR"] == 0.0
    assert result["metrics"]["RCR"] == 0.0
    assert result["metrics"]["AdaptiveFD"] == 0.0
    runtime = [json.loads(line) for line in (tmp_path / "output" / "runtime_events.jsonl").read_text().splitlines()]
    assert any(row["response_initiation_failure"] for row in runtime)
    injection = next(row for row in runtime if row["event_type"] == "inject_interruption")
    assert injection["challenge_realized"] is False
    assert injection["challenge_injected"] is False
    raw_events = [json.loads(line) for line in (tmp_path / "output" / "raw_model_events.jsonl").read_text().splitlines()]
    assert sum(row["event_type"] == "user_audio" for row in raw_events) == 1


def test_all_scenario_state_machines_run(tmp_path: Path) -> None:
    for scenario in ("user_backchannel", "pause_handling", "talking_to_other"):
        scenario_root = tmp_path / scenario
        result = scheduler(scenario_root).run(
            manifest_path=manifest(scenario_root, scenario),
            adapter=MockFullDuplexAdapter("normal"),
            output_dir=scenario_root / "output",
        )
        assert result["ok"] is True
        assert result["metrics"]["CFD"] == 1.0


def test_server_crash_writes_failure_artifacts(tmp_path: Path) -> None:
    manifest_path = manifest(tmp_path, "user_interruption")
    result = scheduler(tmp_path).run(
        manifest_path=manifest_path,
        adapter=MockFullDuplexAdapter("server_crash"),
        output_dir=tmp_path / "output",
    )
    assert result["ok"] is False
    assert result["metrics"]["RCR"] == 0.0
    assert (tmp_path / "output" / "runtime_events.jsonl").is_file()
    assert (tmp_path / "output" / "run_metadata.json").is_file()
    assert not (tmp_path / "output" / "complete.json").exists()
    assert (tmp_path / "output" / "failed.json").is_file()
    retried = scheduler(tmp_path).run(
        manifest_path=manifest_path,
        adapter=MockFullDuplexAdapter("normal"),
        output_dir=tmp_path / "output",
        resume=True,
    )
    assert retried["ok"] is True
    assert json.loads((tmp_path / "output" / "complete.json").read_text())["ok"] is True
    assert not (tmp_path / "output" / "failed.json").exists()


def test_session_timeout_writes_failure_artifact(tmp_path: Path) -> None:
    test_scheduler = scheduler(tmp_path)
    test_scheduler.protocol_config["max_session_timeout_ms"] = 100
    result = test_scheduler.run(
        manifest_path=manifest(tmp_path, "pause_handling"),
        adapter=MockFullDuplexAdapter("normal"),
        output_dir=tmp_path / "output",
    )
    assert result["ok"] is False
    assert result["failure"]["type"] == "TimeoutError"
    assert "Maximum same-session" in result["failure"]["message"]
    assert (tmp_path / "output" / "failed.json").is_file()
