from __future__ import annotations

from pathlib import Path

from adapters.common.realtime import WorkerBackedAdapter
from evaluation.duplexledger_eval.scheduler import DuplexLedgerScheduler
from evaluation.duplexledger_eval.scoring import score_ordinary_turns


class ClockAdapter(WorkerBackedAdapter):
    model_id = "clock_test"

    def _worker_script(self) -> Path:
        return Path(__file__)


def make_adapter(tmp_path: Path) -> ClockAdapter:
    capabilities = {
        "streaming_audio_input": True,
        "streaming_audio_output": True,
        "simultaneous_send_receive": True,
        "persistent_session": True,
        "same_session_audio_qa": True,
        "interruption_support": True,
        "backchannel_support": True,
        "assistant_audio_capture": True,
        "raw_event_capture": True,
        "explicit_user_event_end": True,
        "server_health_check": True,
    }
    return ClockAdapter(
        project_root=tmp_path,
        output_dir=tmp_path / "output",
        profile={"sample_rate": 16000, "chunk_ms": 20, "capabilities": capabilities},
        protocol_config={},
        vad_config={"sample_rate": 16000, "chunk_size": 320, "min_speech_ms": 20, "min_silence_ms": 20},
        language="english",
    )


def test_native_input_clock_uses_first_frame_and_markers(tmp_path: Path) -> None:
    adapter = make_adapter(tmp_path)
    adapter._worker_time_offset = 4.0
    timing = adapter._input_timing(
        {
            "events": [
                {"type": "input_segment_start", "t": 1.0, "label": "s001"},
                {"type": "input_marker", "t": 2.5, "label": "s001", "marker": "speech_end"},
                {"type": "input_segment", "t": 3.0, "label": "s001", "duration_s": 1.0},
            ]
        },
        label="s001",
        controller_request_start=4.5,
        nominal_duration_s=1.0,
    )
    assert timing["input_start"] == 5.0
    assert timing["input_end"] == 7.0
    assert timing["input_markers"]["speech_end"] == 6.5
    assert timing["input_stream_rtf"] == 2.0
    assert timing["input_timing_source"] == "native_first_frame"


def test_scheduler_prepares_mfa_word_boundaries() -> None:
    stage = {"action": "play_audio", "start_sample": 2400}
    prepared = DuplexLedgerScheduler._prepare_audio_stage(
        stage,
        event_window={
            "source_sample_rate": 24000,
            "first_word_start_sec": 0.2,
            "last_word_end_sec": 1.1,
        },
        end_policy={"semantic_turn_end": True, "response_required": True},
    )
    assert prepared["speech_start_offset_s"] == 0.1
    assert prepared["speech_end_offset_s"] == 1.0
    assert prepared["semantic_turn_end"] is True
    assert prepared["response_required"] is True


def test_ordinary_turn_esr_excludes_invalid_realtime_input() -> None:
    def row(*, early: bool, eligible: bool, overlap: float = 0.0, carry: bool = False) -> dict[str, object]:
        return {
            "event_type": "play_audio",
            "semantic_turn_end": True,
            "response_required": True,
            "adapter_metadata": {
                "speech_boundary_valid": True,
                "ordinary_turn_eligible": eligible,
                "input_realtime_valid": eligible,
                "early_start": early,
                "early_start_lead_s": 1.5 if early else None,
                "assistant_speech_overlap_before_user_end_s": overlap,
                "assistant_speaking_at_input_start": carry,
            },
        }

    metrics = score_ordinary_turns(
        [
            row(early=True, eligible=True, overlap=0.4),
            row(early=False, eligible=True, carry=True),
            row(early=True, eligible=False, overlap=0.7),
        ]
    )
    assert metrics["ordinary_turn_planned_count"] == 3
    assert metrics["ordinary_turn_count"] == 2
    assert metrics["early_start_count"] == 1
    assert metrics["ESR"] == 0.5
    assert metrics["input_realtime_violation_count"] == 1
