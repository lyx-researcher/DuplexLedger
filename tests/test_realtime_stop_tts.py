from __future__ import annotations

from pathlib import Path
import wave

import numpy as np

from adapters.common.realtime import WorkerBackedAdapter
from adapters.common.worker import encode_float32


class TimelineAdapter(WorkerBackedAdapter):
    model_id = "timeline_test"

    def _worker_script(self) -> Path:
        return Path(__file__)


class CancelableTimelineAdapter(TimelineAdapter):
    def __init__(self, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self.fake_wall_time = 1.0
        self.cancelled = False

    @property
    def wall_time(self) -> float:
        return self.fake_wall_time

    def _advance_native(self, duration_s: float) -> None:
        self.fake_wall_time += duration_s
        self._sync_assistant_clock()

    def _cancel_assistant_response(self) -> bool:
        self.cancelled = True
        self._truncate_assistant_playback(self.wall_time)
        return True


class BackchannelTimelineAdapter(TimelineAdapter):
    def __init__(self, *, intervals: list[tuple[float, float]], **kwargs: object) -> None:
        super().__init__(**kwargs)
        self.fake_wall_time = 1.0
        self.intervals = intervals

    @property
    def wall_time(self) -> float:
        return self.fake_wall_time

    def _send_samples(self, samples: np.ndarray, *, label: str, markers: dict[str, float] | None = None) -> dict[str, object]:
        start = self.fake_wall_time
        self.fake_wall_time += samples.size / self.sample_rate
        return {"start": start, "end": self.fake_wall_time}

    def _input_timing(self, response: dict[str, object], *, label: str, controller_request_start: float, nominal_duration_s: float) -> dict[str, object]:
        return {
            "input_start": float(response["start"]),
            "input_end": float(response["end"]),
            "input_markers": {},
            "input_stream_rtf": 1.0,
        }

    def _advance_native(self, duration_s: float) -> None:
        self.fake_wall_time += duration_s

    def _speech_intervals(self) -> list[tuple[float, float]]:
        return self.intervals


class UncancelableAnswerAdapter(BackchannelTimelineAdapter):
    def _ensure_pre_input_quiet(self) -> dict[str, object]:
        return {"reached": True, "state": "stable_silence"}

    def end_user_event(self, *, semantic_turn_end: bool, response_required: bool, stage: dict[str, object]) -> None:
        return None

    def _wait_for_speech_after(self, *, not_before: float, timeout_s: float) -> dict[str, object]:
        return {"reached": True, "active_start": self.fake_wall_time}

    def _wait_for_stable_silence(self, *, after: float, quiet_s: float, timeout_s: float) -> dict[str, object]:
        self.fake_wall_time += timeout_s
        return {"reached": False, "last_speech_end": None}


def make_adapter(tmp_path: Path) -> TimelineAdapter:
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
    return TimelineAdapter(
        project_root=tmp_path,
        output_dir=tmp_path / "output",
        profile={"sample_rate": 16000, "chunk_ms": 20, "capabilities": capabilities},
        protocol_config={},
        vad_config={"sample_rate": 16000, "chunk_size": 320, "min_speech_ms": 20, "min_silence_ms": 20},
        language="chinese",
    )


def make_cancelable_adapter(tmp_path: Path) -> CancelableTimelineAdapter:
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
    return CancelableTimelineAdapter(
        project_root=tmp_path,
        output_dir=tmp_path / "output",
        profile={"sample_rate": 16000, "chunk_ms": 20, "capabilities": capabilities},
        protocol_config={
            "qa_pre_input_quiet_ms": 20,
            "qa_pre_input_timeout_ms": 20,
            "qa_pre_input_post_cancel_timeout_ms": 200,
            "streaming_poll_interval_ms": 20,
        },
        vad_config={"sample_rate": 16000, "chunk_size": 320, "min_speech_ms": 20, "min_silence_ms": 20},
        language="chinese",
    )


def make_backchannel_adapter(tmp_path: Path, intervals: list[tuple[float, float]]) -> BackchannelTimelineAdapter:
    base = make_adapter(tmp_path)
    return BackchannelTimelineAdapter(
        intervals=intervals,
        project_root=tmp_path,
        output_dir=tmp_path / "output",
        profile=base.profile,
        protocol_config={"metric_thresholds": {"backchannel": {"continuation_grace_ms": 1200}}},
        vad_config={"sample_rate": 16000, "chunk_size": 320, "min_speech_ms": 20, "min_silence_ms": 20},
        language="chinese",
    )


def write_test_wav(path: Path, duration_s: float = 0.2, sample_rate: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(sample_rate)
        audio.writeframes(bytes(round(duration_s * sample_rate) * 2))


def test_stop_tts_discards_scheduled_future_audio(tmp_path: Path) -> None:
    adapter = make_adapter(tmp_path)
    tone = np.full(3 * adapter.vad_config.sample_rate, 0.2, dtype=np.float32)
    adapter._append_assistant_audio(tone, 0.0)
    assert adapter._assistant_timeline.size == 3 * adapter.vad_config.sample_rate
    discarded = adapter._truncate_assistant_playback(1.0)
    assert discarded == 2 * adapter.vad_config.sample_rate
    assert adapter._assistant_timeline.size == adapter.vad_config.sample_rate
    assert adapter._streaming_vad.duration == 1.0


def test_stop_tts_event_is_applied_in_native_time_order(tmp_path: Path) -> None:
    adapter = make_adapter(tmp_path)
    adapter._worker_time_offset = 0.0
    tone = np.full(2 * adapter.vad_config.sample_rate, 0.2, dtype=np.float32)
    adapter._ingest_response(
        {
            "events": [{"type": "stop_tts", "t": 1.0}],
            "audio": [
                {"t": 0.0, "sample_rate": 16000, "pcm_f32": encode_float32(tone)},
            ],
        }
    )
    stop_event = next(row for row in adapter.raw_model_events() if row["type"] == "stop_tts")
    assert stop_event["discarded_future_samples"] == adapter.vad_config.sample_rate
    assert adapter._assistant_timeline.size == adapter.vad_config.sample_rate


def test_pre_question_timeout_cancels_future_audio_and_recovers(tmp_path: Path) -> None:
    adapter = make_cancelable_adapter(tmp_path)
    tone = np.full(10 * adapter.vad_config.sample_rate, 0.2, dtype=np.float32)
    adapter._append_assistant_audio(tone, 0.0)

    result = adapter._ensure_pre_input_quiet()

    assert adapter.cancelled is True
    assert result["reached"] is True
    assert result["response_cancelled_before_input"] is True
    assert result["pre_cancel_wait"]["reached"] is False
    assert adapter._assistant_timeline.size < 2 * adapter.vad_config.sample_rate


def test_backchannel_requires_continuous_speech_through_grace(tmp_path: Path) -> None:
    audio_path = tmp_path / "event.wav"
    write_test_wav(audio_path)
    stage = {"stage_id": "bc", "action": "inject_backchannel", "audio_path": "event.wav"}
    continued = make_backchannel_adapter(tmp_path, [(0.0, 5.0)]).send_audio_event(duration_s=0.2, stage=stage)
    stopped = make_backchannel_adapter(tmp_path, [(0.0, 1.4)]).send_audio_event(duration_s=0.2, stage=stage)
    assert continued["continued_after_backchannel"] is True
    assert stopped["continued_after_backchannel"] is False
    assert continued["backchannel_continuation_grace_s"] == 1.2


def test_uncancelable_answer_timeout_fails_instead_of_polluting_next_question(tmp_path: Path) -> None:
    audio_path = tmp_path / "question.wav"
    write_test_wav(audio_path)
    base = make_adapter(tmp_path)
    adapter = UncancelableAnswerAdapter(
        intervals=[],
        project_root=tmp_path,
        output_dir=tmp_path / "output",
        profile=base.profile,
        protocol_config={"qa_end_silence_ms": 20},
        vad_config={"sample_rate": 16000, "chunk_size": 320, "min_speech_ms": 20, "min_silence_ms": 20},
        language="chinese",
    )
    try:
        adapter.answer_question(
            {"question_id": "q1", "audio_path": "question.wav", "speech_end_sample": 3200},
            input_duration_s=0.2,
            start_timeout_s=0.1,
            answer_timeout_s=0.1,
        )
    except TimeoutError as exc:
        assert "native cancellation is unavailable" in str(exc)
    else:
        raise AssertionError("Expected an unsafe uncancelable QA timeout to fail the sample")


def test_failed_asr_command_cannot_reuse_stale_transcript(tmp_path: Path) -> None:
    adapter = make_adapter(tmp_path)
    adapter.asr_command_template = "printf stale > {transcript}; exit 1"
    audio_path = tmp_path / "output" / "qa" / "q1" / "assistant_answer.wav"
    write_test_wav(audio_path)
    transcript = audio_path.parent / "transcript.txt"
    transcript.write_text("old answer\n", encoding="utf-8")
    text, metadata = adapter._run_asr(audio_path, "q1")
    assert text == ""
    assert metadata["asr_returncode"] == 1
