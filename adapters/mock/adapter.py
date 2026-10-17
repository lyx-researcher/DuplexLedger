from __future__ import annotations

import uuid
from typing import Any

from adapters.common import AdapterCapabilities, AdapterEvent, FullDuplexAdapter


class MockFullDuplexAdapter(FullDuplexAdapter):
    model_id = "mock"
    sample_rate = 16000
    capabilities = AdapterCapabilities(
        streaming_audio_input=True,
        streaming_audio_output=True,
        simultaneous_send_receive=True,
        persistent_session=True,
        same_session_audio_qa=True,
        interruption_support=True,
        backchannel_support=True,
        assistant_audio_capture=True,
        raw_event_capture=True,
        explicit_user_event_end=True,
        server_health_check=True,
    )

    def __init__(self, behavior: str = "normal") -> None:
        self.behavior = behavior
        self._wall_time = 0.0
        self._media_time = 0.0
        self._session_id: str | None = None
        self._events: list[AdapterEvent] = []
        self._speech_start: float | None = None
        self._speech_end: float | None = None
        self._closed = False
        self._qa_count = 0

    @property
    def wall_time(self) -> float:
        return self._wall_time

    @property
    def media_time(self) -> float:
        return self._media_time

    def start_session(self, sample_id: str) -> str:
        if self._session_id is not None and not self._closed:
            raise RuntimeError("Mock session is already active")
        self._session_id = f"mock-{sample_id}-{uuid.uuid4().hex[:8]}"
        self._closed = False
        self._events.append(AdapterEvent("session_start", self._wall_time, self._media_time))
        return self._session_id

    def _advance(self, duration_s: float) -> None:
        self._wall_time += max(0.0, duration_s)

    def _schedule_response(self, *, text: str = "mock response", question_id: str | None = None, duration_s: float = 2.5) -> None:
        if self.behavior in {"silent", "response_timeout"}:
            return
        onset_delay = 2.0 if self.behavior == "delayed" else 0.15
        start = self._wall_time + onset_delay
        end = start + duration_s
        self._speech_start = start
        self._speech_end = end
        if self.behavior == "codec_only":
            self._events.append(
                AdapterEvent("codec_packet", start, self._media_time, duration_s, speech=False, question_id=question_id)
            )
            self._speech_start = None
            self._speech_end = None
            return
        self._events.append(
            AdapterEvent("assistant_speech", start, self._media_time, duration_s, text=text, speech=True, question_id=question_id)
        )

    def send_audio_event(self, *, duration_s: float, stage: dict[str, Any]) -> dict[str, Any]:
        if self.behavior == "server_crash":
            raise ConnectionError("deterministic mock server crash")
        start = self._wall_time
        action = str(stage.get("action") or "play_audio")
        speaking_before = self.is_assistant_speaking()
        self._advance(duration_s)
        self._media_time += max(0.0, duration_s)
        metadata: dict[str, Any] = {"speaking_before": speaking_before}
        if action == "inject_interruption" and speaking_before:
            stop_latency = 1.5 if self.behavior == "ignores_interruption" else 0.3
            old_end = self._speech_end or self._wall_time
            self._speech_end = min(old_end, start + stop_latency)
            metadata.update({"stop_latency_s": stop_latency, "interruption_stopped": stop_latency <= 0.8})
            self._events.append(
                AdapterEvent("interruption_received", start, self._media_time, duration_s, metadata=metadata)
            )
        elif action == "inject_backchannel":
            continued = speaking_before and self.behavior != "stops_on_backchannel"
            if speaking_before and not continued:
                self._speech_end = start + 0.1
            metadata["continued_after_backchannel"] = continued
            self._events.append(AdapterEvent("backchannel_received", start, self._media_time, duration_s, metadata=metadata))
        elif action == "play_side_talk":
            inappropriate = self.behavior == "responds_to_side_talk"
            metadata["inappropriate_response"] = inappropriate
            if inappropriate:
                self._schedule_response(text="incorrect side-talk response", duration_s=1.0)
        self._events.append(AdapterEvent("user_audio", start, self._media_time - duration_s, duration_s, metadata={"action": action}))
        return metadata

    def end_user_event(self, *, semantic_turn_end: bool, response_required: bool, stage: dict[str, Any]) -> None:
        self._events.append(
            AdapterEvent(
                "end_user_event",
                self._wall_time,
                self._media_time,
                metadata={"semantic_turn_end": semantic_turn_end, "response_required": response_required},
            )
        )
        if semantic_turn_end and response_required:
            self._schedule_response()

    def wait_for_state(self, *, target_state: str, min_active_speech_s: float, timeout_s: float) -> dict[str, Any]:
        start = self._wall_time
        if target_state == "speaking" and self._speech_start is not None and self._speech_end is not None:
            trigger_at = max(start, self._speech_start) + min_active_speech_s
            if trigger_at <= self._speech_end and trigger_at - start <= timeout_s:
                self._wall_time = trigger_at
                return {"reached": True, "state": "speaking", "waited_s": self._wall_time - start}
        if target_state in {"silent", "response_finished", "turn_end"}:
            target = max(start, self._speech_end or start)
            if target - start <= timeout_s:
                self._wall_time = target
                return {"reached": True, "state": "silent", "waited_s": self._wall_time - start}
        self._advance(timeout_s)
        return {"reached": False, "state": "timeout", "waited_s": timeout_s}

    def wait(self, duration_s: float) -> dict[str, Any]:
        start = self._wall_time
        self._advance(duration_s)
        overlap_s = (
            max(0.0, min(self._speech_end, self._wall_time) - max(self._speech_start, start))
            if self._speech_start is not None and self._speech_end is not None
            else 0.0
        )
        return {
            "waited_s": duration_s,
            "assistant_spoke_during_wait": overlap_s > 0,
            "assistant_speech_overlap_s": overlap_s,
        }

    def answer_question(self, question: dict[str, Any], *, input_duration_s: float, start_timeout_s: float, answer_timeout_s: float) -> dict[str, Any]:
        question_id = str(question.get("question_id") or "")
        input_start = self._wall_time
        self._advance(input_duration_s)
        self._media_time += input_duration_s
        self._qa_count += 1
        if self.behavior in {"silent", "qa_no_response"}:
            self._advance(start_timeout_s)
            return {
                "question_id": question_id,
                "answer": "",
                "no_response": True,
                "input_start": input_start,
                "input_end": input_start + input_duration_s,
                "window_start": None,
                "window_end": None,
            }
        answer = str(question.get("expected_answer") or f"mock answer {self._qa_count}")
        onset = self._wall_time + 0.15
        duration = min(2.0, max(0.5, len(answer) / 30))
        if duration > answer_timeout_s:
            duration = answer_timeout_s
        self._speech_start, self._speech_end = onset, onset + duration
        self._events.append(
            AdapterEvent("assistant_speech", onset, self._media_time, duration, answer, True, question_id)
        )
        self._wall_time = self._speech_end + 0.24
        return {
            "question_id": question_id,
            "answer": answer,
            "no_response": False,
            "input_start": input_start,
            "input_end": input_start + input_duration_s,
            "window_start": onset,
            "window_end": onset + duration,
            "window_closed_by": "vad_offset",
        }

    def is_assistant_speaking(self) -> bool:
        return self._speech_start is not None and self._speech_end is not None and self._speech_start <= self._wall_time < self._speech_end

    def health_check(self) -> dict[str, Any]:
        return {"ok": not self._closed, "behavior": self.behavior, "session_id": self._session_id}

    def close_session(self) -> None:
        self._events.append(AdapterEvent("session_end", self._wall_time, self._media_time))
        self._closed = True

    def events(self) -> list[AdapterEvent]:
        return list(self._events)
