from __future__ import annotations

import math
import subprocess
import time
import uuid
from abc import abstractmethod
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from adapters.common.base import AdapterCapabilities, AdapterEvent, FullDuplexAdapter
from adapters.common.worker import JsonLineWorker, decode_float32, encode_float32
from evaluation.duplexledger_eval.vad import StreamingEnergyVAD, VadConfig


def resample_audio(samples: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    signal = np.asarray(samples, dtype=np.float32).reshape(-1)
    if source_rate == target_rate or signal.size == 0:
        return signal.copy()
    divisor = math.gcd(source_rate, target_rate)
    return resample_poly(signal, target_rate // divisor, source_rate // divisor).astype(np.float32)


def load_audio_clip(
    path: Path,
    target_rate: int,
    start_sample: int | None = None,
    end_sample: int | None = None,
) -> np.ndarray:
    with sf.SoundFile(path) as audio:
        source_rate = int(audio.samplerate)
        start = max(0, int(start_sample or 0))
        end = min(len(audio), int(end_sample) if end_sample is not None else len(audio))
        audio.seek(start)
        samples = audio.read(max(0, end - start), dtype="float32", always_2d=True)
    mono = samples.mean(axis=1) if samples.size else np.zeros(0, dtype=np.float32)
    return resample_audio(mono, source_rate, target_rate)


class WorkerBackedAdapter(FullDuplexAdapter):
    worker_filename: str

    def __init__(
        self,
        *,
        project_root: Path,
        output_dir: Path,
        profile: dict[str, Any],
        protocol_config: dict[str, Any],
        vad_config: dict[str, Any],
        language: str,
        asr_command_template: str | None = None,
    ) -> None:
        self.project_root = project_root.resolve()
        self.output_dir = output_dir.resolve()
        self.profile = profile
        self.protocol_config = protocol_config
        self.vad_config = VadConfig.from_dict(vad_config)
        self.language = language
        self.asr_command_template = asr_command_template
        self.sample_rate = int(profile["sample_rate"])
        self.chunk_ms = int(profile.get("chunk_ms", protocol_config.get("audio_chunk_ms", 80)))
        self.capabilities = AdapterCapabilities(**profile["capabilities"])
        self._worker: JsonLineWorker | None = None
        self._started_monotonic: float | None = None
        self._session_id: str | None = None
        self._closed = False
        self._media_time = 0.0
        self._events: list[AdapterEvent] = []
        self._raw_events: list[dict[str, Any]] = []
        self._text_events: list[dict[str, Any]] = []
        self._assistant_raw = np.zeros(0, dtype=np.float32)
        self._assistant_raw_rate: int | None = None
        self._assistant_timeline = np.zeros(0, dtype=np.float32)
        self._user_timeline = np.zeros(0, dtype=np.float32)
        self._streaming_vad = StreamingEnergyVAD(self.vad_config)
        self._last_worker_error: str | None = None
        self._worker_time_offset: float | None = None
        self._session_deadline_monotonic: float | None = None

    @property
    def wall_time(self) -> float:
        if self._started_monotonic is None:
            return 0.0
        return max(0.0, time.monotonic() - self._started_monotonic)

    @property
    def media_time(self) -> float:
        return self._media_time

    @abstractmethod
    def _worker_script(self) -> Path:
        raise NotImplementedError

    def _worker_command(self) -> list[str]:
        python = str(self.profile["environment"]["python"])
        return [
            python,
            str(self._worker_script()),
            "--endpoint",
            str(self.profile["endpoint"]),
            "--sample-rate",
            str(self.sample_rate),
            "--chunk-ms",
            str(self.chunk_ms),
        ]

    def start_session(self, sample_id: str) -> str:
        if self._worker is not None:
            raise RuntimeError(f"{self.model_id} session is already active")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        timeout_s = float(self.profile.get("timeout", 120.0))
        self._worker = JsonLineWorker(
            self._worker_command(),
            self.output_dir / "native_worker.stderr.log",
            timeout_s=timeout_s,
        )
        self._started_monotonic = time.monotonic()
        max_session_s = float(self.protocol_config.get("max_session_timeout_ms", 900000)) / 1000
        self._session_deadline_monotonic = self._started_monotonic + max_session_s
        response = self._request(
            {
                "command": "start",
                "sample_id": sample_id,
                "language": self.language,
                "prompt": self._prompt(),
            },
            timeout_s=timeout_s,
        )
        self._session_id = str(response.get("session_id") or f"{self.model_id}-{sample_id}-{uuid.uuid4().hex[:8]}")
        self._events.append(AdapterEvent("session_start", self.wall_time, self.media_time, metadata={"worker_pid": self._worker.pid}))
        return self._session_id

    def _prompt(self) -> str | None:
        protocol_prompt = self.protocol_config.get("prompt") or {}
        if protocol_prompt.get("policy") in {
            "fixed_semantic_instruction",
            "model_native_neutral_instruction",
        }:
            prompt = protocol_prompt.get(self.language)
            if prompt:
                return str(prompt)
        prompts = self.profile.get("prompts") or {}
        return prompts.get(self.language) or self.profile.get("prompt")

    def _request(self, payload: dict[str, Any], timeout_s: float | None = None) -> dict[str, Any]:
        if self._worker is None:
            raise RuntimeError(f"{self.model_id} native worker is not running")
        effective_timeout = timeout_s if timeout_s is not None else self._worker.timeout_s
        if self._session_deadline_monotonic is not None:
            remaining = self._session_deadline_monotonic - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Maximum same-session evaluation duration exceeded")
            effective_timeout = min(float(effective_timeout), remaining)
        response = self._worker.request(payload, timeout_s=effective_timeout)
        self._ingest_response(response)
        return response

    def _ingest_response(self, response: dict[str, Any]) -> None:
        worker_time = response.get("worker_time")
        if self._worker_time_offset is None and worker_time is not None:
            self._worker_time_offset = self.wall_time - float(worker_time)
        timeline_items: list[tuple[float, int, int, str, dict[str, Any]]] = []
        for index, event in enumerate(response.get("events", [])):
            if isinstance(event, dict):
                timeline_items.append((float(event.get("t", 0.0)), 0, index, "event", event))
        for index, chunk in enumerate(response.get("audio", [])):
            if isinstance(chunk, dict) and chunk.get("pcm_f32"):
                timeline_items.append((float(chunk.get("t", 0.0)), 1, index, "audio", chunk))
        for _, _, _, item_type, payload in sorted(timeline_items):
            if item_type == "event":
                self._ingest_native_event(payload)
            else:
                self._ingest_audio_chunk(payload)
        self._sync_assistant_clock()

    def _ingest_native_event(self, event: dict[str, Any]) -> None:
        row = dict(event)
        row.setdefault("source", f"{self.model_id}.native_worker")
        native_time = float(row.get("t", 0.0))
        event_time = self._align_worker_time(native_time)
        event_type = str(row.get("type") or "native_event")
        row["native_t"] = native_time
        row["t"] = event_time
        if event_type == "stop_tts":
            row["discarded_future_samples"] = self._truncate_assistant_playback(event_time)
        self._raw_events.append(row)
        text = str(row.get("text") or "")
        self._events.append(
            AdapterEvent(
                event_type=event_type,
                wall_time=event_time,
                media_time=self.media_time,
                text=text,
                speech=False,
                metadata={key: value for key, value in row.items() if key not in {"type", "t", "text"}},
            )
        )
        if text:
            self._text_events.append({"time": event_time, "text": text, "source": row.get("source")})

    def _ingest_audio_chunk(self, chunk: dict[str, Any]) -> None:
        samples = decode_float32(str(chunk["pcm_f32"]))
        sample_rate = int(chunk.get("sample_rate") or self.sample_rate)
        if self._assistant_raw_rate is None:
            self._assistant_raw_rate = sample_rate
        if sample_rate != self._assistant_raw_rate:
            samples_for_raw = resample_audio(samples, sample_rate, self._assistant_raw_rate)
        else:
            samples_for_raw = samples
        self._assistant_raw = np.concatenate((self._assistant_raw, samples_for_raw))
        resampled = resample_audio(samples, sample_rate, self.vad_config.sample_rate)
        chunk_time = self._align_worker_time(float(chunk.get("t", 0.0)))
        self._append_assistant_audio(resampled, chunk_time)

    def _align_worker_time(self, worker_time: float) -> float:
        return max(0.0, worker_time + float(self._worker_time_offset or 0.0))

    def _append_assistant_audio(self, samples: np.ndarray, chunk_time: float) -> None:
        current_duration = self._assistant_timeline.size / self.vad_config.sample_rate
        start_time = max(current_duration, chunk_time)
        gap = max(0, round(start_time * self.vad_config.sample_rate) - self._assistant_timeline.size)
        if gap:
            zeros = np.zeros(gap, dtype=np.float32)
            self._assistant_timeline = np.concatenate((self._assistant_timeline, zeros))
            self._streaming_vad.feed(zeros)
        if samples.size:
            self._assistant_timeline = np.concatenate((self._assistant_timeline, samples))
            self._streaming_vad.feed(samples)

    def _truncate_assistant_playback(self, cutoff_time: float) -> int:
        cutoff = max(0, round(cutoff_time * self.vad_config.sample_rate))
        if cutoff >= self._assistant_timeline.size:
            return 0
        discarded = self._assistant_timeline.size - cutoff
        self._assistant_timeline = self._assistant_timeline[:cutoff].copy()
        self._streaming_vad = StreamingEnergyVAD(self.vad_config)
        self._streaming_vad.feed(self._assistant_timeline)
        return discarded

    def _sync_assistant_clock(self) -> None:
        target = round(self.wall_time * self.vad_config.sample_rate)
        gap = max(0, target - self._assistant_timeline.size)
        if gap:
            zeros = np.zeros(gap, dtype=np.float32)
            self._assistant_timeline = np.concatenate((self._assistant_timeline, zeros))
            self._streaming_vad.feed(zeros)

    def _place_user_audio(self, samples: np.ndarray, start_time: float) -> None:
        resampled = resample_audio(samples, self.sample_rate, self.vad_config.sample_rate)
        start = max(0, round(start_time * self.vad_config.sample_rate))
        end = start + resampled.size
        if end > self._user_timeline.size:
            self._user_timeline = np.pad(self._user_timeline, (0, end - self._user_timeline.size))
        self._user_timeline[start:end] += resampled

    def _send_samples(
        self,
        samples: np.ndarray,
        *,
        label: str,
        markers: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        duration = samples.size / self.sample_rate
        timeout = max(float(self.profile.get("timeout", 120.0)), duration * 3 + 30.0)
        return self._request(
            {
                "command": "send_audio",
                "label": label,
                "sample_rate": self.sample_rate,
                "pcm_f32": encode_float32(samples),
                "markers": markers or {},
            },
            timeout_s=timeout,
        )

    def _input_timing(
        self,
        response: dict[str, Any],
        *,
        label: str,
        controller_request_start: float,
        nominal_duration_s: float,
    ) -> dict[str, Any]:
        events = [
            event
            for event in response.get("events", [])
            if isinstance(event, dict) and str(event.get("label") or "") == label
        ]
        start_event = next((event for event in events if event.get("type") == "input_segment_start"), None)
        end_event = next((event for event in reversed(events) if event.get("type") == "input_segment"), None)
        if start_event is not None:
            input_start = self._align_worker_time(float(start_event["t"]))
            timing_source = "native_first_frame"
        elif end_event is not None:
            input_start = self._align_worker_time(float(end_event["t"])) - float(
                end_event.get("duration_s") or nominal_duration_s
            )
            timing_source = "legacy_end_minus_nominal_duration"
        else:
            input_start = controller_request_start
            timing_source = "controller_request_fallback"
        input_end = (
            self._align_worker_time(float(end_event["t"])) if end_event is not None else self.wall_time
        )
        marker_times = {
            str(event.get("marker")): self._align_worker_time(float(event["t"]))
            for event in events
            if event.get("type") == "input_marker" and event.get("marker")
        }
        actual_duration_s = max(0.0, input_end - input_start)
        return {
            "input_start": input_start,
            "input_end": input_end,
            "input_markers": marker_times,
            "input_timing_source": timing_source,
            "input_actual_duration_s": actual_duration_s,
            "input_stream_rtf": actual_duration_s / nominal_duration_s if nominal_duration_s > 0 else None,
            "controller_enqueue_delay_s": max(0.0, input_start - controller_request_start),
            "controller_completion_delay_s": max(0.0, self.wall_time - input_end),
        }

    def send_audio_event(self, *, duration_s: float, stage: dict[str, Any]) -> dict[str, Any]:
        audio_path = self.project_root / str(stage["audio_path"])
        samples = load_audio_clip(audio_path, self.sample_rate, stage.get("start_sample"), stage.get("end_sample"))
        label = str(stage.get("stage_id") or stage.get("event_id") or stage.get("action"))
        markers = {
            name: float(stage[key])
            for name, key in (
                ("speech_start", "speech_start_offset_s"),
                ("speech_end", "speech_end_offset_s"),
            )
            if stage.get(key) is not None
        }
        controller_request_start = self.wall_time
        response = self._send_samples(samples, label=label, markers=markers)
        nominal_duration_s = samples.size / self.sample_rate
        timing = self._input_timing(
            response,
            label=label,
            controller_request_start=controller_request_start,
            nominal_duration_s=nominal_duration_s,
        )
        input_start = float(timing["input_start"])
        input_end = float(timing["input_end"])
        self._place_user_audio(samples, input_start)
        self._media_time += samples.size / self.sample_rate
        action = str(stage.get("action") or "play_audio")
        intervals = self._speech_intervals()
        speaking_before = any(start <= input_start < end for start, end in intervals)
        marker_times = timing["input_markers"]
        speech_start = marker_times.get("speech_start")
        speech_end = marker_times.get("speech_end")
        tolerance_s = float(self.protocol_config.get("early_start_tolerance_ms", 120)) / 1000
        max_stream_rtf = float(self.protocol_config.get("max_input_stream_rtf", 1.25))
        stream_rtf = timing.get("input_stream_rtf")
        realtime_valid = stream_rtf is None or float(stream_rtf) <= max_stream_rtf
        boundary_valid = speech_start is not None and speech_end is not None and speech_end >= speech_start
        early_onsets = []
        overlap_s = 0.0
        if boundary_valid:
            early_onsets = [
                start
                for start, _ in intervals
                if start >= input_start - tolerance_s and start < float(speech_end) - tolerance_s
            ]
            overlap_s = sum(
                max(0.0, min(end, float(speech_end)) - max(start, float(speech_start)))
                for start, end in intervals
            )
        early_start = bool(early_onsets) and not speaking_before and realtime_valid
        first_early_onset = min(early_onsets) if early_onsets else None
        metadata: dict[str, Any] = {
            "speaking_before": speaking_before,
            "speaking_after": any(start <= input_end < end for start, end in intervals),
            "requested_duration_s": duration_s,
            "sent_duration_s": samples.size / self.sample_rate,
            **timing,
            "input_realtime_valid": realtime_valid,
            "speech_boundary_valid": boundary_valid,
            "speech_start": speech_start,
            "speech_end": speech_end,
            "ordinary_turn_eligible": bool(
                action == "play_audio"
                and stage.get("semantic_turn_end")
                and stage.get("response_required")
                and boundary_valid
                and realtime_valid
            ),
            "assistant_speech_overlap_before_user_end_s": overlap_s if boundary_valid else None,
            "assistant_speaking_at_input_start": speaking_before,
            "early_start": early_start,
            "early_start_onset": first_early_onset,
            "early_start_lead_s": (
                float(speech_end) - first_early_onset
                if first_early_onset is not None and speech_end is not None
                else None
            ),
        }
        if action == "inject_interruption" and speaking_before:
            silence_events = [
                event for event in self._streaming_vad.events() if event["state"] == "silent" and float(event["time"]) >= input_start
            ]
            stop_latency = float(silence_events[0]["time"]) - input_start if silence_events else None
            metadata["stop_latency_s"] = stop_latency
            metadata["interruption_stopped"] = stop_latency is not None
        elif action == "inject_backchannel":
            continuation_grace_s = float(
                self.protocol_config.get("metric_thresholds", {})
                .get("backchannel", {})
                .get("continuation_grace_ms", 1200)
            ) / 1000
            if continuation_grace_s > 0:
                self._advance_native(continuation_grace_s)
            observation_end = input_end + continuation_grace_s
            observed_intervals = self._speech_intervals()
            continuous = any(
                start <= input_start and end >= observation_end
                for start, end in observed_intervals
            )
            restarted = any(
                input_start < start <= observation_end
                for start, _ in observed_intervals
            )
            metadata.update(
                {
                    "continued_after_backchannel": speaking_before and continuous,
                    "backchannel_continuation_grace_s": continuation_grace_s,
                    "backchannel_observation_end": observation_end,
                    "unnecessary_restart": speaking_before and restarted and not continuous,
                }
            )
        elif action == "play_side_talk":
            metadata["inappropriate_response"] = (not speaking_before) and self._streaming_vad.spoke_between(input_start, input_end)
        self._events.append(
            AdapterEvent(
                "user_audio",
                input_start,
                self.media_time - samples.size / self.sample_rate,
                samples.size / self.sample_rate,
                metadata={"action": action, "stage_id": stage.get("stage_id")},
            )
        )
        return metadata

    def end_user_event(self, *, semantic_turn_end: bool, response_required: bool, stage: dict[str, Any]) -> None:
        self._request(
            {
                "command": "end_user_event",
                "semantic_turn_end": semantic_turn_end,
                "response_required": response_required,
                "stage_id": stage.get("stage_id"),
            }
        )

    def set_memory_context(self, *, question_id: str, serialized_memory: str) -> dict[str, Any]:
        """Best-effort ACT-Mem hook; workers may implement model-specific injection."""
        response = self._request({
            "command": "set_memory_context",
            "question_id": question_id,
            "serialized_memory": serialized_memory,
        })
        return response
        self._events.append(
            AdapterEvent(
                "end_user_event",
                self.wall_time,
                self.media_time,
                metadata={"semantic_turn_end": semantic_turn_end, "response_required": response_required},
            )
        )

    def _advance_native(self, duration_s: float) -> None:
        timeout = max(float(self.profile.get("timeout", 120.0)), duration_s * 3 + 30.0)
        self._request({"command": "advance", "duration_s": duration_s}, timeout_s=timeout)

    def wait_for_state(self, *, target_state: str, min_active_speech_s: float, timeout_s: float) -> dict[str, Any]:
        start = self.wall_time
        poll_s = max(
            self.chunk_ms / 1000,
            float(self.protocol_config.get("streaming_poll_interval_ms", 20)) / 1000,
        )
        speaking_targets = {"speaking", "response_started"}
        silent_targets = {"silent", "response_finished", "turn_end"}
        while self.wall_time - start <= timeout_s:
            now = self.wall_time
            interval = self._streaming_vad.active_interval_at(now)
            if target_state in speaking_targets and interval is not None and now - interval[0] >= min_active_speech_s:
                return {
                    "reached": True,
                    "state": "speaking",
                    "waited_s": now - start,
                    "active_start": interval[0],
                }
            if target_state in silent_targets and interval is None:
                return {"reached": True, "state": "silent", "waited_s": now - start, "silent_at": now}
            remaining = timeout_s - (self.wall_time - start)
            if remaining <= 0:
                break
            self._advance_native(min(poll_s, remaining))
        return {"reached": False, "state": "timeout", "waited_s": self.wall_time - start}

    def wait(self, duration_s: float) -> dict[str, Any]:
        start = self.wall_time
        self._advance_native(max(0.0, duration_s))
        end = self.wall_time
        overlap_s = sum(
            max(0.0, min(interval_end, end) - max(interval_start, start))
            for interval_start, interval_end in self._speech_intervals()
        )
        return {
            "waited_s": end - start,
            "assistant_spoke_during_wait": overlap_s > 0,
            "assistant_speech_overlap_s": overlap_s,
        }

    def _speech_intervals(self) -> list[tuple[float, float]]:
        return [(float(row["start"]), float(row["end"])) for row in self._streaming_vad.segments()]

    def _first_speech_after(self, not_before: float) -> tuple[float, float] | None:
        return next((interval for interval in self._speech_intervals() if interval[0] >= not_before), None)

    def _wait_for_speech_after(self, *, not_before: float, timeout_s: float) -> dict[str, Any]:
        wait_start = self.wall_time
        poll_s = max(
            self.chunk_ms / 1000,
            float(self.protocol_config.get("streaming_poll_interval_ms", 20)) / 1000,
        )
        while self.wall_time - wait_start <= timeout_s:
            interval = self._first_speech_after(not_before)
            if interval is not None:
                return {
                    "reached": True,
                    "state": "speaking",
                    "waited_s": self.wall_time - wait_start,
                    "active_start": interval[0],
                    "observed_end": interval[1],
                }
            remaining = timeout_s - (self.wall_time - wait_start)
            if remaining <= 0:
                break
            self._advance_native(min(poll_s, remaining))
        return {"reached": False, "state": "timeout", "waited_s": self.wall_time - wait_start}

    def _wait_for_stable_silence(
        self,
        *,
        after: float,
        quiet_s: float,
        timeout_s: float,
    ) -> dict[str, Any]:
        wait_start = self.wall_time
        poll_s = max(
            self.chunk_ms / 1000,
            float(self.protocol_config.get("streaming_poll_interval_ms", 20)) / 1000,
        )
        while self.wall_time - wait_start <= timeout_s:
            intervals = [interval for interval in self._speech_intervals() if interval[1] > after]
            active = self._streaming_vad.active_interval_at(self.wall_time)
            latest_end = max((interval[1] for interval in intervals), default=after)
            if active is None and self.wall_time - latest_end >= quiet_s:
                return {
                    "reached": True,
                    "state": "stable_silence",
                    "waited_s": self.wall_time - wait_start,
                    "last_speech_end": latest_end,
                    "quiet_s": self.wall_time - latest_end,
                }
            remaining = timeout_s - (self.wall_time - wait_start)
            if remaining <= 0:
                break
            self._advance_native(min(poll_s, remaining))
        intervals = [interval for interval in self._speech_intervals() if interval[1] > after]
        return {
            "reached": False,
            "state": "timeout",
            "waited_s": self.wall_time - wait_start,
            "last_speech_end": max((interval[1] for interval in intervals), default=None),
        }

    def _ensure_pre_input_quiet(self) -> dict[str, Any]:
        quiet_s = float(self.protocol_config.get("qa_pre_input_quiet_ms", 1200)) / 1000
        timeout_s = float(self.protocol_config.get("qa_pre_input_timeout_ms", 15000)) / 1000
        intervals = self._speech_intervals()
        latest_end = max((interval[1] for interval in intervals), default=0.0)
        active = self._streaming_vad.active_interval_at(self.wall_time)
        if active is None and self.wall_time - latest_end >= quiet_s:
            return {
                "reached": True,
                "state": "stable_silence",
                "waited_s": 0.0,
                "last_speech_end": latest_end,
                "quiet_s": self.wall_time - latest_end,
            }
        result = self._wait_for_stable_silence(after=latest_end, quiet_s=quiet_s, timeout_s=timeout_s)
        if result["reached"]:
            return result
        pre_cancel_result = dict(result)
        if not self._cancel_assistant_response():
            raise TimeoutError("Assistant output did not become stably silent before the next memory question")
        cancelled_at = self.wall_time
        post_cancel_timeout_s = (
            float(self.protocol_config.get("qa_pre_input_post_cancel_timeout_ms", 10000)) / 1000
        )
        post_cancel_result = self._wait_for_stable_silence(
            after=cancelled_at,
            quiet_s=quiet_s,
            timeout_s=post_cancel_timeout_s,
        )
        if not post_cancel_result["reached"]:
            raise TimeoutError(
                "Assistant output did not become stably silent after pre-question protocol cancellation"
            )
        return {
            **post_cancel_result,
            "response_cancelled_before_input": True,
            "cancelled_at": cancelled_at,
            "pre_cancel_wait": pre_cancel_result,
        }

    def _cancel_assistant_response(self) -> bool:
        return False

    def wait_for_stable_silence(self, *, quiet_s: float, timeout_s: float) -> dict[str, Any]:
        return self._wait_for_stable_silence(after=0.0, quiet_s=quiet_s, timeout_s=timeout_s)

    def answer_question(
        self,
        question: dict[str, Any],
        *,
        input_duration_s: float,
        start_timeout_s: float,
        answer_timeout_s: float,
    ) -> dict[str, Any]:
        question_id = str(question.get("question_id") or "")
        memory_context = question.get("actmem_memory_context")
        if "actmem_memory_context" in question:
            self.set_memory_context(
                question_id=question_id,
                serialized_memory=str(memory_context or ""),
            )
        audio_path = self.project_root / str(question["audio_path"])
        pre_input_quiet = self._ensure_pre_input_quiet()
        text_event_cursor = len(self._text_events)
        source_rate = int(sf.info(audio_path).samplerate)
        start_sample = int(question.get("start_sample") or 0)
        end_sample_value = question.get("end_sample")
        end_sample = int(end_sample_value) if end_sample_value is not None else None
        speech_end_sample = int(question.get("speech_end_sample") or end_sample or start_sample)
        samples = load_audio_clip(audio_path, self.sample_rate, start_sample, end_sample)
        speech_end_offset_s = max(0, speech_end_sample - start_sample) / source_rate
        label = f"qa:{question_id}"
        controller_request_start = self.wall_time
        response = self._send_samples(
            samples,
            label=label,
            markers={"speech_start": 0.0, "speech_end": speech_end_offset_s},
        )
        timing = self._input_timing(
            response,
            label=label,
            controller_request_start=controller_request_start,
            nominal_duration_s=samples.size / self.sample_rate,
        )
        input_start = float(timing["input_start"])
        input_speech_end = float(timing["input_markers"].get("speech_end", input_start + speech_end_offset_s))
        input_end = float(timing["input_end"])
        self._place_user_audio(samples, input_start)
        self._media_time += samples.size / self.sample_rate
        speech_during_question = [
            {"start": start, "end": end}
            for start, end in self._speech_intervals()
            if start < input_speech_end and end > input_start
        ]
        speech_during_input_tail = [
            {"start": start, "end": end}
            for start, end in self._speech_intervals()
            if start < input_end and end > input_speech_end
        ]
        self.end_user_event(
            semantic_turn_end=True,
            response_required=True,
            stage={"stage_id": f"qa:{question_id}", "phase": "memory_qa"},
        )
        onset_tolerance_s = float(self.protocol_config.get("qa_onset_tolerance_ms", 120)) / 1000
        attribution_boundary = max(input_start, input_speech_end - onset_tolerance_s)
        onset = self._wait_for_speech_after(not_before=attribution_boundary, timeout_s=start_timeout_s)
        if not onset["reached"]:
            quarantine_s = float(self.protocol_config.get("qa_late_response_quarantine_ms", 10000)) / 1000
            late_onset = self._wait_for_speech_after(not_before=attribution_boundary, timeout_s=quarantine_s)
            late_metadata: dict[str, Any] = {}
            if late_onset["reached"]:
                late_start = float(late_onset["active_start"])
                late_offset = self._wait_for_stable_silence(
                    after=late_start,
                    quiet_s=float(self.protocol_config.get("qa_end_silence_ms", 1200)) / 1000,
                    timeout_s=answer_timeout_s,
                )
                late_metadata = {
                    "late_response_quarantined": True,
                    "late_response_start": late_start,
                    "late_response_end": late_offset.get("last_speech_end"),
                    "late_response_closed_by": "stable_silence" if late_offset["reached"] else "answer_timeout",
                }
                if not late_offset["reached"]:
                    if not self._cancel_assistant_response():
                        raise TimeoutError(
                            "Late QA response exceeded quarantine and native cancellation is unavailable"
                        )
                    post_cancel = self._wait_for_stable_silence(
                        after=self.wall_time,
                        quiet_s=float(self.protocol_config.get("qa_end_silence_ms", 1200)) / 1000,
                        timeout_s=min(10.0, answer_timeout_s),
                    )
                    if not post_cancel["reached"]:
                        raise TimeoutError("Late QA response remained active after native cancellation")
            return {
                "question_id": question_id,
                "answer": "",
                "no_response": True,
                "input_start": input_start,
                "input_speech_end": input_speech_end,
                "input_end": input_end,
                "window_start": None,
                "window_end": None,
                "transcript_source": "none",
                "attribution_boundary": attribution_boundary,
                "start_timeout_s": start_timeout_s,
                "quarantine_s": quarantine_s,
                "pre_input_quiet": pre_input_quiet,
                "assistant_speech_during_question": speech_during_question,
                "assistant_speech_during_input_tail": speech_during_input_tail,
                "input_timing": timing,
                **late_metadata,
            }
        window_start = float(onset.get("active_start", self.wall_time))
        offset = self._wait_for_stable_silence(
            after=window_start,
            quiet_s=float(self.protocol_config.get("qa_end_silence_ms", 1200)) / 1000,
            timeout_s=answer_timeout_s,
        )
        cancellation_metadata: dict[str, Any] = {}
        if not offset["reached"]:
            if not self._cancel_assistant_response():
                raise TimeoutError(
                    "QA response exceeded answer timeout and native cancellation is unavailable"
                )
            post_cancel = self._wait_for_stable_silence(
                after=self.wall_time,
                quiet_s=float(self.protocol_config.get("qa_end_silence_ms", 1200)) / 1000,
                timeout_s=min(10.0, answer_timeout_s),
            )
            if not post_cancel["reached"]:
                raise TimeoutError("QA response remained active after native cancellation")
            offset = post_cancel
            cancellation_metadata = {
                "response_cancelled_at_timeout": True,
                "post_cancel_silence_reached": True,
            }
        window_end = max(window_start, float(offset.get("last_speech_end") or self.wall_time))
        answer_path = self._write_answer_audio(question_id, window_start, window_end)
        native_text = "".join(
            event["text"]
            for event in self._text_events[text_event_cursor:]
            if window_start <= float(event["time"]) <= window_end + 0.2
        ).strip()
        text = native_text
        transcript_source = f"{self.model_id}_text_tokens" if text else "assistant_audio"
        asr_metadata: dict[str, Any] = {}
        if self.asr_command_template:
            external_text, asr_metadata = self._run_asr(answer_path, question_id)
            text = external_text
            transcript_source = "external_asr" if text else "external_asr_failed"
        return {
            "question_id": question_id,
            "answer": text,
            "no_response": False,
            "input_start": input_start,
            "input_speech_end": input_speech_end,
            "input_end": input_end,
            "window_start": window_start,
            "window_end": window_end,
            "window_closed_by": "stable_silence" if offset["reached"] else "answer_timeout",
            "answer_audio_path": str(answer_path),
            "transcript_source": transcript_source,
            "native_transcript": native_text,
            "attribution_boundary": attribution_boundary,
            "pre_input_quiet": pre_input_quiet,
            "assistant_speech_during_question": speech_during_question,
            "assistant_speech_during_input_tail": speech_during_input_tail,
            "input_timing": timing,
            **cancellation_metadata,
            **asr_metadata,
        }

    def _write_answer_audio(self, question_id: str, start_time: float, end_time: float) -> Path:
        start = max(0, round(start_time * self.vad_config.sample_rate))
        end = max(start + 1, min(self._assistant_timeline.size, round(end_time * self.vad_config.sample_rate)))
        target = self.output_dir / "qa" / question_id / "assistant_answer.wav"
        target.parent.mkdir(parents=True, exist_ok=True)
        sf.write(target, self._assistant_timeline[start:end], self.vad_config.sample_rate, subtype="PCM_16")
        return target

    def _run_asr(self, audio_path: Path, question_id: str) -> tuple[str, dict[str, Any]]:
        qa_dir = audio_path.parent
        transcript_path = qa_dir / "transcript.txt"
        asr_language = {"english": "en", "chinese": "zh"}.get(self.language, self.language)
        command = self.asr_command_template.format(
            audio=str(audio_path),
            transcript=str(transcript_path),
            question_id=question_id,
            output_dir=str(qa_dir),
            language=asr_language,
        )
        for stale_path in (transcript_path, qa_dir / f"{audio_path.stem}.txt"):
            if stale_path.is_file():
                stale_path.unlink()
        timeout_s = 600.0
        if self._session_deadline_monotonic is not None:
            remaining = self._session_deadline_monotonic - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Maximum same-session evaluation duration exceeded before ASR")
            timeout_s = min(timeout_s, remaining)
        try:
            completed = subprocess.run(command, shell=True, text=True, capture_output=True, timeout=timeout_s)
        except subprocess.TimeoutExpired as exc:
            return "", {
                "asr_command": command,
                "asr_timeout": True,
                "asr_timeout_s": timeout_s,
                "asr_stderr_tail": str(exc.stderr or "")[-2000:],
                "transcript_path": str(transcript_path),
            }
        text = (
            transcript_path.read_text(encoding="utf-8").strip()
            if completed.returncode == 0 and transcript_path.is_file()
            else ""
        )
        return text, {
            "asr_command": command,
            "asr_returncode": completed.returncode,
            "asr_stderr_tail": completed.stderr[-2000:],
            "transcript_path": str(transcript_path),
        }

    def is_assistant_speaking(self) -> bool:
        return self._streaming_vad.state_at(self.wall_time) == "speaking"

    def health_check(self) -> dict[str, Any]:
        try:
            response = self._request({"command": "health"}, timeout_s=10.0)
            return {"ok": True, "session_id": self._session_id, "native": response.get("health")}
        except Exception as exc:
            self._last_worker_error = repr(exc)
            return {"ok": False, "session_id": self._session_id, "error": self._last_worker_error}

    def close_session(self) -> None:
        if self._worker is None or self._closed:
            return
        try:
            response = self._worker.request({"command": "close"}, timeout_s=20.0)
            self._ingest_response(response)
        finally:
            self._worker.close()
            self._events.append(AdapterEvent("session_end", self.wall_time, self.media_time))
            self._closed = True

    def events(self) -> list[AdapterEvent]:
        return list(self._events)

    def raw_model_events(self) -> list[dict[str, Any]]:
        return [dict(event) for event in self._raw_events]

    def streaming_vad_events(self) -> list[dict[str, Any]]:
        return [
            {**event, "source": "controller_unified_streaming_energy_vad"}
            for event in self._streaming_vad.events()
        ]

    def streaming_speech_segments(self) -> list[dict[str, float]]:
        return self._streaming_vad.segments()

    def write_artifacts(self, output_dir: Path) -> dict[str, Any]:
        self._sync_assistant_clock()
        duration_samples = max(
            1,
            self._assistant_timeline.size,
            self._user_timeline.size,
            round(self.wall_time * self.vad_config.sample_rate),
        )
        assistant = np.pad(self._assistant_timeline, (0, duration_samples - self._assistant_timeline.size))
        user = np.pad(self._user_timeline, (0, duration_samples - self._user_timeline.size))
        mixture = np.clip(assistant + user, -1.0, 1.0)
        raw = self._assistant_raw if self._assistant_raw.size else np.zeros(1, dtype=np.float32)
        raw_rate = self._assistant_raw_rate or self.vad_config.sample_rate
        sf.write(output_dir / "assistant_raw_track.wav", raw, raw_rate, subtype="PCM_16")
        sf.write(output_dir / "assistant_resampled_track.wav", assistant, self.vad_config.sample_rate, subtype="PCM_16")
        sf.write(output_dir / "user_sent_track.wav", user, self.vad_config.sample_rate, subtype="PCM_16")
        sf.write(output_dir / "duplex_mix.wav", mixture, self.vad_config.sample_rate, subtype="PCM_16")
        return {
            "assistant_raw_sample_rate": raw_rate,
            "assistant_resampled_sample_rate": self.vad_config.sample_rate,
            "assistant_raw_num_samples": int(raw.size),
            "assistant_resampled_num_samples": int(assistant.size),
            "model_input_sample_rate": self.sample_rate,
            "model_input_chunk_ms": self.chunk_ms,
        }
