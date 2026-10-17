from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class VadConfig:
    sample_rate: int = 16000
    onset_threshold: float = 0.015
    offset_threshold: float = 0.009
    min_speech_ms: int = 160
    min_silence_ms: int = 240
    speech_pad_ms: int = 80
    chunk_size: int = 320

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "VadConfig":
        keys = cls.__dataclass_fields__
        return cls(**{key: value[key] for key in keys if key in value})


def _rms(signal: np.ndarray) -> float:
    if signal.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(signal.astype(np.float32)))))


def energy_vad(signal: np.ndarray, config: VadConfig) -> list[dict[str, float]]:
    samples = np.asarray(signal, dtype=np.float32).reshape(-1)
    chunk = max(1, config.chunk_size)
    min_speech_chunks = max(1, round(config.min_speech_ms / 1000 * config.sample_rate / chunk))
    min_silence_chunks = max(1, round(config.min_silence_ms / 1000 * config.sample_rate / chunk))
    active = False
    active_start = 0
    speech_run = 0
    silence_run = 0
    segments: list[tuple[int, int]] = []
    for start in range(0, samples.size, chunk):
        frame = samples[start : start + chunk]
        level = _rms(frame)
        if not active:
            speech_run = speech_run + 1 if level >= config.onset_threshold else 0
            if speech_run >= min_speech_chunks:
                active = True
                active_start = max(0, start - (speech_run - 1) * chunk)
                silence_run = 0
        else:
            silence_run = silence_run + 1 if level < config.offset_threshold else 0
            if silence_run >= min_silence_chunks:
                end = max(active_start, start - (silence_run - 1) * chunk)
                segments.append((active_start, end))
                active = False
                speech_run = 0
                silence_run = 0
    if active:
        segments.append((active_start, samples.size))
    pad = round(config.speech_pad_ms / 1000 * config.sample_rate)
    result = []
    for start, end in segments:
        padded_start = max(0, start - pad)
        padded_end = min(samples.size, end + pad)
        result.append(
            {
                "start": round(padded_start / config.sample_rate, 6),
                "end": round(padded_end / config.sample_rate, 6),
                "confidence": 1.0,
            }
        )
    return result


class StreamingEnergyVAD:
    def __init__(self, config: VadConfig) -> None:
        self.config = config
        self._pending = np.zeros(0, dtype=np.float32)
        self._processed_samples = 0
        self._speech_run = 0
        self._silence_run = 0
        self._active_start: int | None = None
        self._segments: list[tuple[int, int]] = []
        self._events: list[dict[str, Any]] = []

    @property
    def duration(self) -> float:
        return self._processed_samples / self.config.sample_rate

    def feed(self, signal: np.ndarray) -> None:
        samples = np.asarray(signal, dtype=np.float32).reshape(-1)
        if samples.size == 0:
            return
        if self._pending.size:
            samples = np.concatenate((self._pending, samples))
            self._pending = np.zeros(0, dtype=np.float32)
        chunk_size = max(1, self.config.chunk_size)
        complete = samples.size // chunk_size * chunk_size
        for offset in range(0, complete, chunk_size):
            self._feed_frame(samples[offset : offset + chunk_size])
        if complete < samples.size:
            self._pending = samples[complete:].copy()

    def _feed_frame(self, frame: np.ndarray) -> None:
        chunk_size = frame.size
        frame_start = self._processed_samples
        self._processed_samples += chunk_size
        level = _rms(frame)
        min_speech_chunks = max(
            1,
            round(self.config.min_speech_ms / 1000 * self.config.sample_rate / self.config.chunk_size),
        )
        min_silence_chunks = max(
            1,
            round(self.config.min_silence_ms / 1000 * self.config.sample_rate / self.config.chunk_size),
        )
        if self._active_start is None:
            self._speech_run = self._speech_run + 1 if level >= self.config.onset_threshold else 0
            if self._speech_run >= min_speech_chunks:
                self._active_start = max(0, frame_start - (self._speech_run - 1) * chunk_size)
                self._silence_run = 0
                self._events.append(
                    {
                        "state": "speaking",
                        "time": self._active_start / self.config.sample_rate,
                        "observed_at": self._processed_samples / self.config.sample_rate,
                        "confidence": 1.0,
                    }
                )
        else:
            self._silence_run = self._silence_run + 1 if level < self.config.offset_threshold else 0
            if self._silence_run >= min_silence_chunks:
                end = max(self._active_start, frame_start - (self._silence_run - 1) * chunk_size)
                self._segments.append((self._active_start, end))
                self._events.append(
                    {
                        "state": "silent",
                        "time": end / self.config.sample_rate,
                        "observed_at": self._processed_samples / self.config.sample_rate,
                        "confidence": 1.0,
                    }
                )
                self._active_start = None
                self._speech_run = 0
                self._silence_run = 0

    def state_at(self, wall_time: float) -> str:
        sample = max(0, round(wall_time * self.config.sample_rate))
        for start, end in self._segments:
            if start <= sample < end:
                return "speaking"
        if self._active_start is not None and self._active_start <= sample < self._processed_samples:
            return "speaking"
        return "silent"

    def active_interval_at(self, wall_time: float) -> tuple[float, float | None] | None:
        sample = max(0, round(wall_time * self.config.sample_rate))
        for start, end in self._segments:
            if start <= sample < end:
                return start / self.config.sample_rate, end / self.config.sample_rate
        if self._active_start is not None and self._active_start <= sample < self._processed_samples:
            return self._active_start / self.config.sample_rate, None
        return None

    def spoke_between(self, start_time: float, end_time: float) -> bool:
        start_sample = max(0, round(start_time * self.config.sample_rate))
        end_sample = max(start_sample, round(end_time * self.config.sample_rate))
        intervals = list(self._segments)
        if self._active_start is not None:
            intervals.append((self._active_start, self._processed_samples))
        return any(start < end_sample and end > start_sample for start, end in intervals)

    def segments(self) -> list[dict[str, float]]:
        intervals = list(self._segments)
        if self._active_start is not None:
            intervals.append((self._active_start, self._processed_samples))
        return [
            {
                "start": round(start / self.config.sample_rate, 6),
                "end": round(end / self.config.sample_rate, 6),
                "confidence": 1.0,
            }
            for start, end in intervals
        ]

    def events(self) -> list[dict[str, Any]]:
        return [dict(event) for event in self._events]
