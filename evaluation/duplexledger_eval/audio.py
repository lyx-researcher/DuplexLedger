from __future__ import annotations

import math
import struct
import wave
from pathlib import Path


def wav_duration(path: Path, start_sample: int | None = None, end_sample: int | None = None) -> float:
    with wave.open(str(path), "rb") as audio:
        sample_rate = audio.getframerate()
        total = audio.getnframes()
    start = max(0, start_sample or 0)
    end = min(total, end_sample if end_sample is not None else total)
    return max(0, end - start) / sample_rate


def write_mock_track(path: Path, duration_s: float, speech_intervals: list[tuple[float, float]], sample_rate: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    total = max(1, int(math.ceil(duration_s * sample_rate)))
    intervals = [(max(0, int(start * sample_rate)), min(total, int(end * sample_rate))) for start, end in speech_intervals]
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(sample_rate)
        block = bytearray(total * 2)
        for start, end in intervals:
            for index in range(start, end):
                value = int(8000 * math.sin(2 * math.pi * 220 * index / sample_rate))
                struct.pack_into("<h", block, index * 2, value)
        audio.writeframes(block)
