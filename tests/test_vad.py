from __future__ import annotations

import numpy as np

from evaluation.duplexledger_eval.vad import StreamingEnergyVAD, VadConfig, energy_vad


def test_energy_vad_ignores_continuous_zero_packets() -> None:
    config = VadConfig(sample_rate=16000, chunk_size=320)
    signal = np.zeros(16000, dtype=np.float32)
    assert energy_vad(signal, config) == []


def test_energy_vad_detects_tone_between_silence() -> None:
    config = VadConfig(sample_rate=16000, chunk_size=320)
    silence = np.zeros(4000, dtype=np.float32)
    time_axis = np.arange(8000, dtype=np.float32) / 16000
    tone = 0.2 * np.sin(2 * np.pi * 220 * time_axis)
    signal = np.concatenate([silence, tone, silence])
    segments = energy_vad(signal, config)
    assert len(segments) == 1
    assert 0.1 < segments[0]["start"] < 0.4
    assert 0.65 < segments[0]["end"] < 0.9


def test_streaming_vad_tracks_speech_and_silence() -> None:
    config = VadConfig(min_speech_ms=100, min_silence_ms=100, speech_pad_ms=0)
    vad = StreamingEnergyVAD(config)
    silence = np.zeros(round(0.2 * config.sample_rate), dtype=np.float32)
    time_axis = np.arange(round(0.4 * config.sample_rate), dtype=np.float32) / config.sample_rate
    tone = 0.2 * np.sin(2 * np.pi * 220 * time_axis)
    vad.feed(silence)
    vad.feed(tone)
    vad.feed(silence)
    segments = vad.segments()
    assert len(segments) == 1
    assert vad.state_at(0.3) == "speaking"
    assert vad.state_at(0.75) == "silent"
    assert vad.spoke_between(0.25, 0.5) is True
