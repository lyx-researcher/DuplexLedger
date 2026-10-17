from __future__ import annotations

import json
import wave
from pathlib import Path

from construction.builder import qa_speech_window


def write_wav(path: Path, duration_s: float, sample_rate: int = 24000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(sample_rate)
        audio.writeframes(bytes(round(duration_s * sample_rate) * 2))


def test_qa_window_uses_raw_tts_duration(tmp_path: Path) -> None:
    qa_dir = tmp_path / "qa"
    timeline = qa_dir / "question_user_timeline.wav"
    raw = qa_dir / "segments" / "e001_user_raw.wav"
    write_wav(timeline, 8.0)
    write_wav(raw, 1.5)
    (qa_dir / "manifest.json").write_text(
        json.dumps(
            {
                "events": [{"event_id": "e001", "text": "question"}],
                "event_audio": [
                    {
                        "raw_wav": str(raw),
                        "tts_info": {"sample_rate": 24000, "num_samples": 36000},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    window = qa_speech_window(timeline, 400)
    assert window["start_sample"] == 0
    assert window["speech_end_sample"] == 36000
    assert window["end_sample"] == 45600
    assert window["played_duration_s"] == 1.9
    assert window["source_duration_s"] == 8.0
    assert window["window_source"] == "raw_tts_duration"
    assert window["qc_status"] == "pass"
