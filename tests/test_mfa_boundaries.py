from pathlib import Path

from construction.mfa_boundaries import Interval, boundary_errors, intervals_to_chunks, ordinary_event_ids, parse_textgrid_words


def test_parse_textgrid_words(tmp_path: Path) -> None:
    path = tmp_path / "sample.TextGrid"
    path.write_text(
        '''File type = "ooTextFile"
Object class = "TextGrid"

item []:
    item [1]:
        class = "IntervalTier"
        name = "words"
        intervals [1]:
            xmin = 0
            xmax = 0.1
            text = ""
        intervals [2]:
            xmin = 0.1
            xmax = 0.3
            text = "你"
''',
        encoding="utf-8",
    )
    assert parse_textgrid_words(path) == [Interval(0.1, 0.3, "你")]


def test_intervals_to_chunks_clamps_global_end() -> None:
    record = {"event_id": "e001", "speaker": "user", "planned_start_ms": 1000, "planned_end_ms": 1200}
    chunks = intervals_to_chunks([Interval(0.1, 0.4, "好")], record)
    assert chunks[0]["timestamp"] == [1.1, 1.2]
    assert chunks[0]["local_timestamp"] == [0.1, 0.4]


def test_ordinary_event_ids_excludes_adaptive_injection() -> None:
    stages = [
        {"action": "play_audio", "event_id": "e001"},
        {"action": "end_user_event", "event_id": "e001", "semantic_turn_end": True, "response_required": True},
        {"action": "inject_interruption", "event_id": "e005"},
        {"action": "end_user_event", "event_id": "e005", "semantic_turn_end": True, "response_required": True},
    ]
    assert ordinary_event_ids(stages) == {"e001"}


def test_boundary_errors_rejects_invalid_aligned_event() -> None:
    event = {
        "mfa_status": "aligned",
        "first_word_start_sec": 0.5,
        "last_word_end_sec": 1.5,
        "source_duration_s": 1.0,
    }
    assert boundary_errors(event) == ["last_word_after_audio"]
