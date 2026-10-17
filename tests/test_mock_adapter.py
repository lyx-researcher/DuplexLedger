from __future__ import annotations

from adapters.mock import MockFullDuplexAdapter


def test_codec_packets_are_not_speech() -> None:
    adapter = MockFullDuplexAdapter("codec_only")
    adapter.start_session("sample")
    adapter.end_user_event(semantic_turn_end=True, response_required=True, stage={})
    result = adapter.wait_for_state(target_state="speaking", min_active_speech_s=0.5, timeout_s=1.0)
    assert result["reached"] is False
    assert any(event.event_type == "codec_packet" for event in adapter.events())
    assert not any(event.speech for event in adapter.events())


def test_interruption_requires_active_speech() -> None:
    adapter = MockFullDuplexAdapter("normal")
    adapter.start_session("sample")
    adapter.end_user_event(semantic_turn_end=True, response_required=True, stage={})
    reached = adapter.wait_for_state(target_state="speaking", min_active_speech_s=0.5, timeout_s=2.0)
    assert reached["reached"] is True
    metadata = adapter.send_audio_event(duration_s=0.2, stage={"action": "inject_interruption"})
    assert metadata["speaking_before"] is True
    assert metadata["interruption_stopped"] is True


def test_silent_model_records_response_failure() -> None:
    adapter = MockFullDuplexAdapter("silent")
    adapter.start_session("sample")
    adapter.end_user_event(semantic_turn_end=True, response_required=True, stage={})
    result = adapter.wait_for_state(target_state="speaking", min_active_speech_s=0.5, timeout_s=1.0)
    assert result == {"reached": False, "state": "timeout", "waited_s": 1.0}
