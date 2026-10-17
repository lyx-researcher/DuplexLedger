#!/usr/bin/env python3
from __future__ import annotations

import tempfile
import traceback
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tests.test_input_clock_and_esr import (
    test_native_input_clock_uses_first_frame_and_markers,
    test_ordinary_turn_esr_excludes_invalid_realtime_input,
    test_scheduler_prepares_mfa_word_boundaries,
)
from tests.test_mock_adapter import (
    test_codec_packets_are_not_speech,
    test_interruption_requires_active_speech,
    test_silent_model_records_response_failure,
)
from tests.test_new_full_duplex_adapters import (
    test_lychee_worker_command_uses_official_realtime_endpoint,
    test_minicpmo_worker_command_freezes_native_clock_and_seed,
    test_new_profiles_satisfy_duplexledger_capability_contract,
    test_personaplex_worker_command_carries_native_voice_prompt,
)
from tests.test_qa_windows import test_qa_window_uses_raw_tts_duration
from tests.test_realtime_stop_tts import (
    test_backchannel_requires_continuous_speech_through_grace,
    test_failed_asr_command_cannot_reuse_stale_transcript,
    test_pre_question_timeout_cancels_future_audio_and_recovers,
    test_stop_tts_discards_scheduled_future_audio,
    test_stop_tts_event_is_applied_in_native_time_order,
    test_uncancelable_answer_timeout_fails_instead_of_polluting_next_question,
)
from tests.test_scoring import (
    test_aggregate_reports_denominators_and_deterministic_ci,
    test_asr_failure_marks_primary_memory_score_incomplete,
    test_interruption_threshold_comes_from_metrics_config,
    test_non_adaptive_scenarios_do_not_receive_default_rir_rcr,
    test_pause_tolerance_uses_speech_overlap_duration,
)
from tests.test_scheduler import (
    test_all_scenario_state_machines_run,
    test_normal_interruption_is_realized,
    test_session_timeout_writes_failure_artifact,
    test_server_crash_writes_failure_artifacts,
    test_silent_model_cannot_escape_challenge,
)
from tests.test_vad import (
    test_energy_vad_detects_tone_between_silence,
    test_energy_vad_ignores_continuous_zero_packets,
    test_streaming_vad_tracks_speech_and_silence,
)


def main() -> int:
    plain_tests = [
        test_energy_vad_ignores_continuous_zero_packets,
        test_energy_vad_detects_tone_between_silence,
        test_streaming_vad_tracks_speech_and_silence,
        test_codec_packets_are_not_speech,
        test_interruption_requires_active_speech,
        test_silent_model_records_response_failure,
        test_scheduler_prepares_mfa_word_boundaries,
        test_ordinary_turn_esr_excludes_invalid_realtime_input,
        test_interruption_threshold_comes_from_metrics_config,
        test_non_adaptive_scenarios_do_not_receive_default_rir_rcr,
        test_pause_tolerance_uses_speech_overlap_duration,
        test_asr_failure_marks_primary_memory_score_incomplete,
        test_aggregate_reports_denominators_and_deterministic_ci,
        test_new_profiles_satisfy_duplexledger_capability_contract,
    ]
    temporary_tests = [
        test_normal_interruption_is_realized,
        test_silent_model_cannot_escape_challenge,
        test_all_scenario_state_machines_run,
        test_server_crash_writes_failure_artifacts,
        test_session_timeout_writes_failure_artifact,
        test_qa_window_uses_raw_tts_duration,
        test_stop_tts_discards_scheduled_future_audio,
        test_stop_tts_event_is_applied_in_native_time_order,
        test_pre_question_timeout_cancels_future_audio_and_recovers,
        test_native_input_clock_uses_first_frame_and_markers,
        test_backchannel_requires_continuous_speech_through_grace,
        test_uncancelable_answer_timeout_fails_instead_of_polluting_next_question,
        test_failed_asr_command_cannot_reuse_stale_transcript,
        test_personaplex_worker_command_carries_native_voice_prompt,
        test_minicpmo_worker_command_freezes_native_clock_and_seed,
        test_lychee_worker_command_uses_official_realtime_endpoint,
    ]
    failures = []
    for test in plain_tests:
        try:
            test()
            print(f"PASS {test.__name__}")
        except Exception:
            failures.append(test.__name__)
            traceback.print_exc()
    for test in temporary_tests:
        try:
            with tempfile.TemporaryDirectory(prefix="duplexledger_test_") as directory:
                test(Path(directory))
            print(f"PASS {test.__name__}")
        except Exception:
            failures.append(test.__name__)
            traceback.print_exc()
    print(f"tests={len(plain_tests) + len(temporary_tests)} failures={len(failures)}")
    if failures:
        print("failed=" + ",".join(failures))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
