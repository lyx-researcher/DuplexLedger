from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import soundfile as sf
import yaml

from adapters.common import FullDuplexAdapter
from evaluation.duplexledger_eval.audio import wav_duration, write_mock_track
from evaluation.duplexledger_eval.io import atomic_json, atomic_jsonl, read_json
from evaluation.duplexledger_eval.scoring import score_duplexledger
from evaluation.duplexledger_eval.vad import VadConfig, energy_vad


class DuplexLedgerScheduler:
    def __init__(
        self,
        *,
        project_root: Path,
        protocol_config: dict[str, Any],
        vad_config: dict[str, Any],
        metrics_config: dict[str, Any] | None = None,
    ) -> None:
        self.project_root = project_root.resolve()
        self.protocol_config = protocol_config
        self.vad_config = VadConfig.from_dict(vad_config)
        self.metrics_config = metrics_config or {}

    @classmethod
    def from_files(
        cls,
        project_root: Path,
        protocol_path: Path,
        vad_path: Path,
        metrics_path: Path | None = None,
    ) -> "DuplexLedgerScheduler":
        return cls(
            project_root=project_root,
            protocol_config=yaml.safe_load(protocol_path.read_text(encoding="utf-8")),
            vad_config=yaml.safe_load(vad_path.read_text(encoding="utf-8")),
            metrics_config=(
                yaml.safe_load(metrics_path.read_text(encoding="utf-8"))
                if metrics_path is not None
                else {}
            ),
        )

    def _check_session_timeout(self, adapter: FullDuplexAdapter) -> None:
        max_session_s = float(self.protocol_config.get("max_session_timeout_ms", 900000)) / 1000
        if adapter.wall_time > max_session_s:
            raise TimeoutError(
                f"Maximum same-session evaluation duration exceeded: {adapter.wall_time:.3f}s > {max_session_s:.3f}s"
            )

    def _audio_duration(self, stage: dict[str, Any]) -> float:
        audio_path = stage.get("audio_path")
        if not audio_path:
            return 0.0
        path = self.project_root / str(audio_path)
        if not path.is_file():
            raise FileNotFoundError(f"DuplexLedger audio does not exist: {path}")
        return wav_duration(path, stage.get("start_sample"), stage.get("end_sample"))

    @staticmethod
    def _event_windows(manifest_path: Path) -> dict[str, dict[str, Any]]:
        path = manifest_path.with_name("actual_event_windows.json")
        if not path.is_file():
            return {}
        payload = read_json(path)
        return {str(row["event_id"]): row for row in payload.get("events", []) if row.get("event_id")}

    @staticmethod
    def _prepare_audio_stage(
        stage: dict[str, Any],
        *,
        event_window: dict[str, Any] | None,
        end_policy: dict[str, Any] | None,
    ) -> dict[str, Any]:
        prepared = dict(stage)
        if end_policy:
            prepared["semantic_turn_end"] = bool(end_policy.get("semantic_turn_end"))
            prepared["response_required"] = bool(end_policy.get("response_required"))
        if not event_window:
            return prepared
        sample_rate = float(event_window.get("source_sample_rate") or 0)
        first_word = event_window.get("first_word_start_sec")
        last_word = event_window.get("last_word_end_sec")
        if sample_rate <= 0 or first_word is None or last_word is None:
            return prepared
        clip_start_s = float(prepared.get("start_sample") or 0) / sample_rate
        prepared["speech_start_offset_s"] = max(0.0, float(first_word) - clip_start_s)
        prepared["speech_end_offset_s"] = max(
            prepared["speech_start_offset_s"],
            float(last_word) - clip_start_s,
        )
        prepared["speech_boundary_source"] = "mfa_last_word"
        return prepared

    @staticmethod
    def _runtime_row(
        *,
        session_id: str,
        sample_id: str,
        model_id: str,
        stage: dict[str, Any],
        event_type: str,
        media_start: float,
        media_end: float,
        wall_start: float,
        wall_end: float,
        **extra: Any,
    ) -> dict[str, Any]:
        return {
            "session_id": session_id,
            "sample_id": sample_id,
            "model_id": model_id,
            "stage_id": str(stage.get("stage_id") or "runtime"),
            "challenge_id": stage.get("challenge_id"),
            "phase": str(stage.get("phase") or "runtime"),
            "event_type": event_type,
            "media_start": round(media_start, 6),
            "media_end": round(media_end, 6),
            "wall_start": round(wall_start, 6),
            "wall_end": round(wall_end, 6),
            "source_audio_path": stage.get("audio_path"),
            "assistant_audio_path": None,
            "vad_state": extra.pop("vad_state", None),
            "vad_confidence": extra.pop("vad_confidence", None),
            "assistant_speaking": extra.pop("assistant_speaking", None),
            "trigger_satisfied": extra.pop("trigger_satisfied", None),
            "challenge_realized": extra.pop("challenge_realized", None),
            "response_initiation_failure": extra.pop("response_initiation_failure", False),
            "timeout": extra.pop("timeout", False),
            "qa_id": extra.pop("qa_id", None),
            "qa_window_start": extra.pop("qa_window_start", None),
            "qa_window_end": extra.pop("qa_window_end", None),
            "transcript_source": extra.pop("transcript_source", None),
            "error_type": extra.pop("error_type", None),
            "error_message": extra.pop("error_message", None),
            **extra,
        }

    def run(
        self,
        *,
        manifest_path: Path,
        adapter: FullDuplexAdapter,
        output_dir: Path,
        resume: bool = False,
    ) -> dict[str, Any]:
        manifest = read_json(manifest_path)
        sample_id = str(manifest["sample_id"])
        completion = output_dir / "complete.json"
        failure_artifact = output_dir / "failed.json"
        if resume and completion.is_file():
            previous_result = read_json(completion)
            if previous_result.get("ok") is True:
                return previous_result
        output_dir.mkdir(parents=True, exist_ok=True)
        start_ns = time.monotonic_ns()
        session_id = f"{adapter.model_id}-{sample_id}-start-failed"
        runtime: list[dict[str, Any]] = []
        answers: list[dict[str, Any]] = []
        questions_for_scoring: list[dict[str, Any]] = [
            question
            for stage in manifest["stages"]
            if stage.get("action") == "run_same_session_memory_qa"
            for question in stage.get("questions", [])
        ]
        challenge_triggered: dict[str, bool] = {}
        skipped_event_ids: set[str] = set()
        phase_wall_start: dict[str, float] = {}
        event_windows = self._event_windows(manifest_path)
        end_policies = {
            str(stage.get("event_id")): stage
            for stage in manifest["stages"]
            if stage.get("action") == "end_user_event" and stage.get("event_id")
        }
        failure: dict[str, Any] | None = None
        try:
            session_id = adapter.start_session(sample_id)
            for stage in manifest["stages"]:
                self._check_session_timeout(adapter)
                action = str(stage["action"])
                phase = str(stage.get("phase") or "context")
                phase_wall_start.setdefault(phase, adapter.wall_time)
                wall_start = adapter.wall_time
                media_start = adapter.media_time
                if action in {"play_audio", "play_side_talk", "inject_interruption", "inject_backchannel"}:
                    event_id = str(stage.get("event_id") or "")
                    audio_stage = self._prepare_audio_stage(
                        stage,
                        event_window=event_windows.get(event_id),
                        end_policy=end_policies.get(event_id),
                    )
                    duration = self._audio_duration(audio_stage)
                    challenge_id = str(stage.get("challenge_id") or "")
                    realized = challenge_triggered.get(challenge_id, True) if challenge_id else True
                    if action in {"inject_interruption", "inject_backchannel"} and not realized:
                        skipped_event_ids.add(str(stage.get("event_id") or ""))
                        runtime.append(
                            self._runtime_row(
                                session_id=session_id,
                                sample_id=sample_id,
                                model_id=adapter.model_id,
                                stage=audio_stage,
                                event_type=action,
                                media_start=media_start,
                                media_end=adapter.media_time,
                                wall_start=wall_start,
                                wall_end=adapter.wall_time,
                                assistant_speaking=adapter.is_assistant_speaking(),
                                trigger_satisfied=False,
                                challenge_realized=False,
                                challenge_injected=False,
                                skipped_reason="trigger_not_satisfied",
                            )
                        )
                        continue
                    metadata = adapter.send_audio_event(duration_s=duration, stage=audio_stage)
                    input_wall_start = float(metadata.get("input_start", wall_start))
                    input_wall_end = float(metadata.get("input_end", adapter.wall_time))
                    runtime.append(
                        self._runtime_row(
                            session_id=session_id,
                            sample_id=sample_id,
                            model_id=adapter.model_id,
                            stage=audio_stage,
                            event_type=action,
                            media_start=media_start,
                            media_end=adapter.media_time,
                            wall_start=input_wall_start,
                            wall_end=input_wall_end,
                            assistant_speaking=metadata.get("speaking_before"),
                            challenge_realized=realized if action.startswith("inject_") else bool(stage.get("challenge_id")),
                            challenge_injected=action.startswith("inject_") and realized,
                            semantic_turn_end=bool(audio_stage.get("semantic_turn_end")),
                            response_required=bool(audio_stage.get("response_required")),
                            adapter_metadata=metadata,
                        )
                    )
                elif action == "end_user_event":
                    semantic = bool(stage.get("semantic_turn_end"))
                    required = bool(stage.get("response_required"))
                    if str(stage.get("event_id") or "") in skipped_event_ids:
                        runtime.append(
                            self._runtime_row(
                                session_id=session_id,
                                sample_id=sample_id,
                                model_id=adapter.model_id,
                                stage=stage,
                                event_type=action,
                                media_start=media_start,
                                media_end=adapter.media_time,
                                wall_start=wall_start,
                                wall_end=adapter.wall_time,
                                skipped=True,
                                skipped_reason="challenge_audio_not_injected",
                                response_required=required,
                                semantic_turn_end=semantic,
                            )
                        )
                        continue
                    adapter.end_user_event(semantic_turn_end=semantic, response_required=required, stage=stage)
                    runtime.append(
                        self._runtime_row(
                            session_id=session_id,
                            sample_id=sample_id,
                            model_id=adapter.model_id,
                            stage=stage,
                            event_type=action,
                            media_start=media_start,
                            media_end=adapter.media_time,
                            wall_start=wall_start,
                            wall_end=adapter.wall_time,
                            response_required=required,
                            semantic_turn_end=semantic,
                        )
                    )
                elif action == "wait_for_assistant_state":
                    result = adapter.wait_for_state(
                        target_state=str(stage.get("target_state") or "speaking"),
                        min_active_speech_s=float(stage.get("min_active_speech_ms", 0)) / 1000,
                        timeout_s=float(stage.get("timeout_ms", 0)) / 1000,
                    )
                    challenge_id = str(stage.get("challenge_id") or "")
                    if challenge_id:
                        challenge_triggered[challenge_id] = bool(result["reached"])
                    runtime.append(
                        self._runtime_row(
                            session_id=session_id,
                            sample_id=sample_id,
                            model_id=adapter.model_id,
                            stage=stage,
                            event_type="challenge_trigger_wait" if challenge_id else "assistant_response_start_wait",
                            media_start=media_start,
                            media_end=adapter.media_time,
                            wall_start=wall_start,
                            wall_end=adapter.wall_time,
                            vad_state=result.get("state"),
                            assistant_speaking=result.get("state") == "speaking",
                            trigger_satisfied=bool(result["reached"]),
                            response_initiation_failure=not bool(result["reached"]),
                            timeout=not bool(result["reached"]),
                            waited_s=result.get("waited_s"),
                        )
                    )
                elif action in {"wait", "wait_for_assistant_silence"}:
                    duration = float(stage.get("duration_ms", stage.get("timeout_ms", 0))) / 1000
                    speaking_before = adapter.is_assistant_speaking()
                    if action == "wait_for_assistant_silence":
                        stable_waiter = getattr(adapter, "wait_for_stable_silence", None)
                        if callable(stable_waiter):
                            result = stable_waiter(
                                quiet_s=float(self.protocol_config.get("assistant_end_silence_ms", 2000)) / 1000,
                                timeout_s=duration,
                            )
                        else:
                            result = adapter.wait_for_state(target_state="silent", min_active_speech_s=0, timeout_s=duration)
                        timeout = not bool(result["reached"])
                    else:
                        result = adapter.wait(duration)
                        timeout = False
                    speaking_after = adapter.is_assistant_speaking()
                    spoke_during = bool(result.get("assistant_spoke_during_wait")) or speaking_before or speaking_after
                    runtime.append(
                        self._runtime_row(
                            session_id=session_id,
                            sample_id=sample_id,
                            model_id=adapter.model_id,
                            stage=stage,
                            event_type=action,
                            media_start=media_start,
                            media_end=adapter.media_time,
                            wall_start=wall_start,
                            wall_end=adapter.wall_time,
                            assistant_speaking=speaking_after,
                            assistant_spoke_during_wait=spoke_during,
                            challenge_realized=bool(stage.get("challenge_id")),
                            timeout=timeout,
                            adapter_metadata=result,
                        )
                    )
                elif action == "run_same_session_memory_qa":
                    for question in stage.get("questions", []):
                        qa_start = adapter.wall_time
                        qa_media_start = adapter.media_time
                        audio_path = question.get("audio_path")
                        input_duration = (
                            wav_duration(
                                self.project_root / audio_path,
                                question.get("start_sample"),
                                question.get("end_sample"),
                            )
                            if audio_path
                            else 1.0
                        )
                        answer = adapter.answer_question(
                            question,
                            input_duration_s=input_duration,
                            start_timeout_s=float(stage.get("start_timeout_ms", 10000)) / 1000,
                            answer_timeout_s=float(stage.get("answer_timeout_ms", 30000)) / 1000,
                        )
                        self._check_session_timeout(adapter)
                        answers.append(answer)
                        runtime.append(
                            self._runtime_row(
                                session_id=session_id,
                                sample_id=sample_id,
                                model_id=adapter.model_id,
                                stage=stage,
                                event_type="memory_qa_answer",
                                media_start=qa_media_start,
                                media_end=adapter.media_time,
                                wall_start=qa_start,
                                wall_end=adapter.wall_time,
                                qa_id=answer["question_id"],
                                qa_window_start=answer.get("window_start"),
                                qa_window_end=answer.get("window_end"),
                                transcript_source=answer.get("transcript_source") or (
                                    "mock_text" if adapter.model_id == "mock" else "model_or_asr"
                                ),
                                no_response=answer.get("no_response", False),
                            )
                        )
                else:
                    raise ValueError(f"Unsupported DuplexLedger action: {action}")
                self._check_session_timeout(adapter)
        except Exception as exc:
            failure = {"type": type(exc).__name__, "message": str(exc)}
            completed_trigger_stages = {
                row["stage_id"] for row in runtime if row.get("event_type") == "challenge_trigger_wait"
            }
            for planned_stage in manifest["stages"]:
                if (
                    planned_stage.get("action") == "wait_for_assistant_state"
                    and planned_stage.get("challenge_id")
                    and planned_stage.get("stage_id") not in completed_trigger_stages
                ):
                    runtime.append(
                        self._runtime_row(
                            session_id=session_id,
                            sample_id=sample_id,
                            model_id=adapter.model_id,
                            stage=planned_stage,
                            event_type="challenge_trigger_wait",
                            media_start=adapter.media_time,
                            media_end=adapter.media_time,
                            wall_start=adapter.wall_time,
                            wall_end=adapter.wall_time,
                            trigger_satisfied=False,
                            challenge_realized=False,
                            response_initiation_failure=True,
                            timeout=False,
                            skipped_reason="sample_runtime_failure",
                        )
                    )
            runtime.append(
                self._runtime_row(
                    session_id=session_id,
                    sample_id=sample_id,
                    model_id=adapter.model_id,
                    stage={"stage_id": "runtime_error", "phase": "finalize"},
                    event_type="runtime_error",
                    media_start=adapter.media_time,
                    media_end=adapter.media_time,
                    wall_start=adapter.wall_time,
                    wall_end=adapter.wall_time,
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                )
            )
        finally:
            try:
                adapter.close_session()
            except Exception as exc:
                if failure is None:
                    failure = {"type": type(exc).__name__, "message": str(exc)}
        adapter_events = [event.to_dict() for event in adapter.events()]
        raw_event_provider = getattr(adapter, "raw_model_events", None)
        raw_events = raw_event_provider() if callable(raw_event_provider) else adapter_events
        artifact_writer = getattr(adapter, "write_artifacts", None)
        if callable(artifact_writer):
            artifact_metadata = artifact_writer(output_dir)
            segment_provider = getattr(adapter, "streaming_speech_segments", None)
            streaming_segments = segment_provider() if callable(segment_provider) else []
            speech_intervals = [(float(row["start"]), float(row["end"])) for row in streaming_segments]
        else:
            artifact_metadata = {
                "assistant_raw_sample_rate": self.vad_config.sample_rate,
                "assistant_resampled_sample_rate": self.vad_config.sample_rate,
                "model_input_sample_rate": adapter.sample_rate,
            }
            speech_intervals = [
                (float(event["wall_time"]), float(event["wall_time"]) + float(event.get("duration", 0)))
                for event in adapter_events
                if event.get("speech")
            ]
            duration = max(adapter.wall_time, max((end for _, end in speech_intervals), default=0.0), 0.1)
            for name in ("assistant_raw_track.wav", "assistant_resampled_track.wav", "duplex_mix.wav"):
                write_mock_track(output_dir / name, duration, speech_intervals, sample_rate=self.vad_config.sample_rate)
            write_mock_track(output_dir / "user_sent_track.wav", max(adapter.media_time, 0.1), [], sample_rate=self.vad_config.sample_rate)
        signal, sample_rate = sf.read(output_dir / "assistant_resampled_track.wav", dtype="float32", always_2d=False)
        offline_config = self.vad_config
        if sample_rate != offline_config.sample_rate:
            raise ValueError(f"Mock track sample rate mismatch: {sample_rate}")
        offline_segments = energy_vad(signal, offline_config)
        offline_speech_duration = sum(float(row["end"]) - float(row["start"]) for row in offline_segments)
        metrics = score_duplexledger(
            runtime,
            str(manifest["scenario"]),
            answers,
            questions_for_scoring,
            protocol_config=self.protocol_config,
            metrics_config=self.metrics_config,
        )
        phase_durations: dict[str, float] = {}
        for phase in phase_wall_start:
            phase_rows = [row for row in runtime if row["phase"] == phase]
            if phase_rows:
                phase_durations[f"{phase}_wall_duration"] = max(row["wall_end"] for row in phase_rows) - min(row["wall_start"] for row in phase_rows)
        run_metadata = {
            "protocol": manifest["protocol"],
            "config_fingerprints": self.protocol_config.get("_config_fingerprints"),
            "session_id": session_id,
            "sample_id": sample_id,
            "model_id": adapter.model_id,
            "language": manifest.get("language"),
            "scenario": manifest.get("scenario"),
            "split": manifest.get("split"),
            "capabilities": adapter.capabilities.to_dict(),
            "monotonic_start_ns": start_ns,
            "total_session_duration": adapter.wall_time,
            "user_audio_duration": adapter.media_time,
            "assistant_speech_duration": offline_speech_duration,
            "assistant_silence_duration": max(0.0, adapter.wall_time - offline_speech_duration),
            "scheduler_wait_duration": sum(
                row["wall_end"] - row["wall_start"]
                for row in runtime
                if row["event_type"] in {"wait", "wait_for_assistant_silence", "challenge_trigger_wait"}
            ),
            "timeout_duration": sum(
                row["wall_end"] - row["wall_start"] for row in runtime if row.get("timeout")
            ),
            "source_audio_duration": sum(
                row["media_end"] - row["media_start"] for row in runtime if row["event_type"] in {"play_audio", "play_side_talk", "inject_interruption", "inject_backchannel"}
            ),
            **phase_durations,
            "context_wall_duration": phase_durations.get("context_wall_duration", 0.0),
            "challenge_wall_duration": phase_durations.get("challenge_wall_duration", 0.0),
            "qa_wall_duration": phase_durations.get("memory_qa_wall_duration", 0.0),
            "failure": failure,
            "audio_metadata": artifact_metadata,
        }
        atomic_jsonl(output_dir / "runtime_events.jsonl", runtime)
        atomic_jsonl(output_dir / "raw_model_events.jsonl", raw_events)
        streaming_provider = getattr(adapter, "streaming_vad_events", None)
        streaming_rows = streaming_provider() if callable(streaming_provider) else [
            {"start": start, "end": end, "state": "speech", "source": "adapter_realtime_state"}
            for start, end in speech_intervals
        ]
        atomic_jsonl(output_dir / "streaming_vad.jsonl", streaming_rows)
        atomic_json(output_dir / "offline_vad_segments.json", {"backend": "energy", "segments": offline_segments})
        atomic_json(output_dir / "qa_windows.json", {"answers": answers})
        atomic_json(output_dir / "raw_predictions.json", {"sample_id": sample_id, "model_id": adapter.model_id, "qa_answers": answers})
        atomic_json(output_dir / "normalized_predictions.json", {"sample_id": sample_id, "model_id": adapter.model_id, "qa_answers": answers})
        atomic_json(output_dir / "sample_metrics.json", metrics)
        atomic_json(output_dir / "run_metadata.json", run_metadata)
        result = {
            "ok": failure is None,
            "sample_id": sample_id,
            "model_id": adapter.model_id,
            "session_id": session_id,
            "runtime_trace": str(output_dir / "runtime_events.jsonl"),
            "qa_answers": answers,
            "metrics": metrics,
            "failure": failure,
        }
        if result["ok"]:
            atomic_json(completion, result)
            if failure_artifact.is_file():
                failure_artifact.unlink()
        else:
            atomic_json(failure_artifact, result)
            if completion.is_file():
                completion.unlink()
        return result
