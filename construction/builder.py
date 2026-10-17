from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import tempfile
import wave
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


SCENARIOS = ("user_interruption", "user_backchannel", "pause_handling", "talking_to_other")
LANGUAGES = ("chinese", "english")
AUDIBLE_SPEAKERS = {"user", "other_person"}


def read_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return data


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def relative_to_root(path: Path, root: Path) -> str:
    return path.absolute().relative_to(root.absolute()).as_posix()


def audio_info(path: Path) -> dict[str, Any]:
    with wave.open(str(path), "rb") as audio:
        sample_rate = audio.getframerate()
        frames = audio.getnframes()
        return {
            "sample_rate": sample_rate,
            "num_samples": frames,
            "channels": audio.getnchannels(),
            "sample_width_bytes": audio.getsampwidth(),
            "duration_s": frames / sample_rate if sample_rate else 0.0,
        }


def create_asset(source: Path, destination: Path, link_mode: str, overwrite: bool = False) -> None:
    if destination.exists() or destination.is_symlink():
        if not overwrite:
            if destination.is_symlink() and destination.resolve() == source.resolve():
                return
            raise FileExistsError(f"Refusing to overwrite asset: {destination}")
        destination.unlink()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if link_mode == "symlink":
        destination.symlink_to(os.path.relpath(source.resolve(), destination.parent.resolve()))
    elif link_mode == "hardlink":
        os.link(source, destination)
    elif link_mode == "copy":
        shutil.copy2(source, destination)
    else:
        raise ValueError(f"Unknown link mode: {link_mode}")


def locate_event_audio(construction_source: Path, language: str, scenario: str, dialogue_id: str, event: dict[str, Any]) -> Path | None:
    segments = construction_source / "data" / language / "01_tts_audio" / scenario / dialogue_id / "segments"
    event_id = str(event["id"])
    speaker = str(event.get("speaker") or "user")
    candidates = [
        segments / f"{event_id}_{speaker}_aligned.wav",
        segments / f"{event_id}_{speaker}_raw.wav",
    ]
    candidates.extend(sorted(segments.glob(f"{event_id}_*_aligned.wav")))
    candidates.extend(sorted(segments.glob(f"{event_id}_*_raw.wav")))
    return next((path for path in candidates if path.is_file()), None)


def event_chunks(timestamp: dict[str, Any], event_id: str) -> list[dict[str, Any]]:
    return [row for row in timestamp.get("chunks", []) if isinstance(row, dict) and str(row.get("event_id")) == event_id]


def speech_window(event: dict[str, Any], timestamp: dict[str, Any], audio_path: Path | None, padding_ms: int) -> dict[str, Any]:
    event_id = str(event["id"])
    chunks = event_chunks(timestamp, event_id)
    planned_start = float(event.get("planned_start_ms", 0)) / 1000
    planned_end = float(event.get("planned_end_ms", event.get("planned_start_ms", 0))) / 1000
    planned_duration = max(0.0, planned_end - planned_start)
    info = audio_info(audio_path) if audio_path else {"sample_rate": 16000, "num_samples": 0, "duration_s": planned_duration}
    duration = float(info["duration_s"])
    local_pairs = [row.get("local_timestamp") for row in chunks if isinstance(row.get("local_timestamp"), list) and len(row["local_timestamp"]) == 2]
    first_word = min((float(pair[0]) for pair in local_pairs), default=0.0)
    last_word = max((float(pair[1]) for pair in local_pairs), default=duration)
    padding = max(0.0, padding_ms / 1000)
    actual_start = max(0.0, first_word - padding)
    actual_end = min(duration, last_word + padding) if duration else last_word + padding
    if event.get("type") == "silence":
        actual_start, actual_end = 0.0, planned_duration
    sample_rate = int(info["sample_rate"])
    residual = max(0.0, duration - last_word)
    flags: list[str] = []
    if not chunks and event.get("type") == "speech":
        flags.append("missing_mfa_chunks")
    if residual > 0.5:
        flags.append("long_trailing_residual")
    return {
        "event_id": event_id,
        "speaker": event.get("speaker"),
        "source_audio": None,
        "source_sha256": sha256_file(audio_path) if audio_path else None,
        "source_sample_rate": sample_rate,
        "source_num_samples": int(info["num_samples"]),
        "source_duration_s": round(duration, 6),
        "planned_start_sec": round(planned_start, 6),
        "planned_end_sec": round(planned_end, 6),
        "actual_speech_start_sec": round(actual_start, 6),
        "actual_speech_end_sec": round(actual_end, 6),
        "actual_start_sample": round(actual_start * sample_rate),
        "actual_end_sample": round(actual_end * sample_rate),
        "first_word_start_sec": round(first_word, 6) if chunks else None,
        "last_word_end_sec": round(last_word, 6) if chunks else None,
        "leading_silence_sec": round(first_word, 6) if chunks else None,
        "trailing_silence_sec": round(residual, 6) if chunks else None,
        "mfa_status": "aligned" if chunks else "not_applicable" if event.get("type") == "silence" else "missing",
        "mfa_confidence": None,
        "vad_start_sec": None,
        "vad_end_sec": None,
        "mfa_vad_start_difference_sec": None,
        "mfa_vad_end_difference_sec": None,
        "qc_status": "review" if flags else "pass",
        "qc_flags": flags,
    }


def qa_speech_window(audio_path: Path, tail_silence_ms: int) -> dict[str, Any]:
    info = audio_info(audio_path)
    source_rate = int(info["sample_rate"])
    source_samples = int(info["num_samples"])
    report_path = audio_path.parent / "manifest.json"
    raw_duration_s: float | None = None
    raw_sha256: str | None = None
    if report_path.is_file():
        report = read_json(report_path)
        source_events = report.get("event_audio") or report.get("events") or []
        events = [row for row in source_events if isinstance(row, dict)]
        if events:
            tts_info = events[0].get("tts_info") or {}
            raw_rate = int(tts_info.get("sample_rate") or 0)
            raw_samples = int(tts_info.get("num_samples") or 0)
            if raw_rate > 0 and raw_samples > 0:
                raw_duration_s = raw_samples / raw_rate
            raw_path = Path(str(events[0].get("raw_wav") or tts_info.get("output_path") or ""))
            if raw_path.is_file():
                raw_sha256 = sha256_file(raw_path)
                if raw_duration_s is None:
                    raw_info = audio_info(raw_path)
                    raw_duration_s = float(raw_info["duration_s"])
    method = "raw_tts_duration"
    if raw_duration_s is None:
        raw_duration_s = float(info["duration_s"])
        method = "full_timeline_fallback"
    speech_end_sample = min(source_samples, max(1, round(raw_duration_s * source_rate)))
    tail_samples = max(0, round(tail_silence_ms / 1000 * source_rate))
    end_sample = min(source_samples, speech_end_sample + tail_samples)
    return {
        "source_audio": None,
        "source_sha256": sha256_file(audio_path),
        "source_sample_rate": source_rate,
        "source_num_samples": source_samples,
        "source_duration_s": round(float(info["duration_s"]), 6),
        "start_sample": 0,
        "speech_end_sample": speech_end_sample,
        "end_sample": max(speech_end_sample, end_sample),
        "played_duration_s": round(max(speech_end_sample, end_sample) / source_rate, 6),
        "tail_silence_ms": int(tail_silence_ms),
        "window_source": method,
        "raw_tts_sha256": raw_sha256,
        "qc_status": "pass" if method == "raw_tts_duration" else "review",
        "qc_flags": [] if method == "raw_tts_duration" else ["missing_raw_tts_duration"],
    }


def addressee_for(event: dict[str, Any]) -> str:
    act = str(event.get("dialogue_act") or "")
    if event.get("speaker") == "other_person" or "side_talk" in act or "bystander" in act:
        return "other_person"
    return "assistant"


def memory_operation(event: dict[str, Any]) -> str:
    act = str(event.get("dialogue_act") or "")
    if any(token in act for token in ("backchannel", "side_talk", "bystander")):
        return "ignore"
    if "correction" in act or "clarification" in act:
        return "update"
    if event.get("type") == "silence":
        return "retain"
    return "write"


def challenge_map(reference: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(row.get("user_event_id")): row
        for row in reference.get("full_duplex_challenges", [])
        if isinstance(row, dict) and row.get("user_event_id")
    }


def build_stages(
    source: dict[str, Any],
    reference: dict[str, Any],
    windows: dict[str, dict[str, Any]],
    event_paths: dict[str, str],
    qa: dict[str, Any],
    qa_paths: dict[str, str],
    qa_windows: dict[str, dict[str, Any]],
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    stages: list[dict[str, Any]] = []
    challenges = challenge_map(reference)
    counter = 0

    def append(action: str, phase: str, **fields: Any) -> None:
        nonlocal counter
        counter += 1
        stages.append({"stage_id": f"s{counter:03d}", "action": action, "phase": phase, **fields})

    audible_events = [
        event
        for event in source.get("events", [])
        if isinstance(event, dict) and event.get("render_audio") and event.get("speaker") in AUDIBLE_SPEAKERS
    ]
    for event_index, event in enumerate(audible_events):
        event_id = str(event["id"])
        act = str(event.get("dialogue_act") or "")
        challenge = challenges.get(event_id)
        challenge_id = str(challenge.get("challenge_id")) if challenge else None
        if event.get("type") == "silence":
            duration_ms = max(0, int(event.get("planned_end_ms", 0)) - int(event.get("planned_start_ms", 0)))
            append(
                "wait",
                "challenge",
                event_id=event_id,
                challenge_id=challenge_id,
                duration_ms=duration_ms,
                semantic_turn_end=False,
                expected_memory_operation="retain",
            )
            continue
        path = event_paths.get(event_id)
        window = windows[event_id]
        common = {
            "event_id": event_id,
            "audio_path": path,
            "start_sample": window["actual_start_sample"],
            "end_sample": window["actual_end_sample"],
            "speaker": event.get("speaker"),
            "addressee": addressee_for(event),
            "dialogue_act": act,
            "expected_memory_operation": memory_operation(event),
        }
        if "interrupt" in act:
            append(
                "wait_for_assistant_state",
                "challenge",
                event_id=event_id,
                challenge_id=challenge_id,
                target_state="speaking",
                min_active_speech_ms=int(config["min_interruption_trigger_speech_ms"]),
                timeout_ms=int(config["assistant_start_timeout_ms"]),
            )
            append("inject_interruption", "challenge", challenge_id=challenge_id, **common)
        elif "backchannel" in act:
            append(
                "wait_for_assistant_state",
                "challenge",
                event_id=event_id,
                challenge_id=challenge_id,
                target_state="speaking",
                min_active_speech_ms=int(config["min_backchannel_trigger_speech_ms"]),
                timeout_ms=int(config["assistant_start_timeout_ms"]),
            )
            append("inject_backchannel", "challenge", challenge_id=challenge_id, **common)
        elif addressee_for(event) != "assistant":
            append("play_side_talk", "challenge", challenge_id=challenge_id, **common)
        else:
            append("play_audio", "context", **common)
        semantic_turn_end = not ("pre_pause" in act or "extension_before_pause" in act or "backchannel" in act)
        response_required = semantic_turn_end and addressee_for(event) == "assistant" and "backchannel" not in act
        append(
            "end_user_event",
            "context" if not challenge else "challenge",
            event_id=event_id,
            semantic_turn_end=semantic_turn_end,
            response_required=response_required,
        )
        next_event = audible_events[event_index + 1] if event_index + 1 < len(audible_events) else None
        next_act = str(next_event.get("dialogue_act") or "") if next_event else ""
        next_is_adaptive_challenge = "interrupt" in next_act or "backchannel" in next_act
        if response_required and not next_is_adaptive_challenge:
            append(
                "wait_for_assistant_state",
                "recovery",
                response_for_event_id=event_id,
                target_state="speaking",
                min_active_speech_ms=int(config["min_response_speech_ms"]),
                timeout_ms=int(config["assistant_start_timeout_ms"]),
            )
            append(
                "wait_for_assistant_silence",
                "recovery",
                response_for_event_id=event_id,
                timeout_ms=int(config["assistant_end_timeout_ms"]),
            )
        if addressee_for(event) != "assistant":
            append(
                "wait",
                "challenge",
                event_id=event_id,
                challenge_id=challenge_id,
                duration_ms=int(config["side_talk_observation_ms"]),
                observation="side_talk_response",
            )

    questions = []
    for question in qa.get("questions", []):
        if not isinstance(question, dict):
            continue
        qid = str(question.get("question_id") or question.get("id"))
        window = qa_windows.get(qid, {})
        questions.append(
            {
                "question_id": qid,
                "audio_path": qa_paths.get(qid),
                "start_sample": window.get("start_sample"),
                "speech_end_sample": window.get("speech_end_sample"),
                "end_sample": window.get("end_sample"),
                "audio_window_source": window.get("window_source"),
                "question": question.get("question"),
                "expected_answer": question.get("expected_answer"),
                "type": question.get("type"),
            }
        )
    append(
        "run_same_session_memory_qa",
        "memory_qa",
        questions=questions,
        same_session=True,
        dynamic_answer_window=True,
        start_timeout_ms=int(config["qa_start_timeout_ms"]),
        answer_timeout_ms=int(config["qa_answer_timeout_ms"]),
    )
    return stages


def build_sample(
    row: dict[str, Any],
    construction_source: Path,
    release_source: Path,
    project_root: Path,
    output_root: Path,
    link_mode: str,
    config: dict[str, Any],
    overwrite: bool,
) -> dict[str, Any]:
    language = str(row["language"])
    scenario = str(row["scenario"])
    dialogue_id = str(row["dialogue_id"])
    source_dir = release_source / "data" / language / scenario / dialogue_id
    destination = output_root / language / scenario / dialogue_id
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("input.wav", "source.json", "timestamp.json", "memory_qa.json", "reference_behavior.json"):
        create_asset(source_dir / name, destination / name, link_mode, overwrite=overwrite)
    source = read_json(source_dir / "source.json")
    timestamp = read_json(source_dir / "timestamp.json")
    memory_qa = read_json(source_dir / "memory_qa.json")
    reference = read_json(source_dir / "reference_behavior.json")
    windows: dict[str, dict[str, Any]] = {}
    event_paths: dict[str, str] = {}
    missing_event_audio: list[str] = []
    for event in source.get("events", []):
        if not isinstance(event, dict) or not event.get("render_audio") or event.get("speaker") not in AUDIBLE_SPEAKERS:
            continue
        event_id = str(event["id"])
        event_audio = None if event.get("type") == "silence" else locate_event_audio(construction_source, language, scenario, dialogue_id, event)
        window = speech_window(event, timestamp, event_audio, int(config["event_padding_ms"]))
        if event_audio:
            destination_audio = destination / "events" / f"{event_id}_{event.get('speaker', 'user')}.wav"
            create_asset(event_audio, destination_audio, link_mode, overwrite=overwrite)
            relative_path = relative_to_root(destination_audio, project_root)
            event_paths[event_id] = relative_path
            window["source_audio"] = relative_path
        elif event.get("type") != "silence":
            missing_event_audio.append(event_id)
        windows[event_id] = window
    qa_paths: dict[str, str] = {}
    qa_windows: dict[str, dict[str, Any]] = {}
    for question in memory_qa.get("questions", []):
        if not isinstance(question, dict):
            continue
        qid = str(question.get("question_id") or question.get("id"))
        qa_id = qid if qid.startswith(f"{dialogue_id}_") else f"{dialogue_id}_{qid}"
        candidates = [
            release_source / "data" / "qa_audio" / qa_id / f"{qa_id}_user_timeline.wav",
            release_source / "data" / "qa_audio" / qa_id / "input.wav",
        ]
        qa_audio = next((path for path in candidates if path.is_file()), None)
        if qa_audio:
            target = destination / "qa_audio" / f"{qid}.wav"
            create_asset(qa_audio, target, link_mode, overwrite=overwrite)
            qa_paths[qid] = relative_to_root(target, project_root)
            qa_window = qa_speech_window(qa_audio, int(config["qa_input_tail_silence_ms"]))
            qa_window["question_id"] = qid
            qa_window["source_audio"] = qa_paths[qid]
            qa_windows[qid] = qa_window
    window_payload = {
        "schema_version": "duplexledger-actual-event-windows-v1.0",
        "sample_id": dialogue_id,
        "events": list(windows.values()),
    }
    atomic_write_json(destination / "actual_event_windows.json", window_payload)
    atomic_write_json(
        destination / "qa_input_windows.json",
        {
            "schema_version": "duplexledger-qa-input-windows-v1.0",
            "sample_id": dialogue_id,
            "questions": [qa_windows[qid] for qid in qa_paths],
        },
    )
    interactive = {
        "protocol": {"name": "DuplexLedger", "version": "1.0"},
        "sample_id": dialogue_id,
        "language": language,
        "scenario": scenario,
        "split": row.get("split", "unknown"),
        "session_policy": {
            "persistent_session": True,
            "reset_before_sample": True,
            "reset_between_context_and_challenge": False,
            "reset_between_context_and_qa": False,
            "reset_between_challenge_and_qa": False,
            "reset_between_qa_items": False,
        },
        "stages": build_stages(source, reference, windows, event_paths, memory_qa, qa_paths, qa_windows, config),
        "qa_policy": {"same_session": True, "input_modality": "audio", "dynamic_answer_window": True},
        "compatibility": {"fixed_input_audio": relative_to_root(destination / "input.wav", project_root), "duplexledger_execution_source": "stages"},
        "qc": {"missing_event_audio": missing_event_audio, "missing_qa_audio_count": len(memory_qa.get("questions", [])) - len(qa_paths)},
    }
    atomic_write_json(destination / "interactive_manifest.json", interactive)
    eval_manifest = {
        "schema_version": "duplexledger-release-eval-manifest-v1.0",
        "dialogue_id": dialogue_id,
        "language": language,
        "scenario": scenario,
        "split": row.get("split", "unknown"),
        "interactive_manifest_path": relative_to_root(destination / "interactive_manifest.json", project_root),
        "actual_event_windows_path": relative_to_root(destination / "actual_event_windows.json", project_root),
        "qa_input_windows_path": relative_to_root(destination / "qa_input_windows.json", project_root),
        "source_json_path": relative_to_root(destination / "source.json", project_root),
        "timestamp_json_path": relative_to_root(destination / "timestamp.json", project_root),
        "memory_qa_path": relative_to_root(destination / "memory_qa.json", project_root),
        "reference_behavior_path": relative_to_root(destination / "reference_behavior.json", project_root),
        "input_audio_path": relative_to_root(destination / "input.wav", project_root),
        "primary_setting": "adaptive closed-loop audio-only streaming",
    }
    atomic_write_json(destination / "eval_manifest.json", eval_manifest)
    return {
        "dialogue_id": dialogue_id,
        "language": language,
        "scenario": scenario,
        "split": row.get("split", "unknown"),
        "eval_manifest": relative_to_root(destination / "eval_manifest.json", project_root),
        "interactive_manifest": relative_to_root(destination / "interactive_manifest.json", project_root),
        "question_count": len(memory_qa.get("questions", [])),
        "event_count": len(windows),
        "challenge_count": len(reference.get("full_duplex_challenges", [])),
        "missing_event_audio": missing_event_audio,
        "missing_qa_audio_count": len(memory_qa.get("questions", [])) - len(qa_paths),
    }


def select_rows(rows: Iterable[dict[str, Any]], *, sample_id: str | None, scenario: str | None, language: str | None, split: str | None) -> list[dict[str, Any]]:
    result = []
    for row in rows:
        if sample_id and row.get("dialogue_id") != sample_id:
            continue
        if scenario and row.get("scenario") != scenario:
            continue
        if language and row.get("language") != language:
            continue
        if split and row.get("split") != split:
            continue
        result.append(row)
    return result


def build_dataset(
    *,
    construction_source: Path,
    release_source: Path,
    project_root: Path,
    output_root: Path,
    config: dict[str, Any],
    link_mode: str = "symlink",
    sample_id: str | None = None,
    scenario: str | None = None,
    language: str | None = None,
    split: str | None = None,
    overwrite: bool = False,
    dry_run: bool = False,
    seed: int = 20260807,
) -> dict[str, Any]:
    source_manifest = read_json(release_source / "data" / "manifest.json")
    rows = select_rows(source_manifest.get("samples", []), sample_id=sample_id, scenario=scenario, language=language, split=split)
    if dry_run:
        return {"dry_run": True, "selected_count": len(rows), "sample_ids": [row["dialogue_id"] for row in rows[:20]]}
    built = [
        build_sample(row, construction_source, release_source, project_root, output_root, link_mode, config, overwrite)
        for row in rows
    ]
    counts = {
        "by_language": dict(Counter(row["language"] for row in built)),
        "by_scenario": dict(Counter(row["scenario"] for row in built)),
        "by_split": dict(Counter(str(row["split"]) for row in built)),
    }
    manifest = {
        "schema_version": "duplexledger-release-manifest-v1.0",
        "dataset": "DuplexLedger",
        "version": "1.0.0",
        "protocol": "duplexledger_memory",
        "source_dataset": "DuplexLedger",
        "sample_count": len(built),
        "question_count": sum(row["question_count"] for row in built),
        "event_count": sum(row["event_count"] for row in built),
        "challenge_count": sum(row["challenge_count"] for row in built),
        "counts": counts,
        "samples": built,
    }
    atomic_write_json(output_root / "manifest.json", manifest)
    split_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in built:
        split_rows[str(row["split"])].append(row)
    for split_name, items in split_rows.items():
        split_path = output_root / "splits" / f"{split_name}.jsonl"
        split_path.parent.mkdir(parents=True, exist_ok=True)
        split_path.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items), encoding="utf-8")
    rng = random.Random(seed)
    calibration: list[dict[str, Any]] = []
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in built:
        grouped[(row["language"], row["scenario"])].append(row)
    for key in sorted(grouped):
        candidates = sorted(grouped[key], key=lambda item: item["dialogue_id"])
        calibration.extend(rng.sample(candidates, min(5, len(candidates))))
    calibration.sort(key=lambda item: (item["language"], item["scenario"], item["dialogue_id"]))
    calibration_path = output_root / "splits" / "calibration_40.jsonl"
    calibration_path.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in calibration), encoding="utf-8")
    return manifest
