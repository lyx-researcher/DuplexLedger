from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from construction.builder import read_json, sha256_file


REQUIRED_SAMPLE_FILES = (
    "input.wav",
    "source.json",
    "timestamp.json",
    "memory_qa.json",
    "reference_behavior.json",
    "actual_event_windows.json",
    "qa_input_windows.json",
    "interactive_manifest.json",
    "eval_manifest.json",
)


def _validate_interactive(path: Path, project_root: Path) -> list[str]:
    errors: list[str] = []
    data = read_json(path)
    stages = data.get("stages")
    if not isinstance(stages, list) or not stages:
        return [f"{path}: missing stages"]
    session = data.get("session_policy", {})
    for key in ("reset_between_context_and_qa", "reset_between_challenge_and_qa", "reset_between_qa_items"):
        if session.get(key) is not False:
            errors.append(f"{path}: {key} must be false")
    if not data.get("qa_policy", {}).get("same_session"):
        errors.append(f"{path}: QA must use same session")
    if not data.get("qa_policy", {}).get("dynamic_answer_window"):
        errors.append(f"{path}: QA must use dynamic answer windows")
    stage_ids: set[str] = set()
    for stage in stages:
        stage_id = str(stage.get("stage_id") or "")
        if not stage_id or stage_id in stage_ids:
            errors.append(f"{path}: missing or duplicate stage_id {stage_id!r}")
        stage_ids.add(stage_id)
        audio_path = stage.get("audio_path")
        if audio_path:
            candidate = Path(str(audio_path))
            if candidate.is_absolute():
                errors.append(f"{path}: absolute audio path {audio_path}")
            elif not (project_root / candidate).exists():
                errors.append(f"{path}: missing audio {audio_path}")
        if stage.get("action") in {"inject_interruption", "inject_backchannel"}:
            index = stages.index(stage)
            if index == 0 or stages[index - 1].get("action") != "wait_for_assistant_state":
                errors.append(f"{path}: {stage_id} lacks adaptive state wait")
        if stage.get("action") == "play_side_talk" and stage.get("addressee") == "assistant":
            errors.append(f"{path}: side-talk addressed to assistant")
        if stage.get("action") == "run_same_session_memory_qa":
            for question in stage.get("questions", []):
                audio_path = question.get("audio_path")
                if not audio_path or not (project_root / str(audio_path)).is_file():
                    errors.append(f"{path}: missing QA audio {audio_path}")
                    continue
                start_sample = int(question.get("start_sample") or 0)
                speech_end_sample = int(question.get("speech_end_sample") or 0)
                end_sample = int(question.get("end_sample") or 0)
                if not 0 <= start_sample < speech_end_sample <= end_sample:
                    errors.append(
                        f"{path}: invalid QA window {question.get('question_id')}: "
                        f"{start_sample},{speech_end_sample},{end_sample}"
                    )
    if stages[-1].get("action") != "run_same_session_memory_qa":
        errors.append(f"{path}: final stage must be same-session memory QA")
    return errors


def validate_release(data_root: Path, project_root: Path) -> dict[str, Any]:
    manifest_path = data_root / "manifest.json"
    if not manifest_path.is_file():
        return {"valid": False, "errors": [f"missing {manifest_path}"], "sample_count": 0}
    manifest = read_json(manifest_path)
    errors: list[str] = []
    warnings: list[str] = []
    scenario_counts: Counter[str] = Counter()
    language_counts: Counter[str] = Counter()
    checked = 0
    for row in manifest.get("samples", []):
        sample_dir = project_root / Path(row["eval_manifest"]).parent
        checked += 1
        scenario_counts[str(row.get("scenario"))] += 1
        language_counts[str(row.get("language"))] += 1
        for name in REQUIRED_SAMPLE_FILES:
            target = sample_dir / name
            if not target.exists():
                errors.append(f"{sample_dir}: missing {name}")
        if (sample_dir / "interactive_manifest.json").is_file():
            errors.extend(_validate_interactive(sample_dir / "interactive_manifest.json", project_root))
        if (sample_dir / "actual_event_windows.json").is_file():
            windows = read_json(sample_dir / "actual_event_windows.json")
            for event in windows.get("events", []):
                audio_path = event.get("source_audio")
                expected = event.get("source_sha256")
                if audio_path and expected:
                    target = project_root / audio_path
                    if target.is_file() and sha256_file(target) != expected:
                        errors.append(f"{sample_dir}: audio checksum changed: {audio_path}")
                if event.get("qc_status") == "review":
                    warnings.append(f"{row['dialogue_id']}:{event.get('event_id')}:{','.join(event.get('qc_flags', []))}")
    if checked != int(manifest.get("sample_count", -1)):
        errors.append(f"manifest sample_count={manifest.get('sample_count')} but checked={checked}")
    return {
        "valid": not errors,
        "sample_count": checked,
        "errors": errors,
        "warning_count": len(warnings),
        "warnings_preview": warnings[:100],
        "scenario_counts": dict(scenario_counts),
        "language_counts": dict(language_counts),
    }
