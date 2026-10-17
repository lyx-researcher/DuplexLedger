from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


_TIER_BLOCK_RE = re.compile(
    r'item \[\d+\]:\s*\n\s*class = "IntervalTier"\s*\n\s*name = "(?P<name>[^"]+)"(?P<body>.*?)(?=\n\s*item \[\d+\]:|\Z)',
    re.S,
)
_INTERVAL_RE = re.compile(
    r'intervals \[\d+\]:\s*\n\s*xmin = (?P<xmin>[-+0-9.eE]+)\s*\n\s*xmax = (?P<xmax>[-+0-9.eE]+)\s*\n\s*text = "(?P<text>(?:[^"]|"")*)"',
    re.S,
)


@dataclass(frozen=True)
class Interval:
    start: float
    end: float
    text: str


def read_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return data


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def parse_textgrid_words(path: Path, tier_candidates: Iterable[str] = ("words", "word")) -> list[Interval]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    tiers: dict[str, list[Interval]] = {}
    for tier_match in _TIER_BLOCK_RE.finditer(text):
        intervals = []
        for match in _INTERVAL_RE.finditer(tier_match.group("body")):
            label = match.group("text").replace('""', '"').strip()
            intervals.append(Interval(float(match.group("xmin")), float(match.group("xmax")), label))
        tiers[tier_match.group("name").lower()] = intervals
    for candidate in tier_candidates:
        if candidate.lower() in tiers:
            return [interval for interval in tiers[candidate.lower()] if interval.text]
    raise ValueError(f"No word tier in {path}; available tiers: {sorted(tiers)}")


def intervals_to_chunks(intervals: list[Interval], record: dict[str, Any], round_digits: int = 3) -> list[dict[str, Any]]:
    event_start_ms = int(record["planned_start_ms"])
    event_end_ms = int(record["planned_end_ms"])
    event_offset = event_start_ms / 1000
    event_end = event_end_ms / 1000
    chunks = []
    for interval in intervals:
        local_start = max(0.0, interval.start)
        local_end = max(local_start, interval.end)
        global_start = min(max(event_offset + local_start, event_offset), event_end)
        global_end = min(max(event_offset + local_end, global_start), event_end)
        chunks.append(
            {
                "event_id": str(record["event_id"]),
                "speaker": str(record.get("speaker") or "user"),
                "text": interval.text,
                "timestamp": [round(global_start, round_digits), round(global_end, round_digits)],
                "local_timestamp": [round(local_start, round_digits), round(local_end, round_digits)],
                "event_start_ms": event_start_ms,
                "event_end_ms": event_end_ms,
            }
        )
    return chunks


def chunks_to_text(chunks: list[dict[str, Any]], language: str) -> str:
    tokens = [str(chunk.get("text") or "").strip() for chunk in chunks]
    tokens = [token for token in tokens if token]
    if language.lower().startswith(("zh", "chinese", "cmn", "mandarin")):
        return "".join(tokens)
    return " ".join(tokens)


def update_timestamp(
    payload: dict[str, Any],
    records: dict[str, dict[str, Any]],
    chunks_by_event: dict[str, list[dict[str, Any]]],
    textgrid_paths: dict[str, Path],
) -> dict[str, Any]:
    event_ids = set(records)
    chunks = [chunk for chunk in payload.get("chunks", []) if str(chunk.get("event_id")) not in event_ids]
    events = [event for event in payload.get("events", []) if str(event.get("event_id")) not in event_ids]
    for event_id, record in records.items():
        event_chunks = chunks_by_event[event_id]
        events.append(
            {
                "event_id": event_id,
                "speaker": str(record.get("speaker") or "user"),
                "planned_start_ms": int(record["planned_start_ms"]),
                "planned_end_ms": int(record["planned_end_ms"]),
                "original_text": record["original_text"],
                "mfa_lab_text": record["mfa_lab_text"],
                "mfa_tokens": record["mfa_tokens"],
                "textgrid_path": str(textgrid_paths[event_id]),
                "chunks": event_chunks,
            }
        )
        chunks.extend(event_chunks)
    chunks.sort(key=lambda chunk: (float(chunk["timestamp"][0]), float(chunk["timestamp"][1]), str(chunk.get("speaker"))))
    events.sort(key=lambda event: (int(event["planned_start_ms"]), int(event["planned_end_ms"]), str(event["event_id"])))
    payload["chunks"] = chunks
    payload["events"] = events
    language = str(payload.get("language") or "")
    payload["text"] = chunks_to_text(chunks, language)
    if "text_by_speaker" in payload:
        speakers = sorted({str(chunk.get("speaker") or "user") for chunk in chunks})
        payload["text_by_speaker"] = {
            speaker: chunks_to_text([chunk for chunk in chunks if str(chunk.get("speaker") or "user") == speaker], language)
            for speaker in speakers
        }
    return payload


def ordinary_event_ids(stages: list[dict[str, Any]]) -> set[str]:
    played = {str(stage.get("event_id")) for stage in stages if stage.get("action") == "play_audio" and stage.get("event_id")}
    endpoints = {
        str(stage.get("event_id"))
        for stage in stages
        if stage.get("action") == "end_user_event"
        and stage.get("semantic_turn_end")
        and stage.get("response_required")
        and stage.get("event_id")
    }
    return played & endpoints


def boundary_errors(event: dict[str, Any], tolerance: float = 0.001) -> list[str]:
    status = str(event.get("mfa_status") or "")
    first = event.get("first_word_start_sec")
    last = event.get("last_word_end_sec")
    duration = float(event.get("source_duration_s") or 0.0)
    if status != "aligned":
        return []
    errors = []
    if not isinstance(first, (int, float)) or not isinstance(last, (int, float)):
        return ["aligned_without_numeric_boundaries"]
    if float(first) < -tolerance:
        errors.append("first_word_before_audio")
    if float(last) <= float(first):
        errors.append("non_positive_word_span")
    if duration and float(last) > duration + tolerance:
        errors.append("last_word_after_audio")
    return errors


def write_audit_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "sample_id",
        "language",
        "scenario",
        "split",
        "event_id",
        "speaker",
        "mfa_status",
        "first_word_start_sec",
        "last_word_end_sec",
        "source_duration_s",
        "ordinary_response_required",
        "boundary_valid",
        "boundary_errors",
        "qc_flags",
        "source_audio",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    statuses = Counter(str(row["mfa_status"]) for row in rows)
    ordinary = [row for row in rows if row["ordinary_response_required"]]
    missing = [row for row in rows if row["mfa_status"] == "missing"]
    ordinary_missing = [row for row in ordinary if row["mfa_status"] != "aligned"]
    invalid = [row for row in rows if not row["boundary_valid"]]
    breakdown: Counter[str] = Counter(f"{row['language']}/{row['scenario']}" for row in missing)
    return {
        "event_count": len(rows),
        "mfa_status_counts": dict(sorted(statuses.items())),
        "missing_mfa_count": len(missing),
        "invalid_aligned_boundary_count": len(invalid),
        "ordinary_turn_count": len(ordinary),
        "ordinary_turn_aligned_count": sum(row["mfa_status"] == "aligned" for row in ordinary),
        "ordinary_turn_missing_mfa_count": len(ordinary_missing),
        "ordinary_turn_boundary_coverage": (
            sum(row["mfa_status"] == "aligned" for row in ordinary) / len(ordinary) if ordinary else 0.0
        ),
        "missing_by_language_scenario": dict(sorted(breakdown.items())),
    }
