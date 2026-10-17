#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import soundfile as sf
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from evaluation.duplexledger_eval.io import atomic_json, read_json
from evaluation.duplexledger_eval.vad import VadConfig, energy_vad


def main() -> int:
    parser = argparse.ArgumentParser(description="Run unified event-level VAD QC without changing source audio.")
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "vad.yaml")
    parser.add_argument("--sample-id")
    parser.add_argument("--sample-list", type=Path, help="JSONL rows containing dialogue_id values, for example calibration_40.jsonl.")
    parser.add_argument("--split")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=20260807)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    manifest = read_json(args.data_root / "manifest.json")
    config = VadConfig.from_dict(yaml.safe_load(args.config.read_text(encoding="utf-8")))
    rows = manifest.get("samples", [])
    if args.sample_list:
        selected_ids = {
            str(json.loads(line)["dialogue_id"])
            for line in args.sample_list.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        rows = [row for row in rows if row["dialogue_id"] in selected_ids]
    if args.sample_id:
        rows = [row for row in rows if row["dialogue_id"] == args.sample_id]
    if args.split:
        rows = [row for row in rows if row.get("split") == args.split]
    if args.limit:
        rows = rows[: args.limit]
    report = {"sample_count": len(rows), "event_count": 0, "speech_detected": 0, "errors": []}
    if args.dry_run:
        print(json.dumps({**report, "dry_run": True}, ensure_ascii=False, indent=2))
        return 0
    for row in rows:
        sample_dir = PROJECT_ROOT / Path(row["eval_manifest"]).parent
        window_path = sample_dir / "actual_event_windows.json"
        payload = read_json(window_path)
        changed = False
        for event in payload.get("events", []):
            audio_path = event.get("source_audio")
            if not audio_path:
                continue
            report["event_count"] += 1
            try:
                signal, sample_rate = sf.read(PROJECT_ROOT / audio_path, dtype="float32", always_2d=False)
                if getattr(signal, "ndim", 1) > 1:
                    signal = signal.mean(axis=1)
                local_config = VadConfig(
                    sample_rate=sample_rate,
                    onset_threshold=config.onset_threshold,
                    offset_threshold=config.offset_threshold,
                    min_speech_ms=config.min_speech_ms,
                    min_silence_ms=config.min_silence_ms,
                    speech_pad_ms=config.speech_pad_ms,
                    chunk_size=max(1, round(config.chunk_size * sample_rate / config.sample_rate)),
                )
                segments = energy_vad(signal, local_config)
                if segments:
                    start = segments[0]["start"]
                    end = segments[-1]["end"]
                    event["vad_start_sec"] = start
                    event["vad_end_sec"] = end
                    if event.get("first_word_start_sec") is not None:
                        event["mfa_vad_start_difference_sec"] = round(start - float(event["first_word_start_sec"]), 6)
                    if event.get("last_word_end_sec") is not None:
                        event["mfa_vad_end_difference_sec"] = round(end - float(event["last_word_end_sec"]), 6)
                    report["speech_detected"] += 1
                else:
                    if "vad_no_speech" not in event.setdefault("qc_flags", []):
                        event["qc_flags"].append("vad_no_speech")
                    event["qc_status"] = "review"
                changed = True
            except Exception as exc:
                report["errors"].append({"sample_id": row["dialogue_id"], "event_id": event.get("event_id"), "error": repr(exc)})
        if changed:
            atomic_json(window_path, payload)
    report["detection_rate"] = report["speech_detected"] / report["event_count"] if report["event_count"] else 0.0
    output = PROJECT_ROOT / "outputs" / "reports" / "vad_qc.json"
    atomic_json(output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if not report["errors"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
