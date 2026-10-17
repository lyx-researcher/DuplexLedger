#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
WHISPER_BIN = Path("${CONDA_ROOT}/envs/cosyvoice/bin/whisper")
WHISPER_MODEL_DIR = Path("${MODEL_ROOT}/whisper")
sys.path.insert(0, str(PROJECT_ROOT))

from adapters.mock import MockFullDuplexAdapter
from adapters.freeze_omni import FreezeOmniFullDuplexAdapter
from adapters.lychee_fd import LycheeFDFullDuplexAdapter
from adapters.minicpmo45 import MiniCPMO45FullDuplexAdapter
from adapters.moshi import MoshiFullDuplexAdapter
from adapters.personaplex import PersonaPlexFullDuplexAdapter
from evaluation.duplexledger_eval.io import read_json
from evaluation.duplexledger_eval.scheduler import DuplexLedgerScheduler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one adaptive full-duplex DuplexLedger sample.")
    parser.add_argument("--model", default="mock")
    parser.add_argument("--mock-behavior", default="normal", choices=("normal", "delayed", "silent", "response_timeout", "codec_only", "ignores_interruption", "stops_on_backchannel", "responds_to_side_talk", "qa_no_response", "server_crash"))
    parser.add_argument("--sample-id")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "fair_full_duplex_protocol.yaml",
    )
    parser.add_argument("--vad-config", type=Path, default=PROJECT_ROOT / "configs" / "vad.yaml")
    parser.add_argument("--metrics-config", type=Path, default=PROJECT_ROOT / "configs" / "metrics.yaml")
    parser.add_argument("--model-profiles", type=Path, default=PROJECT_ROOT / "configs" / "model_profiles.yaml")
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "outputs" / "calibration")
    parser.add_argument("--save-trace", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--split")
    parser.add_argument("--seed", type=int, default=20260807)
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--asr-command-template")
    return parser.parse_args()


def resolve_manifest(args: argparse.Namespace) -> Path:
    if args.manifest:
        return args.manifest.resolve()
    if not args.sample_id:
        raise ValueError("Provide --manifest or --sample-id")
    global_manifest = read_json(PROJECT_ROOT / "data" / "manifest.json")
    match = next((row for row in global_manifest.get("samples", []) if row.get("dialogue_id") == args.sample_id), None)
    if not match:
        raise KeyError(f"Unknown sample ID: {args.sample_id}")
    return PROJECT_ROOT / match["interactive_manifest"]


def default_asr_template() -> str:
    return (
        f"{WHISPER_BIN} {{audio}} --model small --model_dir {WHISPER_MODEL_DIR} --device cpu "
        "--language {language} --temperature 0 --output_dir {output_dir} "
        "--output_format txt --task transcribe --verbose False "
        "&& test -s {output_dir}/assistant_answer.txt "
        "&& cp {output_dir}/assistant_answer.txt {transcript}"
    )


def main() -> int:
    args = parse_args()
    manifest_path = resolve_manifest(args)
    manifest = read_json(manifest_path)
    profiles = yaml.safe_load(args.model_profiles.read_text(encoding="utf-8"))["models"]
    if args.model not in profiles:
        raise KeyError(f"Unknown model profile: {args.model}")
    if args.dry_run:
        result = {
            "ok": True,
            "dry_run": True,
            "model": args.model,
            "sample_id": manifest["sample_id"],
            "manifest": str(manifest_path),
            "stage_count": len(manifest["stages"]),
            "profile": profiles[args.model],
        }
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    behavior_suffix = args.mock_behavior if args.model == "mock" else None
    output_dir = args.output_root / args.model / manifest["scenario"] / manifest["sample_id"]
    if behavior_suffix:
        output_dir /= behavior_suffix
    if output_dir.exists() and not args.resume and not args.overwrite and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing run: {output_dir}; use --resume or --overwrite")
    protocol_config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    metrics_config = yaml.safe_load(args.metrics_config.read_text(encoding="utf-8"))
    protocol_config["metric_thresholds"] = metrics_config
    protocol_config["_config_fingerprints"] = {
        "protocol_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
        "metrics_sha256": hashlib.sha256(args.metrics_config.read_bytes()).hexdigest(),
    }
    vad_config = yaml.safe_load(args.vad_config.read_text(encoding="utf-8"))
    asr_command_template = args.asr_command_template or (
        protocol_config.get("transcription", {}).get("command_template")
    )
    if args.model != "mock" and asr_command_template is None:
        asr_command_template = default_asr_template()
    if args.model == "mock":
        adapter = MockFullDuplexAdapter(args.mock_behavior)
    elif args.model == "moshi":
        adapter = MoshiFullDuplexAdapter(
            project_root=PROJECT_ROOT,
            output_dir=output_dir,
            profile=profiles[args.model],
            protocol_config=protocol_config,
            vad_config=vad_config,
            language=manifest["language"],
            asr_command_template=asr_command_template,
        )
    elif args.model == "freeze_omni":
        adapter = FreezeOmniFullDuplexAdapter(
            project_root=PROJECT_ROOT,
            output_dir=output_dir,
            profile=profiles[args.model],
            protocol_config=protocol_config,
            vad_config=vad_config,
            language=manifest["language"],
            asr_command_template=asr_command_template,
        )
    elif args.model == "personaplex":
        adapter = PersonaPlexFullDuplexAdapter(
            project_root=PROJECT_ROOT,
            output_dir=output_dir,
            profile=profiles[args.model],
            protocol_config=protocol_config,
            vad_config=vad_config,
            language=manifest["language"],
            asr_command_template=asr_command_template,
        )
    elif args.model == "minicpmo45":
        adapter = MiniCPMO45FullDuplexAdapter(
            project_root=PROJECT_ROOT,
            output_dir=output_dir,
            profile=profiles[args.model],
            protocol_config=protocol_config,
            vad_config=vad_config,
            language=manifest["language"],
            asr_command_template=asr_command_template,
        )
    elif args.model == "lychee_fd":
        adapter = LycheeFDFullDuplexAdapter(
            project_root=PROJECT_ROOT,
            output_dir=output_dir,
            profile=profiles[args.model],
            protocol_config=protocol_config,
            vad_config=vad_config,
            language=manifest["language"],
            asr_command_template=asr_command_template,
        )
    else:
        raise RuntimeError(f"{args.model} is not a completed DuplexLedger adapter and cannot enter the DuplexLedger main protocol")
    scheduler = DuplexLedgerScheduler(
        project_root=PROJECT_ROOT,
        protocol_config=protocol_config,
        vad_config=vad_config,
        metrics_config=metrics_config,
    )
    result = scheduler.run(manifest_path=manifest_path, adapter=adapter, output_dir=output_dir, resume=args.resume)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
