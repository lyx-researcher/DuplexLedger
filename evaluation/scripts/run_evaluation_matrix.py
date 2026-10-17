#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
ASR_PYTHON = Path(os.environ.get("ASR_PYTHON", sys.executable))


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a DuplexLedger model/sample matrix without fabricating unsupported results.")
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--split", default="dev")
    parser.add_argument("--sample-id")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "fair_full_duplex_protocol.yaml",
    )
    parser.add_argument("--metrics-config", type=Path, default=ROOT / "configs" / "metrics.yaml")
    parser.add_argument("--vad-config", type=Path, default=ROOT / "configs" / "vad.yaml")
    parser.add_argument("--model-profiles", type=Path, default=ROOT / "configs" / "model_profiles.yaml")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--seed", type=int, default=20260807)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
    rows = [row for row in manifest["samples"] if row.get("split") == args.split]
    if args.sample_id:
        rows = [row for row in rows if row["dialogue_id"] == args.sample_id]
    if args.limit:
        rows = rows[: args.limit]
    commands = []
    for model in args.models:
        for row in rows:
            command = [
                str(ASR_PYTHON),
                str(ROOT / "evaluation" / "scripts" / "run_evaluation.py"),
                "--model",
                model,
                "--config",
                str(args.config),
                "--metrics-config",
                str(args.metrics_config),
                "--vad-config",
                str(args.vad_config),
                "--model-profiles",
                str(args.model_profiles),
                "--sample-id",
                row["dialogue_id"],
                "--output-root",
                str(args.output_root),
            ]
            if args.resume:
                command.append("--resume")
            commands.append(command)
            if not args.dry_run:
                subprocess.run(command, check=True)
    print(json.dumps({"dry_run": args.dry_run, "command_count": len(commands), "commands": commands[:20]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
