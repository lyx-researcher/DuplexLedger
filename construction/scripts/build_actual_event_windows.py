#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from construction.builder import build_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description="Rebuild MFA-derived actual event windows and DuplexLedger sample metadata.")
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--construction-source", type=Path, default=Path("${CONSTRUCTION_SOURCE_ROOT}"))
    parser.add_argument("--release-source", type=Path, default=Path("${RELEASE_SOURCE_ROOT}"))
    parser.add_argument("--sample-id")
    parser.add_argument("--scenario")
    parser.add_argument("--language")
    parser.add_argument("--split")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=20260807)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    config = yaml.safe_load((PROJECT_ROOT / "configs" / "duplexledger_protocol.yaml").read_text(encoding="utf-8"))
    result = build_dataset(
        construction_source=args.construction_source,
        release_source=args.release_source,
        project_root=PROJECT_ROOT,
        output_root=args.data_root,
        config=config,
        sample_id=args.sample_id,
        scenario=args.scenario,
        language=args.language,
        split=args.split,
        dry_run=args.dry_run,
        seed=args.seed,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
