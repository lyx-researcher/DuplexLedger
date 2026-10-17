#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from construction.builder import build_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the DuplexLedger release from immutable source assets.")
    parser.add_argument("--construction-source", type=Path, default=Path("${CONSTRUCTION_SOURCE_ROOT}"))
    parser.add_argument("--release-source", type=Path, default=Path("${RELEASE_SOURCE_ROOT}"))
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--protocol-config", type=Path, default=PROJECT_ROOT / "configs" / "duplexledger_protocol.yaml")
    parser.add_argument("--link-mode", choices=("symlink", "hardlink", "copy"), default="symlink")
    parser.add_argument("--sample-id")
    parser.add_argument("--scenario")
    parser.add_argument("--language")
    parser.add_argument("--split")
    parser.add_argument("--workers", type=int, default=1, help="Reserved for deterministic parallel builds; currently processed serially.")
    parser.add_argument("--seed", type=int, default=20260807)
    parser.add_argument("--overwrite-derived", action="store_true")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Reuse matching immutable links and rebuild metadata atomically.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = yaml.safe_load(args.protocol_config.read_text(encoding="utf-8"))
    result = build_dataset(
        construction_source=args.construction_source,
        release_source=args.release_source,
        project_root=PROJECT_ROOT,
        output_root=args.output_root,
        config=config,
        link_mode=args.link_mode,
        sample_id=args.sample_id,
        scenario=args.scenario,
        language=args.language,
        split=args.split,
        overwrite=args.overwrite_derived,
        dry_run=args.dry_run,
        seed=args.seed,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.validate and not args.dry_run:
        from construction.validate import validate_release

        report = validate_release(args.output_root, PROJECT_ROOT)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["valid"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
