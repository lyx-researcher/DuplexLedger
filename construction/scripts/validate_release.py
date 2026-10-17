#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from construction.validate import validate_release


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate DuplexLedger public release data.")
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "outputs" / "reports" / "release_validation.json")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--sample-id")
    parser.add_argument("--split")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=20260807)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    report = validate_release(args.data_root, PROJECT_ROOT)
    if not args.dry_run:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
