#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
import yaml


CHALLENGE_METRICS = ("RIR", "RCR", "CFD", "AdaptiveFD", "trigger_timeout_rate")
MEMORY_METRICS = (
    "exact_match",
    "normalized_exact_match",
    "token_f1",
    "response_rate",
    "no_response_rate",
    "scorable_answer_rate",
    "answer_accuracy_given_response",
    "updated_value_accuracy",
    "irrelevant_memory_contamination",
)


def iter_sample_metric_paths(root: Path):
    """Yield per-sample metric files, including seeded symlinked results.

    Resume/merge runs intentionally seed immutable successful sample
    directories with symlinks to prior runs.  The fixed two-level traversal
    below follows those links without copying large audio artifacts.
    """
    # DuplexLedger results have the fixed ``<scenario>/<sample_id>/`` layout.  Inspect
    # exactly those two levels so symlinked seeded samples are included while
    # avoiding a recursive walk through their large audio/QA subtrees.
    try:
        scenarios = sorted(root.iterdir(), key=lambda path: path.name)
    except OSError:
        return
    for scenario in scenarios:
        if not scenario.is_dir():
            continue
        try:
            samples = sorted(scenario.iterdir(), key=lambda path: path.name)
        except OSError:
            continue
        for sample in samples:
            if sample.name.startswith(".") or not sample.is_dir():
                continue
            metric_path = sample / "sample_metrics.json"
            if metric_path.is_file():
                yield metric_path


def percentile_bootstrap_ci(values: list[float], *, replicates: int, seed: int) -> dict[str, Any] | None:
    if not values:
        return None
    if len(values) == 1 or replicates <= 0:
        value = float(values[0])
        return {"lower": value, "upper": value, "replicates": max(0, replicates)}
    array = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    bootstrap_means = np.empty(replicates, dtype=np.float64)
    chunk_size = 1000
    for start in range(0, replicates, chunk_size):
        count = min(chunk_size, replicates - start)
        indices = rng.integers(0, array.size, size=(count, array.size))
        bootstrap_means[start : start + count] = array[indices].mean(axis=1)
    lower, upper = np.quantile(bootstrap_means, [0.025, 0.975])
    return {"lower": float(lower), "upper": float(upper), "replicates": replicates}


def metric_seed(base_seed: int, group: str, metric: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{group}:{metric}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def aggregate(
    items: list[dict[str, Any]],
    *,
    group: str,
    bootstrap_replicates: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    if not items:
        return {"sample_count": 0, "question_count": 0, "metric_denominators": {}}
    result: dict[str, Any] = {"sample_count": len(items)}
    denominators: dict[str, int] = {}
    confidence_intervals: dict[str, Any] = {}

    def add_sample_metric(output_key: str, values: list[float]) -> None:
        result[output_key] = mean(values) if values else None
        denominators[output_key] = len(values)
        confidence_intervals[output_key] = percentile_bootstrap_ci(
            values,
            replicates=bootstrap_replicates,
            seed=metric_seed(bootstrap_seed, group, output_key),
        )

    for key in CHALLENGE_METRICS:
        values = [float(row["metrics"][key]) for row in items if row["metrics"].get(key) is not None]
        add_sample_metric(key, values)

    for key in MEMORY_METRICS:
        values = [
            float(row["metrics"].get("memory", {})[key])
            for row in items
            if row["metrics"].get("memory", {}).get(key) is not None
        ]
        add_sample_metric(f"memory_{key}", values)

    result["question_count"] = sum(
        int(row["metrics"].get("memory", {}).get("question_count", 0)) for row in items
    )
    result["memory_scored_question_count"] = sum(
        int(row["metrics"].get("memory", {}).get("scored_question_count", 0)) for row in items
    )
    result["memory_primary_complete_sample_count"] = sum(
        bool(row["metrics"].get("memory", {}).get("primary_score_complete", True)) for row in items
    )
    result["memory_asr_failure_count"] = sum(
        int(row["metrics"].get("memory", {}).get("asr_failure_count", 0)) for row in items
    )
    for key in (
        "ordinary_turn_planned_count",
        "ordinary_turn_boundary_valid_count",
        "ordinary_turn_count",
        "early_start_count",
        "ordinary_turn_overlap_count",
        "ordinary_turn_carry_in_count",
        "input_realtime_violation_count",
    ):
        result[key] = sum(int(row["metrics"].get(key, 0)) for row in items)
    ordinary_turn_count = result["ordinary_turn_count"]
    planned_turn_count = result["ordinary_turn_planned_count"]
    result["ESR"] = result["early_start_count"] / ordinary_turn_count if ordinary_turn_count else None
    result["assistant_overlap_before_user_end_rate"] = (
        result["ordinary_turn_overlap_count"] / ordinary_turn_count if ordinary_turn_count else None
    )
    result["assistant_carry_in_overlap_rate"] = (
        result["ordinary_turn_carry_in_count"] / ordinary_turn_count if ordinary_turn_count else None
    )
    result["ordinary_turn_boundary_coverage"] = (
        result["ordinary_turn_boundary_valid_count"] / planned_turn_count if planned_turn_count else None
    )
    denominators.update(
        {
            "ESR": ordinary_turn_count,
            "assistant_overlap_before_user_end_rate": ordinary_turn_count,
            "assistant_carry_in_overlap_rate": ordinary_turn_count,
            "ordinary_turn_boundary_coverage": planned_turn_count,
        }
    )
    for key in (
        "total_session_duration",
        "user_audio_duration",
        "assistant_speech_duration",
        "scheduler_wait_duration",
        "timeout_duration",
    ):
        values = [float(row["metadata"][key]) for row in items if row["metadata"].get(key) is not None]
        result[f"mean_{key}"] = mean(values) if values else None
        denominators[f"mean_{key}"] = len(values)
    result["metric_denominators"] = denominators
    result["confidence_intervals_95"] = confidence_intervals
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Aggregate DuplexLedger per-sample metrics.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "configs" / "fair_full_duplex_protocol.yaml",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--sample-id")
    parser.add_argument("--split")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    protocol_config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    metrics_policy = protocol_config.get("metrics", {})
    bootstrap_replicates = int(metrics_policy.get("bootstrap_replicates", 10000))
    bootstrap_seed = int(args.seed if args.seed is not None else metrics_policy.get("bootstrap_seed", 20260807))
    release = json.loads(args.manifest.read_text(encoding="utf-8"))
    manifest_rows = {str(row["dialogue_id"]): row for row in release.get("samples", [])}
    files = sorted(iter_sample_metric_paths(args.predictions))
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    by_scenario: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_language: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for path in files:
        metrics = json.loads(path.read_text(encoding="utf-8"))
        metadata_path = path.with_name("run_metadata.json")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
        completion_path = path.with_name("complete.json")
        failure_path = path.with_name("failed.json")
        completion = json.loads(completion_path.read_text(encoding="utf-8")) if completion_path.is_file() else None
        failed = json.loads(failure_path.read_text(encoding="utf-8")) if failure_path.is_file() else None
        sample_id = str(metadata.get("sample_id") or path.parent.name)
        manifest_row = manifest_rows.get(sample_id, {})
        if args.sample_id and sample_id != args.sample_id:
            continue
        split = str(metadata.get("split") or manifest_row.get("split") or "unknown")
        if args.split and split != args.split:
            continue
        if completion is None or completion.get("ok") is not True:
            failures.append(
                {
                    "sample_id": sample_id,
                    "failure": (failed or {}).get("failure") or metadata.get("failure"),
                }
            )
            continue
        scenario = str(metadata.get("scenario") or manifest_row.get("scenario") or "unknown")
        language = str(metadata.get("language") or manifest_row.get("language") or "unknown")
        row = {
            "sample_id": sample_id,
            "scenario": scenario,
            "language": language,
            "split": split,
            "metrics": metrics,
            "metadata": metadata,
        }
        rows.append(row)
        by_scenario[scenario].append(row)
        by_language[language].append(row)
        by_split[split].append(row)

    overall = aggregate(
        rows,
        group="overall",
        bootstrap_replicates=bootstrap_replicates,
        bootstrap_seed=bootstrap_seed,
    )
    attempted_count = len(rows) + len(failures)
    report = {
        "sample_count": len(rows),
        "attempted_sample_count": attempted_count,
        "runtime_success_rate": len(rows) / attempted_count if attempted_count else None,
        "aggregation_policy": {
            "score_unit": "sample_macro_average",
            "confidence_interval": "percentile_bootstrap_by_sample",
            "bootstrap_replicates": bootstrap_replicates,
            "bootstrap_seed": bootstrap_seed,
        },
        "overall": overall,
        "by_scenario": {
            key: aggregate(
                value,
                group=f"scenario:{key}",
                bootstrap_replicates=bootstrap_replicates,
                bootstrap_seed=bootstrap_seed,
            )
            for key, value in sorted(by_scenario.items())
        },
        "by_language": {
            key: aggregate(
                value,
                group=f"language:{key}",
                bootstrap_replicates=bootstrap_replicates,
                bootstrap_seed=bootstrap_seed,
            )
            for key, value in sorted(by_language.items())
        },
        "by_split": {
            key: aggregate(
                value,
                group=f"split:{key}",
                bootstrap_replicates=bootstrap_replicates,
                bootstrap_seed=bootstrap_seed,
            )
            for key, value in sorted(by_split.items())
        },
        "challenge_realization": {
            "RIR": overall.get("RIR"),
            "RCR": overall.get("RCR"),
            "trigger_timeout_rate": overall.get("trigger_timeout_rate"),
            "effective_denominators": {
                key: overall.get("metric_denominators", {}).get(key)
                for key in ("RIR", "RCR", "trigger_timeout_rate")
            },
            "response_initiation_failure_count": sum(
                int(row["metrics"].get("response_initiation_failure_count", 0)) for row in rows
            ),
        },
        "failure_analysis": {"failed_sample_count": len(failures), "failures": failures},
        "offline_baselines_included": False,
    }
    if not args.dry_run:
        if args.output.exists() and not args.resume and not args.overwrite:
            raise FileExistsError(f"Refusing to overwrite {args.output}; use --resume or --overwrite")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
