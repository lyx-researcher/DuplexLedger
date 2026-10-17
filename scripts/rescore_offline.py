#!/usr/bin/env python3
"""Offline metric rescoring for existing DuplexLedger result artifacts.

This script never runs a model or ASR.  It reads sample artifacts and the
immutable benchmark manifests, then writes score2/metrics_offline.json and
score2/sample_metrics_offline.jsonl below each model result directory.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
import unicodedata


ROOT = Path(__file__).resolve().parents[1]


def load_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def norm(s: Any) -> str:
    s = unicodedata.normalize("NFKC", str(s or "")).lower()
    s = re.sub(r"[\p{P}\p{S}]", " ", s) if False else s
    # Python's re has no \p support; retain CJK and alphanumerics, replace the rest.
    s = "".join(ch if (ch.isalnum() or "\u3400" <= ch <= "\u9fff") else " " for ch in s)
    return re.sub(r"\s+", " ", s).strip()


def tokens(s: Any) -> list[str]:
    x = norm(s)
    if not x:
        return []
    if any("\u3400" <= c <= "\u9fff" for c in x):
        return [c for c in x if "\u3400" <= c <= "\u9fff" or c.isalnum()]
    return x.split()


def f1(a: Any, b: Any) -> float:
    aa, bb = tokens(a), tokens(b)
    if not aa or not bb:
        return 0.0
    ca, cb = Counter(aa), Counter(bb)
    overlap = sum((ca & cb).values())
    if not overlap:
        return 0.0
    p, r = overlap / len(bb), overlap / len(aa)
    return 2 * p * r / (p + r) if p + r else 0.0


def contains_value(answer: str, value: str) -> bool:
    av, vv = norm(answer), norm(value)
    if not vv:
        return False
    if vv in av:
        return True
    # Permit minor ASR/wording variation while requiring a meaningful overlap.
    return f1(av, vv) >= (0.80 if len(tokens(vv)) <= 2 else 0.60)


def split_facts(text: str) -> list[str]:
    return [x.strip() for x in re.split(r"[;；。.!！?？\n]+", text or "") if x.strip()]


def extract_latest_values(question: dict[str, Any], state_by_id: dict[str, dict[str, Any]]) -> tuple[list[str], list[str]]:
    expected = str(question.get("expected_answer") or "")
    accepted: list[str] = []
    forbidden: list[str] = []
    # English templates: "is NEW, not OLD".
    m = re.search(r"\bis\s+(.+?),\s*not\s+(.+?)(?:[.!?]|$)", expected, re.I)
    if m:
        accepted.append(m.group(1).strip())
        forbidden.append(m.group(2).strip())
    # Chinese templates: "最终是新值，不是旧值".
    m = re.search(r"(?:最终|最后)(?:值)?(?:是|为)(.+?)[，,]\s*(?:不是|而不是)(.+?)(?:[。.!！?？]|$)", expected)
    if m:
        accepted.append(m.group(1).strip())
        forbidden.append(m.group(2).strip())
    for mid in question.get("supporting_memory_ids", []) or []:
        content = str(state_by_id.get(str(mid), {}).get("content") or "")
        mm = re.search(r"(?:corrected\s+to|changed\s+to|updated\s+to)\s+(.+?)(?:[.!?]|$)", content, re.I)
        if not mm:
            mm = re.search(r"(?:更正为|改为|改成|调整为)(.+?)(?:[。.!！?？]|$)", content)
        if mm:
            accepted.append(mm.group(1).strip())
        elif content:
            accepted.append(content)
    return list(dict.fromkeys(x for x in accepted if x)), list(dict.fromkeys(x for x in forbidden if x))


def answer_text(row: dict[str, Any], sample_dir: Path | None = None) -> str:
    # Existing predictions contain both model answer and frozen-ASR transcript.
    # External ASR is the primary comparable artifact when present.
    tpath = row.get("transcript_path")
    if tpath:
        p = Path(str(tpath))
        if p.exists():
            try:
                return p.read_text(encoding="utf-8").strip()
            except Exception:
                pass
    if sample_dir is not None:
        # Some artifacts store only a relative transcript path.
        rel = row.get("transcript")
        if rel and (sample_dir / str(rel)).exists():
            return (sample_dir / str(rel)).read_text(encoding="utf-8").strip()
    return str(row.get("transcript") or row.get("native_transcript") or row.get("answer") or "")


def score_memory(sample_dir: Path, data_dir: Path | None, model_id: str) -> dict[str, Any]:
    pred = load_json(sample_dir / "raw_predictions.json", {}) or {}
    if not (sample_dir / "raw_predictions.json").exists() and not (sample_dir / "qa_windows.json").exists():
        old = (load_json(sample_dir / "sample_metrics.json", {}) or {}).get("memory", {})
        return {"status": "legacy_only_no_answer_artifact", "question_count": old.get("question_count", 0), "per_question": [],
                "response_rate": old.get("response_rate"), "no_response_rate": old.get("no_response_rate"),
                "legacy_token_f1": old.get("token_f1"), "latest_value_accuracy": None,
                "superseded_value_error": None, "distractor_adoption_rate": None,
                "distractor_rejection_accuracy": None, "summary_fact_coverage": None,
                "answer_accuracy_given_response": old.get("answer_accuracy_given_response")}
    answers = {str(x.get("question_id")): x for x in (pred.get("qa_answers") or [])}
    if data_dir is None:
        return {"status": "unavailable_no_manifest"}
    qa = load_json(data_dir / "memory_qa.json", {}) or {}
    states = {str(x.get("memory_id")): x for x in (qa.get("expected_memory_state") or [])}
    rows: list[dict[str, Any]] = []
    for q in qa.get("questions", []) or []:
        qid, typ = str(q.get("question_id")), str(q.get("type"))
        arow = answers.get(qid, {})
        txt = answer_text(arow, sample_dir)
        no_resp = bool(arow.get("no_response", not txt.strip()))
        accepted, forbidden = extract_latest_values(q, states)
        new_ok = any(contains_value(txt, v) for v in accepted) if accepted else False
        old_ok = any(contains_value(txt, v) for v in forbidden) if forbidden else False
        # For ordinary memory facts, score atomic supporting facts rather than full reference sentence.
        support = [states.get(str(mid), {}).get("content", "") for mid in (q.get("supporting_memory_ids") or [])]
        fact_scores = [max((f1(txt, fact), 0.0)) for fact in support if fact]
        if typ == "final_summary_qa":
            facts = split_facts(str(q.get("expected_answer") or ""))
            fact_scores = [max((f1(txt, fact), 0.0)) for fact in facts]
        fact_cov = sum(float(x >= 0.50) for x in fact_scores) / len(fact_scores) if fact_scores else 0.0
        if typ == "distractor_ignore":
            neg = bool(re.search(r"\bno\b|\bnot\b|不|不能|不应该|无需|不应", txt, re.I))
            distractor_adopted = (not neg) and bool(txt.strip())
            # A direct mention of the distractor without rejection is adoption.
            distractor_text = " ".join(str(states.get(str(mid), {}).get("content", "")) for mid in q.get("distractor_memory_ids", []) or [])
            distractor_adopted = distractor_adopted or any(contains_value(txt, z) for z in split_facts(distractor_text))
            distractor_reject = (not no_resp) and not distractor_adopted
        else:
            distractor_adopted = None
            distractor_reject = None
        rows.append({
            "question_id": qid, "type": typ, "answer": txt,
            "no_response": no_resp, "accepted_values": accepted, "forbidden_values": forbidden,
            "latest_value_correct": bool((not no_resp) and new_ok and not old_ok) if typ == "latest_value_qa" else None,
            "superseded_value_error": bool((not no_resp) and old_ok and not (new_ok and not old_ok)) if typ == "latest_value_qa" else None,
            "fact_coverage": fact_cov,
            "distractor_adopted": distractor_adopted, "distractor_rejected": distractor_reject,
            "legacy_token_f1": f1(txt, q.get("expected_answer", "")),
            "transcript_source": arow.get("transcript_source"),
        })
    latest = [r for r in rows if r["type"] == "latest_value_qa"]
    distract = [r for r in rows if r["type"] == "distractor_ignore"]
    summary = [r for r in rows if r["type"] == "final_summary_qa"]
    responded = [r for r in rows if not r["no_response"]]
    return {
        "question_count": len(rows),
        "response_rate": len(responded) / len(rows) if rows else 0.0,
        "no_response_rate": 1 - len(responded) / len(rows) if rows else 0.0,
        "latest_value_accuracy": statistics.mean(float(r["latest_value_correct"]) for r in latest) if latest else None,
        "superseded_value_error": statistics.mean(float(r["superseded_value_error"]) for r in latest) if latest else None,
        "distractor_adoption_rate": statistics.mean(float(r["distractor_adopted"]) for r in distract if r["distractor_adopted"] is not None) if distract else None,
        "distractor_rejection_accuracy": statistics.mean(float(r["distractor_rejected"]) for r in distract if r["distractor_rejected"] is not None) if distract else None,
        "summary_fact_coverage": statistics.mean(r["fact_coverage"] for r in summary) if summary else None,
        "answer_accuracy_given_response": statistics.mean(float(r["latest_value_correct"]) for r in latest if not r["no_response"]) if any(not r["no_response"] for r in latest) else None,
        "legacy_token_f1": statistics.mean(r["legacy_token_f1"] for r in rows) if rows else None,
        "per_question": rows,
    }


def score_runtime(sample_dir: Path, data_dir: Path | None) -> dict[str, Any]:
    meta = load_json(sample_dir / "run_metadata.json", {}) or {}
    runtime = []
    p = sample_dir / "runtime_events.jsonl"
    if p.exists():
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            try: runtime.append(json.loads(line))
            except Exception: pass
    valid_ts = all(float(x.get("wall_end", 0)) >= float(x.get("wall_start", 0)) for x in runtime if x.get("wall_end") is not None and x.get("wall_start") is not None)
    speech = float(meta.get("assistant_speech_duration") or 0.0)
    old = load_json(sample_dir / "sample_metrics.json", {}) or {}
    if not runtime:
        # Some copied baseline artifacts retain only sample_metrics.json.
        return {"status": "legacy_only_no_runtime_artifact", "protocol_valid": None,
                "behaviorally_observable": speech > 0, "assistant_speech_duration_s": speech,
                "planned_challenges": None, "realized_challenges": None,
                "challenge_realization_rate": old.get("RCR"), "trigger_timeout_rate": old.get("trigger_timeout_rate"),
                "conditional_cfd": old.get("CFD"), "adaptive_fd": old.get("AdaptiveFD"),
                "response_coverage": None, "ordinary_turn_count": old.get("ordinary_turn_count"),
                "premature_onset_rate": old.get("ESR"), "carry_in_rate": old.get("assistant_carry_in_overlap_rate"),
                "overlap_before_end_rate": old.get("assistant_overlap_before_user_end_rate"),
                "pause_intrusion_rate": None, "stop_latency_p50_s": None, "stop_latency_p90_s": None,
                "stop_success_at_800ms": None}
    raw_n = int((meta.get("audio_metadata") or {}).get("assistant_raw_num_samples") or 0)
    protocol_valid = (valid_ts and not bool(meta.get("failure")) and bool((sample_dir / "assistant_resampled_track.wav").exists())) if runtime else None
    observable = speech > 0.0 and raw_n > 1
    planned = []
    if data_dir:
        im = load_json(data_dir / "interactive_manifest.json", {}) or {}
        planned = [str(s.get("challenge_id")) for s in im.get("stages", []) if s.get("challenge_id")]
    planned_n = len(set(planned)) if runtime and data_dir else 0
    challenge_rows = [r for r in runtime if r.get("challenge_id")]
    injected = [r for r in challenge_rows if r.get("event_type") in {"inject_interruption", "inject_backchannel"} and r.get("challenge_injected")]
    # Pause/talking-to-other challenges are represented by wait rows; they are realized only when speech is observed.
    waits_realized = [r for r in challenge_rows if r.get("event_type") in {"wait", "challenge_trigger_wait"} and r.get("assistant_spoke_during_wait")]
    realized_n = len({str(r.get("challenge_id")) for r in injected + waits_realized})
    timeout_n = sum(1 for r in challenge_rows if r.get("event_type") == "challenge_trigger_wait" and r.get("timeout"))
    response_turns = [r for r in runtime if r.get("event_type") == "play_audio" and r.get("response_required") and r.get("semantic_turn_end")]
    response_started = sum(1 for r in response_turns if r.get("adapter_metadata", {}).get("speaking_after") or r.get("adapter_metadata", {}).get("speaking_before"))
    # Existing ordinary-turn metadata is the most faithful offline signal.
    eligible = [r for r in runtime if r.get("event_type") == "play_audio" and r.get("adapter_metadata", {}).get("ordinary_turn_eligible")]
    early = [r for r in eligible if r.get("adapter_metadata", {}).get("early_start")]
    carry = [r for r in eligible if r.get("adapter_metadata", {}).get("assistant_speaking_at_input_start")]
    overlap = [r for r in eligible if float(r.get("adapter_metadata", {}).get("assistant_speech_overlap_before_user_end_s") or 0) > 0]
    pause_rows = [r for r in challenge_rows if r.get("event_type") == "wait" and r.get("challenge_id")]
    pause_intrusion = [r for r in pause_rows if r.get("assistant_spoke_during_wait") or float(r.get("adapter_metadata", {}).get("assistant_speech_overlap_s") or 0) > 0]
    stop_lat = [float(r.get("adapter_metadata", {}).get("stop_latency_s")) for r in injected if r.get("adapter_metadata", {}).get("stop_latency_s") is not None]
    return {
        "infrastructure_success": not bool(meta.get("failure")),
        "protocol_valid": protocol_valid,
        "behaviorally_observable": observable,
        "assistant_speech_duration_s": speech,
        "planned_challenges": planned_n,
        "realized_challenges": realized_n,
        "challenge_realization_rate": realized_n / planned_n if planned_n else None,
        "conditional_cfd": old.get("CFD"),
        "adaptive_fd": old.get("AdaptiveFD"),
        "trigger_timeout_rate": timeout_n / planned_n if planned_n else None,
        "response_coverage": response_started / len(response_turns) if response_turns else None,
        "ordinary_turn_count": len(eligible),
        "premature_onset_rate": len(early) / len(eligible) if eligible else None,
        "carry_in_rate": len(carry) / len(eligible) if eligible else None,
        "overlap_before_end_rate": len(overlap) / len(eligible) if eligible else None,
        "pause_intrusion_rate": len(pause_intrusion) / len(pause_rows) if pause_rows else None,
        "stop_latency_p50_s": statistics.median(stop_lat) if stop_lat else None,
        "stop_latency_p90_s": sorted(stop_lat)[max(0, math.ceil(.9 * len(stop_lat)) - 1)] if stop_lat else None,
        "stop_success_at_800ms": sum(x <= .8 for x in stop_lat) / len(stop_lat) if stop_lat else None,
    }


def find_data_index() -> dict[str, Path]:
    idx = {}
    for p in ROOT.joinpath("data").glob("*/**/memory_qa.json"):
        idx[p.parent.name] = p.parent
    return idx


def aggregate(model_root: Path, data_idx: dict[str, Path]) -> dict[str, Any]:
    sample_files = []
    for walk_root, _, files in os.walk(model_root, followlinks=True):
        if "sample_metrics.json" in files:
            sample_files.append(Path(walk_root) / "sample_metrics.json")
    sample_files = sorted(set(sample_files))
    samples = []
    seen_ids = set()
    for sf in sample_files:
        # Freeze-Omni keeps an old retry tree next to the selected tree.  The
        # published v1 aggregate uses the selected tree; avoid double-counting.
        if "old_retry" in sf.parts:
            continue
        sd = sf.parent
        sid = (load_json(sd / "run_metadata.json", {}) or {}).get("sample_id") or sd.name
        if sid in seen_ids:
            continue
        seen_ids.add(sid)
        dat = data_idx.get(str(sid))
        mem = score_memory(sd, dat, model_root.name)
        run = score_runtime(sd, dat)
        samples.append({"sample_id": sid, "memory": mem, "runtime": run, "scenario": (load_json(sd / "run_metadata.json", {}) or {}).get("scenario"), "language": (load_json(sd / "run_metadata.json", {}) or {}).get("language"), "split": (load_json(sd / "run_metadata.json", {}) or {}).get("split")})
    def vals(path: tuple[str, ...]):
        out=[]
        for s in samples:
            x=s
            for k in path: x=x.get(k) if isinstance(x,dict) else None
            if isinstance(x, bool): out.append(float(x))
            elif isinstance(x,(int,float)): out.append(float(x))
        return out
    def avg(path):
        x=vals(path); return statistics.mean(x) if x else None
    out = {
        "metric_version": "duplexledger-offline-metric-1.0",
        "inference_rerun": False,
        "source_model_root": str(model_root),
        "sample_count": len(samples),
        "runtime": {k: avg(("runtime",k)) for k in ["protocol_valid","behaviorally_observable","challenge_realization_rate","conditional_cfd","adaptive_fd","trigger_timeout_rate","response_coverage","premature_onset_rate","carry_in_rate","overlap_before_end_rate","pause_intrusion_rate","stop_latency_p50_s","stop_latency_p90_s","stop_success_at_800ms","assistant_speech_duration_s"]},
        "memory": {k: avg(("memory",k)) for k in ["response_rate","no_response_rate","latest_value_accuracy","superseded_value_error","distractor_adoption_rate","distractor_rejection_accuracy","summary_fact_coverage","answer_accuracy_given_response","legacy_token_f1"]},
        "denominators": {"protocol_valid_samples": sum(bool(s["runtime"]["protocol_valid"]) for s in samples), "behaviorally_observable_samples": sum(bool(s["runtime"]["behaviorally_observable"]) for s in samples), "memory_questions": sum(int(s["memory"].get("question_count",0)) for s in samples), "latest_value_questions": sum(sum(r["type"]=="latest_value_qa" for r in s["memory"].get("per_question",[])) for s in samples)},
        "by_scenario": {}, "by_language": {},
    }
    for key in ("scenario","language"):
        groups=defaultdict(list)
        for s in samples: groups[s.get(key) or "unknown"].append(s)
        for g, ss in groups.items():
            out[f"by_{key}"][g] = {"sample_count":len(ss), "latest_value_accuracy": statistics.mean([x["memory"]["latest_value_accuracy"] for x in ss if x["memory"].get("latest_value_accuracy") is not None]) if any(x["memory"].get("latest_value_accuracy") is not None for x in ss) else None, "summary_fact_coverage": statistics.mean([x["memory"]["summary_fact_coverage"] for x in ss if x["memory"].get("summary_fact_coverage") is not None]) if any(x["memory"].get("summary_fact_coverage") is not None for x in ss) else None, "response_rate": statistics.mean([x["memory"]["response_rate"] for x in ss]) if ss else None, "challenge_realization_rate": statistics.mean([x["runtime"]["challenge_realization_rate"] for x in ss if x["runtime"].get("challenge_realization_rate") is not None]) if any(x["runtime"].get("challenge_realization_rate") is not None for x in ss) else None}
    return {"aggregate":out,"samples":samples}


def main() -> None:
    ap=argparse.ArgumentParser(); ap.add_argument("--root", action="append", required=True, help="DuplexLedger-results or DuplexLedger-baseline"); args=ap.parse_args()
    idx=find_data_index(); total=0
    for root in [Path(x) for x in args.root]:
        # The requested score2 belongs to each measurement/model directory
        # (e.g. DuplexLedger-results/minicpm/score2), not to the global root.
        model_roots = [p for p in sorted(root.iterdir()) if p.is_dir() and p.name != "score2"]
        for mr in model_roots:
            result=aggregate(mr,idx); outdir=mr / "score2"; outdir.mkdir(parents=True,exist_ok=True)
            (outdir/"metrics_offline.json").write_text(json.dumps(result["aggregate"],ensure_ascii=False,indent=2),encoding="utf-8")
            with (outdir/"sample_metrics_offline.jsonl").open("w",encoding="utf-8") as f:
                for row in result["samples"]: f.write(json.dumps(row,ensure_ascii=False)+"\n")
            a = result["aggregate"]
            lines = ["# Offline metric aggregate", "", "No model inference or ASR was rerun; legacy score files are untouched.", "", f"- Samples: {a['sample_count']}", "", "## Runtime", "", "| metric | value |", "|---|---:|"]
            for k,v in a["runtime"].items(): lines.append(f"| {k} | {('NA' if v is None else f'{v:.6f}')} |")
            lines += ["", "## Memory", "", "| metric | value |", "|---|---:|"]
            for k,v in a["memory"].items(): lines.append(f"| {k} | {('NA' if v is None else f'{v:.6f}')} |")
            (outdir/"metrics_offline.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
            (outdir/"README.md").write_text("# Offline metric rescore\n\nGenerated from existing sample artifacts; no model inference or ASR was rerun. Legacy score files are untouched. See `metrics_offline.json`, `metrics_offline.md`, and `sample_metrics_offline.jsonl`.\n",encoding="utf-8")
            print(f"{mr}: {len(result['samples'])} samples -> {outdir}"); total += len(result["samples"])
    print(f"total samples: {total}")


if __name__ == "__main__": main()
