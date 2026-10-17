from __future__ import annotations
import json, re, time
from pathlib import Path
from typing import Any
import torch
from .model import ACTMemModel
from .store import TransactionalMemory
from .retriever import TypedRetriever

class ACTMemController:
    def __init__(self, checkpoint: str | None = None, device: str = "cpu", hidden_size: int = 128, threshold: float = .35):
        self.device = torch.device(device if device.startswith("cuda") and torch.cuda.is_available() else "cpu"); self.threshold = threshold
        self.model = ACTMemModel(hidden_size).to(self.device); self.retriever = TypedRetriever(hidden_size).to(self.device)
        if checkpoint:
            p = torch.load(checkpoint, map_location="cpu", weights_only=False); cfg = p.get("args", {}); hs = int(cfg.get("hidden_size", hidden_size))
            self.model = ACTMemModel(hs).to(self.device); self.retriever = TypedRetriever(hs).to(self.device); state = p.get("model", p); self.model.load_state_dict(state.get("model", state), strict=False); self.retriever.load_state_dict(state.get("retriever", {}), strict=False)
        self.model.eval(); self.retriever.eval(); self.store = TransactionalMemory(); self.state = None; self.trace = []
    def reset(self): self.store.reset(); self.state = None; self.trace = []
    def observe_event(self, transcript: str, *, event_id: str = "", event_index: int = 0, speaker: str = "user", addressee: str = "assistant", audible: bool = True) -> dict[str, Any]:
        t = time.perf_counter(); pred = self.model.predict_event(transcript, event_id, event_index, self.state); self.state = pred.pop("state")
        if speaker != "user" or addressee not in ("assistant", "", None) or not audible: pred["operation"] = "IGNORE"; pred["commit_probability"] = 0.0
        delta = self.store.apply(pred["operation"], pred["predicted_slots"], event_id=event_id, event_index=event_index, commit_probability=pred["commit_probability"], threshold=self.threshold)
        row = {**pred, "event_id": event_id, "event_index": event_index, "delta": delta, "latency_ms": (time.perf_counter()-t)*1000}; self.trace.append(row); return row
    @staticmethod
    def question_type(question: str) -> str:
        q = str(question).lower()
        if any(x in q for x in ("distractor", "side", "旁聊", "save into final memory")): return "distractor_ignore"
        if any(x in q for x in ("summary", "summarize", "remembered", "总结")): return "final_summary_qa"
        if any(x in q for x in ("latest", "final value", "current", "corrected", "最终", "最新")): return "latest_value_qa"
        return "ordinary_memory_qa"
    @staticmethod
    def render(question: str, kind: str, slots: list[dict[str, Any]]) -> str:
        if not slots: return ""
        lines = ["<ACT_MEM>", f"mode: {kind}", "Use only current verified facts; never use older values."]
        for s in slots: lines.append(f"entity: {s.get('entity_key')}; value: {s.get('value') or s.get('content')}; evidence: {s.get('source_event_id')}")
        lines.append("Answer the user's question briefly and directly."); lines.append("</ACT_MEM>"); return "\n".join(lines)[:900]
    def prepare_question(self, question: str, stable_silence: bool = True) -> dict[str, Any]:
        kind = self.question_type(question); slots, scores, gate = self.retriever.retrieve(question, self.store.candidates(), kind)
        if not stable_silence: slots, scores, gate = [], [], {**gate, "accepted": False, "reason": "not_stable_silence"}
        card = self.render(question, kind, slots) if slots else ""
        return {"question": question, "question_type": kind, "retrieved_slots": slots, "scores": scores, "gate": gate, "inject": bool(card), "evidence_card": card, "evidence_ids": [s.get("memory_id") for s in slots], "trace_len": len(self.trace)}
    def snapshot(self): return {"store": self.store.snapshot(), "trace": self.trace}
