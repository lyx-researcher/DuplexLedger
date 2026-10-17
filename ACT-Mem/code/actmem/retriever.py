from __future__ import annotations
import math, re
from typing import Any
import torch
import torch.nn.functional as F
from .encoder import HashTextEncoder

class TypedRetriever(torch.nn.Module):
    def __init__(self, hidden_size: int = 128):
        super().__init__(); self.encoder = HashTextEncoder(hidden_size); self.q = torch.nn.Linear(hidden_size, hidden_size); self.k = torch.nn.Linear(hidden_size, hidden_size)
        self.recency = torch.nn.Parameter(torch.tensor(.05)); self.confidence = torch.nn.Parameter(torch.tensor(.2)); self.penalty = torch.nn.Parameter(torch.tensor(1.0))
    @staticmethod
    def _terms(x: str) -> set[str]: return set(re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]", str(x).lower()))
    def score(self, question: str, slots: list[dict[str, Any]]) -> torch.Tensor:
        if not slots: return torch.empty(0, device=self.recency.device)
        q = F.normalize(self.q(self.encoder([question]))[0], dim=-1); texts = [f"{s.get('entity_key','')} {s.get('value','')} {s.get('content','')}" for s in slots]; k = F.normalize(self.k(self.encoder(texts)), dim=-1)
        now = max(int(s.get("event_index", 0)) for s in slots); rec = torch.tensor([math.exp(-float(self.recency.detach()) * max(0, now-int(s.get("event_index",0)))) for s in slots], device=q.device); conf = torch.tensor([float(s.get("confidence",1)) for s in slots], device=q.device)
        bad = torch.tensor([1. if s.get("status") != "active" or s.get("is_distractor") else 0. for s in slots], device=q.device)
        lexical = torch.tensor([len(self._terms(question) & self._terms(texts[i])) / max(1, len(self._terms(question))) for i in range(len(slots))], device=q.device)
        return k @ q + .35 * lexical + self.confidence * conf - self.penalty * bad + .1 * rec
    def forward(self, question: str, slots: list[dict[str, Any]]) -> torch.Tensor:
        return self.score(question, slots)
    @torch.no_grad()
    def retrieve(self, question: str, slots: list[dict[str, Any]], kind: str, top_k: int | None = None):
        if kind == "distractor_ignore": return [], [], {"accepted": False, "reason": "negative_memory_question"}
        scores = self.score(question, slots); k = top_k or (2 if kind == "latest_value_qa" else 8 if kind == "final_summary_qa" else 4)
        if not len(slots): return [], [], {"accepted": False, "reason": "empty_store"}
        order = torch.argsort(scores, descending=True)[:k].tolist(); selected = [slots[i] for i in order]; vals = [float(scores[i]) for i in order]
        margin = vals[0] - vals[1] if len(vals)>1 else float("inf"); accepted = bool(vals and (vals[0] > -.5 or margin > .05))
        if kind == "latest_value_qa" and selected: selected = [max(selected, key=lambda x: int(x.get("event_index",0)))]
        return selected if accepted else [], vals if accepted else [], {"accepted": accepted, "top_score": vals[0] if vals else -float("inf"), "margin": margin, "kind": kind}
