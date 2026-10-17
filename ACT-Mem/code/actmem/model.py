from __future__ import annotations
from typing import Any
import torch
from torch import nn
from .encoder import HashTextEncoder
from .slots import OPS, extract_atomic_slots

class ACTMemModel(nn.Module):
    """Small trainable controller; the full-duplex base is never a submodule."""
    def __init__(self, hidden_size: int = 128):
        super().__init__(); self.hidden_size = hidden_size; self.encoder = HashTextEncoder(hidden_size)
        self.gru = nn.GRUCell(hidden_size, hidden_size); self.operation = nn.Linear(hidden_size, 4)
        self.addressee = nn.Linear(hidden_size, 2); self.complete = nn.Linear(hidden_size, 2); self.confidence = nn.Linear(hidden_size, 1)
    def forward(self, texts: list[str], state: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        z = self.encoder(texts); state = z.new_zeros(z.shape) if state is None else state
        h = self.gru(z, state); return {"hidden": h, "state": h, "operation_logits": self.operation(h), "addressee_logits": self.addressee(h), "complete_logits": self.complete(h), "confidence": torch.sigmoid(self.confidence(h)).squeeze(-1)}
    @torch.no_grad()
    def predict_event(self, text: str, event_id: str = "", event_index: int = 0, state: torch.Tensor | None = None) -> dict[str, Any]:
        o = self.forward([text], state); op = OPS[int(o["operation_logits"].argmax(-1)[0])]; addr = int(o["addressee_logits"].argmax(-1)[0]); comp = int(o["complete_logits"].argmax(-1)[0]); conf = float(o["confidence"][0])
        return {"operation": op, "predicted_operation": op, "addressee": "assistant" if addr else "other", "complete": bool(comp), "confidence": conf, "commit_probability": conf * (1.0 if addr else 0.0) * (1.0 if comp else .5), "predicted_slots": extract_atomic_slots(text, event_id, event_index, conf), "state": o["state"].detach()}
