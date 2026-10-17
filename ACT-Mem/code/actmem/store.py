from __future__ import annotations
import copy
from dataclasses import dataclass, field
from typing import Any
from .slots import normalize_slot

@dataclass
class TransactionalMemory:
    max_slots: int = 32
    active: dict[str, dict[str, Any]] = field(default_factory=dict)
    superseded: dict[str, dict[str, Any]] = field(default_factory=dict)
    uncertain: dict[str, dict[str, Any]] = field(default_factory=dict)
    pending: dict[str, dict[str, Any]] = field(default_factory=dict)
    def reset(self): self.active.clear(); self.superseded.clear(); self.uncertain.clear(); self.pending.clear()
    def _commit_slot(self, slot: dict[str, Any], op: str) -> dict[str, list[str]]:
        s = normalize_slot(slot); sid, key = s["memory_id"], s["entity_key"]; old = []
        if op == "UPDATE": old = [x["memory_id"] for x in self.active.values() if x.get("entity_key") == key and int(x.get("event_index", 0)) < int(s.get("event_index", 0))]
        if old:
            old_id = max(old, key=lambda x: int(self.active[x].get("event_index", 0))); prev = self.active.pop(old_id); prev["status"] = "superseded"; prev["superseded_by"] = sid; self.superseded[old_id] = prev; s["supersedes"] = [old_id]
        self.active[sid] = s; self.uncertain.pop(sid, None); return {"created": [] if old else [sid], "updated": [sid] if old else [], "superseded": old, "aborted": []}
    def apply(self, operation: str, slots: list[dict[str, Any]], *, event_id: str = "", event_index: int = 0, commit_probability: float = 1.0, threshold: float = .35) -> dict[str, Any]:
        op = str(operation).upper(); result = {"created": [], "updated": [], "superseded": [], "aborted": [], "uncertain": []}
        for raw in slots:
            s = normalize_slot({**raw, "source_event_id": raw.get("source_event_id") or event_id, "event_index": event_index, "confidence": min(float(raw.get("confidence", 1)), commit_probability)})
            if op in ("IGNORE", "RETAIN") or commit_probability < threshold:
                s["status"] = "uncertain"; self.uncertain[s["memory_id"]] = s; result["aborted" if op == "IGNORE" else "uncertain"].append(s["memory_id"]); continue
            d = self._commit_slot(s, op)
            for k in result: result[k].extend(d.get(k, []))
        self._trim(); return result
    def _trim(self):
        if len(self.active) <= self.max_slots: return
        old = sorted(self.active.values(), key=lambda x: (float(x.get("confidence", 0)), int(x.get("event_index", 0))))[:len(self.active)-self.max_slots]
        for s in old: self.active.pop(s["memory_id"], None); s["status"] = "uncertain"; self.uncertain[s["memory_id"]] = s
    def candidates(self, include_superseded: bool = False, include_uncertain: bool = False) -> list[dict[str, Any]]:
        v = list(self.active.values())
        if include_superseded: v += list(self.superseded.values())
        if include_uncertain: v += list(self.uncertain.values())
        return copy.deepcopy(v)
    def snapshot(self): return {"active": list(self.active.values()), "superseded": list(self.superseded.values()), "uncertain": list(self.uncertain.values())}
