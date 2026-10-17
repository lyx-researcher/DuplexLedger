from __future__ import annotations
import re
from typing import Any

OPS = ("WRITE", "UPDATE", "IGNORE", "RETAIN")
_NEG = ("do not save", "don't save", "side talk", "side conversation", "unrelated", "旁聊", "不要保存", "不需要保存")

def clean(x: Any) -> str:
    return re.sub(r"\s+", " ", str(x or "")).strip(" ,.;!?，。；！？")

def canonical_entity(entity: str) -> str:
    e = clean(entity).lower()
    e = re.sub(r"^(the|a|an|this|that)\s+", "", e)
    aliases = {"electricity": "electricity_cap", "electricity cap": "electricity_cap", "review time": "review_time", "call time": "call_time"}
    return aliases.get(e, re.sub(r"[^\w\u4e00-\u9fff]+", "_", e).strip("_") or "fact")

def extract_atomic_slots(text: str, event_id: str = "", event_index: int = 0, confidence: float = 1.0) -> list[dict[str, Any]]:
    """Conservative target-free proposal generator used by the runtime.

    The trainable model decides operation/commit; this function only proposes
    spans and deliberately drops explicit side-talk clauses.
    """
    text = clean(text)
    if not text or any(x in text.lower() for x in _NEG):
        # Keep a correction before a side-talk marker, if present.
        text = re.split(r"(?:but that|side detail|旁聊)", text, flags=re.I)[0]
    if not text: return []
    out, occupied = [], []
    pats = [
        r"(?:change|correct|update)\s+(?P<entity>[^,;.!?]+?)\s+to\s+(?P<value>[^,;.!?]+)",
        r"(?P<entity>[^,;.!?]+?)\s+was\s+(?:corrected|updated|changed)\s+to\s+(?P<value>[^,;.!?]+)",
        r"(?P<entity>[A-Za-z][A-Za-z0-9 _-]{1,40}?)\s+(?:is|=)\s+(?P<value>[^,;.!?]+)",
        r"(?P<entity>[\u4e00-\u9fff]{1,12})(?:是|为|改为|改成)(?P<value>[^，。；！？]+)",
    ]
    for pat in pats:
        for m in re.finditer(pat, text, re.I):
            if any(m.start() >= a and m.start() < b for a, b in occupied): continue
            ent, val = clean(m.group("entity")), clean(m.group("value"))
            if not ent or not val: continue
            occupied.append(m.span()); correction = any(w in m.group(0).lower() for w in ("change", "correct", "update", "corrected", "changed"))
            out.append({"memory_id": f"{event_id or event_index}_{len(out)}", "entity_key": canonical_entity(ent), "entity": ent, "value": val,
                        "content": f"{ent} was corrected to {val}" if correction else f"{ent}: {val}", "type": "correction" if correction else "fact",
                        "source_event_id": event_id, "event_index": int(event_index), "confidence": float(confidence), "status": "active", "supersedes": []})
    # Preserve non-assignment clauses as evidence only, but avoid side-talk.
    if not out and not any(x in text.lower() for x in _NEG):
        out.append({"memory_id": f"{event_id or event_index}_0", "entity_key": "episodic_event", "entity": "episodic_event", "value": text,
                    "content": text, "type": "episodic", "source_event_id": event_id, "event_index": int(event_index),
                    "confidence": float(confidence), "status": "active", "supersedes": []})
    return out

def normalize_slot(x: dict[str, Any], status: str = "active") -> dict[str, Any]:
    return {"memory_id": str(x.get("memory_id") or x.get("id") or "slot"), "entity_key": canonical_entity(str(x.get("entity_key") or x.get("entity") or "fact")),
            "entity": clean(x.get("entity") or x.get("entity_key") or "fact"), "value": clean(x.get("value") or x.get("content")),
            "content": clean(x.get("content") or x.get("value")), "type": str(x.get("type") or "episodic"),
            "source_event_id": x.get("source_event_id") or x.get("event_id"), "event_index": int(x.get("event_index", x.get("updated_at", 0)) or 0),
            "confidence": float(x.get("confidence", 1.0)), "status": str(x.get("status", status)), "supersedes": [str(v) for v in x.get("supersedes", [])],
            "is_distractor": bool(x.get("is_distractor", False)), "audibility": str(x.get("audibility", "user_audible")),
            "semantic_complete": bool(x.get("semantic_complete", True))}
