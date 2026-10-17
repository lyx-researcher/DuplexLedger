"""Thin ACT-Mem wrapper for the existing MiniCPM-o DuplexLedger adapter."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any
from .runtime import ACTMemController
try:
    from adapters.minicpmo45.adapter import MiniCPMO45FullDuplexAdapter
except ImportError:
    MiniCPMO45FullDuplexAdapter = object  # type: ignore

class ACTMemMiniCPMAdapter(MiniCPMO45FullDuplexAdapter):
    model_id = "minicpmo45_actmem"
    def __init__(self, *, act_checkpoint: Path, act_data_root: Path, act_device: str = "cpu", act_threshold: float = .35, **kwargs: Any):
        super().__init__(**kwargs); self.act = ACTMemController(str(act_checkpoint), act_device, threshold=act_threshold); self.root=Path(act_data_root); self.sid=""; self._actmem_events={}; self._actmem_questions={}; self.trace=[]
        for p in sorted((self.root/"splits").glob("*/event_ledger.jsonl")):
            for line in p.open(encoding="utf-8"):
                x=json.loads(line); self._actmem_events[(str(x.get("session_id")),str(x.get("event_id")))]=x
        for p in sorted((self.root/"splits").glob("*/qa_retrieval.jsonl")):
            for line in p.open(encoding="utf-8"):
                x=json.loads(line); self._actmem_questions[(str(x.get("session_id")),str(x.get("question_id")))]=x
    def start_session(self, sample_id: str) -> str:
        self.sid=str(sample_id); self.act.reset(); self.trace=[]; return super().start_session(sample_id)
    def send_audio_event(self, *, duration_s: float, stage: dict[str,Any]) -> dict[str,Any]:
        m=super().send_audio_event(duration_s=duration_s,stage=stage); eid=str(stage.get("event_id") or ""); row=self._actmem_events.get((self.sid,eid),{}); text=str(row.get("input",{}).get("noisy_transcript") or row.get("input",{}).get("gold_transcript") or "")
        if text:
            t=self.act.observe_event(text,event_id=eid,event_index=int(row.get("event_index",0)),speaker=str(stage.get("speaker","user")),addressee=str(stage.get("addressee","assistant"))); self.trace.append(t); m["actmem_event"]=t
        return m
    def answer_question(self, question: dict[str,Any], *, input_duration_s:float, start_timeout_s:float, answer_timeout_s:float) -> dict[str,Any]:
        qid=str(question.get("question_id") or ""); row=self._actmem_questions.get((self.sid,qid),{}); text=str(question.get("question") or question.get("input",{}).get("question") or row.get("input",{}).get("noisy_question") or ""); plan=self.act.prepare_question(text,True); enriched=dict(question); enriched["actmem_memory_context"]=plan["evidence_card"] if plan["inject"] else ""; out=super().answer_question(enriched,input_duration_s=input_duration_s,start_timeout_s=start_timeout_s,answer_timeout_s=answer_timeout_s); out["actmem_trace"]=plan; out["actmem_conditioning_path"]="native_streaming_prefill_text_list"; return out
    def write_artifacts(self, output_dir: Path) -> dict[str,Any]:
        base=super().write_artifacts(output_dir); (Path(output_dir)/"actmem_trace.json").write_text(json.dumps({"sample_id":self.sid,"controller":self.act.snapshot()},ensure_ascii=False,indent=2),encoding="utf-8"); return {**base,"actmem_checkpoint":"loaded"}
