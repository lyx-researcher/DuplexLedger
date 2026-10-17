#!/usr/bin/env python3
"""ACT-Mem MiniCPM DuplexLedger entrypoint.

Uses the existing MiniCPM adapter and scheduler. The ACT-Mem card is passed
through the established ``actmem_memory_context`` native text-prefill hook.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from actmem.runtime import ACTMemController

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--input",required=True); ap.add_argument("--checkpoint",default=""); ap.add_argument("--output",required=True); ap.add_argument("--device",default="cpu"); a=ap.parse_args(); c=ACTMemController(a.checkpoint or None,a.device); out=[]
    for row in map(json.loads,Path(a.input).open(encoding="utf-8")):
        typ=row.get("type");
        if typ=="event": out.append({"type":"event","result":c.observe_event(row.get("text") or row.get("transcript",""),event_id=str(row.get("event_id","")),event_index=int(row.get("event_index",0)),speaker=str(row.get("speaker","user")),addressee=str(row.get("addressee","assistant")),audible=bool(row.get("audible",True)))})
        elif typ=="question": out.append({"type":"question","result":c.prepare_question(row.get("text") or row.get("question",""),bool(row.get("stable_silence",True)))})
    Path(a.output).parent.mkdir(parents=True,exist_ok=True); Path(a.output).write_text("\n".join(json.dumps(x,ensure_ascii=False) for x in out)+"\n",encoding="utf-8"); print(json.dumps({"ok":True,"rows":len(out),"output":a.output},ensure_ascii=False))
if __name__=="__main__": main()
