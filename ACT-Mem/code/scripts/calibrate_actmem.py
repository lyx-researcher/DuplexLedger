#!/usr/bin/env python3
"""Select write threshold on calibration_40 only."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from actmem.runtime import ACTMemController

def main():
 p=argparse.ArgumentParser(); p.add_argument('--data-root',required=True); p.add_argument('--checkpoint',required=True); p.add_argument('--output',required=True); p.add_argument('--device',default='cpu'); a=p.parse_args(); rows=[json.loads(x) for x in open(Path(a.data_root)/'splits/calibration/event_ledger.jsonl',encoding='utf-8') if x.strip()]; candidates=[]
 for tau in (.35,.45,.50,.55,.65,.75):
  c=ACTMemController(a.checkpoint,a.device,threshold=tau); sid=None; tp=fp=fn=0
  for r in sorted(rows,key=lambda x:(str(x['session_id']),int(x.get('event_index',0)))):
   if r['session_id']!=sid: sid=r['session_id']; c.reset()
   pred=c.observe_event(str(r['input'].get('noisy_transcript') or r['input'].get('gold_transcript','')),event_id=str(r['event_id']),event_index=int(r['event_index']),speaker=str(r['input'].get('speaker_observation','user')),addressee=str(r['input'].get('addressee_observation','assistant'))); gold=bool(r['target'].get('memory_eligible')); wrote=bool(pred['delta']['created'] or pred['delta']['updated']); tp+=gold and wrote; fp+=(not gold) and wrote; fn+=gold and not wrote
  precision=tp/max(1,tp+fp); recall=tp/max(1,tp+fn); f1=2*precision*recall/max(1e-9,precision+recall); candidates.append({'tau_write':tau,'precision':precision,'recall':recall,'f1':f1})
 selected=max(candidates,key=lambda x:x['f1']); value={'schema_version':'actmem-calibration-v1','split':'calibration','selected':selected,'candidates':candidates}; path=Path(a.output); path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(selected,ensure_ascii=False))
if __name__=='__main__': main()
