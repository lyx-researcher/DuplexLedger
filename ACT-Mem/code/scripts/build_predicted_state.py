#!/usr/bin/env python3
"""Chronologically roll out ACT-Mem without reading target memory at inference."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from actmem.runtime import ACTMemController

def main():
 p=argparse.ArgumentParser(); p.add_argument('--data-root',required=True); p.add_argument('--checkpoint',required=True); p.add_argument('--output-dir',required=True); p.add_argument('--split',nargs='+',default=['train','validation']); p.add_argument('--device',default='cpu'); a=p.parse_args(); out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
 for split in a.split:
  rows=[json.loads(x) for x in open(Path(a.data_root)/'splits'/split/'event_ledger.jsonl',encoding='utf-8') if x.strip()]; rows.sort(key=lambda x:(str(x['session_id']),int(x.get('event_index',0)))); c=ACTMemController(a.checkpoint,a.device); sid=None; traces=[]
  for r in rows:
   if r['session_id']!=sid: sid=r['session_id']; c.reset()
   x=c.observe_event(str(r['input'].get('noisy_transcript') or r['input'].get('gold_transcript','')),event_id=str(r['event_id']),event_index=int(r['event_index']),speaker=str(r['input'].get('speaker_observation','user')),addressee=str(r['input'].get('addressee_observation','assistant')))
   traces.append({'session_id':sid,'event_id':r['event_id'],'event_index':r['event_index'],'prediction':x,'memory_state':c.store.snapshot()})
  path=out/f'{split}_predicted_state.jsonl'; path.write_text('\n'.join(json.dumps(x,ensure_ascii=False) for x in traces)+'\n',encoding='utf-8'); print(json.dumps({'split':split,'rows':len(traces),'output':str(path)},ensure_ascii=False))
if __name__=='__main__': main()
