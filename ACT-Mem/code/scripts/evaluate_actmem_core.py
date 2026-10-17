#!/usr/bin/env python3
"""Core diagnostic evaluation; not a replacement for the audio scorer."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from actmem.runtime import ACTMemController

def main():
 p=argparse.ArgumentParser(); p.add_argument('--data-root',required=True); p.add_argument('--checkpoint',required=True); p.add_argument('--split',default='validation'); p.add_argument('--output',required=True); p.add_argument('--device',default='cpu'); a=p.parse_args(); erows=[json.loads(x) for x in open(Path(a.data_root)/'splits'/a.split/'event_ledger.jsonl',encoding='utf-8') if x.strip()]; qrows=[json.loads(x) for x in open(Path(a.data_root)/'splits'/a.split/'qa_retrieval.jsonl',encoding='utf-8') if x.strip()]; by={}; c=ACTMemController(a.checkpoint,a.device); sid=None
 for r in sorted(erows,key=lambda x:(str(x['session_id']),int(x.get('event_index',0)))):
  if r['session_id']!=sid: sid=r['session_id']; c.reset()
  c.observe_event(str(r['input'].get('noisy_transcript') or r['input'].get('gold_transcript','')),event_id=str(r['event_id']),event_index=int(r['event_index']),speaker=str(r['input'].get('speaker_observation','user')),addressee=str(r['input'].get('addressee_observation','assistant'))); by[sid]=c.store.snapshot()
 hits=[]; clean=[]
 for r in qrows:
  c.reset(); snap=by.get(str(r['session_id']),{}); c.store.active={str(x['memory_id']):x for x in snap.get('active',[])}; plan=c.prepare_question(str(r['input'].get('noisy_question') or r['input'].get('question',''))); got=set(map(str,plan['evidence_ids'])); pos=set(map(str,r['target'].get('positive_memory_ids',[]))); forbidden=set(map(str,r['target'].get('forbidden_memory_ids',[]))); hits.append(float(bool(got&pos)) if pos else float(not got)); clean.append(float(not bool(got&forbidden)))
 value={'split':a.split,'questions':len(qrows),'retrieval_hit_rate':sum(hits)/max(1,len(hits)),'forbidden_clean_rate':sum(clean)/max(1,len(clean))}; path=Path(a.output); path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(value,ensure_ascii=False))
if __name__=='__main__': main()
