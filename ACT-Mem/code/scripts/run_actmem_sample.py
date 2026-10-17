#!/usr/bin/env python3
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
import yaml
ROOT=Path(__file__).resolve().parents[3]; sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/"ACT-Mem/code"))
from actmem.minicpm_adapter import ACTMemMiniCPMAdapter
from evaluation.duplexledger_eval.io import read_json
from evaluation.duplexledger_eval.scheduler import DuplexLedgerScheduler

def main():
 p=argparse.ArgumentParser(); p.add_argument('--sample-id',required=True); p.add_argument('--checkpoint',required=True); p.add_argument('--data-root',type=Path,required=True); p.add_argument('--output-root',type=Path,required=True); p.add_argument('--manifest-root',type=Path,required=True); p.add_argument('--calibration',type=Path,default=None); p.add_argument('--tau-write',type=float,default=None); p.add_argument('--act-device',default='cuda'); p.add_argument('--overwrite',action='store_true'); a=p.parse_args(); gm=read_json(a.manifest_root/'manifest.json'); s=next(x for x in gm['samples'] if x.get('dialogue_id')==a.sample_id); mp=ROOT/s['interactive_manifest']; m=read_json(mp); cfg=ROOT/'configs/fair_full_duplex_protocol.yaml'; vadp=ROOT/'configs/vad.yaml'; metricsp=ROOT/'configs/metrics.yaml'; prot=yaml.safe_load(cfg.read_text()); metrics=yaml.safe_load(metricsp.read_text()); prot['metric_thresholds']=metrics; prot['_config_fingerprints']={'protocol_sha256':hashlib.sha256(cfg.read_bytes()).hexdigest(),'metrics_sha256':hashlib.sha256(metricsp.read_bytes()).hexdigest()}; vad=yaml.safe_load(vadp.read_text()); prof=yaml.safe_load((ROOT/'configs/model_profiles.yaml').read_text())['models']['minicpmo45']; out=a.output_root/'minicpmo45_actmem'/m['scenario']/m['sample_id']; out.mkdir(parents=True,exist_ok=True)
 if any(out.iterdir()) and not a.overwrite: print('skip existing',out); return
 tau=a.tau_write
 if tau is None and a.calibration and a.calibration.exists():
  calib=json.loads(a.calibration.read_text(encoding='utf-8')); tau=float(calib.get('selected',{}).get('tau_write',0.35))
 asr=prot.get('transcription',{}).get('command_template'); ad=ACTMemMiniCPMAdapter(act_checkpoint=Path(a.checkpoint),act_data_root=a.data_root,act_device=a.act_device,act_threshold=float(tau or 0.35),project_root=ROOT,output_dir=out,profile=prof,protocol_config=prot,vad_config=vad,language=m['language'],asr_command_template=asr); res=DuplexLedgerScheduler(project_root=ROOT,protocol_config=prot,vad_config=vad,metrics_config=metrics).run(manifest_path=mp,adapter=ad,output_dir=out,resume=False); print(json.dumps({'sample_id':a.sample_id,'ok':res.get('ok'),'output':str(out),'tau_write':float(tau or 0.35),'act_device':a.act_device},ensure_ascii=False))
if __name__=='__main__': main()
