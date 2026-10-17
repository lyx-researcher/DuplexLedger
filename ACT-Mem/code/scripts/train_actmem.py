#!/usr/bin/env python3
"""Train ACT-Mem controller/retriever. MiniCPM is intentionally absent."""
from __future__ import annotations
import argparse, json, random, sys, os
from pathlib import Path
import torch
from torch import nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
ROOT=Path(__file__).resolve().parents[3]; sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from actmem.model import ACTMemModel
from actmem.retriever import TypedRetriever
from actmem.slots import OPS

def load(p): return [json.loads(x) for x in Path(p).open(encoding="utf-8") if x.strip()]

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--data-root",default=os.environ.get("ACTMEM_DATA_ROOT", "")); ap.add_argument("--output-dir",required=True); ap.add_argument("--checkpoint",default=""); ap.add_argument("--stage",choices=("joint","adapt"),default="joint"); ap.add_argument("--hidden-size",type=int,default=128); ap.add_argument("--epochs",type=int,default=5); ap.add_argument("--adapt-epochs",type=int,default=2); ap.add_argument("--batch-size",type=int,default=32); ap.add_argument("--lr",type=float,default=3e-4); ap.add_argument("--max-steps",type=int,default=0); ap.add_argument("--seed",type=int,default=20260907); a=ap.parse_args();
    if not a.data_root: ap.error("--data-root or ACTMEM_DATA_ROOT is required")
    random.seed(a.seed); torch.manual_seed(a.seed)
    world=int(os.environ.get("WORLD_SIZE","1")); rank=int(os.environ.get("RANK","0")); local=int(os.environ.get("LOCAL_RANK",rank))
    if world>1 and not dist.is_initialized(): dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
    if torch.cuda.is_available(): torch.cuda.set_device(local); dev=torch.device("cuda",local)
    else: dev=torch.device("cpu")
    events=load(Path(a.data_root)/"splits/train/event_ledger.jsonl"); qa=load(Path(a.data_root)/"splits/train/qa_retrieval.jsonl")
    if world>1:
        # Pad before rank slicing so every DDP worker executes the same number
        # of collectives, including the last batch.
        def shard(values):
            need=(-len(values)) % world
            padded=values + values[:need]
            return padded[rank::world]
        events,qa=shard(events),shard(qa)
    model=ACTMemModel(a.hidden_size).to(dev); ret=TypedRetriever(a.hidden_size).to(dev)
    if a.checkpoint:
        p=torch.load(a.checkpoint,map_location="cpu",weights_only=False); cfg=p.get("args",{}); hs=int(cfg.get("hidden_size",a.hidden_size)); model=ACTMemModel(hs).to(dev); ret=TypedRetriever(hs).to(dev); model.load_state_dict(p.get("model",{}),strict=False); ret.load_state_dict(p.get("retriever",{}),strict=False)
    if a.stage=="adapt":
        for p in model.parameters(): p.requires_grad=False
    model_runner=DDP(model,device_ids=[local] if dev.type=="cuda" else None,find_unused_parameters=False) if world>1 and a.stage=="joint" else model
    ret_runner=DDP(ret,device_ids=[local] if dev.type=="cuda" else None,find_unused_parameters=True) if world>1 and a.stage=="adapt" else ret
    params=[p for p in list(model.parameters())+list(ret.parameters()) if p.requires_grad]; opt=torch.optim.AdamW(params,lr=a.lr,weight_decay=.01); epochs=a.epochs if a.stage=="joint" else a.adapt_epochs; step=0; best=1e9; out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
    for ep in range(epochs):
        random.shuffle(events); random.shuffle(qa); total=0.; n=0; model.train(); ret.train()
        for st in range(0,len(events),a.batch_size) if a.stage=="joint" else []:
            rows=events[st:st+a.batch_size]; texts=[r["input"].get("noisy_transcript") or r["input"].get("gold_transcript","") for r in rows]; pred=model_runner(texts); labels=torch.tensor([OPS.index(str(r["target"].get("operation","RETAIN"))) for r in rows],device=dev); addr=torch.tensor([1 if r["target"].get("addressee_target","assistant")=="assistant" else 0 for r in rows],device=dev); complete=torch.tensor([1 if r["target"].get("memory_eligible",False) else 0 for r in rows],device=dev)
            loss=nn.functional.cross_entropy(pred["operation_logits"],labels,weight=torch.tensor([1.,1.5,1.4,.8],device=dev))+0.3*nn.functional.cross_entropy(pred["addressee_logits"],addr)+0.3*nn.functional.cross_entropy(pred["complete_logits"],complete)+0.2*nn.functional.binary_cross_entropy(pred["confidence"],complete.float())
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(params,1.0); opt.step(); total+=float(loss.detach()); n+=1; step+=1
            if a.max_steps and step>=a.max_steps: break
        # Retrieval is trained against positive/hard-negative memory ids.
        if not (a.max_steps and step>=a.max_steps):
            for st in range(0,len(qa),a.batch_size):
                rows=qa[st:st+a.batch_size]; losses=[]
                for r in rows:
                    q=str(r.get("input",{}).get("noisy_question") or r.get("input",{}).get("question","")); ctx=r.get("memory_context",{}); slots=list(ctx.get("active_memory_items",[]))+list(ctx.get("superseded_memory_items",[]))+list(ctx.get("distractor_memory_items",[])); scores=ret_runner(q,slots)
                    if not len(scores): continue
                    pos=set(map(str,r.get("target",{}).get("positive_memory_ids",[]))); neg=set(map(str,r.get("target",{}).get("forbidden_memory_ids",[])+r.get("target",{}).get("hard_negative_memory_ids",[])+r.get("target",{}).get("distractor_memory_ids",[]))); labels=torch.tensor([1. if str(s.get("memory_id")) in pos else 0. for s in slots],device=dev); l=nn.functional.binary_cross_entropy_with_logits(scores,labels)
                    if pos and neg:
                        ps=[scores[i] for i,s in enumerate(slots) if str(s.get("memory_id")) in pos]; ns=[scores[i] for i,s in enumerate(slots) if str(s.get("memory_id")) in neg]; l=l+0.5*torch.stack([nn.functional.relu(.25-p+n) for p in ps for n in ns]).mean()
                    losses.append(l)
                if losses:
                    loss=torch.stack(losses).mean(); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(params,1.0); opt.step(); total+=float(loss.detach()); n+=1
        payload={"model":model.state_dict(),"retriever":ret.state_dict(),"args":vars(a),"epoch":ep,"train_loss":total/max(1,n)}
        if rank==0:
            torch.save(payload,out/"last.pt"); torch.save(payload,out/"best.pt"); print(f"epoch={ep+1} loss={payload['train_loss']:.4f}",flush=True)
        if world>1: dist.barrier()
        if a.max_steps and step>=a.max_steps: break
    if world>1: dist.destroy_process_group()

if __name__=="__main__": main()
