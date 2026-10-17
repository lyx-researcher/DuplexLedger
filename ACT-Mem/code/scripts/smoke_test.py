#!/usr/bin/env python3
import json, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from actmem.runtime import ACTMemController

# Use deterministic store transitions so this smoke test validates the
# transaction/version/retrieval protocol independently of an untrained model.
c=ACTMemController()
c.store.apply("WRITE", [{"memory_id":"m1","entity_key":"review_time","value":"end of the month","content":"review time: end of the month"}], event_id="e1", event_index=1, commit_probability=1.0)
c.store.apply("UPDATE", [{"memory_id":"m2","entity_key":"review_time","value":"Saturday morning","content":"review time was corrected to Saturday morning"}], event_id="e2", event_index=2, commit_probability=1.0)
c.store.apply("IGNORE", [{"memory_id":"m3","entity_key":"binder_cover","value":"side detail","content":"side detail should not be saved"}], event_id="e3", event_index=3, commit_probability=0.0)
q=c.prepare_question("What is the final value for review time?"); assert q["inject"] and any("Saturday" in str(s.get("value")) for s in q["retrieved_slots"])
d=c.prepare_question("Should side distractor information be saved into final memory?"); assert not d["inject"]
print(json.dumps({"ok":True,"latest":q,"distractor":d,"snapshot":c.snapshot()},ensure_ascii=False,indent=2))
