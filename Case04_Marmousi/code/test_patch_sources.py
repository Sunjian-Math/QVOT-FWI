#!/usr/bin/env python3
"""Compile each generated official workspace variant against the exact sealed source bytes."""
import argparse, hashlib, json
from pathlib import Path
from patch_formal_source import patch_source
p=argparse.ArgumentParser();p.add_argument("case",nargs="?",default=str(Path(__file__).resolve().parents[1]))
a=p.parse_args();C=Path(a.case).resolve()/ "code"
items=[("51813037619","r447_nl2.py","NL2",False,False),("51245695067","r420_pure.py","QVOT",False,False),
       ("51599577521","marmcomp_pure.py","GSOT100",False,False),("51599577521","marmcomp_pure.py","VUOT100",False,False),
       ("51609826315","marmcomp_pure.py","GSOT12",False,False),("51609826315","marmcomp_pure.py","GSOT12",True,False),
       ("51609826315","marmcomp_pure.py","VUOT12",False,False),("51609826315","marmcomp_pure.py","VUOT12",True,False),
       ("51812174290","marmcomp_pure.py","VUOTrestart",False,False),("51812174290","marmcomp_pure.py","VUOTrestart",False,True)]
out=[]
for run,fn,phase,fresh,restart in items:
    b=(C/("source_"+run)/fn).read_bytes()
    modified=patch_source(b.decode(),phase,fresh=fresh,fresh_restart=restart)
    compile(modified,f"{run}_{phase}.py","exec")
    out.append(dict(run=run,source=fn,phase=phase,fresh=fresh,fresh_restart=restart,original_sha256=hashlib.sha256(b).hexdigest(),patched_sha256=hashlib.sha256(modified.encode()).hexdigest()))
for name in ("replay.py","replay_phase.py","formal_control.py","fresh_vuot_state.py","patch_formal_source.py","local_archive_transport.py","local_cpu_gate.py","test_formal_stop.py"):
    p=C/name;compile(p.read_bytes(),str(p),"exec")
print(json.dumps({"variants":out,"status":"STATIC_SOURCE_COMPILE_PASS","new_GPU_runs":0},indent=2))

