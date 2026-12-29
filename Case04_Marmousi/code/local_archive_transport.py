#!/usr/bin/env python3
"""Offline-only transport adapter. Original solver and objective code are unchanged.
Reads archived original run receipts and checkpoint blobs; never fabricates GitHub status or contacts an external service.
Local independent CPU gate is invoked by a fresh process. All acknowledgements and new checkpoints are local files.
"""
import os,json,base64,hashlib,io,re,subprocess,sys
from pathlib import Path
C=Path(os.environ['MARM_CASE_PACKAGE']).resolve()
L=Path(os.environ['MARM_LOCAL_TRANSPORT']).resolve();L.mkdir(parents=True,exist_ok=True)
method=os.environ['COMPARATOR']; node=int(os.environ['NODE_ID'])
phase=os.environ['MARM_REPLAY_STAGE']
def sha(b):return hashlib.sha256(b).hexdigest()
def req(path,method='GET',data=None,missing=False):
    assert method=='GET' and data is None,"Offline replay cannot publish or mutate external services"
    if path.startswith('/actions/runs/'):
        p=C/'evidence/original_action_metadata'/('run_'+path.rsplit('/',1)[-1]+'.json')
    elif path.startswith('/actions/jobs/'):
        p=C/'evidence/original_action_metadata'/('job_'+path.rsplit('/',1)[-1]+'.json')
    elif path.startswith('/contents/'):
        item,ref=path.split('?',1)
        item=item.removeprefix('/contents/')
        d=C/'evidence/VUOT/restart_273'
        names={'live_input/terminal.json':'original_failed_run_terminal_273.json','live_input/0273.npz':'original_273_input.npz','live_input/0100.npz':'original_100_input_in_formal300.npz','pilot_receipt.json':'r444_pilot_receipt.json'}
        p=d/names[item]
        b=p.read_bytes()
        return dict(encoding='base64',content=base64.b64encode(b).decode(),sha=hashlib.sha1(('blob %d\0'%len(b)).encode()+b).hexdigest())
    else:raise KeyError(path)
    return json.loads(p.read_text())
def previous(n,path):
    if os.environ.get("MARM_FRESH_PREFIX"):
        root=Path(os.environ["MARM_FRESH_PREFIX"]).resolve(strict=True)
        p=root/"local_transport"/str(n)/path
        # Actual newly computed phase1 output only, never the frozen reference.
        return p.read_bytes()
    d=C/'evidence'/method
    if path=='live_input/terminal.json':return (d/'original_phase_100_terminal.json').read_bytes()
    if path=='live_input/0100.npz':return (d/'live_0100.npz').read_bytes()
    if path.endswith('-0100.json') and 'live_ack/' in path:return (d/'ack_0100.json').read_bytes()
    if path.endswith('-0273.json'):return (C/'evidence/VUOT/restart_273/score_0273.json').read_bytes()
    raise KeyError((n,path))
def init(n):(L/str(n)).mkdir(exist_ok=True)
def put(n,path,data):
    f=L/str(n)/path;f.parent.mkdir(parents=True,exist_ok=True);tmp=f.with_suffix(f.suffix+'.tmp')
    tmp.write_bytes(data);tmp.replace(f)
def put_json(n,path,data):put(n,path,json.dumps(data,allow_nan=False).encode())
def get(n,path):
    f=L/str(n)/path
    if f.is_file():return f.read_bytes()
    if n=='score' and path.startswith('live_ack/'):
        hit=re.fullmatch(r'live_ack/s([13])-(\d{4})\.json',path)
        assert hit and int(hit[1])==node
        k=int(hit[2]);inp=L/str(node)/f'live_input/{k:04}.npz'
        if not inp.is_file():return None
        gate=subprocess.check_output([sys.executable,'-B',str(C/'code/local_cpu_gate.py'),str(C),str(L),str(node),str(k),phase,method],env={**os.environ,'CUDA_VISIBLE_DEVICES':'','LD_PRELOAD':''})
        ans=json.loads(gate);put_json('score',path,ans);return json.dumps(ans).encode()
    return None

