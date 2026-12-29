#!/usr/bin/env python3
"""Internal phase launcher; official entry is replay.py. No GPU execution without --execute."""
import os,sys,time,json,argparse,subprocess,shlex,shutil,hashlib
from pathlib import Path
P=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser()
p.add_argument('method',choices=['NL2','QVOT','GSOT100','GSOT12','VUOT100','VUOT12','VUOTrestart'])
p.add_argument('workspace')
p.add_argument('--python',default=sys.executable)
p.add_argument('--libstd',default='/usr/lib/x86_64-linux-gnu/libstdc++.so.6.0.30')
p.add_argument('--execute',action='store_true')
a=p.parse_args();R=Path(a.workspace).resolve()
script=P/'code/prepare_gpu_replay.py'
subprocess.run([a.python,str(script),a.method,str(R),'--python',a.python,'--libstd',a.libstd],check=True)
O=R/'results'
m=a.method
env=dict(os.environ)
env.update(PYTHONPATH=str(R/'overlay'),R307_ROOT=str(R),SWEEP_CORE=str(R/'core_patched/libsweep_core.so'),R335_TRAIN_INPUT=str(R/'input/training_only.npz'),TORCH_EXTENSIONS_DIR=str(R/'torch_extensions'),LD_PRELOAD=str(Path(a.libstd).resolve()),CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',PYTHONOPTIMIZE='0',NIGHT_DEADLINE=str(time.time()+48*3600),MARM_CASE_PACKAGE=str(P),MARM_LOCAL_TRANSPORT=str(R/'local_transport'),MARM_REPLAY_STAGE=m,GITHUB_RUN_ID='offline-replay',GITHUB_RUN_ATTEMPT='1')
anchor=dict(eps=[81.6,115.2,216.],species=[.112,.04,.01625],shot=[.26,.2,.16],receiver=[1.4,3.,5.1],time=[45.5625,40.5,72.9],source='R385 S3 q_mix_time_receiver',frozen=True,clean=True)
if m=='NL2':
    anchor.update(receiver=[1.4,3.,6.],time=[45.5625,40.5,60.75],source='matched L2 control, Q reference reporting only');anchor.pop('clean',None)
    env.update(MODE='nl2_formal300',NODE_ID='2')
    cmd=[a.python,'-u',str(O/'r447_nl2.py'),'nl2_formal300','--arm','nl2_formal300']
elif m=='QVOT':
    env.update(MODE='local300',NODE_ID='3')
    cmd=[a.python,'-u',str(O/'r420_pure.py'),'local300','--arm','s3arm39']
else:
    method='GSOT' if m.startswith('GSOT') else 'VUOT'
    mode='gsotpilot' if method=='GSOT' else 'vuotpilot';node='1' if method=='GSOT' else '3'
    env.update(MODE=mode,NODE_ID=node,COMPARATOR=method)
    # Separate original transport is preserved in package; only this workspace uses local archived receipt readers.
    (O/'marmcomp_live.py').rename(O/'marmcomp_live_original.py')
    shutil.copy2(P/'code/local_archive_transport.py',O/'marmcomp_live.py')
    if m=='VUOTrestart' and not os.environ.get("MARM_FRESH_RESTART_PREFIX"):
        localhome=R/'sandbox_home';arm=localhome/'results/marmcomp-formal300-51609826315-1-s3/results/arm_vuot'
        arm.mkdir(parents=True)
        src=P/'evidence/VUOT/restart_273'
        with (arm.parent/'MANIFEST_pure.sha256').open('w') as f:
            for name in ['stage_receipts.json','preconditioner_stage2.npy','variable_scale_stage2.npy','raw_gradient_12Hz.npy','velocity_0100.npy','velocity_0273.npy']:
                shutil.copy2(src/name,arm/name);h=hashlib.sha256((arm/name).read_bytes()).hexdigest()
                f.write(h+'  arm_vuot/'+name+'\n')
        env['HOME']=str(localhome)
    cmd=[a.python,'-u',str(O/'marmcomp_pure.py'),mode]
env['ANCHOR_CONFIG']=json.dumps(anchor)
from patch_formal_source import install
install(P,R,m)
keys=['PYTHONPATH','R307_ROOT','SWEEP_CORE','R335_TRAIN_INPUT','TORCH_EXTENSIONS_DIR','LD_PRELOAD','CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','PYTHONNOUSERSITE','PYTHONDONTWRITEBYTECODE','PYTHONOPTIMIZE','NIGHT_DEADLINE','MARM_CASE_PACKAGE','MARM_LOCAL_TRANSPORT','MARM_REPLAY_STAGE','MARM_FRESH_PREFIX','MARM_FRESH_RESTART_PREFIX','GITHUB_RUN_ID','GITHUB_RUN_ATTEMPT','MODE','NODE_ID','COMPARATOR','HOME','ANCHOR_CONFIG']
runfile=R/'run_formal_phase.sh'
runfile.write_text('#!/bin/bash\nset -euo pipefail\n'+'\n'.join('export '+k+'='+shlex.quote(env[k]) for k in keys if k in env)+'\n'+shlex.join(cmd)+'\n')
runfile.chmod(0o700)
print('Prepared',runfile,'; no GPU process launched.' if not a.execute else '; explicitly requested GPU run.')
if a.execute: subprocess.run(cmd,env=env,cwd=R,check=True)

