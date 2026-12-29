#!/usr/bin/env python3
"""Prepare original GPU source inputs in a NEW workspace. No GPU run is launched.
Open README_CN.md and the original committed workflow for the exact launch environment.
Phase 2 / restart preserve the historical sealed starting models and local evidence.
"""
from pathlib import Path
import argparse,hashlib,tarfile,shutil,json,os,sys,subprocess,shlex
r=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser()
p.add_argument('method',choices=['NL2','QVOT','GSOT100','GSOT12','VUOT100','VUOT12','VUOTrestart'])
p.add_argument('workspace')
p.add_argument('--libstd',default='/usr/lib/x86_64-linux-gnu/libstdc++.so.6.0.30')
p.add_argument('--python',default=sys.executable)
a=p.parse_args()
root=Path(a.workspace).resolve();root.mkdir(exist_ok=False,parents=True)
arc=r/'data'/'R342_Marmousi_Training_Only_Portability.tar.gz'
assert hashlib.sha256(arc.read_bytes()).hexdigest()=='76ddd51f0f1c1689f36c7b4efbb44f0314cd6ef7c24c56833562047ac70811ce'
with tarfile.open(arc) as t:
    assert all(m.isfile() and not Path(m.name).is_absolute() and '..' not in Path(m.name).parts for m in t.getmembers())
    t.extractall(root)
subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=root,check=True)
ids={'NL2':'51813037619','QVOT':'51245695067','GSOT100':'51599577521','VUOT100':'51599577521','GSOT12':'51609826315','VUOT12':'51609826315','VUOTrestart':'51812174290'}
src=r/'code'/('source_'+ids[a.method]);out=root/'results'
for path in src.iterdir():
    if path.suffix in ('.py','.cpp'):shutil.copy2(path,out/path.name)
if a.method=='NL2':
    shutil.copy2(r/'code/NL2_native_reference/native_reference.npz',out/'native_reference.npz')
if (out/'repair.cpp').exists():
    subprocess.run(['g++','-O3','-march=native','-fno-fast-math','-ffp-contract=off','-shared','-fPIC',str(out/'repair.cpp'),'-o',str(out/'repair.so')],check=True)
(root/'results/evidence').mkdir(exist_ok=True)
(root/'results/preflight').mkdir(parents=True,exist_ok=True)
env={**os.environ,'EXPECTED_CUFFT_SHA':'8e7f52f5eb42b28bac29943a1213d940bf4c59bf9f73027286474a7d8f7dc8a2'}
subprocess.run([a.python,str(r/'code/localize_paths.py'),str(root),str(Path(a.libstd).resolve(strict=True))],env=env,check=True)
print('Prepared verified historical source workspace:',root)
print('Original source workflows:',src)
print('Set PYTHONPATH=',str(root/'overlay'))
print('Set R307_ROOT=',str(root))
print('Set SWEEP_CORE=',str(root/'core_patched/libsweep_core.so'))
print('Set R335_TRAIN_INPUT=',str(root/'input/training_only.npz'))
print('Set TORCH_EXTENSIONS_DIR=',str(root/'torch_extensions'))
print('Set LD_PRELOAD=',str(Path(a.libstd).resolve()))
print('Read README_CN.md: local archived transport adapter optional, original GPU rerun not performed.')
