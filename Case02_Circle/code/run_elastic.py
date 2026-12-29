from pathlib import Path
import argparse,shutil,subprocess,sys,os
p=argparse.ArgumentParser();p.add_argument('--method',choices=['NL2','GSOT','VUOT','QVOT'],required=True);p.add_argument('--out',required=True);p.add_argument('--from-initial',action='store_true');a=p.parse_args()
code=Path(__file__).resolve().parent;data=code.parent/'data';out=Path(a.out).resolve()
os.environ.setdefault("QVOT_CASE_PARAMETERS",str(code.parent/"config/comparators.json"))
assert not out.exists() and out != code.parent and code.parent not in out.parents
out.mkdir(parents=True);work=out/'runtime';shutil.copytree(code,work)
def run(script,*args):
 subprocess.run([sys.executable,str(work/script),*map(str,args)],cwd=work,check=True)
if a.method=='QVOT':
 src=out/'stage_source';src.mkdir()
 if a.from_initial:run('coarse.py',src,data)
 else:shutil.copytree(data/'QVOT/coarse',src/'COARSE_BAND_TV')
 run('qvot_final.py',out/'results',data,src,*(['--fresh-coarse'] if a.from_initial else []))
else:
 if a.method=='VUOT':
  subprocess.run(['gcc','-O3','-shared','-fPIC','sdmm.c','-o','_sdmm.so','-l:libfftw3.so.3','-lm'],cwd=work,check=True)
 run('comparator.py',out/'results',data,a.method)
