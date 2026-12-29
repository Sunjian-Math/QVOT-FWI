#!/usr/bin/env python3
"""Dispatch the native frozen FWI workflows with external acquisition files."""
from pathlib import Path
import argparse, os, subprocess, sys, json, shutil, zipfile, shlex
ROOT=Path(__file__).resolve().parent
METHOD="QVOT"
# METHOD="NL2"
# METHOD="GSOT"
# METHOD="VUOT"
CASES={"layer":"Case01_ThreeLayer","circle":"Case02_Circle","square":"Case03_SquareNoise","marmousi":"Case04_Marmousi"}
METHODS=("QVOT","NL2","GSOT","VUOT")
def stage(case,archive,dest):
    name=CASES[case];shutil.copytree(ROOT/name,dest)
    with zipfile.ZipFile(archive) as z:
        for n in z.namelist():
            parts=Path(n).parts
            if name not in parts or n.endswith("/"):continue
            rel=Path(*parts[parts.index(name)+1:]);r=rel.parts
            if not r or ".." in r or rel.is_absolute():raise ValueError(n)
            allowed=(r[0]=="data" or (case=="square" and r[:2]==("code","runtime") and rel.suffix in (".npz",".npy",".json")) or (case=="marmousi" and (r[0]=="evidence" or str(rel) in ("code/NL2_native_reference/native_reference.npz","config/source_and_stop.json"))))
            if not allowed or (case=="circle" and r[:2]==("data","QVOT")):continue
            p=dest/rel
            if p.exists():continue
            p.parent.mkdir(parents=True,exist_ok=True)
            with z.open(n) as src,p.open("wb") as dst:shutil.copyfileobj(src,dst)
    return dest
def plan(case,method,path,out,condition):
    code=path/"code"
    if case=="layer":return [code/"replay.py","--method",method,"--out",out]
    if case=="circle":return [code/"run_elastic.py","--method",method,"--out",out,"--from-initial"]
    if case=="square":
        if condition not in json.loads((path/"config/cases.json").read_text()):raise ValueError(condition)
        return [code/"replay_first_hit.py","--method",method.lower(),"--case",condition,"--out",out]
    return [code/"replay.py",method,out,"--execute"]
def config_check(case,method,source):
    if case=="layer":cfg=json.loads((source/"config/methods.json").read_text())[method]["config"]
    elif case=="circle":cfg={} if method=="QVOT" else json.loads((source/"config/comparators.json").read_text())[method]
    elif case=="square":cfg=json.loads((source/"config/rule_and_methods.json").read_text())["methods"][method.lower()]
    else:cfg=json.loads((source/"config"/(method+".json")).read_text()).get("native_data_parameters",{})
    missing=[key for key,val in cfg.items() if val is None]
    if missing:raise ValueError("Missing configuration values: "+", ".join(missing))
def main():
    p=argparse.ArgumentParser();p.add_argument("--case",choices=tuple(CASES),default="layer");p.add_argument("--method",choices=METHODS,default=METHOD);p.add_argument("--archive",type=Path);p.add_argument("--out",type=Path,required=True);p.add_argument("--condition",default="formal_clean");p.add_argument("--execute",action="store_true");a=p.parse_args()
    source=ROOT/CASES[a.case];out=a.out.resolve()
    if out.exists() or ROOT in out.parents:raise ValueError("Use a new output directory outside this source package.")
    if a.execute:config_check(a.case,a.method,source)
    if a.archive:
        dest=out.parent/(out.name+"-inputs")
        if a.execute:source=stage(a.case,a.archive,dest)
    cmd=[sys.executable,"-B",*map(str,plan(a.case,a.method,source,out,a.condition))]
    print(shlex.join(cmd),flush=True)
    if not a.execute:return
    if not (source/"data").is_dir():p.error("Supply --archive or place matching inputs in the case data directory.")
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",QVOT_CASE_PARAMETERS=str(source/"config/comparators.json"))
    subprocess.run(cmd,cwd=source,env=env,check=True)
    if a.case=="square":
        subprocess.run([sys.executable,"-B",str(source/"code/score_new_square_checkpoint.py"),"--case",a.condition,"--output-dir",str(out)],cwd=source,env=env,check=True)
if __name__=="__main__":main()
