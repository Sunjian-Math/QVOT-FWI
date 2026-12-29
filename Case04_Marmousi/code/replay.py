#!/usr/bin/env python3
"""Case04 official replay entry: frozen CPU evidence or explicitly requested new GPU inversion."""
import argparse, hashlib, json, os, subprocess, sys, time
from pathlib import Path
P=Path(__file__).resolve().parents[1]

def atomic(p,obj):
    q=p.with_suffix(".tmp");q.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n");q.replace(p)

def offline(python):
    # Uses the immutable original result arrays and accepted-step scalar audit.
    subprocess.run([python,"-B",str(P/"code/verify_frozen.py")],cwd=P,check=True)
    print((P/"metrics.csv").read_text(),end="")
    print("FROZEN_DATA_REPLAY_PASS: no GPU, no optimizer run.")

def score_final(path,truth,k,status,report):
    # Truth is opened only AFTER the online solver has terminated.
    import numpy as np
    from scipy.ndimage import uniform_filter
    a=np.load(path,allow_pickle=False);t=np.load(truth,allow_pickle=False).astype(np.float64)
    assert a.shape==t.shape==(141,681) and a.dtype==np.float64 and np.isfinite(a).all()
    e=a-t
    mu=uniform_filter(a,7);mt=uniform_filter(t,7)
    va=49/48*(uniform_filter(a*a,7)-mu*mu);vt=49/48*(uniform_filter(t*t,7)-mt*mt);cv=49/48*(uniform_filter(a*t,7)-mu*mt)
    c1=(.01*np.ptp(t))**2;c2=(.03*np.ptp(t))**2
    ss=((2*mu*mt+c1)*(2*cv+c2)/((mu*mu+mt*mt+c1)*(va+vt+c2)))
    return dict(step=k,status=status,RMSE_m_s=float(np.sqrt(np.mean(e*e))),relative_L2_percent=float(100*np.linalg.norm(e)/np.linalg.norm(t)),SSIM=float(ss[3:-3,3:-3].mean()),deep_RMSE_m_s=float(np.sqrt(np.mean(e[80:]*e[80:]))),model_sha256=hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest(),model_file=str(path),online_stop_record=report)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("method",choices=["offline","NL2","GSOT","VUOT","QVOT"])
    p.add_argument("workspace",nargs="?")
    p.add_argument("--python",default=sys.executable)
    p.add_argument("--libstd",default="/usr/lib/x86_64-linux-gnu/libstdc++.so.6.0.30")
    p.add_argument("--mode",choices=["fresh","historical-prefix"],default="fresh")
    p.add_argument("--execute",action="store_true")
    a=p.parse_args()
    if a.method=="offline":
        if a.execute or a.workspace or a.mode!="fresh":p.error("offline mode does not take workspace/--execute/--mode")
        return offline(a.python)
    if not a.workspace:p.error("new GPU workspace is required")
    if not a.execute:
        print("No GPU launched. To reproduce from the original common initial model, append --execute; frozen-data reproduction: python code/replay.py offline")
        return
    root=Path(a.workspace).resolve();root.mkdir(parents=True,exist_ok=False)
    m=a.method;start=time.monotonic();rows=[]
    journal={"method":m,"replay_mode":a.mode,"execution_kind":"new_GPU_explicit_opt_in","frequency_Hz":[3,6,12],"accepted_step_caps":[25,75,200],"final_rule":{"window":5,"consecutive_confirmation_windows":16,"confirmation_span":20,"objective_relative":.02,"cumulative_physical_model_relative":.0013},"historical_first_stops_are_not_programmed_as_targets":True,"phases":rows}
    env={**os.environ,"PYTHONDONTWRITEBYTECODE":"1"}
    for field in ("MARM_FRESH_PREFIX","MARM_FRESH_RESTART_PREFIX"):env.pop(field,None)
    def save():
        journal["total_subprocess_wall_elapsed_s_including_setup_and_local_CPU_checks"]=time.monotonic()-start
        atomic(root/"replay_session.json",journal)
    def phase(name,prior=None,restart=None):
        path=root/name;tmp=root/(name+".log")
        childenv=dict(env)
        if prior:childenv["MARM_FRESH_PREFIX"]=str(prior)
        if restart:childenv["MARM_FRESH_RESTART_PREFIX"]=str(restart)
        cmd=[a.python,"-B",str(P/"code/replay_phase.py"),name,str(path),"--python",a.python,"--libstd",a.libstd,"--execute"]
        print(f"START {name}; live log: {tmp}",flush=True)
        t=time.monotonic()
        with tmp.open("x") as fp:
            z=subprocess.run(cmd,env=childenv,cwd=root,stdout=fp,stderr=subprocess.STDOUT)
        if path.is_dir():tmp.rename(path/"execution.log");log=path/"execution.log"
        else:log=tmp
        rec=dict(phase=name,exit_code=z.returncode,actual_wall_elapsed_s=time.monotonic()-t,log=str(log),fresh_phase1_prefix=str(prior) if prior else None,fresh_restart_prefix=str(restart) if restart else None)
        rows.append(rec);save();print("END",name,z.returncode,flush=True)
        return path,z.returncode,log
    def success(x):
        path,ec,log=x
        if ec:
            journal["status"]="failed_or_not_converged";journal["diagnostic_log"]=str(log);save()
            raise RuntimeError(f"Phase failed; last accepted checkpoints retained at {path}. See {log}. No successful convergence claimed.")
        return path
    try:
        if m in ("NL2","QVOT"):
            last=success(phase(m));arm=last/"results"/("arm_nl2_formal300" if m=="NL2" else "arm_s3arm39")
        elif a.mode=="historical-prefix":
            name="GSOT12" if m=="GSOT" else "VUOTrestart"
            last=success(phase(name));arm=last/"results"/("arm_gsot" if m=="GSOT" else "arm_vuot_restart273")
        else:
            first=success(phase(m+"100"))
            second,ec,log=phase(m+"12",prior=first)
            if not ec:
                arm=second/"results"/("arm_gsot" if m=="GSOT" else "arm_vuot")
            elif m=="VUOT" and "VUOT independent certificate failed: no approximate update" in log.read_text(errors="replace"):
                # A single recovery using the existing certified R445 method.
                # Validation requires actual fresh accepted checkpoint/terminal and
                # redoes its full baseline + FD gate. No old model is imported.
                last=success(phase("VUOTrestart",restart=second));arm=last/"results/arm_vuot_restart"
            else:success((second,ec,log))
        state=json.loads((arm/"formal_stop_state.json").read_text())
        receipt=json.loads((arm/"receipt.json").read_text())
        k=int(state["step"]);assert 120<=k<=300 and receipt["complete"] and int(receipt["steps"])==k
        assert state["status"] in ("criteria_met","iteration_cap")
        assert state["converged"]== (state["status"]=="criteria_met")
        assert state["converged"] or k==300
        result=score_final(arm/f"velocity_{k:04d}.npy",P/"data/truth.npy",k,state["status"],state)
        journal["status"]=state["status"];journal["result"]=result;save()
        print(json.dumps(result,indent=2,allow_nan=False))
    except Exception:
        if journal.get("status") not in ("criteria_met","iteration_cap"):journal["status"]="failed_or_not_converged";save()
        raise

if __name__=="__main__":main()
