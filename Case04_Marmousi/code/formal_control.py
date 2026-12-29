from __future__ import annotations
"""Marmousi prospective strict sustained physical-model stopping, independent of truth."""
import csv, hashlib, json, math, os
from pathlib import Path
import numpy as np

WINDOW=5
CONFIRM=16
JTOL=.02
MTOL=.0013
MAX_STEP=300
FINAL_START=100

class FormalStop(Exception):
    """Successful persistent joint stop; distinct from a solver failure or budget exhaustion."""

def window_decision(step,objective_changes,path_updates,start_model_rms):
    """A single five-update window; RMS division equals L2 division on the same grid."""
    if not FINAL_START<step<=MAX_STEP:raise ValueError("incorrect final-stage step")
    if len(objective_changes)!=WINDOW or len(path_updates)!=WINDOW:
        if step>=FINAL_START+WINDOW:raise ValueError("missing five-step window")
        return dict(window_end=step,EJ_percent=None,Em_percent=None,window5_pass=False)
    if not math.isfinite(start_model_rms) or start_model_rms<=0 or any(not math.isfinite(v) or v<0 for v in [*objective_changes,*path_updates]):
        raise ValueError("invalid physical stopping data")
    ej=max(objective_changes);em=math.fsum(path_updates)/start_model_rms
    return dict(window_end=step,EJ_percent=100*ej,Em_percent=100*em,window5_pass=ej<=JTOL and em<=MTOL)

def sustained_decision(step,windows):
    if not FINAL_START<step<=MAX_STEP:raise ValueError("incorrect final-stage step")
    ends=[w["window_end"] for w in windows]
    expected=list(range(max(FINAL_START+WINDOW,step-CONFIRM+1),step+1))
    if ends!=expected:raise ValueError("wrong rolling confirmation windows")
    n=0
    for w in reversed(windows):
        if not w["window5_pass"]:break
        n+=1
    ok=(len(windows)==CONFIRM and n==CONFIRM)
    state=dict(step=step,frequency_Hz=12.,status="criteria_met" if ok else "iteration_cap" if step==MAX_STEP else "window_not_ready" if len(windows)<CONFIRM else "continue",
        E_J_definition="maximum of native adjacent relative objective changes across the sixteen five-step windows",
        E_m_definition="maximum of relative cumulative physical-model updates across the sixteen five-step windows",
        EJ_percent=max(w["EJ_percent"] for w in windows) if windows else None,
        Em_percent=max(w["Em_percent"] for w in windows) if windows else None,
        last5_EJ_percent=windows[-1]["EJ_percent"] if windows else None,
        last5_Em_percent=windows[-1]["Em_percent"] if windows else None,
        confirmation_windows=n,required_confirmation_windows=CONFIRM,confirmation_span=WINDOW+CONFIRM-1,
        converged=ok)
    return state

def _sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def _rms(a):return float(np.sqrt(np.mean(a*a,dtype=np.float64)))
def _write(p,row):
    t=p.with_suffix(".tmp");t.write_text(json.dumps(row,indent=2,allow_nan=False)+"\n");t.replace(p)

def evaluate_checkpoint(d,trace,frequency,step):
    """After genuine accepted checkpoint persisted; only a fully sustained criterion throws FormalStop."""
    if float(frequency)!=12.:
        if not((float(frequency)==3. and 1<=step<=25) or (float(frequency)==6. and 26<=step<=100)):
            raise ValueError("unexpected frequency or accepted step")
        return
    if step>MAX_STEP or len(trace)!=step or int(trace[-1]["step"])!=step:
        raise ValueError("wrong accepted-step count")
    P=Path(os.environ["MARM_CASE_PACKAGE"])
    freshprefix=os.environ.get("MARM_FRESH_RESTART_PREFIX")
    archival=(os.environ.get("MARM_REPLAY_STAGE")=="VUOTrestart" and not freshprefix)
    prefix_path=(Path(freshprefix)/"results/arm_vuot") if freshprefix else None
    hist=None;cache={}
    def scalar(k,col):
        nonlocal hist
        if not archival or k>273:raise FileNotFoundError(f"missing accepted physical array {k}")
        if hist is None:
            with (P/"results/VUOT/scores_by_step.csv").open(newline="") as fp:
                hist={int(x["step"]):x for x in csv.DictReader(fp)}
        e=hist[k]
        if e["model_array_sha256"]!=trace[k-1]["model_sha"]:raise ValueError("archive-prefix hash mismatch")
        return float(e[col])
    def array(k):
        if k in cache:return cache[k]
        n=f"velocity_{k:04d}.npy";a_path=[Path(d)/n]
        if prefix_path:a_path.append(prefix_path/n)
        if archival and k<=273:a_path.append(P/"results/VUOT/models"/n)
        for p in a_path:
            if p.is_file():
                a=np.load(p,allow_pickle=False)
                if a.shape!=(141,681) or a.dtype!=np.float64 or not np.isfinite(a).all() or _sha(a)!=trace[k-1]["model_sha"]:
                    raise ValueError(f"physical checkpoint verification failed: {p}")
                cache[k]=a;return a
        cache[k]=None;return None
    windows=[]
    for e in range(max(FINAL_START+WINDOW,step-CONFIRM+1),step+1):
        subset=trace[e-WINDOW:e]
        if [int(z["step"]) for z in subset]!=list(range(e-WINDOW+1,e+1)) or any(float(z["frequency"])!=12. for z in subset):
            raise ValueError("window crosses frequency boundary or skips an accepted step")
        changes=[abs(float(z["Q_after"])-float(z["Q_before"]))/max(abs(float(z["Q_before"])),1e-30) for z in subset]
        a=[array(k) for k in range(e-WINDOW,e+1)]
        den=scalar(e-WINDOW,"model_rms_m_s") if a[0] is None else _rms(a[0])
        updates=[]
        for i,row in enumerate(subset,1):
            k=e-WINDOW+i
            actual=scalar(k,"step_velocity_rms_m_s") if a[i] is None or a[i-1] is None else _rms(a[i]-a[i-1])
            if abs(actual-float(row["step_rms"]))>1e-7:raise ValueError(f"recorded physical path and checkpoint mismatch at step {k}")
            updates.append(actual)
        r=window_decision(e,changes,updates,den)
        r["model_rms_start_m_s"]=den;r["cumulative_model_RMS_path_m_s"]=math.fsum(updates)
        windows.append(r)
    state=sustained_decision(step,windows)
    state["earliest_confirmation_start_step"]=step-(WINDOW+CONFIRM-1)+1 if len(windows)==CONFIRM else None
    state["archived_prefix_scalar_count"]=sum(x is None for x in cache.values())
    _write(Path(d)/"formal_stop_state.json",state)
    with (Path(d)/"formal_stop_history.jsonl").open("a") as fp:
        fp.write(json.dumps(state,allow_nan=False)+"\n")
    if state["converged"]:
        raise FormalStop("formal joint convergence: sixteen consecutive five-step windows spanning twenty accepted 12-Hz updates")

def stopped(d,k):
    p=Path(d)/"formal_stop_state.json"
    if not p.is_file():return False
    s=json.loads(p.read_text())
    return s.get("step")==k and s.get("status")=="criteria_met" and s.get("converged") is True

def complete(d,k):
    if k==MAX_STEP:
        p=Path(d)/"formal_stop_state.json"
        if not p.is_file():return False
        s=json.loads(p.read_text())
        return s.get("step")==k and s.get("status") in ("criteria_met","iteration_cap")
    return stopped(d,k)

def stage_ok(d,f,n,start,ns):
    if f==12.:return 0<n-start<=ns and complete(d,n)
    return n-start==ns

def status(d,k):
    if complete(d,k):return json.loads((Path(d)/"formal_stop_state.json").read_text())["status"]
    return "incomplete_not_converged"
