"""Verified input to a fresh VUOT same-frequency restart, never a frozen future endpoint."""
import hashlib, io, json, os, shutil
from pathlib import Path
import numpy as np

import os,json
from pathlib import Path
def _vuot_tol():
    return float(json.loads((Path(os.environ["MARM_CASE_PACKAGE"])/"config/VUOT.json").read_text())["native_data_parameters"]["inner_tol"])

def _sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def _file_sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def prefix():return Path(os.environ["MARM_FRESH_RESTART_PREFIX"]).resolve(strict=True)
def terminal():
    root=prefix()
    log=(root/"execution.log").read_text(errors="replace")
    if "VUOT independent certificate failed: no approximate update" not in log:
        raise ValueError("fresh VUOT recovery is only permitted after the certified-inner-solver failure")
    d=root/"local_transport/3/live_input"
    t=json.loads((d/"terminal.json").read_text());tr=t["trace"];k=len(tr)
    assert t["node"]==3 and t["receipt"] is None and 101<=k<300
    assert [int(z["step"]) for z in tr]==list(range(1,k+1))
    assert all(float(z["frequency"])==(3. if i<=25 else 6. if i<=100 else 12.) and z["Q_descended"] and z["Q_after"]<=z["Q_before"] for i,z in enumerate(tr,1))
    assert len(t["audits"])==3 and all(z["pass_fd"] and z["scaled_error"]<=1e-10 for z in t["audits"])
    return t
def read_model():
    t=terminal();row=t["trace"][-1];k=int(row["step"]);pc=row["pcg_after"]
    assert pc["max_gap"]<=_vuot_tol() and pc["max_residual"]<=_vuot_tol() and pc["max_dual_constraint"]<=1+1e-12
    root=prefix();p=root/"local_transport/3/live_input"/f"{k:04d}.npz"
    with np.load(p,allow_pickle=False) as n:a=n["model"].copy();m=json.loads(n["meta"].item())
    source=root/"results/arm_vuot"/f"velocity_{k:04d}.npy"
    assert a.shape==(141,681) and a.dtype==np.float64 and np.isfinite(a).all()
    assert m["node"]==3 and m["method"]=="VUOT" and m["step"]==k and m["run"]=="offline-replay"
    assert _sha(a)==m["array_sha256"]==row["model_sha"] and m["file_sha256"]==_file_sha(source)
    assert np.array_equal(np.load(source,allow_pickle=False),a)
    return a,row
def restore_stage(d,a):
    t=terminal();k=len(t["trace"]);arm=prefix()/"results/arm_vuot"
    source_files=["stage_receipts.json","preconditioner_stage2.npy","variable_scale_stage2.npy","raw_gradient_12Hz.npy","velocity_0100.npy"]
    hashes={}
    for n in source_files:
        p=arm/n;hashes[n]=_file_sha(p);assert not (d/n).exists()
        shutil.copy2(p,d/n)
    state=json.loads((d/"stage_receipts.json").read_text())[-1]
    assert state["stage"]==2 and state["frequency"]==12. and state["first_step"]==100 and state["last_step"]==k and state["accepted_steps"]==k-100
    assert state["maxiter"]==200 and state["maxfun"]==600 and state["maxcor"]==100 and state["maxls"]==20
    P=np.load(d/"preconditioner_stage2.npy",allow_pickle=False)
    D=np.load(d/"variable_scale_stage2.npy",allow_pickle=False)
    g0=np.load(d/"raw_gradient_12Hz.npy",allow_pickle=False)
    v100=np.load(d/"velocity_0100.npy",allow_pickle=False)
    assert all(x.shape==a.shape and x.dtype==np.float64 and np.isfinite(x).all() for x in (P,D,g0,v100,a))
    assert _sha(v100)==t["trace"][99]["model_sha"]
    gp=float(np.sqrt(np.mean(g0*g0)));row=np.sqrt(np.mean(g0*g0,axis=1))
    expect=np.ones(a.shape,np.float64);expect[:]=np.clip(gp/np.maximum(row,.01*gp),.25,8.)[:,None]
    assert np.array_equal(expect,P) and np.array_equal(state["scale"]*np.sqrt(P),D)
    assert float(D.min())==state["scale_min"] and float(D.max())==state["scale_max"] and gp==state["raw_gradient_rms"]
    err=float(np.max(np.abs(v100+D*((a-v100)/D)-a)));assert err<=2e-12
    receipt=dict(source_file_sha256=hashes,source_kind="fresh_failed_12Hz_locally_replayed_not_frozen",source_step=k,original_12Hz_stage=state,original_base_sha=_sha(v100),original_variable_scale_sha=_sha(D),recentered_at=k,original_coordinate_reconstruction_max_abs=err,lbfgs_history_restarted=True,old_solver_state_absent=True)
    (d/"fresh_source_stage_receipt.json").write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n")
    return D,state

