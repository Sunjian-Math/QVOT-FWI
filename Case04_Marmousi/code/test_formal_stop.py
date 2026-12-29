#!/usr/bin/env python3
"""CPU-only unit and integration checks of actual stop-control behavior; no GPU imports."""
import csv, hashlib, json, os, tempfile, unittest
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from formal_control import evaluate_checkpoint, window_decision, FormalStop, stage_ok, complete
from fresh_vuot_state import read_model, restore_stage

shape=(141,681)
def sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def hs(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def model(k):return np.full(shape,2500.+.05*k,dtype=np.float64)

def trace_to(k,bad_steps=()):
    q=100.
    tr=[]
    for j in range(1,k+1):
        old=q;q*=.97 if j in bad_steps else .995
        tr.append(dict(step=j,frequency=3 if j<=25 else 6 if j<=100 else 12,Q_before=old,Q_after=q,Q_descended=True,model_sha=sha(model(j)),step_rms=float(np.sqrt(np.mean((model(j)-model(j-1))**2))),pcg_after={"max_gap":1e-8,"max_residual":1e-8,"max_dual_constraint":1.0}))
    return tr
def save_models(root,a,b):
    root.mkdir(parents=True,exist_ok=True)
    for k in range(a,b+1):np.save(root/f"velocity_{k:04d}.npy",model(k),allow_pickle=False)

class RuleTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.prev={k:os.environ.get(k) for k in ("MARM_CASE_PACKAGE","MARM_REPLAY_STAGE","MARM_FRESH_RESTART_PREFIX")}
        os.environ["MARM_CASE_PACKAGE"]=str(self.root)
        os.environ.pop("MARM_FRESH_RESTART_PREFIX",None);os.environ["MARM_REPLAY_STAGE"]="NL2"
    def tearDown(self):
        for k,v in self.prev.items():
            if v is None:os.environ.pop(k,None)
            else:os.environ[k]=v
        self.tmp.cleanup()
    def test_phase_reset_and_first_stop(self):
        d=self.root/"phase";save_models(d,100,121);tr=trace_to(121,{101})
        evaluate_checkpoint(d,tr[:100],6.,100)
        self.assertFalse((d/"formal_stop_state.json").exists())
        for k in range(101,120):
            evaluate_checkpoint(d,tr[:k],12.,k)
            self.assertEqual(json.loads((d/"formal_stop_state.json").read_text())["status"],"window_not_ready")
        evaluate_checkpoint(d,tr[:120],12.,120)
        self.assertFalse(complete(d,120))
        with self.assertRaises(FormalStop):evaluate_checkpoint(d,tr[:121],12.,121)
        self.assertTrue(complete(d,121))
        self.assertTrue(stage_ok(d,12.,121,100,200))
        self.assertFalse(stage_ok(d,6.,99,25,75))
        self.assertTrue(stage_ok(d,6.,100,25,75))
    def test_two_conditions_and_budget(self):
        self.assertFalse(window_decision(105,[.01]*5,[2.]*5,2500.)["window5_pass"])
        self.assertFalse(window_decision(105,[.021]*5,[.01]*5,2500.)["window5_pass"])
        self.assertTrue(window_decision(105,[.019]*5,[.1]*5,2500.)["window5_pass"])
        self.assertFalse(window_decision(105,[.01]*5,[.7]*5,2500.)["window5_pass"])
        d=self.root/"phase";save_models(d,280,300);tr=trace_to(300,{299})
        evaluate_checkpoint(d,tr,12.,300)
        self.assertEqual(json.loads((d/"formal_stop_state.json").read_text())["status"],"iteration_cap")
        self.assertFalse(json.loads((d/"formal_stop_state.json").read_text())["converged"])
        self.assertTrue(complete(d,300))
    def test_fresh_restart_keeps_window(self):
        pref=self.root/"actual_fresh_phase";save_models(pref/"results/arm_vuot",250,273)
        d=self.root/"recovery";save_models(d,274,290);tr=trace_to(290,{270})
        os.environ["MARM_REPLAY_STAGE"]="VUOTrestart";os.environ["MARM_FRESH_RESTART_PREFIX"]=str(pref)
        for k in (274,278,289):evaluate_checkpoint(d,tr[:k],12.,k)
        with self.assertRaises(FormalStop):evaluate_checkpoint(d,tr,12.,290)
        r=json.loads((d/"formal_stop_state.json").read_text())
        self.assertEqual(r["archived_prefix_scalar_count"],0)
        self.assertEqual(r["confirmation_windows"],16)
        self.assertTrue(r["converged"])
    def test_archived_restart_missing_norm(self):
        hist=self.root/"results/VUOT";save_models(hist/"models",270,273);tr=trace_to(290,{270})
        with (hist/"scores_by_step.csv").open("w",newline="") as fp:
            w=csv.DictWriter(fp,fieldnames=["step","model_array_sha256","model_rms_m_s","step_velocity_rms_m_s"]);w.writeheader()
            for j in range(254,274):
                w.writerow(dict(step=j,model_array_sha256=tr[j-1]["model_sha"],model_rms_m_s=float(np.sqrt(np.mean(model(j)**2))),step_velocity_rms_m_s=tr[j-1]["step_rms"]))
        d=self.root/"recovery";save_models(d,274,290);os.environ["MARM_REPLAY_STAGE"]="VUOTrestart"
        evaluate_checkpoint(d,tr[:274],12.,274)
        self.assertGreater(json.loads((d/"formal_stop_state.json").read_text())["archived_prefix_scalar_count"],0)
        with self.assertRaises(FormalStop):evaluate_checkpoint(d,tr,12.,290)
        self.assertEqual(json.loads((d/"formal_stop_state.json").read_text())["archived_prefix_scalar_count"],0)
    def test_real_scipy_callback_exception(self):
        calls=[]
        def cb(z):
            calls.append(z.copy())
            raise FormalStop("CPU scipy callback halts at accepted state")
        with self.assertRaises(FormalStop):
            minimize(lambda x:(np.sum(x*x),2*x),[2.,3.],jac=True,method="L-BFGS-B",bounds=[(-9,9),(-9,9)],callback=cb)
        self.assertEqual(len(calls),1)
    def test_fresh_restart_actual_state_and_affine_scale(self):
        k=273;pref=self.root/"actual_fresh";arm=pref/"results/arm_vuot";save_models(arm,100,100);save_models(arm,k,k)
        os.environ["MARM_FRESH_RESTART_PREFIX"]=str(pref)
        (pref/"execution.log").write_text("VUOT independent certificate failed: no approximate update")
        d=pref/"local_transport/3/live_input";d.mkdir(parents=True)
        tr=trace_to(k)
        (d/"terminal.json").write_text(json.dumps(dict(node=3,receipt=None,trace=tr,audits=[dict(pass_fd=True,scaled_error=0.)]*3)))
        meta=dict(node=3,method="VUOT",step=k,run="offline-replay",array_sha256=sha(model(k)),file_sha256=hs(arm/f"velocity_{k:04d}.npy"))
        np.savez_compressed(d/f"{k:04d}.npz",model=model(k),meta=json.dumps(meta))
        g0=np.ones(shape,dtype=np.float64);P=np.ones_like(g0);D=P*3.
        for n,x in [("preconditioner_stage2.npy",P),("variable_scale_stage2.npy",D),("raw_gradient_12Hz.npy",g0)]:np.save(arm/n,x)
        stage=dict(stage=2,frequency=12.,first_step=100,last_step=k,accepted_steps=k-100,evals=175,maxiter=200,maxfun=600,maxcor=100,maxls=20,scale=3.,scale_min=3.,scale_max=3.,raw_gradient_rms=1.,Q0=.5)
        (arm/"stage_receipts.json").write_text(json.dumps([stage]))
        (self.root/"config").mkdir(exist_ok=True)
        (self.root/"config/VUOT.json").write_text(json.dumps({"native_data_parameters":{"inner_tol":1e-5}}))
        a,r=read_model()
        self.assertTrue(np.array_equal(a,model(k)));self.assertEqual(r["step"],k)
        copy=self.root/"new_restart";copy.mkdir()
        actual,rs=restore_stage(copy,a)
        self.assertTrue(np.array_equal(actual,D));self.assertEqual(rs["Q0"],.5)
        self.assertEqual(json.loads((copy/"fresh_source_stage_receipt.json").read_text())["source_step"],k)

if __name__=="__main__":unittest.main(verbosity=2)
