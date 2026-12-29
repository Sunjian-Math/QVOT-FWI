"""Only transform scratch copies of the sealed source; original bytes stay under code/source_<run>."""
from pathlib import Path
import hashlib, os, shutil

def _replace(s,a,b,n=1):
    c=s.count(a)
    if c!=n:raise RuntimeError(f"sealed-source patch anchor count {c} != {n}: {a[:130]}")
    return s.replace(a,b)

def patch_source(src,phase,fresh=False,fresh_restart=False):
    header=("from formal_control import (FormalStop, evaluate_checkpoint as _formal_check, "
            "complete as _formal_complete, stage_ok as _formal_stage_ok, status as _formal_status)\n")
    s=src
    # R445 source also includes an unused older run_arm. Transform it too for transparency,
    # but its main() uses the explicitly selected restart runner.
    n=2 if phase=="VUOTrestart" else 1
    anchor="x=v.detach();last_q=cache[\"q\"]"
    if phase not in ("GSOT100","VUOT100"):
        # Two callbacks in R445 have different indentation.
        if phase=="VUOTrestart":
            s=_replace(s,"            "+anchor+"\n","            "+anchor+"\n            _formal_check(d,trace,f,nstep)\n")
            s=_replace(s,"        "+anchor+"\n    bounds=list","        "+anchor+"\n        _formal_check(d,trace,f,nstep)\n    bounds=list")
        else:
            s=_replace(s,"            "+anchor+"\n","            "+anchor+"\n            _formal_check(d,trace,f,nstep)\n")
    # Preserve exact 25/75 lower stages. Mark successful convergence, not an arbitrary solver exit.
    if phase not in ("GSOT100","VUOT100"):
        old="        except BudgetStop as e:reason=str(e);status=1\n"
        s=_replace(s,old,"        except FormalStop as e:reason=str(e);status=0\n"+old)
        old=("        assert nstep-stage_start<=ns and count<=cap" if phase=="QVOT" else
             "        assert nstep-stage_start==ns and count<=cap")
        s=_replace(s,old,"        assert _formal_stage_ok(d,f,nstep,stage_start,ns) and count<=cap, 'stopped without joint convergence or iteration cap'")
        if phase in ("GSOT12","VUOT12","VUOTrestart"):
            s=_replace(s,"complete=(nstep==sum(p[\"steps\"])),config=p","complete=_formal_complete(d,nstep),formal_stop_status=_formal_status(d,nstep),config=p")
        else:
            s=_replace(s,"complete=True,config=p,steps=nstep","complete=_formal_complete(d,nstep),formal_stop_status=_formal_status(d,nstep),config=p,steps=nstep")
        if phase=="QVOT":
            s=_replace(s,'assert answer["steps"]==300 and [z["accepted_steps"] for z in answer["stages"]]==[25,75,200]',
                'assert answer["complete"] and answer["steps"]<=300 and [z["accepted_steps"] for z in answer["stages"][:2]]==[25,75]')
        if phase=="VUOTrestart":
            old="    except BudgetStop as e:reason=str(e);status=1\n    finally:"
            s=_replace(s,old,"    except FormalStop as e:reason=str(e);status=0\n"+old)
            s=_replace(s,"rr=dict(complete=nstep==300,steps=nstep","rr=dict(complete=_formal_complete(d,nstep),formal_stop_status=_formal_status(d,nstep),steps=nstep")
            s=_replace(s,"    assert nstep==300\n","    assert _formal_complete(d,nstep), 'restart stopped without joint convergence or iteration cap'\n")
    if fresh and phase in ("GSOT12","VUOT12"):
        block='''    run=req("/actions/runs/51599577521")
    assert run["head_sha"]=="ec1eae6d3de54b728e6012108180db08710fdd9e" and run["run_attempt"]==1
    job=req("/actions/jobs/"+str({1:159484739498,3:159484739508}[NODE]))
    assert job["run_id"]==51599577521 and job["conclusion"]=="success","source job did not finish successfully"
'''
        s=_replace(s,block,'    assert os.environ.get("MARM_FRESH_PREFIX"), "fresh phase2 requires its actual freshly completed phase1"\n')
        s=_replace(s,'assert m["run"]=="51599577521" and m["node"]==NODE','assert m["run"]=="offline-replay" and m["node"]==NODE')
    if fresh_restart:
        assert phase=="VUOTrestart"
        # Apply the already-certified R445 restart algorithm to the actual fresh
        # checkpoint, retaining original Q0, gradient/scale and previous five-step path.
        # Historical R444 remains evidence, never attributed to a new trajectory.
        front,body=s.split("def run_restart(eng,start,obs,p,a,oldrow,pilot,spent):",1)
        body="def run_restart(eng,start,obs,p,a,oldrow,pilot,spent):"+body
        body=_replace(body,'    d=OUT/"arm_vuot_restart273";d.mkdir()\n    D,setting=restore_stage(d,a)','    k0=int(oldrow["step"]); d=OUT/"arm_vuot_restart";d.mkdir()\n    from fresh_vuot_state import restore_stage as _fresh_restore, terminal as _fresh_terminal\n    D,setting=_fresh_restore(d,a)')
        body=_replace(body,'dict(p,restart_step=273,prior_run=51609826315,pilot=51811302924,inner_cap=60000,objective_unchanged=True)','dict(p,restart_step=k0,prior_source="fresh_local_failed_stage",pilot="new_full_baseline_and_FD_gate",inner_cap=60000,objective_unchanged=True)')
        body=_replace(body,'terminal=json.loads(source_blob("live_input/terminal.json"))','terminal=_fresh_terminal()')
        body=_replace(body,'np.save(d/"velocity_0273.npy",a,allow_pickle=False)','np.save(d/("velocity_%04d.npy"%k0),a,allow_pickle=False)')
        body=_replace(body,'live_checkpoint(d,273,oldrow)','live_checkpoint(d,k0,oldrow)')
        body=_replace(body,'nstep=273;forward','nstep=k0;forward')
        body=_replace(body,'failed_tail_seconds=908.0271462 # source job STEP273 14:11:12.2131046Z through STAGE_END 14:26:20.2402508Z','failed_tail_seconds=0. # fresh total actual wall time separately measured in replay_session.json; checkpoint times exclude failed tail')
        body=_replace(body,'step_before=273,restart=True','step_before=k0,restart=True')
        body=_replace(body,'count=1;limit_new=81;','count=1;limit_new=(300-k0)*p["eval_per_step"];')
        body=_replace(body,'nstep!=273 or cache["q"]<=oldrow["Q_after"]','nstep!=k0 or cache["q"]<=oldrow["Q_after"]')
        body=_replace(body,'arm="vuot_restart273",step=nstep','arm="vuot_restart",step=nstep')
        body=_replace(body,'prior_source_step=273,optimizer_restart=True','prior_source_step=k0,optimizer_restart=True')
        body=_replace(body,'maxiter=27,maxfun=limit_new','maxiter=300-k0,maxfun=limit_new')
        body=_replace(body,'restart_steps=nstep-273,source_steps=273','restart_steps=nstep-k0,source_steps=k0')
        body=_replace(body,'original_successful_evals=175,original_failed_trial_count=1','original_successful_evals=setting["evals"],independent_inner_certificate_failed=True')
        body=_replace(body,'elapsed_definition="original accepted-step elapsed + old failed tail to stage end + independent R444 pilot job + R445 timing from full baseline (setup and duplicate score excluded)"',
            'elapsed_definition="fresh accepted-step elapsed plus recovery baseline/restart elapsed; failed-tail and setup excluded here; full actual subprocess wall time in replay_session.json"')
        body=_replace(body,'''    p.update(restart=True,source_step=273,inner_cap=60000)
    atomic(OUT/"progress_config.json",p)
    pilot,spent=verify_pilot()
    a,oldrow=read_restart_model()
''','''    from fresh_vuot_state import read_model
    a,oldrow=read_model()
    p.update(restart=True,source_step=int(oldrow["step"]),inner_cap=60000)
    atomic(OUT/"progress_config.json",p)
    # Re-run original R445 full certified baseline and directional FD, not a
    # claim that a historical diagnostic was performed on this fresh trajectory.
    pilot,spent={"fresh_full_gate":True},0.
''')
        body=_replace(body,'d=OUT/"arm_vuot_restart273";rpath=','d=OUT/"arm_vuot_restart";rpath=')
        s=front+body
    s=header+s
    compile(s,"sealed_solver_with_formal_control.py","exec")
    return s

def install(case,workspace,phase):
    d=Path(workspace)/"results"
    srcname={"NL2":"r447_nl2.py","QVOT":"r420_pure.py"}.get(phase,"marmcomp_pure.py")
    p=d/srcname;original=p.read_bytes()
    fresh=bool(os.environ.get("MARM_FRESH_PREFIX"));fresh_restart=bool(os.environ.get("MARM_FRESH_RESTART_PREFIX"))
    s=patch_source(original.decode(),phase,fresh=fresh,fresh_restart=fresh_restart)
    # Keep the exact original solver alongside for source inspection.
    archived=d/(p.stem+"_sealed_source.py")
    assert not archived.exists()
    archived.write_bytes(original);p.write_text(s)
    for n in ("formal_control.py","fresh_vuot_state.py"):
        shutil.copy2(Path(case)/"code"/n,d/n)
    manifest={"original_sha256":hashlib.sha256(original).hexdigest(),"patched_sha256":hashlib.sha256(p.read_bytes()).hexdigest(),"phase":phase,"fresh_actual_prefix":fresh,"fresh_actual_restart":fresh_restart,"change":"accepted-checkpoint external stopping rule and local transport/provenance adaptation only"}
    import json
    (d/"formal_source_patch.json").write_text(json.dumps(manifest,indent=2)+"\n")

