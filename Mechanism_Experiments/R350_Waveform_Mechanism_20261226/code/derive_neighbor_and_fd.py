#!/usr/bin/env python3
"""Postprocess already computed adjacent grid objectives and FD context; no native loss re-run."""
from pathlib import Path
import csv,json
import numpy as np
import run_mechanism as rm
root=Path(__file__).resolve().parents[1];res=root/'results'
def load(p):
    with p.open() as f:return list(csv.DictReader(f))
scan=load(res/'scan.csv');out=[];summ=[]
for scenario in rm.SCENARIOS:
    for m in rm.METHODS:
        candidates=[r for r in scan if r['scenario']==scenario and r['method']==m]
        by={round(float(r['x_cycles'])*20):r for r in candidates}
        assert set(by)==set(range(-40,41))
        rows=[]
        for k in range(-40,41):
            if k==0:continue
            toward=k-int(np.sign(k));a,b=by[k],by[toward]
            q=dict(scenario=scenario,method=m,x_cycles=k/20,toward_x_cycles=toward/20,native_gradient_direction=a['direction'])
            if a['status']!='ok' or b['status']!='ok':
                q.update(status='failure',neighbor_direction='failure',certificate_direction='failure')
            else:
                ref=float(a['raw_reference_J']);ja=float(a['J']);jb=float(b['J'])
                ga=float(a.get('certificate_gap_abs') or 0);gb=float(b.get('certificate_gap_abs') or 0)
                diff=(ja-jb)/ref;lo=(ja-jb-gb)/ref;hi=(ja+ga-jb)/ref
                def classify(x):return 'decrease' if x>1e-10 else ('increase' if x< -1e-10 else 'neutral')
                cert='decrease' if lo>1e-10 else ('increase' if hi< -1e-10 else 'indeterminate')
                q.update(status='ok',normalized_actual_difference=diff,normalized_difference_lower=lo,normalized_difference_upper=hi,
                         neighbor_direction=classify(diff),certificate_direction=cert,
                         raw_J_at_x=ja,raw_J_toward_x=jb,raw_cert_gap_at_x=ga,raw_cert_gap_toward_x=gb)
            rows.append(q);out.append(q)
        z=dict(scenario=scenario,method=m,nonzero_total=80)
        for c in ['decrease','increase','neutral','failure']:z['actual_'+c+'_count']=sum(r['neighbor_direction']==c for r in rows)
        for c in ['decrease','increase','indeterminate','failure']:z['certificate_'+c+'_count']=sum(r['certificate_direction']==c for r in rows)
        for side,name in [(-1,'left'),(1,'right')]:
            rr=sorted((r for r in rows if side*r['x_cycles']>0),key=lambda r:abs(r['x_cycles']))
            for target,field in [('actual','neighbor_direction'),('certified','certificate_direction')]:
                edge=0.;failed=None
                for r in rr:
                    if r[field]!='decrease':failed=r;break
                    edge=r['x_cycles']
                z[name+'_'+target+'_bound_x']=edge;z[name+'_'+target+'_first_fail_x']=failed['x_cycles'] if failed else None
                z[name+'_'+target+'_first_fail_type']=failed[field] if failed else ''
        z['gradient_actual_disagreement_count']=sum((r['native_gradient_direction']=='correct' and r['neighbor_direction']=='increase') or (r['native_gradient_direction']=='wrong' and r['neighbor_direction']=='decrease') for r in rows)
        summ.append(z)
fd=load(res/'fd_audit.csv');fout=[]
refs={(s,m):float(next(z['ref_raw_J'] for z in load(res/'direction_summary.csv') if z['scenario']==s and z['method']==m)) for s in rm.SCENARIOS for m in rm.METHODS if any(z['scenario']==s and z['method']==m and z.get('ref_raw_J') for z in load(res/'direction_summary.csv'))}
for q in fd:
    new=dict(q)
    if q['status']=='ok':
        ref=refs[q['scenario'],q['method']];ad=float(q['adjoint_raw_per_cycle']);central=float(q['central_raw_per_cycle'])
        le=float(q['one_sided_left']);ri=float(q['one_sided_right']);tol=1e-4*max(abs(le),abs(ri),ref)
        new.update(absolute_discrepancy_over_reference=abs(ad-central)/ref,
                   one_sided_difference_over_reference=abs(le-ri)/ref,
                   native_near_stationary=bool(abs(ad)/ref<=1e-7),
                   branch_slope_between_one_sided=bool(min(le,ri)-tol<=ad<=max(le,ri)+tol))
    fout.append(new)
rm.csvsave(res/'neighbor_objective.csv',out);rm.csvsave(res/'neighbor_direction_summary.csv',summ);rm.csvsave(res/'fd_context.csv',fout)
rm.jsonsave(res/'neighbor_postprocess_receipt.json',dict(plan_sha256=rm.fs(root/'neighbor_descent_postprocess_plan.json'),base_scan_sha256=rm.fs(res/'scan.csv'),base_fd_sha256=rm.fs(res/'fd_audit.csv'),rows=len(out),all_grid_points_reused=True,additional_native_evaluations=0))
print(json.dumps(summ,indent=2))
