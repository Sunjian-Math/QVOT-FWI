#!/usr/bin/env python3
"""Read-only exhaustive validation of the delivered locked scans and postprocessing."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
import run_mechanism as rm
root=Path(__file__).resolve().parents[1];res=root/'results'
def rr(p):
    with p.open() as f:return list(csv.DictReader(f))
def sz(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def ok(x):return str(x).lower()=='true'
receipt=json.loads((res/'experiment_receipt.json').read_text())
assert receipt['plan_SHA256']==rm.fs(root/'analysis_plan.json')
assert receipt['decomposition_plan_SHA256']==rm.fs(root/'qvot_decomposition_plan.json')
assert receipt['source_hashes']==rm.source_gate()
scan=rr(res/'scan.csv');fd=rr(res/'fd_audit.csv');geo=rr(res/'qvot_geometry.csv');summary=rr(res/'direction_summary.csv')
expected={(s,m,i) for s in rm.SCENARIOS for m in rm.METHODS for i in range(-40,41)}
assert len(scan)==len(expected)==972
assert {(r['scenario'],r['method'],round(20*float(r['x_cycles']))) for r in scan}==expected
assert len(fd)==3*4*6*2
assert len(summary)==12
# Only recomputed analytic waveform vs the stored waveform is compared with a
# near-machine-precision tolerance across different NumPy/libm versions.
analytic_max_abs=np.zeros(2);analytic_max_norm_relative=np.zeros(2)
for s in rm.SCENARIOS:
    with np.load(res/s/'waveforms.npz',allow_pickle=False) as f:xs=f['shift_cycles'];p=f['prediction'];d=f['target'];dy=f['prediction_derivative_per_cycle']
    check=json.loads((res/s/'run_receipt.json').read_text());assert check['target_sha256']==sz(d)
    np.testing.assert_array_equal(xs,rm.X);assert p.shape==dy.shape==(81,2,3,96)
    for i,x in enumerate(xs):
        a,b=rm.waveform(s,float(x))
        for ix,(fresh,stored) in enumerate(((a,p[i]),(b,dy[i]))):
            diff=fresh-stored
            analytic_max_abs[ix]=max(analytic_max_abs[ix],float(np.max(np.abs(diff))))
            analytic_max_norm_relative[ix]=max(analytic_max_norm_relative[ix],float(np.linalg.norm(diff)/max(np.linalg.norm(stored),1e-300)))
            np.testing.assert_allclose(fresh,stored,rtol=8e-15,atol=5e-15)
    assert np.array_equal(p[40],d)
    if s=='periodic_alias':
        for i in (0,20,40,60,80):assert np.array_equal(p[i],d)
    for m in rm.METHODS:
        rows=sorted((r for r in scan if r['scenario']==s and r['method']==m),key=lambda r:float(r['x_cycles']))
        path=res/s/(m+'_states.npz')
        if not path.is_file():assert all(r['status']!='ok' for r in rows);continue
        with np.load(path,allow_pickle=False) as f:gs=f['native_raw_data_gradient'];cs=f['raw_per_trace_directional_contribution'];ref=float(f['raw_reference_J'])
        assert gs.shape==(81,2,3,96) and cs.shape==(81,2,3)
        for i,r in enumerate(rows):
            if r['status']!='ok':assert np.isnan(gs[i]).all();continue
            g=gs[i];c=np.sum(g*dy[i],axis=-1)
            np.testing.assert_allclose(c,cs[i],rtol=1e-11,atol=1e-13)
            np.testing.assert_allclose(c.sum(),float(r['dJ_dx']),rtol=1e-10,atol=1e-12)
            np.testing.assert_allclose(float(r['J'])/ref,float(r['J_display']),rtol=1e-11,atol=1e-13)
            if s=='periodic_alias' and i in (0,20,40,60,80):assert abs(float(r['J']))<1e-12
            if m=='VUOT':assert max(float(r['certified_gap']),float(r['certified_residual']))<=rm.CFG["methods"]["vuot"]["inner_tol"]+1e-12
assert len(geo)==243
assert all(ok(r['geometry_audit_pass']) for r in geo)
sharp=rr(res/'sharp_certificate.csv');neighbors=rr(res/'neighbor_objective.csv');ec=rr(res/'event_direction_components.csv')
assert len(sharp)==243 and len(neighbors)==960 and len(ec)==324
assert all(ok(r['lower_bound_verified']) for r in sharp if r['status']=='ok')
assert not any(ok(r.get('sharp_sufficient_certificate')) and not ok(r.get('actual_direction_correct')) for r in sharp)
assert max(float(r['event_sum_error']) for r in ec if r['status']=='ok')<=1e-9
fails=[(r['scenario'],r['method'],r['x_cycles'],r.get('error')) for r in scan if r['status']!='ok']
print('ANALYTIC_REGEN_ROUNDOFF_MAX_ABS_VALUE_DERIV',analytic_max_abs.tolist(),'MAX_L2_RELATIVE',analytic_max_norm_relative.tolist(),'NUMPY',np.__version__,'RTOL',8e-15,'ATOL',5e-15)
print('PASS exhaustive data/gradient and certificate consistency',len(scan),'scan records,',len(fd),'FD records,',len(geo),'QVOT decomposition records,',len(neighbors),'adjacent comparisons,',len(ec),'event decompositions')
print('ORIGINAL_NATIVE_SCAN_FAILURES_RETAINED',len(fails))
print('FD_GUIDE_NONPASSES_RETAINED',sum(not ok(x.get('within_guide')) for x in fd))
man=root/'MANIFEST.sha256'
if man.exists():
    lines=man.read_text().splitlines();pins={n:h for h,n in (s.split('  ',1) for s in lines)}
    assert len(pins)==len(lines)
    assert all(rm.fs(root/n)==h for n,h in pins.items())
    assert set(pins)=={q.relative_to(root).as_posix() for q in root.rglob('*') if q.is_file() and q.name!='MANIFEST.sha256'}
    print('PASS manifest',len(pins),'members')
