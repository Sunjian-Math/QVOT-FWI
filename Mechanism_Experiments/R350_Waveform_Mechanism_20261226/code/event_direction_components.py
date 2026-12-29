#!/usr/bin/env python3
"""Algebraically distribute the locked two-event waveform directional slope into its event contributions."""
from pathlib import Path
import csv,json
import numpy as np
import run_mechanism as rm
root=Path(__file__).resolve().parents[1];p=root/'results'/'relative_multievent'
with np.load(p/'waveforms.npz',allow_pickle=False) as f:
    xs=f['shift_cycles'];dy=f['prediction_derivative_per_cycle']
s,r,t=rm.S,rm.R,rm.TT;T=rm.T
a1=1+.1*s+.05*r;a2=-.7*(1-.1*s+.04*r)
c1=.155+.006*s+.004*r;c2=.275-.004*s+.007*r
v1=1+.2*s+.12*r;v2=-(1-.15*s+.1*r)
allrows=[]
for m in rm.METHODS:
    fpath=p/(m+'_states.npz')
    if not fpath.exists():continue
    with np.load(fpath,allow_pickle=False) as f:gr=f['native_raw_data_gradient'];ref=float(f['raw_reference_J'])
    for i,x in enumerate(xs):
        y,z1=rm.ricker(t-c1-T*x*v1);y,z2=rm.ricker(t-c2-T*x*v2);g1=-T*a1*v1*z1;g2=-T*a2*v2*z2
        np.testing.assert_allclose(g1+g2,dy[i],rtol=1e-12,atol=1e-14)
        if not np.isfinite(gr[i]).all():
            allrows.append(dict(method=m,x_cycles=float(x),status='original_scan_failure'));continue
        p1=np.sum(gr[i]*g1,axis=-1);p2=np.sum(gr[i]*g2,axis=-1)
        e1=float(p1.sum());e2=float(p2.sum());full=float(np.sum(gr[i]*dy[i]));err=abs(e1+e2-full)
        assert err<=1e-11+1e-9*abs(full)
        allrows.append(dict(method=m,x_cycles=float(x),status='ok',event1_raw_slope=e1,event2_raw_slope=e2,total_raw_slope=full,
                            event1_display_slope=e1/ref,event2_display_slope=e2/ref,total_display_slope=full/ref,
                            per_trace_event1_raw=json.dumps(p1.tolist()),per_trace_event2_raw=json.dumps(p2.tolist()),
                            event_sum_error=err))
rm.csvsave(root/'results/event_direction_components.csv',allrows)
print('EVENT_DIRECTION_COMPONENTS_PASS',len(allrows))
