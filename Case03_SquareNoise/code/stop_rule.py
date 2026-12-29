"""Common accepted-iteration rule, defined on raw native objective and physical velocity."""
import numpy as np
WINDOW,JTOL,MTOL,PERSIST,CAP=20,.000002,.0007,40,600
SPAN=WINDOW+PERSIST-1
def evaluate(trajectory,objectives,initial_change):
    """trajectory is initial velocity then each accepted velocity; objectives excludes initial J."""
    a=np.asarray(trajectory,dtype=np.float64);j=np.asarray(objectives,dtype=np.float64)
    assert a.ndim==2 and a.shape[0]==len(j)+1
    if len(j)<SPAN:return None
    # Only the final union of 40 overlapping 20-step windows is needed to decide the current step.
    a=a[-SPAN-1:];d=np.r_[abs(initial_change),abs(np.diff(j))/np.maximum(abs(j[:-1]),1e-30)][-SPAN:]
    q=np.linalg.norm(np.diff(a,axis=0),axis=1);n=np.linalg.norm(a,axis=1)
    ej=[float(d[i-WINDOW:i].max()) for i in range(WINDOW,SPAN+1)]
    em=[float(q[i-WINDOW:i].sum()/n[i-WINDOW]) for i in range(WINDOW,SPAN+1)]
    assert len(ej)==len(em)==PERSIST and all(np.isfinite(ej)) and all(np.isfinite(em))
    E_J=max(ej);E_m=max(em)
    return dict(step=len(j),E_J=E_J,E_m=E_m,last_window_E_J=ej[-1],last_window_E_m=em[-1],persistence_windows=PERSIST,effective_span=SPAN,streak_start_step=len(j)-PERSIST+1,passed=E_J<=JTOL and E_m<=MTOL)
def stop_status(trajectory,objectives,initial_change):
    a=evaluate(trajectory,objectives,initial_change)
    if a is None:return None
    if a['passed']:return dict(a,stop_reason='joint_rule')
    if a['step']>=CAP:return dict(a,stop_reason='iteration_cap')
    return None
def test():
    a=np.ones((601,2))*2;j=.999999**np.arange(1,601)
    assert stop_status(a[:59],j[:58],1e-6) is None
    first=stop_status(a[:60],j[:59],1e-6)
    assert first['step']==59 and first['stop_reason']=='joint_rule' and first['streak_start_step']==20
    # A single bad accepted objective change at update 20 invalidates 20 overlapping windows.
    q=np.full(600,1e-6);q[19]=1e-4;jbad=np.cumprod(1-q)
    assert stop_status(a[:79],jbad[:78],1e-6) is None
    assert stop_status(a[:80],jbad[:79],1e-6)['step']==79
    # Oscillation must fail cumulative model path even when both window endpoints coincide.
    b=a.copy();b[1::2,0]+=.01
    assert np.linalg.norm(b[20]-b[0])==0 and not evaluate(b[:60],j[:59],1e-6)['passed']
    assert stop_status(b[:600],j[:599],1e-6) is None
    assert stop_status(b,j,1e-6)['stop_reason']=='iteration_cap'
    # A stable model with continuing objective changes still fails the joint gate.
    v=.9999**np.arange(1,601)
    assert stop_status(a,v,1e-4)['stop_reason']=='iteration_cap'
    print('PASS strict joint-rule synthetic unit tests: first 59 accepted updates, reset at bad window, oscillating model path, 600 cap.')
if __name__=='__main__':test()
