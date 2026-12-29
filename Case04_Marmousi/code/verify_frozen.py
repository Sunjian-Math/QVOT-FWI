#!/usr/bin/env python3
"""CPU-only verification of frozen real-data first hit, twenty-step persistence and scores."""
from pathlib import Path
import csv,hashlib,json,math,numpy as np
from scipy.ndimage import uniform_filter
R=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ash(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def close(a,b,t=1e-8):return abs(float(a)-float(b))<=t
def score(v,t):
    er=v-t;r=float(np.sqrt(np.mean(er*er)));tr=float(np.sqrt(np.mean(t*t)))
    c1=(.01*np.ptp(t))**2;c2=(.03*np.ptp(t))**2
    u=uniform_filter(v,7);w=uniform_filter(t,7)
    va=49/48*(uniform_filter(v*v,7)-u*u);vb=49/48*(uniform_filter(t*t,7)-w*w);ca=49/48*(uniform_filter(v*t,7)-u*w)
    s=(2*u*w+c1)*(2*ca+c2)/((u*u+w*w+c1)*(va+vb+c2))
    return dict(RMSE_m_s=r,relative_L2_percent=100*r/tr,SSIM=float(s[3:-3,3:-3].mean()),deep_RMSE_m_s=float(np.sqrt(np.mean(er[80:]**2))),deep_relative_L2_percent=100*float(np.linalg.norm(er[80:])/np.linalg.norm(t[80:])),deep_SSIM=float(s[83:-3,3:-3].mean()))
def rows(p):
    with p.open(newline="") as f:return list(csv.DictReader(f))
entries={p.strip().removeprefix("./"):h for h,p in (l.split(maxsplit=1) for l in (R/"MANIFEST.sha256").read_text().splitlines())}
for p,h in entries.items():assert sha(R/p)==h,p
assert set(entries)=={str(p.relative_to(R)) for p in R.rglob("*") if p.is_file() and p.name!="MANIFEST.sha256"}
truth0=np.load(R/"data/truth.npy",allow_pickle=False);truth=truth0.astype(np.float64)
assert ash(truth0)=="8f90d8cd80e2e6312a1ddd1ef4cbc97a11422fc8f768cec80164504c73c662d4"
T=json.loads((R/"config/source_and_stop.json").read_text())
assert T["selected"]==dict(NL2=284,GSOT=266,VUOT=290,QVOT=278)
for m,k in T["selected"].items():
    d=R/"results"/m;h=rows(d/"scores_by_step.csv")
    full=h
    tr=json.loads((d/"accepted_trace_through_selected.json").read_text())
    assert len(h)==len(full)==k+1 and len(tr)==k
    assert [int(x["step"]) for x in full]==list(range(k+1))
    hits=[];prev_good=0;one={}
    for i in range(1,k+1):
        r=tr[i-1];assert r["step"]==i and r["model_sha"]==full[i]["model_array_sha256"]
        assert close(r["step_rms"],full[i]["step_velocity_rms_m_s"],1e-7)
        assert float(r["frequency"])==(3. if i<=25 else 6. if i<=100 else 12.)
        if i<105:continue
        ej=100*max(abs(float(tr[j-1]["Q_after"])-float(tr[j-1]["Q_before"]))/max(abs(float(tr[j-1]["Q_before"])),1e-30) for j in range(i-4,i+1))
        em=100*math.fsum(float(full[j]["step_velocity_rms_m_s"]) for j in range(i-4,i+1))/float(full[i-5]["model_rms_m_s"])
        one[i]=(ej,em)
        good=ej<=2. and em<=.13
        prev_good=prev_good+1 if good else 0
        assert close(ej,full[i]["last5_EJ_percent"],1e-10) and close(em,full[i]["last5_Em_percent"],1e-10)
        assert (full[i]["window5_pass"]=="True")==good and int(full[i]["consecutive_passing_windows"])==prev_good
        recent=[one[j] for j in range(max(105,i-15),i+1)]
        assert close(max(x[0] for x in recent),full[i]["EJ_percent"],1e-10) and close(max(x[1] for x in recent),full[i]["Em_percent"],1e-10)
        confirmed=prev_good>=16
        assert (full[i]["stop_pass"]=="True")==confirmed
        if confirmed:hits.append(i)
    assert hits==[k],(m,hits)
    expected={0,*range(k-20,k+1)}
    if m in ('GSOT','VUOT'):expected.add(100)
    if m=='VUOT':expected.add(273)
    assert {int(p.stem.rsplit('_',1)[-1]) for p in (d/'models').glob('velocity_*.npy')}==expected
    if m=='VUOT':
        restart=R/'evidence/VUOT/restart_273'
        pre=json.loads((restart/'original_failed_run_terminal_273.json').read_text())['trace']
        assert len(pre)==273
        assert all(a['step']==b['step'] and a['frequency']==b['frequency'] and a['model_sha']==b['model_sha'] for a,b in zip(pre,tr[:273]))
        assert [r['step'] for r in tr[273:]]==list(range(274,291))
        with np.load(restart/'original_273_input.npz',allow_pickle=False) as z:
            assert np.array_equal(z['model'],np.load(d/'models/velocity_0273.npy',allow_pickle=False))
    # The actual twenty-step qualifying span is retained as 21 separate native arrays.
    a={}
    for i in range(k-20,k+1):
        p=d/"models"/f"velocity_{i:04d}.npy"; x=np.load(p,allow_pickle=False)
        assert ash(x)==h[i]["model_array_sha256"] and sha(p)==h[i]["source_npy_sha256"];a[i]=x
        assert close(np.sqrt(np.mean(x*x)),h[i]["model_rms_m_s"],1e-7)
    for i in range(k-15,k+1):
        em=100*math.fsum(float(np.linalg.norm(a[j]-a[j-1])) for j in range(i-4,i+1))/float(np.linalg.norm(a[i-5]))
        assert close(em,h[i]["last5_Em_percent"],1e-9)
    assert all(one[i][0]<=2. and one[i][1]<=.13 for i in range(k-15,k+1))
    for name,value in score(a[k],truth).items():assert close(value,h[k][name]),(m,name,value)
    with np.load(R/"data/figure_inputs.npz",allow_pickle=False) as f:
        assert int(f["step_"+m])==k and np.array_equal(f["velocity_"+m],a[k]) and np.array_equal(f["truth"],truth0)
        assert np.array_equal(f["initial"],np.load(R/"data/initial_velocity.npy",allow_pickle=False))
    print(m,k,h[k]["RMSE_m_s"],h[k]["SSIM"],"first_sustained_stop_verified",len(hits),flush=True)
print("CPU_OFFLINE_VERIFICATION_PASS",flush=True)
