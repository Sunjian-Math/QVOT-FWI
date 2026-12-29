#!/usr/bin/env python3
"""Supplementary inverse-sandwich bound on every previously fixed waveform point."""
from pathlib import Path
import csv,json,sys
import numpy as np
from scipy.sparse.linalg import factorized
import run_mechanism as rm
root=Path(__file__).resolve().parents[1]
res=root/'results'
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def mean(a):return sum(a)/len(a) if a else None
def boolean(x):return str(x).lower()=='true'
allrows=[];summary=[]
for scenario in rm.SCENARIOS:
    sd=res/scenario
    geom=rows(sd/'qvot_geometry.csv');scan=[r for r in rows(sd/'scan.csv') if r['method']=='QVOT']
    geo={float(r['x_cycles']):r for r in geom};refrow={float(r['x_cycles']):r for r in scan}
    with np.load(sd/'waveforms.npz',allow_pickle=False) as f:
        d=f['target'];pred=f['prediction'];dpred=f['prediction_derivative_per_cycle'];xs=f['shift_cycles']
    model=rm.NativeLoss('QVOT',d,rm.waveform(scenario,.5)[0]);g=rm.QGeometry(model.qref)
    U=g.Ls+2*g.C;Us=factorized(U.tocsc());Ds=g.Dsolver;N=g.n
    local=[]
    for i,x in enumerate(xs):
        x=float(x);p=pred[i];dp=dpred[i]
        row=dict(scenario=scenario,x_cycles=x,shift_ms=1000*x*rm.T,raw_reference_J=model.ref_value)
        if x not in geo or refrow[x].get('status')!='ok':
            row.update(status='base_failure',error=refrow.get(x,{}).get('error','missing native objective'))
            allrows.append(row);local.append(row);continue
        a0=geo[x]
        dr=rm.core.lift(p.ravel(),model.qref['eps'])[0]-model.qref['rho_d']
        drp=rm.core.jacobian_dense(p.ravel(),model.qref['eps'])@dp.ravel()
        u=(dr[:N]+dr[N:])/np.sqrt(2);v=(dr[:N]-dr[N:])/np.sqrt(2)
        up=(drp[:N]+drp[N:])/np.sqrt(2);vp=(drp[:N]-drp[N:])/np.sqrt(2)
        env_prime=float(up@g.Lsolve(u))
        a=v-g.Ld@g.Lsolve(u);b=np.sign(x)*(vp-g.Ld@g.Lsolve(up))
        au=Us(a);ad=Ds(a);bu=Us(b);bd=Ds(b)
        aa=float(a@(ad-au));bb=float(b@(bd-bu));ab=float(a@(.5*(bu+bd)))
        psd=aa>=-1e-11 and bb>=-1e-11
        low=ab-.5*float(np.sqrt(max(0.,aa)*max(0.,bb)))
        margin=float(np.sign(x)*env_prime+low)
        actual=float(np.sign(x)*float(refrow[x]['dJ_dx']))
        coarse=float(a0['certificate_margin_signed'])
        valid=psd and margin<=actual+1e-11+1e-9*max(abs(margin),abs(actual))
        tol=1e-12+1e-10*max(abs(env_prime),abs(low))
        row.update(status='ok',kappa=g.kappa,quadratic_K_aa=aa,quadratic_K_bb=bb,PSD_numeric_check=psd,
                   lower_bound_signed_polarity=low,sharp_certificate_margin=margin,
                   coarse_certificate_margin=coarse,actual_signed_raw_derivative=actual,
                   lower_bound_verified=valid,sharp_sufficient_certificate=bool(x!=0 and valid and margin>tol),
                   coarse_sufficient_certificate=boolean(a0['sufficient_certificate']),
                   actual_direction_correct=refrow[x]['direction']=='correct',
                   actual_direction_class=refrow[x]['direction'])
        local.append(row);allrows.append(row)
    nr=[r for r in local if r['x_cycles']!=0];ok=[r for r in nr if r['status']=='ok']
    summary.append(dict(scenario=scenario,nonzero_count=len(nr),computed_count=len(ok),
                        actual_correct=sum(r['actual_direction_correct'] for r in ok),
                        coarse_certified=sum(r['coarse_sufficient_certificate'] for r in ok),
                        sharp_certified=sum(r['sharp_sufficient_certificate'] for r in ok),
                        sharp_only=sum(r['sharp_sufficient_certificate'] and not r['coarse_sufficient_certificate'] for r in ok),
                        coarse_only=sum(r['coarse_sufficient_certificate'] and not r['sharp_sufficient_certificate'] for r in ok),
                        verified_bound_count=sum(r['lower_bound_verified'] for r in ok),
                        sharp_false_certificate_count=sum(r['sharp_sufficient_certificate'] and not r['actual_direction_correct'] for r in ok),
                        coarse_false_certificate_count=sum(r['coarse_sufficient_certificate'] and not r['actual_direction_correct'] for r in ok)))
rm.csvsave(res/'sharp_certificate.csv',allrows);rm.csvsave(res/'sharp_certificate_summary.csv',summary)
rm.jsonsave(res/'sharp_certificate_receipt.json',dict(locked_plan_sha256=rm.fs(root/'sharp_certificate_postprocess_plan.json'),base_results_sha256=rm.fs(res/'scan.csv'),rows=len(allrows),summary=summary,no_new_conditions=True))
print(json.dumps(summary,indent=2))
