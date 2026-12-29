#!/usr/bin/env python3
"""Locked, CPU-only waveform data-objective mechanism experiment using frozen R350 source."""
from __future__ import annotations
import argparse,ast,csv,hashlib,json,math,os,sys,time
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
from types import ModuleType
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import factorized
from scipy.optimize import linear_sum_assignment
from scipy.fft import dctn,idctn

ROOT=Path(__file__).resolve().parents[1]
NATIVE=ROOT/'native'
sys.path.insert(0,str(NATIVE))
from qvvw2 import core
from paper_vuot import PaperVUOT
P=json.loads((ROOT/'analysis_plan.json').read_text())
PD=json.loads((ROOT/'qvot_decomposition_plan.json').read_text())
CFG=json.loads((ROOT/'frozen_method_config.json').read_text())
METHODS=('NL2','GSOT','VUOT','QVOT')
SCENARIOS=('single_check','relative_multievent','periodic_alias')
T=float(P['period_s']);DT=float(P['dt_s']);F=float(P['frequency_hz'])
X=np.arange(-40,41,dtype=np.float64)/20.0
NS,NR,NT=P['shape_shot_receiver_time']
TGRID=np.arange(NT,dtype=np.float64)*DT
S=(np.arange(NS,dtype=np.float64)[:,None,None]-.5)
R=(np.arange(NR,dtype=np.float64)[None,:,None]-1)
TT=TGRID[None,None,:]

def sha(b):return hashlib.sha256(b).hexdigest()
def ash(a):return sha(np.ascontiguousarray(a).tobytes())
def fs(f):return sha(Path(f).read_bytes())
def jsonsave(f,x):Path(f).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def csvsave(f,rows):
    keys=sorted({k for r in rows for k in r})
    with Path(f).open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=keys);w.writeheader();w.writerows(rows)
def finite(x):return np.all(np.isfinite(x))
def close(a,b,rtol=1e-9,atol=1e-11):return abs(float(a)-float(b))<=atol+rtol*max(abs(float(a)),abs(float(b)))
def relerr(a,b,floor=1e-30):return np.linalg.norm(np.asarray(a)-np.asarray(b))/max(np.linalg.norm(a),np.linalg.norm(b),floor)

def source_gate():
    pin={'qvvw2/core.py':'6b5b719055d84bae8434e289d0d5612d8cab4b583abfea84c26727c01635fb4c',
         'qvvw2/input_validation.py':'08f8abe',
         'circle_single_grid.py':'144bcdd76709e885ea9ebde6121b0859a1419f2e47c4571f1c8834d31d1a4e3d',
         'paper_vuot.py':'dafcf1c6371aebe93070221dde2b5eefe22dc1de8fe394b36c83654cc6beed49'}
    for m in METHODS:pin['drivers/'+m.lower()+'.py']=CFG['driver_identity_receipts'][m.lower()]['training_isolation_adapter']
    actual={k:fs(NATIVE/k) for k in pin}
    assert all(actual[k].startswith(v) for k,v in pin.items()),actual
    assert CFG['methods']=={m.lower():v for m,v in P['source']['configuration'].items()}
    assert (NS,NR,NT)==(2,3,96) and (T,DT,F)==(.04,.0045,25.)
    return actual

def ricker(u):
    v=np.pi*F*u;w=(1-2*v*v)*np.exp(-v*v)
    dwdu=(np.pi*F)*(4*v*v*v-6*v)*np.exp(-v*v)
    return w,dwdu
def waveform(name,x):
    a=1+.1*S+.05*R
    if name=='single_check':
        c=.213+.006*S+.004*R
        w,wp=ricker(TT-c-T*x)
        y=a*w;dy=-T*a*wp
    elif name=='relative_multievent':
        a2=-.7*(1-.1*S+.04*R)
        c1=.155+.006*S+.004*R;c2=.275-.004*S+.007*R
        v1=1+.2*S+.12*R;v2=-(1-.15*S+.10*R)
        w1,q1=ricker(TT-c1-T*x*v1);w2,q2=ricker(TT-c2-T*x*v2)
        y=a*w1+a2*w2;dy=-T*(a*v1*q1+a2*v2*q2)
    elif name=='periodic_alias':
        phase=2*np.pi*F*(TT-.006*S-.004*R)-2*np.pi*np.mod(x,1.)
        y=a*np.sin(phase);dy=-2*np.pi*a*np.cos(phase)
    else:raise ValueError(name)
    assert y.shape==dy.shape==(NS,NR,NT) and finite(y) and finite(dy)
    return y,dy

def ast_select(path,names,env,kind=ast.FunctionDef):
    nodes=[n for n in ast.parse(Path(path).read_text()).body if isinstance(n,kind) and n.name in names]
    assert {n.name for n in nodes}==set(names)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),env)
    return env

class NativeLoss:
    def __init__(self,method,d,yref):
        self.method=method;self.d=d;self.cfg=dict(CFG['methods'][method.lower()])
        drv=NATIVE/'drivers'/(method.lower()+'.py')
        self.qref=None
        if method=='NL2':
            e=ast_select(drv,{'nl_for'},{'np':np,'native_nl':core.normalized_l2_objective_grad})
            self.f=lambda y:e['nl_for'](y,d)
        elif method=='GSOT':
            e=ast_select(drv,{'GraphLoss'},dict(np=np,d=d,y0=yref,RMS=float(np.sqrt(np.mean(d*d))),
                         dt=DT,linear_sum_assignment=linear_sum_assignment),ast.ClassDef)
            self.f=e['GraphLoss'](self.cfg)
        elif method=='VUOT':
            e=ast_select(drv,{'AuditedVUOT'},dict(np=np,PaperVUOT=PaperVUOT,dctn=dctn,idctn=idctn),ast.ClassDef)
            self.f=e['AuditedVUOT'](d,self.cfg)
        elif method=='QVOT':
            c=ModuleType('frozen_circle_loss_native')
            c.lift=core.lift;c.qgrad=core.frozen_objective_grad
            ast_select(NATIVE/'circle_single_grid.py',{'qloss'},c.__dict__)
            src=ast.parse(drv.read_text()).body
            branches=[n for n in src if isinstance(n,ast.If) and isinstance(n.test,ast.Compare)
                      and isinstance(n.test.left,ast.Name) and n.test.left.id=='METHOD'
                      and any(isinstance(a,ast.Constant) and a.value=='qvot' for a in n.test.comparators)
                      and any(isinstance(t,ast.Attribute) and isinstance(t.value,ast.Name) and t.value.id=='c' and t.attr=='ref'
                              for s in n.body if isinstance(s,ast.Assign) for t in s.targets)]
            assert len(branches)==1
            e=dict(np=np,sparse=sparse,factorized=factorized,d=d,c=c,cfg=self.cfg)
            # Exact original setup statements; no GPU/PDE driver top-level code is executed.
            exec(compile(ast.Module(body=branches[0].body,type_ignores=[]),str(drv),'exec'),e)
            self.f=e['loss'];self.qref=c.ref
        else:raise ValueError(method)
        ref=self.raw(yref)
        if not ref['ok']:raise RuntimeError('fixed reference failed: '+ref['error'])
        self.ref_value=ref['J'];assert self.ref_value>1e-25 and finite(self.ref_value)
        self.base=self.ref_value if method in ('GSOT','VUOT') else 1.
        self.reference=ref
        self.self0=self.raw(d)
    def raw(self,y):
        try:
            v,g=self.f(y);v=float(v);g=np.asarray(g,dtype=np.float64)
            assert g.shape==y.shape and finite(v) and finite(g)
            out=dict(ok=True,J=v,g=g,certificate_gap_abs=0.)
            if self.method=='VUOT':
                rec=self.f.last
                assert len(rec)==NS
                out.update(certified_gap=max(z['gap'] for z in rec),
                           certified_residual=max(z['residual'] for z in rec),
                           certified_dual_constraint=max(z['dual_constraint'] for z in rec),
                           certified_max_iterations=max(z['iterations'] for z in rec),
                           certificate_gap_abs=sum(max(0.,z.get('primal',0.)-z.get('dual',0.)) for z in rec)/y.size)
                assert max(out['certified_gap'],out['certified_residual'])<=self.cfg['inner_tol']+1e-12
            return out
        except Exception as exc:return dict(ok=False,error=type(exc).__name__+': '+str(exc))
    def eval_x(self,scenario,x):
        y,dy=waveform(scenario,float(x));r=self.raw(y)
        if not r['ok']:return r
        g=r['g'];dd=float(np.sum(g*dy))
        trace=np.sum(g*dy,axis=-1)
        assert close(dd,trace.sum(),rtol=1e-12,atol=1e-12)
        r.update(dJ_dx=dd,dJ_dtau_s=dd/T,dJ_train_dx=dd/self.base,
                 J_train=r['J']/self.base,J_display=r['J']/self.ref_value,dJ_display_dx=dd/self.ref_value,
                 trace_contribution=trace)
        return r

class QGeometry:
    def __init__(self,qref):
        self.ref=qref;B=qref['B'].tocsr();n=qref['d'].size;self.n=n
        self.B=B
        cross=-B[:n,n:].diagonal()
        assert np.all(cross>0)
        self.C=sparse.diags(cross,format='csr')
        off=B[:n,n:]+self.C;assert np.linalg.norm(off.data)<1e-13
        Lp=B[:n,:n]-self.C;Lm=B[n:,n:]-self.C
        self.Ls=(Lp+Lm)*.5;self.Ld=(Lp-Lm)*.5
        co=self.Ls.tocoo();mask=co.row!=co.col;ii,jj=co.row[mask],co.col[mask]
        self.kappa=float(np.max(np.abs(np.asarray(self.Ld[ii,jj]).ravel())/(-co.data[mask])))
        assert 0<=self.kappa<1
        self.solver=factorized(self.Ls[:-1,:-1].tocsc())
        D=(1-self.kappa**2)*self.Ls+2*self.C
        self.Dsolver=factorized(D.tocsc())
    def Lsolve(self,u):
        v=u-u.mean();z=np.r_[self.solver(v[:-1]),0.];return z-z.mean()
    def eta(self,dr):
        b=dr-dr.mean();z=np.r_[self.ref['solver'](b[:-1]),0.];return z-z.mean()
    def analyze(self,y,dy,native,x):
        n=self.n;rf=self.ref
        rho,_=core.lift(y.ravel(),rf['eps']);dr=rho-rf['rho_d']
        drp=core.jacobian_dense(y.ravel(),rf['eps'])@dy.ravel()
        eta=self.eta(dr)
        u=(dr[:n]+dr[n:])/np.sqrt(2);v=(dr[:n]-dr[n:])/np.sqrt(2)
        up=(drp[:n]+drp[n:])/np.sqrt(2);vp=(drp[:n]-drp[n:])/np.sqrt(2)
        a=self.Lsolve(u);ap=self.Lsolve(up)
        b=(eta[:n]-eta[n:])/np.sqrt(2)
        w=v-self.Ld@a;wp=vp-self.Ld@ap
        Je=.5*float(u@a);Jp=.5*float(w@b);de=float(up@a);dp=float(wp@b)
        aux=float(drp@eta)
        bv=float(w@self.Dsolver(w));bp=float(wp@self.Dsolver(wp))
        assert min(bv,bp)>=-1e-11
        bound=float(np.sqrt(max(0.,bv)*max(0.,bp)))
        errJ=abs(Je+Jp-native['J']);errD=abs(de+dp-native['dJ_dx'])
        checks=dict(energy_reconstruction=close(Je+Jp,native['J']),
                    derivative_reconstruction=close(de+dp,native['dJ_dx']),
                    original_lift_derivative=close(aux,native['dJ_dx']),
                    energy_nonnegative=min(Je,Jp)>=-1e-11,
                    polarity_bound=abs(dp)<=bound+1e-11+1e-9*max(abs(dp),bound))
        margin=float(np.sign(x)*de-bound)
        return dict(J_env=Je,J_pol=Jp,dJ_env_dx=de,dJ_pol_dx=dp,polarity_derivative_bound=bound,
                    certificate_margin_signed=margin,kappa=self.kappa,exact_J=Je+Jp,exact_deriv=de+dp,
                    reconstruction_energy_error=errJ,reconstruction_derivative_error=errD,
                    lift_chain_error=abs(aux-native['dJ_dx']),mass_derivative_sum=float(drp.sum()),
                    native_solve_relative_residual=float(np.linalg.norm(self.B@eta-(dr-dr.mean()))/max(np.linalg.norm(dr),1e-30)),
                    geometry_audit_pass=all(checks.values()),geometry_checks=';'.join(k+'='+str(bool(v)) for k,v in checks.items()),
                    sufficient_certificate=bool(x!=0 and margin>1e-12+1e-10*max(abs(de),bound) and all(checks.values())),
                    actual_positive_direction=bool(x!=0 and np.sign(x)*native['dJ_dx']>0))
    def local_curvature(self,d,dy):
        b=core.jacobian_dense(d.ravel(),self.ref['eps'])@dy.ravel()
        return float(b@self.eta(b)),float(np.linalg.norm(b))

def direction(r,x):
    if not r.get('ok'):return 'failure'
    if x==0:return 'reference'
    g=r['dJ_display_dx']
    if abs(g)<=1e-7:return 'neutral'
    return 'correct' if x*g>0 else 'wrong'
def interval(records,side):
    subset=[r for r in records if side*r['x_cycles']>0]
    subset.sort(key=lambda z:abs(z['x_cycles']))
    end=0.;first_failure=None;cause=''
    for r in subset:
        if r['direction']!='correct':
            first_failure=r['x_cycles'];cause=r['direction'];break
        end=r['x_cycles']
    return dict(inner_side_bound_x=end,first_fail_x=first_failure,first_fail_type=cause,scan_boundary_reached=first_failure is None)
def plain(r):
    return {k:v for k,v in r.items() if k not in ('g','trace_contribution','ok')}

def experiment_one(scenario,outname):
    # All experiment families and grid/FD choices fixed in analysis_plan.json before evaluation.
    out=Path(outname);out.mkdir(parents=True,exist_ok=True)
    sdir=out/scenario;sdir.mkdir(exist_ok=False)
    d,yd0=waveform(scenario,0.)
    yref,_=waveform(scenario,.5)
    ys=[];dys=[]
    for x in X:
        y,dy=waveform(scenario,x);ys.append(y);dys.append(dy)
    np.savez_compressed(sdir/'waveforms.npz',time_s=TGRID,shift_cycles=X,shift_seconds=T*X,
                        target=d,prediction=np.array(ys),prediction_derivative_per_cycle=np.array(dys),
                        prediction_derivative_per_second=np.array(dys)/T)
    records=[];fds=[];groups=[];geoms=[];curv=[];failures=[]
    for m in METHODS:
        print('START',scenario,m,flush=True);start=time.monotonic()
        try:l=NativeLoss(m,d,yref)
        except Exception as e:
            why=type(e).__name__+': '+str(e)
            rec=[dict(scenario=scenario,method=m,x_cycles=float(x),shift_seconds=float(T*x),shift_ms=float(1000*T*x),status='calibration_failure',direction='failure' if x!=0 else 'reference',error=why) for x in X]
            records.extend(rec);failures.extend(rec);fds.extend(dict(scenario=scenario,method=m,x_cycles=x,h_cycle=h,h_s=T*h,status='calibration_failure',error=why) for x in P['parameter']['fd_points_x'] for h in P['parameter']['fd_steps_x'])
            groups.append(dict(scenario=scenario,method=m,correct_count=0,wrong_count=0,neutral_count=0,failure_count=80,direction_total_nonzero=80,left_bound_x=0.,right_bound_x=0.,first_left_fail_x=-.05,first_right_fail_x=.05,first_left_fail_type='calibration_failure',first_right_fail_type='calibration_failure',CPU_elapsed_seconds=time.monotonic()-start,success_scan_count=0))
            print('CALIBRATION_FAILURE',scenario,m,why,flush=True)
            continue
        qg=QGeometry(l.qref) if m=='QVOT' else None
        assert l.self0['ok'],l.self0
        assert abs(l.self0['J'])<1e-7 and np.linalg.norm(l.self0['g'])<1e-6
        cache={};rec=[];grad=[];trace=[]
        def ev(x):
            x=float(x)
            k=x.hex()
            if k not in cache:cache[k]=l.eval_x(scenario,x)
            return cache[k]
        for j,x in enumerate(X):
            r=ev(x);row=dict(scenario=scenario,method=m,x_cycles=float(x),shift_seconds=float(T*x),shift_ms=float(1000*T*x),
                            status='ok' if r['ok'] else 'failure',direction=direction(r,x),raw_reference_J=l.ref_value,
                            native_training_loss_divisor=l.base)
            row.update(plain(r));rec.append(row)
            if r['ok']:
                grad.append(r['g']);trace.append(r['trace_contribution'])
                if qg is not None:
                    gg=qg.analyze(ys[j],dys[j],r,x)
                    gg.update(scenario=scenario,x_cycles=float(x),shift_ms=float(1000*T*x),raw_reference_J=l.ref_value)
                    gg['direction_class']=row['direction'];geoms.append(gg)
            else:
                grad.append(np.full(d.shape,np.nan));trace.append(np.full((NS,NR),np.nan));failures.append(row)
            if m=='VUOT' and j%10==0:print('VUOT_PROGRESS',scenario,j,float(x),row['status'],flush=True)
        np.savez_compressed(sdir/(m+'_states.npz'),shift_cycles=X,native_raw_data_gradient=np.array(grad),
                            raw_per_trace_directional_contribution=np.array(trace),raw_reference_J=l.ref_value,
                            native_training_loss_divisor=l.base)
        records.extend(rec)
        # Independent fixed-node finite differences; no best-h or failed-node reselection.
        for x in P['parameter']['fd_points_x']:
            r0=ev(x)
            for h in P['parameter']['fd_steps_x']:
                rp=ev(x+h);rm=ev(x-h)
                a=dict(scenario=scenario,method=m,x_cycles=x,h_cycle=h,h_s=h*T)
                if not all(z['ok'] for z in (r0,rp,rm)):
                    a.update(status='failure',error=' | '.join(z.get('error','ok') for z in (r0,rp,rm)))
                else:
                    fd=(rp['J']-rm['J'])/(2*h);ad=r0['dJ_dx'];left=(r0['J']-rm['J'])/h;right=(rp['J']-r0['J'])/h
                    scale=max(abs(fd),abs(ad),1e-7*l.ref_value)
                    uncert=(rp['certificate_gap_abs']+rm['certificate_gap_abs'])/(2*h)
                    err=abs(fd-ad)/scale;th=.02 if m=='VUOT' else .002
                    a.update(status='ok',central_raw_per_cycle=fd,adjoint_raw_per_cycle=ad,
                             one_sided_left=left,one_sided_right=right,relative_discrepancy=err,
                             one_sided_relative_difference=abs(left-right)/scale,
                             fd_abs_certificate_uncertainty=uncert,
                             fd_relative_certificate_uncertainty=uncert/scale,
                             numeric_guide_relative=th,within_guide=bool(err<=th))
                fds.append(a)
        if m in ('NL2','QVOT'):
            if m=='NL2':
                u=d.ravel()/np.linalg.norm(d);v=yd0.ravel()
                dv=(v-u*(u@v))/np.linalg.norm(d)
                exact=float(dv@dv);nondegenerate=float(np.linalg.norm(dv))
            else:exact,nondegenerate=qg.local_curvature(d,yd0)
            h=1e-4;ap,am=ev(h),ev(-h)
            curv.append(dict(scenario=scenario,method=m,analytic_native_local_curvature_per_cycle2=exact,
                             tangent_norm=nondegenerate,step_cycle=h,
                             derivative_centered_curvature=(ap['dJ_dx']-am['dJ_dx'])/(2*h) if ap['ok'] and am['ok'] else None,
                             both_fd_points_ok=bool(ap['ok'] and am['ok'])))
        left=interval(rec,-1);right=interval(rec,1);counts={cat:sum(r['direction']==cat for r in rec if r['x_cycles']!=0) for cat in ('correct','wrong','neutral','failure')}
        row=dict(scenario=scenario,method=m,**{k+'_count':v for k,v in counts.items()},
                 direction_total_nonzero=80,left_bound_x=left['inner_side_bound_x'],right_bound_x=right['inner_side_bound_x'],
                 first_left_fail_x=left['first_fail_x'],first_right_fail_x=right['first_fail_x'],
                 first_left_fail_type=left['first_fail_type'],first_right_fail_type=right['first_fail_type'],
                 left_scan_boundary_reached=left['scan_boundary_reached'],right_scan_boundary_reached=right['scan_boundary_reached'],
                 ref_raw_J=l.ref_value,training_divisor=l.base,self_J=l.self0['J'],self_gradient_norm=float(np.linalg.norm(l.self0['g'])),
                 CPU_elapsed_seconds=time.monotonic()-start,success_scan_count=sum(r['status']=='ok' for r in rec))
        groups.append(row);print('DONE',scenario,m,row,flush=True)
    csvsave(sdir/'scan.csv',records);csvsave(sdir/'fd_audit.csv',fds);csvsave(sdir/'direction_summary.csv',groups)
    csvsave(sdir/'qvot_geometry.csv',geoms);csvsave(sdir/'local_curvature.csv',curv)
    jsonsave(sdir/'run_receipt.json',dict(scenario=scenario,source_hashes=source_gate(),scan_count=len(records),
                                          fd_checks=len(fds),geometry_points=len(geoms),failure_count=len(failures),
                                          target_sha256=ash(d),fixed_plan_sha256=fs(ROOT/'analysis_plan.json'),
                                          no_GPU_used=True,native_methods=METHODS))
    return str(sdir)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=ROOT/'results');ap.add_argument('--workers',type=int,default=3);args=ap.parse_args()
    out=args.out.resolve();assert not out.exists(),'choose new output directory, refusing overwrite'
    out.mkdir(parents=True);actual=source_gate()
    print('LOCKED_PLAN',fs(ROOT/'analysis_plan.json'),fs(ROOT/'qvot_decomposition_plan.json'),flush=True)
    print('SOURCE_RECEIPTS',actual,flush=True)
    # No torch/CUDA or PDE call. Each scenario has its own solver state.
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(experiment_one,s,str(out)):s for s in SCENARIOS}
        for fut in as_completed(futures):print('SCENARIO_COMPLETE',futures[fut],fut.result(),flush=True)
    for fn in ('scan.csv','fd_audit.csv','direction_summary.csv','qvot_geometry.csv','local_curvature.csv'):
        rows=[]
        for s in SCENARIOS:
            with (out/s/fn).open() as f:rows.extend(csv.DictReader(f))
        csvsave(out/fn,rows)
    jsonsave(out/'experiment_receipt.json',dict(plan_SHA256=fs(ROOT/'analysis_plan.json'),decomposition_plan_SHA256=fs(ROOT/'qvot_decomposition_plan.json'),source_hashes=actual,scenarios=list(SCENARIOS),methods=list(METHODS),direction_gridpoints=len(X),workers=args.workers,native_only=True,no_gpu=True))
    print('MECHANISM_COMPLETE',out,flush=True)
if __name__=='__main__':main()
