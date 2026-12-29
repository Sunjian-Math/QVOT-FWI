"""Check extracted formula modules against the byte-preserved CPU sources.

Run: python -B -m losses.test_cpu_equivalence --root /path/to/reproduction
All computations use small synthetic data. No waveform simulation or GPU.
"""
import argparse
import ast
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import factorized
from scipy.optimize import linear_sum_assignment
from scipy.fft import dctn,idctn
from . import METHODS
from . import nl2, gsot, vuot, qvot
from ._common import SOURCE_HASHES

if not __debug__:
    raise RuntimeError("Tests must not run with Python optimization enabled")


def only_definitions(path, names, scope):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    nodes = [n for n in tree.body
             if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    if sorted(n.name for n in nodes) != sorted(names):
        raise RuntimeError(f"Missing or ambiguous definitions in {path}: {names}")
    m = ast.Module(body=nodes, type_ignores=[])
    exec(compile(m, str(path), "exec"), scope)
    return scope


def select(files, name):
    selected = [p for p in files if p.name == name]
    if len(selected) != 1:
        raise RuntimeError(f"Expected one source {name}: {selected}")
    return selected[0]


def driver(files):
    selected = [p for p in files if p.name == "direct280.py" or p.name == "driver.py"
                or p.parent.name == "drivers"]
    if len(selected) != 1:
        raise RuntimeError(f"Expected exactly one original driver: {selected}")
    return selected[0]


def cfg(root, method):
    if root.name == "Case01_ThreeLayer":
        return json.loads((root/"config/methods.json").read_text())[method]["config"]
    if root.name == "Case02_Circle":
        return json.loads((root/"config/method_parameters.json").read_text())[method]
    return json.loads((root/"config/rule_and_methods.json").read_text())["methods"][method.lower()]


def core_scope(files):
    scope = dict(np=np)
    only_definitions(select(files, "input_validation.py"), ["finite_array","positive_weights"], scope)
    only_definitions(select(files, "core.py"),
                     ["normalized_l2_objective_grad","lift","jt_eta","frozen_objective_grad"], scope)
    return scope


def native_graph(path, d, conf, scope):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    blocks = []
    for n in ast.walk(tree):
        if not isinstance(n, ast.If):
            continue
        if ast.unparse(n.test) not in ("METHOD == 'qvvw2'", "METHOD == 'qvot'"):
            continue
        for k, st in enumerate(n.body):
            if isinstance(st, ast.Assign) and len(st.targets)==1 and ast.unparse(st.targets[0])=="c.ref":
                blocks.append(n.body[:k+1])
    if len(blocks)!=1:
        raise RuntimeError(f"Expected one sealed graph construction, got {len(blocks)}: {path}")
    ctx = dict(np=np, sparse=sparse, factorized=factorized, d=d, cfg=conf,
               c=SimpleNamespace(lift=scope["lift"]))
    exec(compile(ast.Module(body=blocks[0],type_ignores=[]), str(path), "exec"), ctx)
    return ctx["c"].ref


def compare(name, a, b):
    if not all(np.isfinite(x).all() for x in map(np.asarray, a+b)):
        raise RuntimeError(f"{name}: nonfinite objective or derivative")
    np.testing.assert_array_equal(a[0],b[0],err_msg=name+" objective")
    np.testing.assert_array_equal(a[1],b[1],err_msg=name+" gradient")
    return {"value":float(a[0]), "max_gradient_difference":float(np.max(np.abs(a[1]-b[1])))}


def test_small(root, p, d, y0):
    ff = {m: mod.source_files(root) for m, mod in METHODS.items()}
    core = core_scope(ff["NL2"])
    f,g=core["normalized_l2_objective_grad"](p.ravel(),d.ravel())
    out={"NL2":compare("NL2",nl2.evaluate(p,d),(f,g.reshape(p.shape)))}
    s=cfg(root,"GSOT");dt=.004
    ctx=dict(np=np, linear_sum_assignment=linear_sum_assignment, d=d, y0=y0, dt=dt,
             RMS=float(np.sqrt(np.mean(d*d))))
    only_definitions(driver(ff["GSOT"]), ["GraphLoss"],ctx)
    obj=ctx["GraphLoss"](s)
    out["GSOT"]=compare("GSOT",gsot.create(d,y0,dt,tau=s["tau"])(p),obj(p))
    v=cfg(root,"VUOT")
    ctx=dict(np=np,dctn=dctn,idctn=idctn)
    only_definitions(select(ff["VUOT"],"paper_vuot.py"),["PaperVUOT"],ctx)
    only_definitions(driver(ff["VUOT"]),["AuditedVUOT"],ctx)
    obj=ctx["AuditedVUOT"](d,v)
    native=obj(p)
    a=vuot.create(d,mass=v["mass"],time_factor=v["time_factor"],inner_tol=v["inner_tol"])
    out["VUOT"]=compare("VUOT",a(p),native)
    np.testing.assert_array_equal([a.worst_gap,a.worst_residual,a.max_inner_iterations],
                                  [obj.worst_gap,obj.worst_residual,obj.max_inner_iterations])
    q=cfg(root,"QVOT")
    native_setup=native_graph(driver(ff["QVOT"]),d,q,core)
    qsetup=qvot.setup(d,eps=q["eps"],graph_weights=q["graph_weights"],cross_weight=q["cross_weight"])
    np.testing.assert_array_equal(native_setup["B"].data,qsetup["B"].data)
    np.testing.assert_array_equal(native_setup["B"].indices,qsetup["B"].indices)
    np.testing.assert_array_equal(native_setup["B"].indptr,qsetup["B"].indptr)
    f,g=core["frozen_objective_grad"](p.ravel(),native_setup)
    out["QVOT"]=compare("QVOT",qvot.evaluate(p,qsetup),(f,g.reshape(p.shape)))
    return out


def test_marmousi(root,p,d):
    # Only the actual native source fingerprints and R447 CPU data expression are checked.
    files={m:mod.source_files(root) for m,mod in METHODS.items()}
    out={"native_source_fingerprints":"PASS_ALL_4_METHODS",
         "accelerated_GSOT_VUOT_QVOT":"NOT_EXECUTED; use original case04 replay on GPU"}
    try:
        import torch
    except ImportError:
        return {**out,"NL2_torch_cpu":"SKIPPED_TORCH_NOT_INSTALLED"}
    ctx={"torch":torch}
    only_definitions(select(files["NL2"],"r447_nl2.py"),["nl2_value"],ctx)
    a=torch.tensor(p,dtype=torch.float64,requires_grad=True)
    b=torch.tensor(d,dtype=torch.float64)
    f=ctx["nl2_value"](a,b); grad,=torch.autograd.grad(f,a)
    fx,gx=nl2.evaluate(p,d)
    np.testing.assert_allclose(float(f.detach()),fx,rtol=1e-12,atol=1e-14)
    np.testing.assert_allclose(grad.detach().numpy(),gx,rtol=1e-12,atol=1e-14)
    return {**out,"NL2_torch_cpu":"PASS"}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
    ap.add_argument("--case",type=Path,action="append",help="Test specified frozen case paths instead of all root cases")
    a=ap.parse_args()
    paths=a.case or [a.root/c for c in SOURCE_HASHES]
    rng=np.random.default_rng(39631)
    d=rng.normal(size=(2,3,5));p=d+.05*rng.normal(size=d.shape);y0=d+.38*rng.normal(size=d.shape)
    results={}
    for r in paths:
        if r.name=="Case02_Circle":
            results[r.name]={"native_source_fingerprints":{m:len(mod.source_files(r)) for m,mod in METHODS.items()}, "elastic_production_GPU":"NOT_EXECUTED"}
        elif r.name=="Case04_Marmousi":
            results[r.name]=test_marmousi(r,p,d)
        else:
            results[r.name]=test_small(r,p,d,y0)
    print(json.dumps({"test":"raw data-fidelity CPU source equivalence","no_gpu":True,
                      "cases":results},indent=2,allow_nan=False))


if __name__=="__main__":
    main()
