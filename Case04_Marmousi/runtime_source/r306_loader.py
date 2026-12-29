"""R306 exact loader checks for precompiled R302 SWEEP cores; no solver changes."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

VERS = re.compile(r"\bName: ((?:GLIBCXX|CXXABI)_[A-Za-z0-9_.]+)\b")
PINS = {
    "control": "3bfd6224bacf26be3dc33baf2adb5e6bf3712c42a3af7ad490c38a6a1d7a9f04",
    "patched": "a6027ad4e5756d1b161c76d8e66946ff9af7676baccaaba28bc7394a986ec160",
}

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()

def run_text(argv,env=None):
    q=subprocess.run(argv,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env=env,check=False)
    return q.returncode,q.stdout

def elf_defs(text):
    active=False
    result=set()
    for line in text.splitlines():
        if "Version definition section" in line:active=True
        elif "Version needs section" in line:active=False
        if active:result.update(VERS.findall(line))
    return result

def elf_needs(text):
    active=False
    dep=None
    result=set()
    for line in text.splitlines():
        if "Version needs section" in line:active=True
        if not active:continue
        match=re.search(r"\bFile:\s+(\S+)",line)
        if match:dep=match[1]
        if dep=="libstdc++.so.6":result.update(VERS.findall(line))
    return result

def exact_ldd_path(text,lib):
    # GNU ldd may show an absolute preloaded DSO without '=>'; its verbose
    # version rows additionally show the loader's provider for each version.
    variants=[]; actual=[]
    relevant=[]
    for line in text.splitlines():
        if "GLIBCXX_" in line or "CXXABI_" in line:
            if "not found" in line:raise RuntimeError(line)
        paths=re.findall(r"/[^\s()]*libstdc\+\+\.so\.6(?:\.[0-9.]+)?(?=\s|$)",line)
        if not paths:continue
        relevant.append(line.strip())
        for path in paths:
            p=Path(path)
            if p.is_absolute():
                variants.append(p.resolve())
                if "(GLIBCXX_3.4.30)" in line and "=>" in line:actual.append(p.resolve())
    assert variants and set(variants)=={lib}, (str(lib),[str(x) for x in variants],relevant)
    return dict(paths=sorted({str(x) for x in variants}),glibcxx_3_4_30_provider=sorted({str(x) for x in actual}),lines=relevant)

def resolved_maps(prefix):
    found=set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields=line.split(maxsplit=5)
        if len(fields)<6:continue
        path=fields[5]
        if not path.startswith("/") or not Path(path.removesuffix(" (deleted)")).name.startswith(prefix):continue
        assert not path.endswith(" (deleted)"),path
        found.add(Path(path).resolve())
    return found

def attest_versions(out,lib,cores,cufft):
    out=Path(out)
    lib=Path(lib).resolve(strict=True)
    cufft=Path(cufft).resolve(strict=True)
    rc,text=run_text(["readelf","-W","-d",str(lib)])
    (out/"system_libstdcxx_dynamic.txt").write_text(text)
    assert rc==0 and re.search(r"\(SONAME\).*\[libstdc\+\+\.so\.6\]",text),text
    rc,text=run_text(["readelf","-W","-V",str(lib)])
    (out/"system_libstdcxx_versions.txt").write_text(text)
    available=elf_defs(text)
    assert rc==0 and "GLIBCXX_3.4.30" in available, str(lib)
    proof={}
    for variant,core_path in cores.items():
        core=Path(core_path).resolve(strict=True)
        rc,text=run_text(["readelf","-W","-V",str(core)])
        (out/f"{variant}_needed_versions.txt").write_text(text)
        needed=elf_needs(text)
        assert rc==0 and needed and not (needed-available), (variant, sorted(needed-available))
        env=dict(os.environ,LD_PRELOAD=str(lib),LC_ALL="C")
        # Scope the wheel directory to ldd ONLY. The real Python smoke and
        # original solver preserve LD_LIBRARY_PATH and import torch first.
        old=env.get("LD_LIBRARY_PATH","")
        env["LD_LIBRARY_PATH"]=str(cufft.parent)+(os.pathsep+old if old else "")
        rc,ldd=run_text(["ldd","-v",str(core)],env)
        (out/f"{variant}_ldd.txt").write_text(ldd)
        assert rc==0, (variant,rc,ldd)
        providers=exact_ldd_path(ldd,lib)
        if "GLIBCXX_3.4.30" in needed:assert providers["glibcxx_3_4_30_provider"]==[str(lib)],providers
        unresolved=[x.strip() for x in ldd.splitlines() if "=> not found" in x]
        proof[variant]=dict(core=str(core),core_sha256=sha(core),required_from_libstdcxx=sorted(needed),ldd_provider=providers,
                            ldd_other_unresolved=unresolved)
    assert any("GLIBCXX_3.4.30" in r["required_from_libstdcxx"] for r in proof.values()),proof
    res=dict(compiler_runtime=str(lib),sha256=sha(lib),defined_glibcxx_3_4_30=True,
             ldd_only_cufft_search_dir=str(cufft.parent),cores=proof)
    (out/"loader_versions.json").write_text(json.dumps(res,indent=2)+"\n")
    print("R306_RUNTIME_COMPATIBLE",str(lib),res["sha256"],flush=True)

def smoke(out,root,variant,lib,cufft):
    # Same imports/entry point as the immutable R304 scientific diagnostic.
    import importlib.metadata as md
    import numpy
    import torch
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot
    from scipy.ndimage import uniform_filter
    import sweep
    from sweep.equations import Acoustic
    from sweep.propagator.torch import PropTorch
    from sweep.signal import ricker
    from sweep.datasets import load_marmousi, MARMOUSI_DH
    from sweep.propagator.options import Full
    from sweep.backend.c import loader, abi
    from sweep.utils.torch import EdgePadding
    import sweep.propagator._c as native
    import sweep.propagator._torch_eager as eager
    root=Path(root).resolve(strict=True); out=Path(out)
    lib=Path(lib).resolve(strict=True); cufft=Path(cufft).resolve(strict=True)
    core=root/("core_"+variant)/"libsweep_core.so"
    assert os.environ["LD_PRELOAD"]==str(lib)
    assert Path(os.environ["SWEEP_CORE"]).resolve(strict=True)==core
    assert Path(sweep.__file__).resolve().parent==root/"overlay/sweep"
    assert torch.__version__=="2.6.0+cu126" and md.version("sweep-solver")=="0.3.7" and md.version("sweepx")=="0.4.2"
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    assert list(torch.cuda.get_device_capability(0))==[8,9]
    assert native.EdgePadding is eager.EdgePadding is EdgePadding
    assert abi.ABI_VERSION==5 and sha(core)==PINS[variant]
    assert resolved_maps("libstdc++.so.6")=={lib}, resolved_maps("libstdc++.so.6")
    dll=loader.core_lib("cuda")
    assert Path(dll._name).resolve(strict=True)==core and dll.sweep_core_abi_version()==5
    assert dll.sweep_layout_count()==len(abi.LAYOUT_PROBE) and dll.sweep_entry_count()>0
    assert resolved_maps("libstdc++.so.6")=={lib},resolved_maps("libstdc++.so.6")
    assert resolved_maps("libsweep_core.so")=={core},resolved_maps("libsweep_core.so")
    assert resolved_maps("libcufft.so.11")=={cufft},resolved_maps("libcufft.so.11")
    res=dict(passed=True,variant=variant,core=str(core),core_sha256=sha(core),runtime=str(lib),
             runtime_sha256=sha(lib),cufft=str(cufft),abi=5,entry_count=int(dll.sweep_entry_count()),
             layout_count=int(dll.sweep_layout_count()),torch=torch.__version__,gpu=torch.cuda.get_device_name(0))
    (out/f"{variant}_dlopen.json").write_text(json.dumps(res,indent=2)+"\n")
    print("R306_DLOPEN_VERIFIED",json.dumps(res),flush=True)

if __name__=="__main__":
    action,*args=sys.argv[1:]
    if action=="ldd":
        out,lib,cufft,root=args
        cores={a:Path(root)/("core_"+a)/"libsweep_core.so" for a in PINS}
        assert all(sha(p)==PINS[a] for a,p in cores.items())
        attest_versions(out,lib,cores,cufft)
    elif action=="smoke":smoke(*args)
    else:raise SystemExit("unknown R306 loader action")
