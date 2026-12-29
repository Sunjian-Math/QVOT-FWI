import hashlib,json,os,pathlib,sys,importlib.metadata as m
root,lib=map(pathlib.Path,sys.argv[1:])
path=root/"input/r306_patched_dlopen.json"
original=path.read_bytes()
a=json.loads(original)
assert a["passed"] and a["variant"]=="patched"
d=m.distribution("nvidia-cufft-cu12")
assert d.version=="11.3.0.4"
local=pathlib.Path(d.locate_file("nvidia/cufft/lib/libcufft.so.11")).resolve(strict=True)
h=hashlib.sha256()
with local.open("rb") as f:
    for b in iter(lambda:f.read(2097152),b""):h.update(b)
assert h.hexdigest()==os.environ["EXPECTED_CUFFT_SHA"],"cuFFT bytes differ from original S3"
assert hashlib.sha256(lib.read_bytes()).hexdigest()==a["runtime_sha256"]
record=dict(original_receipt_sha256=hashlib.sha256(original).hexdigest(),cufft_sha256=h.hexdigest(),libstd_sha256=a["runtime_sha256"],old={key:a[key] for key in ("cufft","runtime")},new=dict(cufft=str(local),runtime=str(lib)),only_paths_changed=True)
(root/"results/evidence/r306_patched_dlopen.original.json").write_bytes(original)
a.update(record["new"])
assert all(a[k]==v for k,v in json.loads(original).items() if k not in ("cufft","runtime"))
path.write_text(json.dumps(a,indent=2)+"\n")
record["localized_receipt_sha256"]=hashlib.sha256(path.read_bytes()).hexdigest()
(root/"results/evidence/r356_path_mapping.json").write_text(json.dumps(record,indent=2)+"\n")
print("R356_PATHS_ONLY_MAPPED",json.dumps(record),flush=True)
