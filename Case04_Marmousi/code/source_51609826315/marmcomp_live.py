import os,json,time,base64,hashlib,urllib.request,urllib.error,io
from pathlib import Path
import numpy as np
API=os.environ["GITHUB_API_URL"]+"/repos/"+os.environ["GITHUB_REPOSITORY"]
TOKEN=os.environ["GH_TOKEN"]
RUN=os.environ["GITHUB_RUN_ID"]; ATT=os.environ["GITHUB_RUN_ATTEMPT"]
ISSUE=28
def req(path,method="GET",data=None,missing=False):
    for k in range(4):
        try:
            q=urllib.request.Request(API+path,data=None if data is None else json.dumps(data,allow_nan=False).encode(),method=method,headers={"Authorization":"Bearer "+TOKEN,"Accept":"application/vnd.github+json","Content-Type":"application/json","User-Agent":"marmcomp-live-pilot"})
            with urllib.request.urlopen(q,timeout=25) as f:return json.load(f)
        except urllib.error.HTTPError as e:
            if e.code==404 and missing:return None
            if e.code not in (429,500,502,503,504):raise
        except (OSError,TimeoutError):pass
        time.sleep(2**k)
    raise RuntimeError("GitHub live transport failed: "+path)
def branch(node):return "marmcomp-live-formal300-"+RUN+"-"+ATT+"-"+str(node)
def sha(a):return hashlib.sha256(a).hexdigest()
def previous(node,path):
    ref="marmcomp-live-formal100-51599577521-1-"+str(node)
    r=req("/contents/"+path+"?ref="+ref)
    assert r["encoding"]=="base64"
    data=base64.b64decode(r["content"])
    assert hashlib.sha1(("blob "+str(len(data))+"\0").encode()+data).hexdigest()==r["sha"]
    return data
def get(node,path):
    r=req("/contents/"+path+"?ref="+branch(node),missing=True)
    if r is None:return None
    assert r["encoding"]=="base64"
    data=base64.b64decode(r["content"])
    assert hashlib.sha1(("blob "+str(len(data))+"\0").encode()+data).hexdigest()==r["sha"]
    return data
def init(node):
    assert req("")["private"]
    ref="/git/ref/heads/"+branch(node)
    if req(ref,missing=True) is None:
        req("/git/refs","POST",dict(ref="refs/heads/"+branch(node),sha=os.environ["GITHUB_SHA"]))
def put(node,path,data):
    existing=None
    if existing is not None:
        assert existing==data,"immutable checkpoint conflict"
        return
    try:
        req("/contents/"+path,"PUT",dict(message="Sealed Marmousi checkpoint "+path,content=base64.b64encode(data).decode(),branch=branch(node)))
    except Exception:
        if get(node,path)!=data:raise
def put_json(node,path,obj):put(node,path,json.dumps(obj,sort_keys=True,allow_nan=False).encode())
def note(obj):req("/issues/"+str(ISSUE)+"/comments","POST",dict(body=obj))

