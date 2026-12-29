"""Fixed server-3 R307 geometry and effect-free scientific gate helpers."""
import hashlib, json, math
from pathlib import Path
import numpy as np

COARSE=(141,681)
FINE=(421,2041)
SHOT_IDS=(0,9)
COARSE_DH=25.
COARSE_DT=.002
COARSE_NT=2000
NREC=200
NT_FINE=16000
RATIO=3
TIME_FACTOR=8
ABCN_COARSE=50
ABCN_FINE=150
M=4
CHUNK=224  # Number of time steps between snapshots, not number of snapshots.
FD_H=(8.,4.,2.,1.,.5)
FDTOL=.01
CHAIN_TOL=1e-5
REPLAY_TOL=1e-4  # Registered equivalence veto (strict, not a tuned PDE tolerance).
GIB=1<<30
ALLOC_CAP=10*GIB
FREE_MIN=12*GIB
TRUTH_FINE_SHA="96eaa15ad33e0bf3aac9d5f6c391b88ea079512de12c22fbc12e61f3fc797f2b"
INITIAL_FINE_SHA="ee0c63092ffaf01bbb9539b314d85d6ec9e8161efec96a0a0334df1bfdb65177"
PHYSICS_PLAN="refined8p333m_0p25ms"
PHYSICS_LIMITS=dict(time=.005,reference=.01,space_time=.02,fine_time=.005)
PHYSICS_SHA=dict(truth=TRUTH_FINE_SHA,initial=INITIAL_FINE_SHA)

def path_sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):h.update(block)
    return h.hexdigest()

def array_sha(a):return hashlib.sha256(np.asarray(a).tobytes()).hexdigest()

def relative(a,b):
    a=np.asarray(a,dtype=np.float64);b=np.asarray(b,dtype=np.float64)
    assert a.shape==b.shape
    return float(np.linalg.norm(a-b)/max(float(np.linalg.norm(b)),1e-30))

def scalar_relative(a,b):return abs(a-b)/max(abs(a),abs(b),1e-20)

def ladder_ok(r):
    assert tuple(x["h"] for x in r)==FD_H
    # Preserve original adjacent-two 1% rule. In addition, require the
    # receiver-dot cross-check on that same adjacent pair (not a substitute).
    return any(max(a["relative"],b["relative"],a["receiver_relative"],b["receiver_relative"])<=FDTOL for a,b in zip(r,r[1:]))

def geometry():
    sx=np.linspace(COARSE[1]*.1,COARSE[1]*.9,20).astype(np.int64)
    rx=np.linspace(0,COARSE[1]-1,NREC).astype(np.int64)
    s=np.stack([sx,np.full(20,2,dtype=np.int64)],axis=1)
    r=np.repeat(np.stack([rx,np.full(NREC,4,dtype=np.int64)],axis=1)[None,...],20,axis=0)
    sample=np.arange(TIME_FACTOR-1,NT_FINE,TIME_FACTOR,dtype=np.int64)
    assert tuple((n-1)*RATIO+1 for n in COARSE)==FINE
    assert len(sample)==COARSE_NT and sample[0]==7 and sample[-1]==15999
    assert np.allclose((sample+1)*(COARSE_DT/TIME_FACTOR),(np.arange(COARSE_NT)+1)*COARSE_DT,rtol=0.,atol=1e-13)
    assert all(np.allclose(a*(COARSE_DH/RATIO)*RATIO,a*COARSE_DH,rtol=0.,atol=1e-9) for a in (s,r))
    return s,r,sample

def memory_bounds(spatial,slab_x,slab_z,nt,chunk=CHUNK,batch=1):
    z,x=map(int,spatial)
    assert all(v>0 for v in (z,x,slab_x,slab_z,nt,chunk,batch))
    assert slab_x<=x and slab_z<=z
    one=4*z*x*batch
    fields=4*batch*(2*z*x+2*z*slab_x+2*x*slab_z)
    count=math.ceil(nt/chunk)
    replay=one*chunk
    return dict(padded_shape=[z,x],slab_x=slab_x,slab_z=slab_z,nt=nt,batch=batch,chunk_steps=chunk,expected_count=count,
                full_tape_bytes=nt*one,snapshot_bytes=fields*count,replay_bytes=replay,principal_bytes=fields*count+replay)

def check_physical_gate(g):
    assert g["physical_pass"] is True and g["qualified_plan"]==PHYSICS_PLAN
    assert g["legacy_author_observations_certified"] is False and g["observed_archive_unchanged"] is True
    assert g["thresholds"]==PHYSICS_LIMITS
    for label,want in PHYSICS_SHA.items():
        ops=[x for x in g["operations"] if x["label"]==label and x["scope"]=="full" and (x["ratio"],x["time_factor"])==(3,8)]
        assert len(ops)==1,ops
        x=ops[0]
        assert x["shot_count"]==20 and x["sha256"]==want
        assert x["dt_s"]==COARSE_DT/8 and x["dh_m"]==COARSE_DH/3 and x["source_multiplier"]==9/64
        assert (x["physical_sample_first"],x["physical_sample_last"])==(7,15999)
        q=[r for r in g["rows"] if r["label"]==label and r["scope"]=="full" and r["plan"]==PHYSICS_PLAN]
        assert len(q)==1 and q[0]["passed"] is True
        assert q[0]["shots"]==list(range(20))
        for k,v in PHYSICS_LIMITS.items():
            assert max(q[0]["aligned"][k].values())<=v
    return True
