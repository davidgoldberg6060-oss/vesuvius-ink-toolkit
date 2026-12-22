"""Shared utilities: reserved-region guard + metrics. MIT Treyvon Pattillo.
3D Ink rule: highest-z third of each 8-9um Grand Prize volume is reserved;
NO training use in any form. Every manifest row must prove z1 <= floor(2Z/3).
Shared here on purpose: the guard and small numeric helpers only. Each tool's
architecture, loss, gating and reference logic live in its own folder.
"""
import csv

def check_row(z0,z1,volume_z,is_grand_prize=True,atlas_allowed=None):
    if z1<=z0 or z0<0: return False,"invalid z range"
    if atlas_allowed is False: return False,"ATLAS 3DINK_PRIZE_ALLOWED=false"
    if not is_grand_prize: return True,"non-Grand-Prize volume"
    if volume_z<=0: return False,"unknown Z: cannot prove safe"
    limit=int(2*volume_z/3)
    if z1>limit: return False,f"overlaps reserved z>={limit}"
    return True,f"below reserved third (z1={z1}<={limit})"

def read_manifest(path):
    """Read manifest.csv and gate EVERY row through check_row before any use.
    Columns: scroll,volume_z,z0,z1,path,label_path[,extra tool columns].
    Raises ValueError on the first unsafe/incomplete row; returns list of dicts."""
    with open(path,newline="") as f:
        rows=list(csv.DictReader(f))
    if not rows: raise ValueError(f"manifest {path} has no rows")
    for i,r in enumerate(rows):
        try:
            z0,z1,vz=int(r["z0"]),int(r["z1"]),int(r["volume_z"])
        except Exception as e:
            raise ValueError(f"manifest row {i}: bad z/volume_z fields: {r}") from e
        atlas=r.get("atlas_3dink_allowed","").strip().lower()
        ok,why=check_row(z0,z1,vz,atlas_allowed=(False if atlas=="false" else None))
        if not ok: raise ValueError(f"manifest row {i} REJECTED by reserved guard: {why}: {r}")
        if not r.get("path"): raise ValueError(f"manifest row {i}: missing path")
    return rows

def auc(scores,labels):
    import numpy as np; s=np.asarray(scores,float).ravel(); y=np.asarray(labels).ravel()
    pos,neg=s[y==1],s[y==0]
    if len(pos)==0 or len(neg)==0: return float("nan")
    return float((pos[:,None]>neg[None,:]).mean()+0.5*(pos[:,None]==neg[None,:]).mean())

def dice(a,b,t=0.5):
    import numpy as np; a=np.asarray(a)>t; b=np.asarray(b)>t
    return float(2*(a&b).sum()/max(1,a.sum()+b.sum()))

def blur2d(a,iters=8):
    """Cheap separable-ish box blur by repeated neighbour averaging (numpy)."""
    import numpy as np; b=np.asarray(a,float).copy()
    for _ in range(iters):
        b=(np.roll(b,1,0)+np.roll(b,-1,0)+np.roll(b,1,1)+np.roll(b,-1,1))/4.0
    return b

def highpass(a,iters=8):
    import numpy as np; return np.clip(np.asarray(a,float)-blur2d(a,iters),0,None)

def sigmoid(x):
    import numpy as np; return 1.0/(1.0+np.exp(-np.asarray(x,float)))
