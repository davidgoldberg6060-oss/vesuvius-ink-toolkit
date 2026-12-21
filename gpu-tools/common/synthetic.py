"""Synthetic reserved-safe dataset + public manifest builder. MIT Treyvon Pattillo.

Synthetic data proves the training loop end-to-end (checkpoint + metrics);
it is NOT real papyrus and supports no letter claim. Every manifest row is
gated by common.check_row: synthetic rows declare volume_z=3000 with z1 far
below the reserved highest-z third (limit 2000).
"""
import csv, os
import numpy as np
from common import check_row, blur2d

FIELDS = ["scroll","volume_z","z0","z1","split","path","label_path","ink2d_path",
          "blank_path","blank3d_path","depth_path","fiber_path","heatmap_path",
          "soft_path","weight_path","teacher_a_path","teacher_b_path","sheet_path"]

def _sample(rng, depth, size):
    D,H,W = depth,size,size
    yy,xx = np.mgrid[0:H,0:W]
    # smooth sheet surface + smooth fiber brightness + thick-through-z blob
    surf = D/2 + 2.0*np.sin(xx/W*3.1+rng.uniform(0,6)) + 1.5*np.cos(yy/H*2.3+rng.uniform(0,6))
    depth_map = np.clip(np.round(surf),1,D-2).astype(np.int64)
    fiber = 0.6*np.exp(-((yy-rng.uniform(0,H))**2)/(2*(H/3)**2)) \
          + 0.4*np.sin((xx*np.cos(rng.uniform(0,3))+yy*np.sin(rng.uniform(0,3)))/3.0)
    vol = rng.normal(0,0.25,(D,H,W)).astype(np.float32)
    vol += fiber[None].astype(np.float32)*0.5
    by,bx = rng.uniform(0,H),rng.uniform(0,W)
    vol += (1.2*np.exp(-((yy-by)**2+(xx-bx)**2)/(2*(size/6)**2)))[None].astype(np.float32)
    # letter-like strokes on the sheet plane only (thin in z)
    ink2d = np.zeros((H,W),np.float32); centers=[]
    for r in range(8,H-10,12):
        for c in range(6,W-8,9):
            if rng.random()<0.25: continue
            ink2d[r:r+7,c:c+2]=1; ink2d[r,c:c+6]=1
            if rng.random()<0.5: ink2d[r+3,c:c+6]=1
            centers.append((r+3,c+3))
    ink3d = np.zeros((D,H,W),np.float32); sheet = np.zeros((D,H,W),np.float32)
    for d in range(D):
        on = (depth_map==d)
        sheet[d]=on
        ink3d[d]=ink2d*on
        vol[d]+=ink3d[d]*1.4
        if d>0: vol[d]+=ink2d*(depth_map==d-1)*0.4
        if d<D-1: vol[d]+=ink2d*(depth_map==d+1)*0.4
    vol = ((vol-vol.mean())/(vol.std()+1e-6)).astype(np.float32)
    # derived labels for the other nine tools
    theta = np.arctan2(np.gradient(fiber,axis=0),np.gradient(fiber,axis=1)+1e-6)
    coh = np.clip(np.abs(np.gradient(fiber,axis=0))+np.abs(np.gradient(fiber,axis=1)),0,1)
    fiber_lbl = np.stack([np.cos(2*theta),np.sin(2*theta),coh]).astype(np.float32)
    heat = np.zeros((3,H,W),np.float32)
    for cy,cx in centers:
        heat[0]+=np.exp(-((yy-cy)**2+(xx-cx)**2)/(2*2.0**2))
    heat[0]=np.clip(heat[0],0,1)
    soft_a = np.clip(blur2d(ink2d,3)+rng.normal(0,0.08,(H,W)),0,1).astype(np.float32)
    soft_b = np.clip(blur2d(ink2d,5)+rng.normal(0,0.08,(H,W)),0,1).astype(np.float32)
    return dict(crop=vol, ink3d=ink3d, ink2d=ink2d, blank=(1-ink2d).astype(np.float32),
                blank3d=(1-ink3d).astype(np.float32), depth=depth_map, fiber=fiber_lbl,
                heatmap=heat, soft=((soft_a+soft_b)/2).astype(np.float32),
                weight=(1-np.abs(soft_a-soft_b)).astype(np.float32),
                teacher_a=soft_a, teacher_b=soft_b, sheet=sheet)

def make_synthetic(outdir, n=24, depth=16, size=64, seed=42):
    """Write n synthetic samples + manifest.csv under outdir; return manifest path."""
    os.makedirs(outdir,exist_ok=True)
    rng=np.random.default_rng(seed); rows=[]
    for i in range(n):
        s=_sample(rng,depth,size); pre=os.path.join(outdir,f"syn{i:03d}")
        paths={}
        for k,v in s.items():
            p=f"{pre}_{k}.npy"; np.save(p,v); paths[k]=os.path.basename(p)
        z0=100+i*depth; z1=z0+depth
        ok,why=check_row(z0,z1,3000); assert ok,why
        rows.append(dict(scroll="synthetic",volume_z=3000,z0=z0,z1=z1,
            split="val" if i%5==4 else "train", path=paths["crop"],
            label_path=paths["ink3d"], ink2d_path=paths["ink2d"],
            blank_path=paths["blank"], blank3d_path=paths["blank3d"],
            depth_path=paths["depth"], fiber_path=paths["fiber"],
            heatmap_path=paths["heatmap"], soft_path=paths["soft"],
            weight_path=paths["weight"], teacher_a_path=paths["teacher_a"],
            teacher_b_path=paths["teacher_b"], sheet_path=paths["sheet"]))
    man=os.path.join(outdir,"manifest.csv")
    with open(man,"w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
    return man

def make_public_manifest(data_dir, out_csv, scroll, volume_z, z0, z1):
    """Pair *_crop.npy with *_label.npy in data_dir into a gated manifest.
    Caller must supply the true volume_z/z-range of the public crops; the
    reserved guard rejects anything touching the highest-z third."""
    ok,why=check_row(z0,z1,volume_z)
    if not ok: raise ValueError(f"public manifest rejected by reserved guard: {why}")
    crops=sorted(f for f in os.listdir(data_dir) if f.endswith("_crop.npy"))
    if not crops: raise ValueError(f"no *_crop.npy files in {data_dir}")
    rows=[]
    for i,c in enumerate(crops):
        lbl=c[:-9]+"_label.npy"
        if not os.path.exists(os.path.join(data_dir,lbl)):
            raise ValueError(f"missing label pair for {c}: {lbl}")
        row={k:"" for k in FIELDS}
        row.update(scroll=scroll,volume_z=volume_z,z0=z0,z1=z1,
                   split="val" if i%5==4 else "train",path=c,label_path=lbl)
        rows.append(row)
    with open(out_csv,"w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
    return out_csv
