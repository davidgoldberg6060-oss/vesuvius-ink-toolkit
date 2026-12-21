"""Shared real training engine for the 10 GPU tools. MIT Treyvon Pattillo.

Each tool keeps its own Net + loss_fn + step_fn (distinct logic); this module
only owns the loop: reserved-guard re-check, train/val split, shuffle, AMP on
CUDA, grad clip, cosine LR, best+last checkpoint (dict with state_dict,
epoch, metrics, config), and metrics JSON history. Synthetic fallback: if
--manifest is missing (or --synthetic given) a synthetic reserved-safe
dataset is generated first, so a Kaggle run always trains and checkpoints.
"""
import argparse, json, os, random, sys, time
sys.path.insert(0, os.path.dirname(__file__))
from common import check_row, read_manifest

def _default_out(name):
    base = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
    return os.path.join(base, name)

def add_train_args(ap, ckpt_name, default_epochs=20, default_lr=1e-3):
    ap.add_argument("--epochs",type=int,default=default_epochs)
    ap.add_argument("--manifest",default=None,help="manifest.csv; omit/missing -> synthetic")
    ap.add_argument("--synthetic",action="store_true",help="generate synthetic reserved-safe data")
    ap.add_argument("--synthetic-n",type=int,default=24)
    ap.add_argument("--synthetic-size",type=int,default=64)
    ap.add_argument("--synthetic-depth",type=int,default=16)
    ap.add_argument("--synthetic-dir",default=None)
    ap.add_argument("--out",default=_default_out(ckpt_name))
    ap.add_argument("--metrics",default=None,help="default: <out>.metrics.json")
    ap.add_argument("--lr",type=float,default=default_lr)
    ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--dry-run",action="store_true")
    return ap

def resolve_manifest(a):
    """Return (rows, manifest_path, synthetic_bool); paths made absolute."""
    synthetic = a.synthetic or not a.manifest or not os.path.exists(a.manifest)
    if synthetic:
        from synthetic import make_synthetic
        outdir = a.synthetic_dir or _default_out("synthetic_data")
        man = make_synthetic(outdir, n=a.synthetic_n, depth=a.synthetic_depth,
                             size=a.synthetic_size, seed=a.seed)
        print(f"synthetic dataset: {a.synthetic_n} samples -> {man} "
              f"(proves loop/checkpoint; NOT real papyrus)")
    else:
        man = a.manifest
    rows = read_manifest(man)
    base = os.path.dirname(os.path.abspath(man))
    for r in rows:
        ok,why = check_row(int(r["z0"]),int(r["z1"]),int(r["volume_z"]))
        assert ok, why
        for k,v in list(r.items()):
            if k.endswith("_path") or k=="path":
                if v and v!="-" and not os.path.isabs(v):
                    r[k]=os.path.join(base,v)
    print(f"manifest OK: {len(rows)} reserved-safe rows ({man})")
    return rows, man, synthetic

def load_np(path):
    import numpy as np
    return np.load(path).astype("float32")

def fit_depth(arr, depth):
    """Crop/pad (edge) axis0 of a (D,H,W) slab to exactly depth."""
    import numpy as np
    if arr.shape[0]==depth: return arr
    if arr.shape[0]>depth:
        s=(arr.shape[0]-depth)//2; return arr[s:s+depth]
    pad=depth-arr.shape[0]
    return np.pad(arr,((pad//2,pad-pad//2),(0,0),(0,0)),mode="edge")

def run_training(tool, net, rows, step_fn, a, eval_fn=None, config=None):
    """step_fn(net,row,dev)->loss tensor. eval_fn(net,rows,dev)->dict (optional).
    Saves best checkpoint to a.out, last to a.out+'.last', metrics JSON."""
    import torch
    random.seed(a.seed); torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"tool={tool} device={dev} "
          f"{torch.cuda.get_device_name(0) if dev=='cuda' else ''}")
    net = net.to(dev)
    train=[r for r in rows if r.get("split")!="val"] or rows
    val=[r for r in rows if r.get("split")=="val"] or rows[-max(1,len(rows)//5):]
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,max(1,a.epochs))
    scaler=torch.amp.GradScaler("cuda",enabled=(dev=="cuda"))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)),exist_ok=True)
    metrics_path = a.metrics or (a.out+".metrics.json")
    hist=[]; best=float("inf"); t0=time.time()
    for ep in range(a.epochs):
        net.train(); random.shuffle(train); tot=0.0
        for r in train:
            opt.zero_grad()
            with torch.autocast("cuda",enabled=(dev=="cuda")):
                loss=step_fn(net,r,dev)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.0)
            scaler.step(opt); scaler.update(); tot+=float(loss.detach())
        sched.step()
        net.eval(); vtot=0.0
        with torch.no_grad():
            for r in val:
                with torch.autocast("cuda",enabled=(dev=="cuda")):
                    vtot+=float(step_fn(net,r,dev).detach())
        rec=dict(epoch=ep,train_loss=tot/len(train),val_loss=vtot/len(val),
                 lr=float(opt.param_groups[0]["lr"]),elapsed_s=round(time.time()-t0,1))
        if eval_fn:
            try:
                with torch.no_grad(): rec.update(eval_fn(net,val,dev))
            except Exception as e: rec["eval_error"]=str(e)
        hist.append(rec)
        ckpt=dict(tool=tool,epoch=ep,state_dict=net.state_dict(),metrics=rec,
                  config=config or {},seed=a.seed,device=dev)
        torch.save(ckpt,a.out+".last")
        if rec["val_loss"]<best:
            best=rec["val_loss"]; torch.save(ckpt,a.out)
        with open(metrics_path,"w") as f:
            json.dump(dict(tool=tool,device=dev,best_val_loss=best,
                           checkpoint=a.out,history=hist),f,indent=1)
        print(f"epoch {ep} train {rec['train_loss']:.4f} val {rec['val_loss']:.4f} "
              f"-> {a.out} metrics {metrics_path}",flush=True)
    print(f"DONE tool={tool} best_val_loss={best:.4f} checkpoint={a.out} "
          f"metrics={metrics_path} elapsed={time.time()-t0:.1f}s")
    return dict(best_val_loss=best,checkpoint=a.out,metrics=metrics_path,history=hist)
