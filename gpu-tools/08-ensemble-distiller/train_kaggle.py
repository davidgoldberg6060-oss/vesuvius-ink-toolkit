"""08 train. MIT Treyvon Pattillo. Loss: agreement-weighted distillation BCE, T=2.
Manifest: slab (D,H,W), soft_path/label (H,W), weight_path (H,W)."""
import argparse,os,sys
sys.path.insert(0,os.path.join(os.path.dirname(__file__),"..","common"))
sys.path.insert(0,os.path.dirname(__file__))
from training import add_train_args,resolve_manifest,run_training,load_np,fit_depth

def loss_fn(logits,soft,weight,temp=2.0):
    import torch,torch.nn.functional as F
    t=torch.sigmoid(torch.logit(soft.clamp(1e-6,1-1e-6))/temp)
    bce=F.binary_cross_entropy_with_logits(logits/temp,t,reduction="none")
    return (weight*bce).sum()/weight.sum().clamp(min=1)
def step_fn(net,r,dev,a):
    import torch
    assert r.get("weight_path"),"08 needs weight_path"
    x=fit_depth(load_np(r["path"]),a.depth)
    soft=load_np(r.get("soft_path") or r["label_path"]); wt=load_np(r["weight_path"])
    t=lambda v: torch.tensor(v[None,None],device=dev)
    return loss_fn(net(torch.tensor(x[None],device=dev)),t(soft),t(wt))
def eval_fn(net,rows,dev,a):
    import torch,numpy as np
    from common import auc
    ps,ys=[],[]
    for r in rows:
        out=net(torch.tensor(fit_depth(load_np(r["path"]),a.depth)[None],device=dev))
        ps.append(torch.sigmoid(out).cpu().numpy().ravel())
        ys.append((load_np(r.get("soft_path") or r["label_path"])>0.5).astype(float).ravel())
    return dict(val_soft_auc=auc(np.concatenate(ps),np.concatenate(ys)))

def main():
    ap=argparse.ArgumentParser(); add_train_args(ap,"ckpt08.pt",default_epochs=20,default_lr=1e-3)
    ap.add_argument("--depth",type=int,default=16)
    a=ap.parse_args(); rows,man,synth=resolve_manifest(a)
    if a.dry_run: print("dry-run OK: manifest gated, no training"); return
    from model import Net
    run_training("08-ensemble-distiller",Net(depth=a.depth),rows,lambda net,r,dev: step_fn(net,r,dev,a),a,
                 eval_fn=lambda net,vr,dev: eval_fn(net,vr,dev,a),
                 config=dict(manifest=man,synthetic=synth,**dict(depth=a.depth)))
if __name__=="__main__": main()
