"""09 train. MIT Treyvon Pattillo. Masked BCE on agreement-gated pseudo-labels + uncertainty.
Manifest: slab (D,H,W), teacher_a_path, teacher_b_path. --epochs is per round; total=rounds*epochs."""
import argparse,os,sys
sys.path.insert(0,os.path.join(os.path.dirname(__file__),"..","common"))
sys.path.insert(0,os.path.dirname(__file__))
from training import add_train_args,resolve_manifest,run_training,load_np,fit_depth

def loss_fn(ink_logits,unc_logits,pseudo):
    import torch,torch.nn.functional as F
    mask=(pseudo>=0).float(); target=pseudo.clamp(0,1)
    bce=F.binary_cross_entropy_with_logits(ink_logits,target,reduction="none")
    masked=(mask*bce).sum()/mask.sum().clamp(min=1)
    err=torch.abs(torch.sigmoid(ink_logits)-target).detach()
    unc=(mask*F.mse_loss(torch.sigmoid(unc_logits),err,reduction="none")).sum()/mask.sum().clamp(min=1)
    return masked+0.1*unc
def _pseudo(r):
    from model import pseudo_labels,tile_dice_gate
    sa=load_np(r["teacher_a_path"]); sb=load_np(r["teacher_b_path"])
    reg=load_np(r["registry_path"]).astype(bool) if r.get("registry_path") else None
    p=pseudo_labels(sa,sb,reg).astype("float32"); p[~tile_dice_gate(sa,sb)]=-1
    return p
def step_fn(net,r,dev,a):
    import torch
    assert r.get("teacher_a_path") and r.get("teacher_b_path"),"09 needs two teacher maps"
    x=fit_depth(load_np(r["path"]),a.depth)
    ink,unc=net(torch.tensor(x[None],device=dev))
    return loss_fn(ink,unc,torch.tensor(_pseudo(r)[None,None],device=dev))
def eval_fn(net,rows,dev,a):
    import torch,numpy as np
    from common import auc
    ps,ys=[],[]
    for r in rows:
        ink,_=net(torch.tensor(fit_depth(load_np(r["path"]),a.depth)[None],device=dev))
        p=_pseudo(r); m=p>=0
        ps.append(torch.sigmoid(ink).cpu().numpy().ravel()[m.ravel()]); ys.append(p[m])
    return dict(val_pseudo_auc=auc(np.concatenate(ps),np.concatenate(ys)),
                val_accepted_frac=float(np.mean([(_pseudo(r)>=0).mean() for r in rows])))

def main():
    ap=argparse.ArgumentParser(); add_train_args(ap,"ckpt09.pt",default_epochs=10,default_lr=5e-4)
    ap.add_argument("--depth",type=int,default=16); ap.add_argument("--rounds",type=int,default=3)
    a=ap.parse_args(); a.epochs*=a.rounds; rows,man,synth=resolve_manifest(a)
    if a.dry_run: print("dry-run OK: manifest gated, no training"); return
    from model import Net
    run_training("09-pseudo-labeler",Net(depth=a.depth),rows,lambda net,r,dev: step_fn(net,r,dev,a),a,
                 eval_fn=lambda net,vr,dev: eval_fn(net,vr,dev,a),
                 config=dict(manifest=man,synthetic=synth,**dict(depth=a.depth,rounds=a.rounds)))
if __name__=="__main__": main()
