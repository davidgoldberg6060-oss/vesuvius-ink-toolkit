"""07 train. MIT Treyvon Pattillo. Loss: BCE + w_blank blank penalty + hard-blank mining + blank BCE.
Manifest: slab (D,H,W), ink2d_path/label (H,W), blank_path (H,W)."""
import argparse,os,sys
sys.path.insert(0,os.path.join(os.path.dirname(__file__),"..","common"))
sys.path.insert(0,os.path.dirname(__file__))
from training import add_train_args,resolve_manifest,run_training,load_np,fit_depth

def loss_fn(ink_logits,blank_logits,y,blank,w_blank=0.3,hard_w=0.05):
    import torch,torch.nn.functional as F
    p=torch.sigmoid(ink_logits)
    hard=((y==0)&(p>0.5)).float()
    mining=hard_w*(hard*p*(1-p)).sum()/hard.sum().clamp(min=1)
    return (F.binary_cross_entropy_with_logits(ink_logits,y)
            +w_blank*(p*blank*(1-y)).mean()+mining
            +0.5*F.binary_cross_entropy_with_logits(blank_logits,blank))
def step_fn(net,r,dev,a):
    import torch
    x=fit_depth(load_np(r["path"]),a.depth); y=load_np(r.get("ink2d_path") or r["label_path"])
    blank=load_np(r["blank_path"]) if r.get("blank_path") else 1.0-y
    ink,blk=net(torch.tensor(x[None],device=dev))
    t=lambda v: torch.tensor(v[None,None],device=dev)
    return loss_fn(ink,blk,t(y),t(blank),w_blank=a.w_blank)
def eval_fn(net,rows,dev,a):
    import torch,numpy as np
    from common import auc,dice
    ps,ys=[],[]
    for r in rows:
        ink,_=net(torch.tensor(fit_depth(load_np(r["path"]),a.depth)[None],device=dev))
        ps.append(torch.sigmoid(ink).cpu().numpy().ravel())
        ys.append(load_np(r.get("ink2d_path") or r["label_path"]).ravel())
    p,y=np.concatenate(ps),np.concatenate(ys)
    return dict(val_auc=auc(p,y),val_dice=dice(p,y),val_blank_fp=float((p[y==0]>0.5).mean()))

def main():
    ap=argparse.ArgumentParser(); add_train_args(ap,"ckpt07.pt",default_epochs=20,default_lr=5e-4)
    ap.add_argument("--depth",type=int,default=16); ap.add_argument("--w-blank",type=float,default=0.3)
    a=ap.parse_args(); rows,man,synth=resolve_manifest(a)
    if a.dry_run: print("dry-run OK: manifest gated, no training"); return
    from model import Net
    run_training("07-blank-penalty-trainer",Net(depth=a.depth),rows,lambda net,r,dev: step_fn(net,r,dev,a),a,
                 eval_fn=lambda net,vr,dev: eval_fn(net,vr,dev,a),
                 config=dict(manifest=man,synthetic=synth,**dict(depth=a.depth,w_blank=a.w_blank)))
if __name__=="__main__": main()
