"""01 train (Kaggle GPU). MIT Treyvon Pattillo. Loss: BCE+Dice ink + blank-head BCE + blank penalty.
Real loop via common.training: synthetic fallback, val split, best checkpoint + metrics JSON.
Usage: python train_kaggle.py --synthetic --epochs 20   |   --manifest manifest.csv --epochs 20
Manifest: crop (D,H,W), label ink (D,H,W), optional blank3d_path."""
import argparse,os,sys
sys.path.insert(0,os.path.join(os.path.dirname(__file__),"..","common"))
sys.path.insert(0,os.path.dirname(__file__))
from training import add_train_args,resolve_manifest,run_training,load_np,fit_depth

def loss_fn(out,ink,blank,w_blank=2.0):
    import torch,torch.nn.functional as F
    bce=F.binary_cross_entropy_with_logits(out["ink"],ink)
    p=torch.sigmoid(out["ink"]); dice=1-(2*(p*ink).sum()+1)/(p.sum()+ink.sum()+1)
    return bce+dice+0.5*F.binary_cross_entropy_with_logits(out["blank"],blank)+w_blank*(p*blank).mean()
def step_fn(net,r,dev,a):
    import torch
    x=load_np(r["path"]); y=load_np(r["label_path"])
    b=load_np(r["blank3d_path"]) if r.get("blank3d_path") else 1.0-y
    t=lambda v: torch.tensor(v[None,None],device=dev)
    return loss_fn(net(t(x)),t(y),t(b))
def eval_fn(net,rows,dev,a):
    import torch
    from common import auc,dice
    ps,ys=[],[]
    for r in rows:
        x=torch.tensor(load_np(r["path"])[None,None],device=dev)
        ps.append(torch.sigmoid(net(x)["ink"]).cpu().numpy().ravel())
        ys.append(load_np(r["label_path"]).ravel())
    import numpy as np; p,y=np.concatenate(ps),np.concatenate(ys)
    return dict(val_auc=auc(p,y),val_dice=dice(p,y),val_blank_fp=float((p[y==0]>0.5).mean()))

def main():
    ap=argparse.ArgumentParser(); add_train_args(ap,"ckpt01.pt",default_epochs=20,default_lr=1e-3)
    
    a=ap.parse_args(); rows,man,synth=resolve_manifest(a)
    if a.dry_run: print("dry-run OK: manifest gated, no training"); return
    from model import Net
    run_training("01-3d-ink-detector",Net(),rows,lambda net,r,dev: step_fn(net,r,dev,a),a,
                 eval_fn=lambda net,vr,dev: eval_fn(net,vr,dev,a),
                 config=dict(manifest=man,synthetic=synth,**{}))
if __name__=="__main__": main()
