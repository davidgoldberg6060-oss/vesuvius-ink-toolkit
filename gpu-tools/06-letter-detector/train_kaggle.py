"""06 train. MIT Treyvon Pattillo. Loss: focal centre heatmap + masked L1 offset.
Manifest: ink map (H,W) (synthetic: ink2d), heatmap_path/label (3,H,W)."""
import argparse,os,sys
sys.path.insert(0,os.path.join(os.path.dirname(__file__),"..","common"))
sys.path.insert(0,os.path.dirname(__file__))
from training import add_train_args,resolve_manifest,run_training,load_np,fit_depth

def loss_fn(heat,offset,y,alpha=2.0,beta=4.0):
    import torch,torch.nn.functional as F
    target=y[:,:1]; p=torch.sigmoid(heat); pos=(target>0.99).float(); neg=1-pos
    focal=-(pos*(1-p)**alpha*torch.log(p+1e-9)
            +neg*(1-target)**beta*p**alpha*torch.log(1-p+1e-9)).sum()/max(1.0,float(pos.sum()))
    off=(torch.abs(offset-y[:,1:])*pos).sum()/max(1.0,float(pos.sum()))
    return focal+off
def _ink(r):
    if r.get("ink2d_path"): return load_np(r["ink2d_path"])
    x=load_np(r["path"]); return x[x.shape[0]//2] if x.ndim==3 else x
def step_fn(net,r,dev,a):
    import torch
    heat,off=net(torch.tensor(_ink(r)[None,None],device=dev))
    y=torch.tensor(load_np(r.get("heatmap_path") or r["label_path"])[None],device=dev)
    return loss_fn(heat,off,y)
def eval_fn(net,rows,dev,a):
    import torch,numpy as np
    from common import auc
    ps,ys=[],[]
    for r in rows:
        heat,_=net(torch.tensor(_ink(r)[None,None],device=dev))
        ps.append(torch.sigmoid(heat).cpu().numpy().ravel())
        ys.append((load_np(r.get("heatmap_path") or r["label_path"])[0]>0.5).astype(float).ravel())
    return dict(val_heat_auc=auc(np.concatenate(ps),np.concatenate(ys)))

def main():
    ap=argparse.ArgumentParser(); add_train_args(ap,"ckpt06.pt",default_epochs=20,default_lr=1e-3)
    
    a=ap.parse_args(); rows,man,synth=resolve_manifest(a)
    if a.dry_run: print("dry-run OK: manifest gated, no training"); return
    from model import Net
    run_training("06-letter-detector",Net(),rows,lambda net,r,dev: step_fn(net,r,dev,a),a,
                 eval_fn=lambda net,vr,dev: eval_fn(net,vr,dev,a),
                 config=dict(manifest=man,synthetic=synth,**{}))
if __name__=="__main__": main()
