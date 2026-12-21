"""05 train. MIT Treyvon Pattillo. Label-free pairwise ranking vs blur/shuffle/shift.
Manifest: stack (D,H,W), label unused."""
import argparse,os,sys
sys.path.insert(0,os.path.join(os.path.dirname(__file__),"..","common"))
sys.path.insert(0,os.path.dirname(__file__))
from training import add_train_args,resolve_manifest,run_training,load_np,fit_depth

def degrade(x,mode):
    import torch,torch.nn.functional as F
    if mode=="blur": return F.avg_pool2d(F.pad(x,(2,2,2,2),mode="reflect"),5,stride=1)
    if mode=="shuffle":
        B,C,H,W=x.shape; t=8
        v=x.view(B,C,H//t,t,W//t,t).permute(0,2,4,1,3,5).reshape(B,-1,C,t,t)
        v=v[:,torch.randperm(v.shape[1],device=x.device)]
        return v.view(B,H//t,W//t,C,t,t).permute(0,3,1,4,2,5).reshape(B,C,H,W)
    return x.roll(shifts=3,dims=3)
def loss_fn(net,plane,margin=0.5):
    import torch,torch.nn.functional as F
    s=net(plane)
    return sum(F.relu(margin-(s-net(degrade(plane,m)))).mean()
               for m in ("blur","shuffle","shift"))/3
def step_fn(net,r,dev,a):
    import torch,numpy as np
    stack=load_np(r["path"]); idx=np.linspace(0,stack.shape[0]-1,min(4,stack.shape[0])).astype(int)
    return sum(loss_fn(net,torch.tensor(stack[d][None,None],device=dev)) for d in idx)/len(idx)
def eval_fn(net,rows,dev,a):
    import torch
    wins=tot=0
    for r in rows:
        stack=load_np(r["path"]); plane=torch.tensor(stack[stack.shape[0]//2][None,None],device=dev)
        s=float(net(plane))
        for m in ("blur","shuffle","shift"):
            wins+= s>float(net(degrade(plane,m))); tot+=1
    return dict(val_focus_win_rate=wins/max(1,tot))

def main():
    ap=argparse.ArgumentParser(); add_train_args(ap,"ckpt05.pt",default_epochs=20,default_lr=1e-3)
    
    a=ap.parse_args(); rows,man,synth=resolve_manifest(a)
    if a.dry_run: print("dry-run OK: manifest gated, no training"); return
    from model import Net
    run_training("05-depth-autofocus",Net(),rows,lambda net,r,dev: step_fn(net,r,dev,a),a,
                 eval_fn=lambda net,vr,dev: eval_fn(net,vr,dev,a),
                 config=dict(manifest=man,synthetic=synth,**{}))
if __name__=="__main__": main()
