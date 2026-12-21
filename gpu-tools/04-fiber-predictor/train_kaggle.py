"""04 train. MIT Treyvon Pattillo. Loss: coherence-weighted angular + coherence BCE.
Manifest: crop (D,H,W) mid-plane or image (H,W); fiber_path/label (3,H,W)."""
import argparse,os,sys
sys.path.insert(0,os.path.join(os.path.dirname(__file__),"..","common"))
sys.path.insert(0,os.path.dirname(__file__))
from training import add_train_args,resolve_manifest,run_training,load_np,fit_depth

def loss_fn(out,y):
    import torch,torch.nn.functional as F
    pred=F.normalize(out[:,:2],dim=1); coh=y[:,2:3]
    angular=1-(pred*y[:,:2]).sum(1,keepdim=True)
    return (angular*coh).mean()+F.binary_cross_entropy_with_logits(out[:,2:3],coh)
def _img(r):
    x=load_np(r["path"]); return x[x.shape[0]//2] if x.ndim==3 else x
def step_fn(net,r,dev,a):
    import torch
    x=torch.tensor(_img(r)[None,None],device=dev)
    y=torch.tensor(load_np(r.get("fiber_path") or r["label_path"])[None],device=dev)
    return loss_fn(net(x),y)
def eval_fn(net,rows,dev,a):
    import torch,torch.nn.functional as F
    vals=[]
    for r in rows:
        out=net(torch.tensor(_img(r)[None,None],device=dev))
        y=torch.tensor(load_np(r.get("fiber_path") or r["label_path"])[None],device=dev)
        vals.append(float((1-(F.normalize(out[:,:2],dim=1)*y[:,:2]).sum(1)).mean()))
    return dict(val_angular_err=float(sum(vals)/len(vals)))

def main():
    ap=argparse.ArgumentParser(); add_train_args(ap,"ckpt04.pt",default_epochs=20,default_lr=1e-3)
    
    a=ap.parse_args(); rows,man,synth=resolve_manifest(a)
    if a.dry_run: print("dry-run OK: manifest gated, no training"); return
    from model import Net
    run_training("04-fiber-predictor",Net(),rows,lambda net,r,dev: step_fn(net,r,dev,a),a,
                 eval_fn=lambda net,vr,dev: eval_fn(net,vr,dev,a),
                 config=dict(manifest=man,synthetic=synth,**{}))
if __name__=="__main__": main()
