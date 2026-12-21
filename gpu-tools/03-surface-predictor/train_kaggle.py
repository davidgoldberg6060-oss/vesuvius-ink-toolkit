"""03 train. MIT Treyvon Pattillo. Loss: CE over z + TV + jump hinge.
Manifest: crop (D,H,W), depth_path/label int depth map (H,W)."""
import argparse,os,sys
sys.path.insert(0,os.path.join(os.path.dirname(__file__),"..","common"))
sys.path.insert(0,os.path.dirname(__file__))
from training import add_train_args,resolve_manifest,run_training,load_np,fit_depth

def loss_fn(z_logits,z_label,w_tv=0.1,w_jump=1.0):
    import torch,torch.nn.functional as F
    from model import Net
    surf=Net.soft_argmax(z_logits)
    dx=surf[:,:,1:]-surf[:,:,:-1]; dy=surf[:,1:]-surf[:,:-1]
    return F.cross_entropy(z_logits,z_label.long())+w_tv*(dx.abs().mean()+dy.abs().mean())\
        +w_jump*(F.relu(dx.abs()-4).mean()+F.relu(dy.abs()-4).mean())
def step_fn(net,r,dev,a):
    import torch
    x=torch.tensor(load_np(r["path"])[None,None],device=dev)
    y=torch.tensor(load_np(r.get("depth_path") or r["label_path"])[None],device=dev)
    return loss_fn(net(x),y)
def eval_fn(net,rows,dev,a):
    import torch
    errs=[]
    for r in rows:
        x=torch.tensor(load_np(r["path"])[None,None],device=dev)
        pred=net(x).argmax(1).cpu().numpy()
        errs.append(abs(pred-load_np(r.get("depth_path") or r["label_path"])[None]).mean())
    return dict(val_depth_mae=float(sum(errs)/len(errs)))

def main():
    ap=argparse.ArgumentParser(); add_train_args(ap,"ckpt03.pt",default_epochs=20,default_lr=1e-3)
    
    a=ap.parse_args(); rows,man,synth=resolve_manifest(a)
    if a.dry_run: print("dry-run OK: manifest gated, no training"); return
    from model import Net
    run_training("03-surface-predictor",Net(),rows,lambda net,r,dev: step_fn(net,r,dev,a),a,
                 eval_fn=lambda net,vr,dev: eval_fn(net,vr,dev,a),
                 config=dict(manifest=man,synthetic=synth,**{}))
if __name__=="__main__": main()
