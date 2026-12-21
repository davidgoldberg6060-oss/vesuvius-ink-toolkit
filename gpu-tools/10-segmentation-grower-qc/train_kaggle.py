"""10 train. MIT Treyvon Pattillo. Loss: sheet BCE+Dice + jump BCE (labels derived from depth gradient).
Manifest: crop (D,H,W), sheet_path/label (D,H,W)."""
import argparse,os,sys
sys.path.insert(0,os.path.join(os.path.dirname(__file__),"..","common"))
sys.path.insert(0,os.path.dirname(__file__))
from training import add_train_args,resolve_manifest,run_training,load_np,fit_depth

def derive_jump_labels(depth_map,step=4.0):
    import numpy as np
    gx=np.zeros_like(depth_map,bool); gy=np.zeros_like(depth_map,bool)
    gx[...,1:]=np.abs(np.diff(depth_map,axis=-1))>step
    gy[...,1:,:]=np.abs(np.diff(depth_map,axis=-2))>step
    return (gx|gy).astype("float32")
def loss_fn(sheet_logits,jump_logits,sheet,jump):
    import torch,torch.nn.functional as F
    p=torch.sigmoid(sheet_logits); dice=1-(2*(p*sheet).sum()+1)/(p.sum()+sheet.sum()+1)
    jump_bce=F.binary_cross_entropy_with_logits(
        jump_logits,jump,pos_weight=torch.tensor(20.0,device=jump.device))
    return F.binary_cross_entropy_with_logits(sheet_logits,sheet)+dice+jump_bce
def step_fn(net,r,dev,a):
    import torch,numpy as np
    x=load_np(r["path"]); y=load_np(r.get("sheet_path") or r["label_path"])
    if y.ndim==2:  # depth map -> sheet volume
        D=x.shape[0]; sheet=np.zeros_like(x)
        for d in range(D): sheet[d]=(np.round(y)==d)
        y=sheet.astype("float32")
    jump=np.broadcast_to(derive_jump_labels(y.argmax(0).astype("float32")),y.shape).copy()
    t=lambda v: torch.tensor(v[None,None],device=dev)
    sheet,jmp=net(t(x)); return loss_fn(sheet,jmp,t(y),t(jump))
def eval_fn(net,rows,dev,a):
    import torch,numpy as np
    from common import dice
    vals=[]
    for r in rows:
        x=load_np(r["path"]); y=load_np(r.get("sheet_path") or r["label_path"])
        sheet,_=net(torch.tensor(x[None,None],device=dev))
        vals.append(dice(torch.sigmoid(sheet).cpu().numpy(),y))
    return dict(val_sheet_dice=float(sum(vals)/len(vals)))

def main():
    ap=argparse.ArgumentParser(); add_train_args(ap,"ckpt10.pt",default_epochs=20,default_lr=1e-3)
    
    a=ap.parse_args(); rows,man,synth=resolve_manifest(a)
    if a.dry_run: print("dry-run OK: manifest gated, no training"); return
    from model import Net
    run_training("10-segmentation-grower-qc",Net(),rows,lambda net,r,dev: step_fn(net,r,dev,a),a,
                 eval_fn=lambda net,vr,dev: eval_fn(net,vr,dev,a),
                 config=dict(manifest=man,synthetic=synth,**{}))
if __name__=="__main__": main()
