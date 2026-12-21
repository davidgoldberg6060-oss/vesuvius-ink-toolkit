"""02 train. MIT Treyvon Pattillo. Loss: BCE+Dice+blank+depth-entropy; depth-offset aug, never Z-flip.
Manifest: slab (D,H,W), ink2d_path/label (H,W). Synthetic fallback via common.training."""
import argparse,os,sys
sys.path.insert(0,os.path.join(os.path.dirname(__file__),"..","common"))
sys.path.insert(0,os.path.dirname(__file__))
from training import add_train_args,resolve_manifest,run_training,load_np,fit_depth

def loss_fn(logits,depth_w,y,w_blank=1.0,w_entropy=0.01):
    import torch,torch.nn.functional as F
    p=torch.sigmoid(logits); dice=1-(2*(p*y).sum()+1)/(p.sum()+y.sum()+1)
    entropy=-(depth_w*torch.log(depth_w+1e-9)).sum()
    return F.binary_cross_entropy_with_logits(logits,y)+dice+w_blank*(p*(1-y)).mean()+w_entropy*entropy
def step_fn(net,r,dev,a):
    import torch,numpy as np
    from model import percentile_stretch
    slab=load_np(r["path"]); y=load_np(r.get("ink2d_path") or r["label_path"])
    if net.training and slab.shape[0]>a.depth:
        off=int(np.random.randint(0,slab.shape[0]-a.depth+1)); slab=slab[off:off+a.depth]
    slab=percentile_stretch(fit_depth(slab,a.depth)).astype("float32")
    logits,w=net(torch.tensor(slab[None],device=dev))
    return loss_fn(logits,w,torch.tensor(y[None,None],device=dev))
def eval_fn(net,rows,dev,a):
    import torch,numpy as np
    from common import auc,dice
    from model import percentile_stretch
    ps,ys=[],[]
    for r in rows:
        slab=percentile_stretch(fit_depth(load_np(r["path"]),a.depth)).astype("float32")
        logits,_=net(torch.tensor(slab[None],device=dev))
        ps.append(torch.sigmoid(logits).cpu().numpy().ravel())
        ys.append(load_np(r.get("ink2d_path") or r["label_path"]).ravel())
    p,y=np.concatenate(ps),np.concatenate(ys)
    return dict(val_auc=auc(p,y),val_dice=dice(p,y),val_blank_fp=float((p[y==0]>0.5).mean()))

def main():
    ap=argparse.ArgumentParser(); add_train_args(ap,"ckpt02.pt",default_epochs=20,default_lr=5e-4)
    ap.add_argument("--depth",type=int,default=16)
    a=ap.parse_args(); rows,man,synth=resolve_manifest(a)
    if a.dry_run: print("dry-run OK: manifest gated, no training"); return
    from model import Net
    run_training("02-2d-ink-finetuner",Net(depth=a.depth),rows,lambda net,r,dev: step_fn(net,r,dev,a),a,
                 eval_fn=lambda net,vr,dev: eval_fn(net,vr,dev,a),
                 config=dict(manifest=man,synthetic=synth,**dict(depth=a.depth)))
if __name__=="__main__": main()
