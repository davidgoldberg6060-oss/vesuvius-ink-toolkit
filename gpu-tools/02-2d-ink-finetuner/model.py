"""02 2D Ink Fine-Tuner. MIT Treyvon Pattillo. Principles only, no copied code. Reserved highest-z third excluded via common.check_row on every manifest row. Free GPU only (Kaggle/Colab).
Distinct logic: per-tile DEPTH SWEEP over a 2.5D slab. The sheet depth drifts
across a tile grid, so each tile picks the depth whose high-pass response is
most concentrated (letter strokes), not the brightest depth (fiber plane).
Torch net mirrors it: learned depth-attention pooling over slab channels
(softmax weights) feeding a 2D U-Net; no Z-flip augmentation (polarity matters).
"""
import numpy as np

def percentile_stretch(slab,lo=1,hi=99):
    a,b=np.percentile(slab,[lo,hi]); return np.clip((slab-a)/max(b-a,1e-9),0,1)

def depth_sweep_score(slab,tile=16):
    """slab (D,H,W) -> (score map, chosen depth per tile).
    Tile depth = argmax over d of 97th-percentile high-pass (stroke concentration)."""
    import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(__file__),"..","common"))
    from common import highpass
    slab=percentile_stretch(slab); D,H,W=slab.shape
    hp=np.stack([highpass(slab[d]) for d in range(D)])
    out=np.zeros((H,W)); chosen={}
    for ty in range(0,H,tile):
        for tx in range(0,W,tile):
            blk=hp[:,ty:ty+tile,tx:tx+tile]
            conc=np.quantile(blk.reshape(D,-1),0.97,axis=1)
            d=int(np.argmax(conc)); chosen[(ty,tx)]=d; out[ty:ty+tile,tx:tx+tile]=blk[d]
    return out/(out.max()+1e-9),chosen

try:
    import torch,torch.nn as nn
    class _B(nn.Module):
        def __init__(s,ci,co):
            super().__init__()
            s.net=nn.Sequential(nn.Conv2d(ci,co,3,padding=1),nn.GroupNorm(4,co),nn.SiLU(),
                                nn.Conv2d(co,co,3,padding=1),nn.GroupNorm(4,co),nn.SiLU())
        def forward(s,x): return s.net(x)
    class Net(nn.Module):
        """In (B,D,H,W) slab -> depth-attention pool -> 2D U-Net -> ink logits (B,1,H,W).
        forward also returns depth weights so training can regularize their entropy."""
        def __init__(s,depth=16,base=24):
            super().__init__(); s.depth_logits=nn.Parameter(torch.zeros(depth))
            s.e1,s.e2,s.e3=_B(1,base),_B(base,base*2),_B(base*2,base*4); s.pool=nn.MaxPool2d(2)
            s.up2=nn.ConvTranspose2d(base*4,base*2,2,stride=2); s.up1=nn.ConvTranspose2d(base*2,base,2,stride=2)
            s.d2,s.d1=_B(base*4,base*2),_B(base*2,base); s.head=nn.Conv2d(base,1,1)
        def forward(s,x):
            w=torch.softmax(s.depth_logits,0).view(1,-1,1,1)
            pooled=(x*w).sum(1,keepdim=True)  # learned depth sweep, differentiable
            e1=s.e1(pooled); e2=s.e2(s.pool(e1)); e3=s.e3(s.pool(e2))
            d2=s.d2(torch.cat([s.up2(e3),e2],1)); d1=s.d1(torch.cat([s.up1(d2),e1],1))
            return s.head(d1),w
except ImportError:
    Net=None
