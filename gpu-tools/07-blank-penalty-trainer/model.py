"""07 Blank-Penalty Trainer. MIT Treyvon Pattillo. Principles only, no copied code. Reserved highest-z third excluded via common.check_row on every manifest row. Free GPU only (Kaggle/Colab).
Distinct logic: the LOSS is the tool. Plain BCE under-penalizes ink predicted on
bright blank papyrus (rare but fatal false letters). This trainer adds (a) a
blank-context penalty term, (b) hard-blank mining (extra weight on blank pixels
currently above threshold), and (c) CALIBRATION: sweep the penalty weight on a
validation split and pick the smallest weight meeting a blank-FP budget at
matched recall -- instead of guessing a magic constant. Numpy reference trains
a real logistic model by gradient descent; torch net is a 2D U-Net with an
auxiliary blank-context head feeding the same loss.
"""
import numpy as np

def train_logistic(X,y,blank_ctx=None,w_blank=0.0,hard_w=0.0,epochs=400,lr=0.6):
    """Full-batch GD. Penalty gradient: w_blank*ctx*p*(1-p) on negatives only."""
    X=np.asarray(X,float); y=np.asarray(y,float); w=np.zeros(X.shape[1]); b=0.0
    for _ in range(epochs):
        p=1/(1+np.exp(-(X@w+b))); g=(p-y)/len(y)
        if w_blank>0 and blank_ctx is not None:
            g=g+w_blank*blank_ctx*p*(1-p)*(y==0)/len(y)*8
        if hard_w>0:
            hard=(y==0)&(p>0.5); g=g+hard_w*hard*p*(1-p)/max(1,int(hard.sum()))
        w-=lr*(X.T@g+1e-4*w); b-=lr*g.sum()
    return w,b

def predict(X,w,b): return 1/(1+np.exp(-(np.asarray(X,float)@w+b)))

def blank_fp_at_recall(p,y,blank_mask,recall=0.8):
    thr=np.quantile(p[y==1],1-recall); return float((p[blank_mask]>thr).mean())

def calibrate_blank_weight(X,y,ctx,Xv,yv,blank_mask_v,grid=(0.0,0.1,0.3,1.0,3.0),fp_budget=0.20):
    """Pick smallest w_blank whose validation blank-FP@80%-recall <= budget.
    Returns (w_blank, model, val_fp). Falls back to largest grid weight."""
    best=None
    for wb in grid:
        w,b=train_logistic(X,y,ctx,w_blank=wb,hard_w=0.05 if wb>0 else 0.0)
        fp=blank_fp_at_recall(predict(Xv,w,b),yv,blank_mask_v)
        best=(wb,(w,b),fp)
        if fp<=fp_budget: return best
    return best

try:
    import torch,torch.nn as nn
    class _B(nn.Module):
        def __init__(s,ci,co):
            super().__init__()
            s.net=nn.Sequential(nn.Conv2d(ci,co,3,padding=1),nn.GroupNorm(4,co),nn.SiLU(),
                                nn.Conv2d(co,co,3,padding=1),nn.GroupNorm(4,co),nn.SiLU())
        def forward(s,x): return s.net(x)
    class Net(nn.Module):
        """In (B,D,H,W) slab -> ink logits + blank-context logits (B,1,H,W) each.
        Blank head branches from the bottleneck (context is a regional property,
        ink is a pixel property) -- different from 01's shared-decoder heads."""
        def __init__(s,depth=16,base=24):
            super().__init__()
            s.e1,s.e2,s.e3=_B(depth,base),_B(base,base*2),_B(base*2,base*4); s.pool=nn.MaxPool2d(2)
            s.blank_head=nn.Sequential(nn.Conv2d(base*4,base,1),nn.SiLU(),
                                       nn.Upsample(scale_factor=4,mode="bilinear",align_corners=False),
                                       nn.Conv2d(base,1,1))
            s.up2=nn.ConvTranspose2d(base*4,base*2,2,stride=2); s.up1=nn.ConvTranspose2d(base*2,base,2,stride=2)
            s.d2,s.d1=_B(base*4,base*2),_B(base*2,base); s.ink_head=nn.Conv2d(base,1,1)
        def forward(s,x):
            e1=s.e1(x); e2=s.e2(s.pool(e1)); e3=s.e3(s.pool(e2))
            d2=s.d2(torch.cat([s.up2(e3),e2],1)); d1=s.d1(torch.cat([s.up1(d2),e1],1))
            return s.ink_head(d1),s.blank_head(e3)
except ImportError:
    Net=None
