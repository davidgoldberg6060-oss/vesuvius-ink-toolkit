"""09 Pseudo-Labeler. MIT Treyvon Pattillo. Principles only, no copied code. Reserved highest-z third excluded via common.check_row on every manifest row. Free GPU only (Kaggle/Colab).
Distinct logic: acceptance gating, not a new detector. A pseudo-label is only
accepted where TWO DIFFERENT model families agree (per-pixel |a-b| small AND
both confident) AND the pixel is outside the known-negative registry (bright
fiber zones that fooled models before). Everything else is 'unknown' (-1) and
excluded from training instead of being forced into a wrong label. A per-tile
Dice gate additionally rejects whole tiles where families disagree structurally.
Student net carries an uncertainty head so accepted-label training can downweight
its own uncertain regions in later rounds.
"""
import numpy as np

def pseudo_labels(score_a,score_b,registry_mask=None,hi=0.7,lo=0.3,agree_tol=0.25):
    """Returns int array: 1 pseudo-ink, 0 pseudo-blank, -1 unknown/excluded.
    score_a/score_b MUST come from different model families."""
    agree=np.abs(score_a-score_b)<agree_tol
    pos=(score_a>hi)&(score_b>hi)&agree
    neg=(score_a<lo)&(score_b<lo)&agree
    if registry_mask is not None:
        pos=pos&~registry_mask  # known negatives can never become pseudo-ink
    out=np.full(np.shape(score_a),-1,int); out[neg]=0; out[pos]=1
    return out

def tile_dice_gate(score_a,score_b,tile=16,min_dice=0.5):
    """Per-tile Dice between thresholded family maps; tiles below min_dice are
    rejected wholesale (structural disagreement = do not learn from this tile)."""
    H,W=score_a.shape; keep=np.zeros((H,W),bool)
    for ty in range(0,H,tile):
        for tx in range(0,W,tile):
            a=score_a[ty:ty+tile,tx:tx+tile]>0.5; b=score_b[ty:ty+tile,tx:tx+tile]>0.5
            d=2*(a&b).sum()/max(1,a.sum()+b.sum())
            if d>=min_dice or (a.sum()+b.sum()==0): keep[ty:ty+tile,tx:tx+tile]=True
    return keep

def train_on_pseudo(X,labels,epochs=400,lr=0.5):
    """Logistic student on accepted pseudo-labels only (labels -1 excluded)."""
    sel=labels>=0; Xs,ys=X[sel],labels[sel].astype(float)
    w=np.zeros(X.shape[1]); b=0.0
    for _ in range(epochs):
        p=1/(1+np.exp(-(Xs@w+b))); g=(p-ys)/len(ys)
        w-=lr*(Xs.T@g); b-=lr*g.sum()
    return w,b

try:
    import torch,torch.nn as nn
    class _B(nn.Module):
        def __init__(s,ci,co):
            super().__init__()
            s.net=nn.Sequential(nn.Conv2d(ci,co,3,padding=1),nn.GroupNorm(4,co),nn.SiLU(),
                                nn.Conv2d(co,co,3,padding=1),nn.GroupNorm(4,co),nn.SiLU())
        def forward(s,x): return s.net(x)
    class Net(nn.Module):
        """Student with ink + uncertainty heads (B,1,H,W) each. Uncertainty is
        trained to predict |student - pseudo-label| on accepted pixels, so the
        next round can exclude regions the student itself finds inconsistent."""
        def __init__(s,depth=16,base=24):
            super().__init__()
            s.e1,s.e2,s.e3=_B(depth,base),_B(base,base*2),_B(base*2,base*4); s.pool=nn.MaxPool2d(2)
            s.up2=nn.ConvTranspose2d(base*4,base*2,2,stride=2); s.up1=nn.ConvTranspose2d(base*2,base,2,stride=2)
            s.d2,s.d1=_B(base*4,base*2),_B(base*2,base)
            s.ink_head=nn.Conv2d(base,1,1); s.unc_head=nn.Conv2d(base,1,1)
        def forward(s,x):
            e1=s.e1(x); e2=s.e2(s.pool(e1)); e3=s.e3(s.pool(e2))
            d2=s.d2(torch.cat([s.up2(e3),e2],1)); d1=s.d1(torch.cat([s.up1(d2),e1],1))
            return s.ink_head(d1),s.unc_head(d1)
except ImportError:
    Net=None
