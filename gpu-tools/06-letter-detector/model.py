"""06 Letter Detector. MIT Treyvon Pattillo. Principles only, no copied code. Reserved highest-z third excluded via common.check_row on every manifest row. Free GPU only (Kaggle/Colab).
Distinct logic: stroke-template matching with a background/counter penalty.
A letter is ink ON the template strokes and (near) blank where the template is
blank -- including counters (the hole in O). Fiber streaks, blobs and random
strokes carry as much ink mass but put it in the wrong places, so mean-ink
scoring cannot separate them and template-minus-background can. Torch net
mirrors it: dilated FPN-lite with centre-heatmap + offset heads (detect letter
centres, not pixels), focal loss on the heatmap.
"""
import numpy as np

def _clean(kind):
    p=np.zeros((12,12))
    if kind=="O": p[2:10,2:4]=1; p[2:10,8:10]=1; p[2:4,2:10]=1; p[8:10,2:10]=1
    elif kind=="H": p[2:10,2:4]=1; p[2:10,8:10]=1; p[5:7,2:10]=1
    elif kind=="E": p[2:10,2:4]=1; p[2:4,2:9]=1; p[5:7,2:8]=1; p[8:10,2:9]=1
    elif kind=="T": p[2:4,2:10]=1; p[2:10,5:7]=1
    return p
TEMPLATES={k:_clean(k) for k in ("O","H","E","T")}

def letter_score(patch,bg_weight=1.8):
    """patch 14x14 ink map -> best template score over templates and +-1 shifts.
    score = mean ink on strokes - bg_weight * mean ink off strokes."""
    ink=np.clip(patch,0,None); best=-9.0
    for t0 in TEMPLATES.values():
        for dy in (-1,0,1):
            for dx in (-1,0,1):
                t=np.zeros((14,14)); t[1+dy:13+dy,1+dx:13+dx]=t0
                s=(ink*t).sum()/t.sum()-bg_weight*(ink*(1-t)).mean()
                best=max(best,float(s))
    return best

def word_regularity(centres,row_tol=3):
    """Fraction of detected centres sharing a text row with another centre.
    Real letters line up in rows; scattered false positives do not."""
    if len(centres)<2: return 0.0
    rows=np.array([c[0] for c in centres]); ok=0
    for i,r in enumerate(rows):
        if np.any(np.abs(np.delete(rows,i)-r)<=row_tol): ok+=1
    return ok/len(centres)

try:
    import torch,torch.nn as nn
    class Net(nn.Module):
        """In (B,1,H,W) ink map -> centre heatmap logits (B,1,H,W) + offset (B,2,H,W).
        Dilated stack keeps full resolution (centres are points, not regions)."""
        def __init__(s,base=32):
            super().__init__()
            def blk(ci,co,dil): return nn.Sequential(nn.Conv2d(ci,co,3,padding=dil,dilation=dil),
                                                     nn.GroupNorm(4,co),nn.SiLU())
            s.body=nn.Sequential(blk(1,base,1),blk(base,base,2),blk(base,base,4),blk(base,base,2),blk(base,base,1))
            s.heat=nn.Conv2d(base,1,1); s.offset=nn.Conv2d(base,2,1)
        def forward(s,x):
            h=s.body(x); return s.heat(h),s.offset(h)
except ImportError:
    Net=None
