"""08 Ensemble Distiller. MIT Treyvon Pattillo. Principles only, no copied code. Reserved highest-z third excluded via common.check_row on every manifest row. Free GPU only (Kaggle/Colab).
Distinct logic: family-collapse BEFORE averaging. Three checkpoints of one
model family are one opinion, not three: averaging all teachers raw lets a
duplicated family's shared bias (e.g. bright-fiber false ink) outvote diverse
families. Here teachers are averaged within family first, families are then
averaged equally, and each pixel's distillation weight scales with cross-family
agreement (disagreement regions teach less). Same-family agreement never counts
as cross-family evidence. Student is a compact depthwise-separable net.
"""
import numpy as np

def family_collapse(teacher_scores,families):
    """teacher_scores: list of arrays; families: list of family ids (same length).
    Returns (soft_label, agreement_weight): family means averaged equally;
    weight = clip(1-2*std_across_families, 0.05, 1)."""
    fams=sorted(set(families)); fam_means=[]
    for f in fams:
        members=[s for s,fid in zip(teacher_scores,families) if fid==f]
        fam_means.append(np.mean(members,axis=0))
    fam_means=np.stack(fam_means)
    soft=fam_means.mean(axis=0)
    weight=np.clip(1-2*fam_means.std(axis=0),0.05,1.0)
    return soft,weight

def train_student(X,soft,weight=None,epochs=400,lr=0.5):
    """Logistic student on soft labels, sample-weighted by agreement."""
    X=np.asarray(X,float); w=np.zeros(X.shape[1]); b=0.0
    sw=np.ones(len(soft)) if weight is None else np.asarray(weight,float)
    for _ in range(epochs):
        p=1/(1+np.exp(-(X@w+b))); g=sw*(p-soft)/sw.sum()
        w-=lr*(X.T@g); b-=lr*g.sum()
    return w,b

try:
    import torch,torch.nn as nn
    class _DS(nn.Module):
        """Depthwise-separable block: student must be cheap to run per scroll."""
        def __init__(s,ci,co):
            super().__init__()
            s.net=nn.Sequential(nn.Conv2d(ci,ci,3,padding=1,groups=ci),nn.Conv2d(ci,co,1),
                                nn.GroupNorm(4,co),nn.SiLU())
        def forward(s,x): return s.net(x)
    class Net(nn.Module):
        """Compact student: in (B,D,H,W) slab -> ink logits (B,1,H,W), ~4x fewer
        params than the 02 fine-tuner at same width (depthwise separable)."""
        def __init__(s,depth=16,base=24):
            super().__init__(); s.stem=nn.Conv2d(depth,base,3,padding=1)
            s.e2,s.e3=_DS(base,base*2),_DS(base*2,base*4); s.pool=nn.MaxPool2d(2)
            s.up2=nn.ConvTranspose2d(base*4,base*2,2,stride=2); s.up1=nn.ConvTranspose2d(base*2,base,2,stride=2)
            s.d2,s.d1=_DS(base*4,base*2),_DS(base*2,base); s.head=nn.Conv2d(base,1,1)
        def forward(s,x):
            e1=s.stem(x); e2=s.e2(s.pool(e1)); e3=s.e3(s.pool(e2))
            d2=s.d2(torch.cat([s.up2(e3),e2],1)); d1=s.d1(torch.cat([s.up1(d2),e1],1))
            return s.head(d1)
except ImportError:
    Net=None
