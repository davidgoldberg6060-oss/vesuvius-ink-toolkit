"""05 Depth Autofocus. MIT Treyvon Pattillo. Principles only, no copied code. Reserved highest-z third excluded via common.check_row on every manifest row. Free GPU only (Kaggle/Colab).
Distinct logic: label-free focus score = high-frequency stroke energy x line
regularity. At the true sheet depth, letter strokes are sharp (high-pass energy
concentrated) AND arranged in text lines (row-projection autocorrelation at the
line period). A bright fiber plane wins on intensity/variance but has neither.
Tile-shuffle is used as a training degradation (ranking loss), not as a
standalone diagnostic: in synthetic tests its score drop did not separate the
true depth from neighbours, so no collapse claim is made.
Torch net mirrors it: small CNN scoring one plane -> scalar, trained by pairwise
ranking (sharp plane must outscore its blurred/shuffled degradation).
"""
import numpy as np

def focus_score(plane,line_period=12):
    import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(__file__),"..","common"))
    from common import blur2d,highpass
    hf=float(np.quantile(np.abs(plane-blur2d(plane,4)),0.98))
    row=highpass(plane).mean(axis=1)
    if len(row)>line_period and row.std()>1e-9:
        ac=float(np.corrcoef(row[:-line_period],row[line_period:])[0,1])
    else:
        ac=0.0
    return hf*(1.0+max(ac,0.0))

def line_regularity(plane,line_period=12):
    import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(__file__),"..","common"))
    from common import highpass
    row=highpass(plane).mean(axis=1)
    if len(row)<=line_period or row.std()<=1e-9: return 0.0
    return float(np.corrcoef(row[:-line_period],row[line_period:])[0,1])


def pick_depth(stack):
    scores=[focus_score(stack[d]) for d in range(stack.shape[0])]
    return int(np.argmax(scores)),scores

try:
    import torch,torch.nn as nn
    class Net(nn.Module):
        """In (B,1,H,W) plane -> scalar focus score (B,). Global-pool CNN:
        the output is one number per plane, unlike every segmentation head here."""
        def __init__(s,base=16):
            super().__init__()
            s.body=nn.Sequential(
                nn.Conv2d(1,base,3,padding=1),nn.GroupNorm(4,base),nn.SiLU(),nn.MaxPool2d(2),
                nn.Conv2d(base,base*2,3,padding=1),nn.GroupNorm(4,base*2),nn.SiLU(),nn.MaxPool2d(2),
                nn.Conv2d(base*2,base*4,3,padding=1),nn.GroupNorm(4,base*4),nn.SiLU(),
                nn.AdaptiveAvgPool2d(1))
            s.head=nn.Linear(base*4,1)
        def forward(s,x): return s.head(s.body(x).flatten(1)).squeeze(1)
except ImportError:
    Net=None
