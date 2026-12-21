"""04 Fiber Predictor. MIT Treyvon Pattillo. Principles only, no copied code. Reserved highest-z third excluded via common.check_row on every manifest row. Free GPU only (Kaggle/Colab).
Distinct logic: structure-tensor orientation field. Papyrus fibers are locally
parallel stripes: the smoothed gradient covariance (Jxx,Jyy,Jxy) gives a stable
fiber angle (mod pi) and a coherence in [0,1]. Ink blobs are near-isotropic, so
coherence separates fiber texture from ink-like blobs. Torch net mirrors it:
dilated 2D residual net outputting (cos2t, sin2t, coherence) -- double-angle
encoding because fiber direction has no arrow (t == t+pi).
"""
import numpy as np

def fiber_field(img,smooth=4):
    """Return (fiber_angle rad mod pi, coherence 0..1) per pixel."""
    import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(__file__),"..","common"))
    from common import blur2d
    gy,gx=np.gradient(blur2d(img,2))
    Jxx,Jyy,Jxy=blur2d(gx*gx,smooth),blur2d(gy*gy,smooth),blur2d(gx*gy,smooth)
    coherence=np.sqrt((Jxx-Jyy)**2+4*Jxy**2)/(Jxx+Jyy+1e-9)
    grad_angle=0.5*np.arctan2(2*Jxy,Jxx-Jyy)   # dominant gradient direction
    return (grad_angle+np.pi/2)%np.pi,coherence

def angle_error_deg(pred,true):
    """Mean absolute angle error modulo pi, in degrees."""
    d=np.abs((pred-true+np.pi/2)%np.pi-np.pi/2); return float(np.degrees(d).mean())

try:
    import torch,torch.nn as nn
    class _Res(nn.Module):
        def __init__(s,c,dil):
            super().__init__()
            s.net=nn.Sequential(nn.Conv2d(c,c,3,padding=dil,dilation=dil),nn.GroupNorm(4,c),nn.SiLU(),
                                nn.Conv2d(c,c,3,padding=dil,dilation=dil),nn.GroupNorm(4,c))
            s.act=nn.SiLU()
        def forward(s,x): return s.act(x+s.net(x))
    class Net(nn.Module):
        """In (B,1,H,W) -> (B,3,H,W): cos2t, sin2t, coherence logit. Dilated
        residual stack (receptive field for stripe period, no downsampling:
        orientation is a per-pixel field)."""
        def __init__(s,base=32):
            super().__init__(); s.stem=nn.Conv2d(1,base,3,padding=1)
            s.blocks=nn.Sequential(_Res(base,1),_Res(base,2),_Res(base,4),_Res(base,2),_Res(base,1))
            s.head=nn.Conv2d(base,3,1)
        def forward(s,x): return s.head(s.blocks(s.stem(x)))
except ImportError:
    Net=None
