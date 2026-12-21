"""01 3D Ink Detector. MIT Treyvon Pattillo. Principles only, no copied code. Reserved highest-z third excluded via common.check_row on every manifest row. Free GPU only (Kaggle/Colab).
Distinct logic: volumetric thinness gate. Ink sits in a thin sheet plane, so a
true ink voxel is bright at its z and dim a few slices away; thick fiber/mineral
brightness stays bright through z and is gated down. The torch net mirrors this:
3D U-Net with TWO heads (ink + blank-context) so training can penalize ink
predicted inside blank context. Numpy reference below is what smoke_test runs.
"""
import numpy as np

def thinness_gate(vol, z, dz=4):
    """vol (Z,H,W); return per-pixel gate in [0,1]: 1 = thin in z (ink-like)."""
    plane=vol[z]
    off=0.5*(vol[max(0,z-dz)]+vol[min(vol.shape[0]-1,z+dz)])
    return np.clip(plane-off,0,1)

def reference_score(vol, z=None):
    """Ink score map at sheet plane z: in-plane high-pass x thinness gate.
    High-pass removes smooth fiber brightness; thinness removes thick blobs."""
    import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(__file__),"..","common"))
    from common import highpass
    if z is None: z=vol.shape[0]//2
    s=highpass(vol[z])*thinness_gate(vol,z)
    return s/(s.max()+1e-9)

try:
    import torch, torch.nn as nn
    class _B(nn.Module):
        def __init__(s,ci,co):
            super().__init__()
            s.net=nn.Sequential(nn.Conv3d(ci,co,3,padding=1),nn.GroupNorm(4,co),nn.SiLU(),
                                nn.Conv3d(co,co,3,padding=1),nn.GroupNorm(4,co),nn.SiLU())
        def forward(s,x): return s.net(x)
    class Net(nn.Module):
        """3D U-Net, in (B,1,D,H,W) crop<=256^3, out dict ink/blank logits (B,1,D,H,W)."""
        def __init__(s,base=16):
            super().__init__()
            s.e1,s.e2,s.e3=_B(1,base),_B(base,base*2),_B(base*2,base*4)
            s.pool=nn.MaxPool3d(2)
            s.up2=nn.ConvTranspose3d(base*4,base*2,2,stride=2); s.up1=nn.ConvTranspose3d(base*2,base,2,stride=2)
            s.d2,s.d1=_B(base*4,base*2),_B(base*2,base)
            s.ink_head=nn.Conv3d(base,1,1); s.blank_head=nn.Conv3d(base,1,1)
        def forward(s,x):
            e1=s.e1(x); e2=s.e2(s.pool(e1)); e3=s.e3(s.pool(e2))
            d2=s.d2(torch.cat([s.up2(e3),e2],1)); d1=s.d1(torch.cat([s.up1(d2),e1],1))
            return {"ink":s.ink_head(d1),"blank":s.blank_head(d1)}
except ImportError:
    Net=None  # CPU smoke uses reference_score above
