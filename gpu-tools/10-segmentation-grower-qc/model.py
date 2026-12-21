"""10 Segmentation Grower + QC. MIT Treyvon Pattillo. Principles only, no copied code. Reserved highest-z third excluded via common.check_row on every manifest row. Free GPU only (Kaggle/Colab).
Distinct logic: continuity-constrained region growing with a jump QC gate.
Naive growing by absolute depth/brightness leaks across a sheet jump onto the
neighbouring sheet (same brightness, offset depth). Here growth may only step
to neighbours whose surface depth differs by <= step voxels; blocked frontier
steps larger than the jump threshold are recorded as QC jump flags, so a bad
segmentation is caught BEFORE ink compute is spent on it. Torch net mirrors it:
3D U-Net with anisotropic factorized kernels + sheet and jump heads.
"""
import numpy as np
from collections import deque

def grow_region(zmap,seed,step=2.5,jump=4.0):
    """BFS from seed over surface-depth map. Returns (region, jump_flags).
    region: pixels reachable by steps <= step. jump_flags: frontier pixels
    blocked by a depth discontinuity > jump (sheet-jump evidence)."""
    H,W=zmap.shape; region=np.zeros((H,W),bool); jumps=np.zeros((H,W),bool)
    dq=deque([seed]); region[seed]=True
    while dq:
        r,c=dq.popleft()
        for dr,dc in ((1,0),(-1,0),(0,1),(0,-1)):
            nr,nc=r+dr,c+dc
            if 0<=nr<H and 0<=nc<W and not region[nr,nc]:
                dz=abs(float(zmap[nr,nc])-float(zmap[r,c]))
                if dz<=step: region[nr,nc]=True; dq.append((nr,nc))
                elif dz>jump: jumps[nr,nc]=True
    return region,jumps

def qc_report(region,jumps):
    """QC verdict before ink spend: jump-frontier density + region size."""
    frontier=max(1,int(region.sum()))
    return {"region_px":int(region.sum()),"jump_px":int(jumps.sum()),
            "jump_density":float(jumps.sum()/frontier),
            "verdict":"REVIEW" if jumps.sum()>0.02*frontier else "OK"}

try:
    import torch,torch.nn as nn
    class _Aniso(nn.Module):
        """Factorized anisotropic block: (1,3,3) in-plane then (3,1,1) through
        depth -- sheets are thin in z and extended in-plane, kernels match."""
        def __init__(s,ci,co):
            super().__init__()
            s.net=nn.Sequential(nn.Conv3d(ci,co,(1,3,3),padding=(0,1,1)),nn.GroupNorm(4,co),nn.SiLU(),
                                nn.Conv3d(co,co,(3,1,1),padding=(1,0,0)),nn.GroupNorm(4,co),nn.SiLU())
        def forward(s,x): return s.net(x)
    class Net(nn.Module):
        """In (B,1,D,H,W) -> sheet logits + jump logits (B,1,D,H,W) each."""
        def __init__(s,base=16):
            super().__init__()
            s.e1,s.e2,s.e3=_Aniso(1,base),_Aniso(base,base*2),_Aniso(base*2,base*4); s.pool=nn.MaxPool3d(2)
            s.up2=nn.ConvTranspose3d(base*4,base*2,2,stride=2); s.up1=nn.ConvTranspose3d(base*2,base,2,stride=2)
            s.d2,s.d1=_Aniso(base*4,base*2),_Aniso(base*2,base)
            s.sheet_head=nn.Conv3d(base,1,1); s.jump_head=nn.Conv3d(base,1,1)
        def forward(s,x):
            e1=s.e1(x); e2=s.e2(s.pool(e1)); e3=s.e3(s.pool(e2))
            d2=s.d2(torch.cat([s.up2(e3),e2],1)); d1=s.d1(torch.cat([s.up1(d2),e1],1))
            return s.sheet_head(d1),s.jump_head(d1)
except ImportError:
    Net=None
