"""03 Surface Predictor. MIT Treyvon Pattillo. Principles only, no copied code. Reserved highest-z third excluded via common.check_row on every manifest row. Free GPU only (Kaggle/Colab).
Distinct logic: saturating sheet evidence + continuity tracking. A neighbouring
sheet can be BRIGHTER than the target sheet, so raw argmax jumps to it. Capping
evidence (brightness above sheet level earns nothing) plus a per-step continuity
cost (dynamic programming across x) keeps the track on one sheet. Torch net
mirrors it: 3D encoder -> per-(y,x) distribution over z (softmax), trained with
cross-entropy over z + total-variation smoothness on the soft-argmax surface.
"""
import numpy as np

def track_surface(vol,lam=0.55,cap=1.4):
    """vol (Z,H,W) -> surface z map (H,W). DP across x per row:
    cost(z) = -capped_evidence(z) + lam*|z - z_prev|. Jump gate: steps in the
    returned map larger than 4 voxels are sheet jumps (see jump_mask)."""
    import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(__file__),"..","common"))
    from common import blur2d
    Z,H,W=vol.shape; ev=np.clip(vol,-0.5,cap); zz=np.arange(Z); surf=np.zeros((H,W))
    for y in range(H):
        cost=-ev[:,y,0].copy(); back=np.zeros((W,Z),int)
        for x in range(1,W):
            trans=cost[None,:]+lam*np.abs(zz[:,None]-zz[None,:])
            back[x]=np.argmin(trans,axis=1); cost=np.min(trans,axis=1)-ev[:,y,x]
        z=int(np.argmin(cost)); path=[z]
        for x in range(W-1,0,-1):
            z=int(back[x,z]); path.append(z)
        surf[y]=path[::-1]
    return blur2d(surf,2)

def jump_mask(surf,step=4.0):
    """QC gate: True where neighbouring surface z differs by > step (sheet jump)."""
    gx=np.zeros_like(surf,bool); gy=np.zeros_like(surf,bool)
    gx[:,1:]=np.abs(np.diff(surf,axis=1))>step; gy[1:]=np.abs(np.diff(surf,axis=0))>step
    return gx|gy

try:
    import torch,torch.nn as nn
    class Net(nn.Module):
        """In (B,1,D,H,W) -> z-logits (B,D,H,W): 3D convs, D kept as class axis.
        No decoder: the head IS the per-column sheet-depth distribution."""
        def __init__(s,base=16):
            super().__init__()
            def blk(ci,co): return nn.Sequential(nn.Conv3d(ci,co,3,padding=1),nn.GroupNorm(4,co),nn.SiLU(),
                                                 nn.Conv3d(co,co,(1,3,3),padding=(0,1,1)),nn.GroupNorm(4,co),nn.SiLU())
            s.body=nn.Sequential(blk(1,base),blk(base,base*2))
            s.head=nn.Conv3d(base*2,1,1)
        def forward(s,x):
            h=s.body(x); return s.head(h)[:,0]  # (B,D,H,W)
        @staticmethod
        def soft_argmax(z_logits):
            import torch; p=torch.softmax(z_logits,dim=1)
            zz=torch.arange(z_logits.shape[1],device=z_logits.device,dtype=p.dtype)
            return (p*zz.view(1,-1,1,1)).sum(1)
except ImportError:
    Net=None
