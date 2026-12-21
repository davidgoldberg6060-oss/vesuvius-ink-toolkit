"""Segmentation sheet-jump detector — Vesuvius letter-finding tool. MIT, Treyvon Pattillo."""

import numpy as np
def synthetic(seed=7, n=24, size=96):
    """Synthetic ink maps: letter-stroke patches (label1) vs blank/blob/crack (0)."""
    rng=np.random.default_rng(seed); maps=[]; labels=[]
    for i in range(n):
        m=rng.normal(0.08,0.04,(size,size)); lab=i%2
        if lab:
            for k in range(5):  # letter-like strokes in a row
                x=10+k*16; y=38
                m[y:y+22,x:x+3]+=0.75; m[y:y+3,x:x+11]+=0.7; m[y+19:y+22,x:x+11]+=0.65
                if k%2: m[y:y+22,x+8:x+11]+=0.7
        else:
            kind=i%3
            if kind==0: pass
            elif kind==1:
                yy,xx=np.mgrid[0:size,0:size]; m+=0.8*np.exp(-(((xx-48)/18)**2+((yy-48)/14)**2))
            else:
                for t in range(size): m[min(size-1,t+int(6*np.sin(t/9))),t]+=0.8
        maps.append(np.clip(m+rng.normal(0,0.03,m.shape),0,1)); labels.append(lab)
    return maps, np.array(labels)
def auc(scores, labels):
    order=np.argsort(scores); ranks=np.empty(len(scores)); ranks[order]=np.arange(1,len(scores)+1)
    pos=labels==1; return float((ranks[pos].sum()-pos.sum()*(pos.sum()+1)/2)/(pos.sum()*(~pos).sum()))

def score(depth):
    gy=np.abs(np.diff(depth,axis=0)); gx=np.abs(np.diff(depth,axis=1))
    # jump = long straight discontinuity line
    row_line=gy.mean(axis=1).max(); col_line=gx.mean(axis=0).max()
    base=np.median(gy.mean(axis=1))+np.median(gx.mean(axis=0))+1e-9
    return float(max(row_line,col_line)/base)
def demo():
    rng=np.random.default_rng(2); clean=np.cumsum(rng.normal(0,.02,(96,96)),axis=0)+rng.normal(0,.02,(96,96))
    jumped=clean.copy(); jumped[48:,:]+=1.5
    print(f"sheet-jump clean={score(clean):.3f} jumped={score(jumped):.3f} flag_threshold=5.0")

if __name__=="__main__": demo()
