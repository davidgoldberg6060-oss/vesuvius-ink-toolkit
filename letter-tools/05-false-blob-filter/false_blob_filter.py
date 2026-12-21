"""False-blob filter — Vesuvius letter-finding tool. MIT, Treyvon Pattillo."""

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

def components(hot):
    seen=np.zeros_like(hot,bool); comps=[]
    for y in range(hot.shape[0]):
        for x in range(hot.shape[1]):
            if hot[y,x] and not seen[y,x]:
                stack=[(y,x)]; seen[y,x]=True; pts=[]
                while stack:
                    cy,cx=stack.pop(); pts.append((cy,cx))
                    for dy,dx in ((1,0),(-1,0),(0,1),(0,-1)):
                        ny,nx=cy+dy,cx+dx
                        if 0<=ny<hot.shape[0] and 0<=nx<hot.shape[1] and hot[ny,nx] and not seen[ny,nx]:
                            seen[ny,nx]=True; stack.append((ny,nx))
                comps.append(pts)
    return comps
def score(m):
    comps=[c for c in components(m>0.5) if len(c)>=8]
    if not comps: return 0.0
    elong=[]
    for c in comps:
        ys=[p[0] for p in c]; xs=[p[1] for p in c]
        elong.append(max(np.ptp(ys),np.ptp(xs))+1/(min(np.ptp(ys),np.ptp(xs))+1))
    return float(np.clip(len(comps)/6,0,1)*0.6+np.clip(np.mean(elong)/4,0,1)*0.4)
def demo():
    maps,labels=synthetic(); s=[score(m) for m in maps]
    print(f"false-blob-filter synthetic AUC={auc(s,labels):.3f}")

if __name__=="__main__": demo()
