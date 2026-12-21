"""Multi-model agreement ranker — Vesuvius letter-finding tool. MIT, Treyvon Pattillo."""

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

def dice(a,b,t=0.5):
    A,B=a>t,b>t; return 2*(A&B).sum()/max(1,A.sum()+B.sum())
def score(maps_by_family):
    fams=list(maps_by_family)
    if len(fams)<2: raise ValueError("need >=2 model families")
    pairs=[dice(maps_by_family[fams[i]],maps_by_family[fams[j]]) for i in range(len(fams)) for j in range(i+1,len(fams))]
    prod=np.prod([maps_by_family[f] for f in fams],axis=0)
    return float(0.7*np.mean(pairs)+0.3*np.clip(prod.mean()*8,0,1))
def demo():
    maps,labels=synthetic(); rng=np.random.default_rng(1); scores=[]
    for m,lab in zip(maps,labels):
        a=np.clip(m+rng.normal(0,.05,m.shape),0,1)
        b=np.clip(m+rng.normal(0,.05,m.shape),0,1) if lab else np.clip(rng.normal(.1,.05,m.shape),0,1)
        scores.append(score({"reader":a,"ink9um":b}))
    print(f"agreement-ranker synthetic AUC={auc(scores,labels):.3f} (single-map mean AUC={auc([m.mean() for m in maps],labels):.3f})")


def disagreement_mine(maps_by_family):
    """Next-level: patches one family loves and another rejects = false-ink
    training gold. Returns disagreement score (high = mine as negative)."""
    fams=list(maps_by_family); means=[float((maps_by_family[f]>0.5).mean()) for f in fams]
    return float(max(means)-min(means))

if __name__=="__main__": demo()
