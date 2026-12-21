"""Patch triage heatmap — Vesuvius letter-finding tool. MIT, Treyvon Pattillo."""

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

def triage(m, win=48, step=24):
    out=[]
    for y in range(0,m.shape[0]-win+1,step):
        for x in range(0,m.shape[1]-win+1,step):
            w=m[y:y+win,x:x+win]; out.append((float((w>0.5).mean()*w.mean()*4),y,x))
    return sorted(out,reverse=True)
def demo():
    rng=np.random.default_rng(3); big=rng.normal(.08,.04,(192,192))
    maps,labels=synthetic(n=2); big[72:168,72:168]=maps[1]  # plant letters centre
    ranked=triage(np.clip(big,0,1))
    print(f"patch-triage top window score={ranked[0][0]:.3f} at y={ranked[0][1]} x={ranked[0][2]} (planted centre 72,72) windows={len(ranked)}")

if __name__=="__main__": demo()
