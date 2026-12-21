"""Threshold calibrator — Vesuvius letter-finding tool. MIT, Treyvon Pattillo."""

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

def calibrate(maps,labels):
    best=None
    for t in np.linspace(.1,.9,33):
        pred=np.array([ (m>t).mean()>0.03 for m in maps])
        tp=int((pred&(labels==1)).sum()); fp=int((pred&(labels==0)).sum()); fn=int((~pred&(labels==1)).sum()); tn=int((~pred&(labels==0)).sum())
        prec=tp/max(1,tp+fp); rec=tp/max(1,tp+fn); f1=2*prec*rec/max(1e-9,prec+rec)
        if best is None or f1>best[0]: best=(f1,float(t),prec,rec)
    return best
def demo():
    maps,labels=synthetic(); f1,t,p,r=calibrate(maps,labels)
    print(f"threshold-calibrator best_t={t:.2f} F1={f1:.3f} precision={p:.3f} recall={r:.3f} (vs t=0.50 default)")

if __name__=="__main__": demo()
