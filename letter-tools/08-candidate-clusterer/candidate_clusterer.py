"""Candidate clusterer / word grouping — Vesuvius letter-finding tool. MIT, Treyvon Pattillo."""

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

def cluster(cands, line_tol=14, gap=26):
    # cands: (x,y,w,h,score)
    lines=[]
    for c in sorted(cands,key=lambda c:(c[1],c[0])):
        placed=False
        for line in lines:
            if abs(np.mean([p[1] for p in line])-c[1])<=line_tol:
                line.append(c); placed=True; break
        if not placed: lines.append([c])
    words=[]
    for line in lines:
        line=sorted(line); cur=[line[0]]
        for c in line[1:]:
            if c[0]-(cur[-1][0]+cur[-1][2])<=gap: cur.append(c)
            else: words.append(cur); cur=[c]
        words.append(cur)
    return lines,words
def regularity(cands):
    lines,words=cluster(cands)
    if not cands: return 0.0
    in_words=sum(len(w) for w in words if len(w)>=3)/len(cands)
    return float(in_words)
def demo():
    rng=np.random.default_rng(0)
    real=[(10+i*16,40,11,22,.9) for i in range(6)]+[(10+i*16,80,11,22,.9) for i in range(5)]
    noise=[(int(rng.integers(0,180)),int(rng.integers(0,180)),11,22,.9) for _ in range(11)]
    print(f"candidate-clusterer regularity real={regularity(real):.3f} noise={regularity(noise):.3f} words_real={len(cluster(real)[1])}")

if __name__=="__main__": demo()
