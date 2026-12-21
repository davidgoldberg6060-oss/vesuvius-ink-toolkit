"""Greek letter template matcher — Vesuvius letter-finding tool. MIT, Treyvon Pattillo."""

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

TEMPLATES={}
def _t(rows): return np.array([[c=='#' for c in r] for r in rows],float)
TEMPLATES['Alpha']=_t([".##.","#..#","####","#..#","#..#"]); TEMPLATES['Epsilon']=_t(["####","#...","###.","#...","####"])
TEMPLATES['Eta']=_t(["#..#","#..#","####","#..#","#..#"]); TEMPLATES['Iota']=_t(["####",".##.",".##.",".##.","####"])
TEMPLATES['Kappa']=_t(["#..#","#.#.","##..","#.#.","#..#"]); TEMPLATES['Mu']=_t(["#..#","####","####","#..#","#..#"])
TEMPLATES['Nu']=_t(["#..#","##.#","#.##","#..#","#..#"]); TEMPLATES['Omicron']=_t([".##.","#..#","#..#","#..#",".##."])
TEMPLATES['Pi']=_t(["####","#..#","#..#","#..#","#..#"]); TEMPLATES['Rho']=_t(["###.","#..#","###.","#...","#..."])
TEMPLATES['Tau']=_t(["####",".##.",".##.",".##.",".##."]); TEMPLATES['Chi']=_t(["#..#",".##.",".##.",".##.","#..#"])
def _resize(a,h=20,w=16):
    yi=(np.linspace(0,a.shape[0]-1,h)).astype(int); xi=(np.linspace(0,a.shape[1]-1,w)).astype(int); return a[np.ix_(yi,xi)]
def match(m):
    # slide a letter-sized window, correlate each template; best over all
    best=("none",-1)
    templates={n:_resize(t) for n,t in TEMPLATES.items()}
    for y in range(0,m.shape[0]-26,4):
        for x in range(0,m.shape[1]-18,3):
            w=m[y:y+26,x:x+18]
            if (w>0.5).sum()<15: continue
            c=_resize(w)
            for name,tt in templates.items():
                v=float(np.corrcoef(c.ravel(),tt.ravel())[0,1])
                cols=(w>0.5).mean(axis=0); peaks=int(((cols[1:-1]>cols[:-2])&(cols[1:-1]>=cols[2:])&(cols[1:-1]>0.3)).sum())
                # counter/hole check: enclosed background inside hot bbox (letters have counters, solid blobs don't)
                hot=w>0.5; seen=np.zeros_like(hot); stack=[(0,0)]
                while stack:
                    cy,cx=stack.pop()
                    if seen[cy,cx] or hot[cy,cx]: continue
                    seen[cy,cx]=True
                    for dy,dx in ((1,0),(-1,0),(0,1),(0,-1)):
                        ny,nx=cy+dy,cx+dx
                        if 0<=ny<26 and 0<=nx<18 and not seen[ny,nx]: stack.append((ny,nx))
                holes=int((~hot&~seen).sum())
                border=hot[0].any() or hot[-1].any() or hot[:,0].any() or hot[:,-1].any()
                v=v*min(1.0,peaks/2)*(1.0 if holes>=4 and not border else 0.25)
                if v>best[1]: best=(name,v)
    return best if best[1]>-1 else ("none",0.0)
def demo():
    maps,labels=synthetic(n=12); s=[match(m)[1] for m in maps]
    print(f"template-matcher synthetic AUC={auc(s,labels):.3f} example={match(maps[1])}")

if __name__=="__main__": demo()
