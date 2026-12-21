"""Ink confidence receipt — Vesuvius letter-finding tool. MIT, Treyvon Pattillo."""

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

import hashlib,json
def _h(s): return hashlib.sha256(s.encode()).hexdigest()
def make_receipt(map_bytes, families, thresholds, scores, label):
    entries=[]; prev="0"*64
    for f,t,s in zip(families,thresholds,scores):
        e={"family":f,"threshold":t,"score":s,"prev":prev}; e["chain"]=_h(json.dumps(e,sort_keys=True)); prev=e["chain"]; entries.append(e)
    return {"label":label,"map_sha256":hashlib.sha256(map_bytes).hexdigest(),"entries":entries,"head":prev}
def verify(receipt, map_bytes):
    if receipt["map_sha256"]!=hashlib.sha256(map_bytes).hexdigest(): return False,"map hash mismatch"
    prev="0"*64
    for e in receipt["entries"]:
        core={k:e[k] for k in ("family","threshold","score","prev")}
        if e["prev"]!=prev or e["chain"]!=_h(json.dumps(core,sort_keys=True)): return False,"chain broken"
        prev=e["chain"]
    return (prev==receipt["head"]),"ok" if prev==receipt["head"] else "head mismatch"
def demo():
    maps,labels=synthetic(n=2); b=maps[1].tobytes()
    r=make_receipt(b,["reader","ink9um"],[160,192],[0.91,0.88],"synthetic-demo")
    ok,why=verify(r,b); r2=json.loads(json.dumps(r)); r2["entries"][0]["score"]=0.99
    ok2,why2=verify(r2,b)
    print(f"ink-receipt verify={ok} ({why}) tampered_verify={ok2} ({why2})")

if __name__=="__main__": demo()
