"""Manifest CLI. MIT Treyvon Pattillo.
Synthetic:  python common/make_manifest.py --synthetic --out-dir data/synth
Public:     python common/make_manifest.py --public-dir data/public --out data/public/manifest.csv \
              --scroll PHercXXXX --volume-z 8000 --z0 0 --z1 2000
Public dir must hold *_crop.npy / *_label.npy pairs; z-range must be the true
crop range and pass the reserved highest-z-third guard or this refuses.
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from synthetic import make_synthetic, make_public_manifest

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--synthetic",action="store_true")
    ap.add_argument("--out-dir",default="synthetic_data")
    ap.add_argument("--n",type=int,default=24); ap.add_argument("--size",type=int,default=64)
    ap.add_argument("--depth",type=int,default=16); ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--public-dir"); ap.add_argument("--out")
    ap.add_argument("--scroll"); ap.add_argument("--volume-z",type=int)
    ap.add_argument("--z0",type=int); ap.add_argument("--z1",type=int)
    a=ap.parse_args()
    if a.synthetic:
        print(make_synthetic(a.out_dir,n=a.n,depth=a.depth,size=a.size,seed=a.seed)); return
    if not (a.public_dir and a.scroll and a.volume_z and a.z0 is not None and a.z1):
        ap.error("public mode needs --public-dir --scroll --volume-z --z0 --z1")
    out=a.out or os.path.join(a.public_dir,"manifest.csv")
    print(make_public_manifest(a.public_dir,out,a.scroll,a.volume_z,a.z0,a.z1))
if __name__=="__main__": main()
