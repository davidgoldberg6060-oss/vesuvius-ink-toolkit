#!/usr/bin/env python3
"""Validate Dec 14 improvement legs honestly on w035 + known negatives.
Variants: ensemble product/zscore/min, tile_phases=2, segment QC,
synthetic depth-sweep autofocus, bleed-through leg (synthetic mirror).
No inference; existing maps only. Synthetic tests labelled as such."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "claim-verifier"))
from letter_hunter import hunt, load_map, segment_qc, autofocus, hunt_sweep
from validate import DATASETS
import claim_verifier as cv

def auc(pos, neg):
    return sum(1 for p in pos for n in neg if p > n) / (len(pos) * len(neg))

def run_variant(**kw):
    pos, neg, best_neg, top = [], [], 0, []
    for label, cls, ma, mb in DATASETS:
        if not (os.path.exists(ma) and os.path.exists(mb)):
            continue
        rows, *_ = hunt(ma, mb, label=label, **kw)
        scores = [r["score"] for r in rows]
        (pos if cls == "positive" else neg).extend(scores)
        if cls == "negative":
            best_neg = max(best_neg, max(scores))
        top.append((max(scores), label))
    return dict(auc=round(auc(pos, neg), 4), best_pos=round(max(pos), 4),
                best_neg=round(best_neg, 4),
                pos_above_best_neg=sum(1 for p in pos if p > best_neg),
                n_pos=len(pos), n_neg=len(neg))

def main():
    out = {}
    for name, kw in [("baseline_geomean", {}),
                     ("product", dict(ensemble="product")),
                     ("zscore", dict(ensemble="zscore")),
                     ("min", dict(ensemble="min")),
                     ("tile_phases2", dict(tile_phases=2)),
                     ("product_phases2", dict(ensemble="product",
                                              tile_phases=2))]:
        out[name] = run_variant(**kw)
        print(name, out[name], flush=True)

    # Segment QC separation
    qc = {}
    for label, cls, ma, mb in DATASETS:
        if os.path.exists(ma) and os.path.exists(mb):
            qc[label] = dict(cls=cls, **segment_qc(load_map(ma), load_map(mb)))
            print("QC", label, qc[label]["verdict"],
                  qc[label]["speckle_frac"], qc[label]["ink_frac"])
    out["segment_qc"] = qc

    # Synthetic depth sweep: w035 maps attenuated by depth offset + noise.
    # Centre depth = true maps; autofocus must pick it. SYNTHETIC.
    label, cls, ma, mb = DATASETS[0]
    a, b = load_map(ma), load_map(mb)
    rng = np.random.default_rng(1)
    configs = []
    for d in range(-15, 16, 5):
        att = np.exp(-(d / 8.0) ** 2)
        na = np.clip(a * att + rng.normal(0, 18, a.shape), 0, 255)
        nb = np.clip(b * att + rng.normal(0, 18, b.shape), 0, 255)
        configs.append(dict(name=f"depth{d:+d}", a=na.astype(np.float32),
                            b=nb.astype(np.float32)))
    # inverted orientation config (mirrored maps)
    configs.append(dict(name="mirrored", a=np.fliplr(a).copy(),
                        b=np.fliplr(b).copy()))
    ranking = autofocus(configs)
    print("autofocus synthetic:", ranking[:3])
    out["autofocus_synthetic"] = ranking
    rows, _ = hunt_sweep(configs, label="w035-sweep-synthetic")
    out["sweep_synthetic_best"] = {k: rows[0][k] for k in
                                   ("score", "config", "y", "x")}
    print("sweep best window:", out["sweep_synthetic_best"])

    # Bleed-through leg: synthetic mirrored adjacent must flag; unrelated
    # negative map as adjacent must not.
    bleed_mirror = cv.leg_bleed_through(a, np.fliplr(a).copy())
    neg_map = load_map(DATASETS[1][2])
    h, w = min(a.shape[0], neg_map.shape[0]), min(a.shape[1], neg_map.shape[1])
    bleed_unrel = cv.leg_bleed_through(a[:h, :w], neg_map[:h, :w])
    out["bleed_synthetic_mirror"] = bleed_mirror
    out["bleed_unrelated"] = bleed_unrel
    print("bleed mirror:", bleed_mirror["max_correlation"],
          bleed_mirror["suspect_bleed"], "| unrelated:",
          bleed_unrel["max_correlation"], bleed_unrel["suspect_bleed"])

    # Ensemble leg on control vs a negative
    out["ensemble_w035"] = cv.leg_ensemble(a, b)
    na_, nb_ = load_map(DATASETS[1][2]), load_map(DATASETS[1][3])
    out["ensemble_negative"] = cv.leg_ensemble(na_, nb_)
    print("ensemble w035:", out["ensemble_w035"])
    print("ensemble neg :", out["ensemble_negative"])

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "results", "improvements-validation.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2, default=str)
    print("wrote", path)

if __name__ == "__main__":
    main()
