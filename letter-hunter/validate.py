#!/usr/bin/env python3
"""Validation: does Letter Hunter rank the w035 positive control above the
known-negative PHerc1203 pockets and PHerc0358 blob segments?

All maps are existing ink TIFF outputs; no inference is run. Cross-family
pair everywhere: reader (v3/v4) vs ink9um-s42. Windows 512 px, stride 256,
9.362 um/px (letter ~89 px). Writes results/validation.json + crops, and
prints the pooled ranking. Honest pass/fail: PASS only if every w035 window
in the pooled top-10 outranks... (see criteria printed at the end).
"""
import json, os, statistics, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from letter_hunter import hunt, save_crops

ROOT = os.path.expanduser("~/workspace/vesuvius-prize")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

DATASETS = [
    # (label, class, map_a reader, map_b ink9um)
    ("w035-control", "positive",
     f"{ROOT}/all-scrolls/control-tests/koine-r1/outputs/reader-v3_koine.tif",
     f"{ROOT}/all-scrolls/control-tests/koine-r1/outputs/ink9um-s42-s075000_koine.tif"),
] + [
    (f"pherc1203-{p}", "negative",
     f"{ROOT}/ink-outputs/win_{p}_r3.tif",
     f"{ROOT}/ink-outputs/win_{p}_s42_s075000.tif")
    for p in ("321811_qbr", "56743_qbr", "30118636_qbl",
              "30118636_qbr", "30118636_qtr")
] + [
    (f"pherc0358-{s}", "negative",
     f"{ROOT}/fresh-scroll/pherc0358/kernel/outputs/PHerc0358_{s}_reader-v4.tif",
     f"{ROOT}/fresh-scroll/pherc0358/kernel/outputs/PHerc0358_{s}_ink9um-s42-s075000.tif")
    for s in ("2155_3092_10319", "2358_2561_4423", "2549_3955_7370",
              "4001_5452_7369", "4683_5621_10320", "5114_5317_4423")
]


def main():
    pooled, per_dataset = [], {}
    for label, cls, ma, mb in DATASETS:
        if not (os.path.exists(ma) and os.path.exists(mb)):
            print(f"SKIP {label}: missing map(s)"); continue
        rows, meta, a, b = hunt(ma, mb, label=label)
        for r in rows:
            r["class"] = cls
        pooled += rows
        scores = [r["score"] for r in rows]
        per_dataset[label] = dict(
            cls=cls, n_windows=len(rows), best=max(scores),
            median=round(statistics.median(scores), 4),
            best_window={k: rows[0][k] for k in
                         ("y", "x", "score", "agreement", "dice160",
                          "agreed_frac", "letterform", "n_plausible",
                          "regularity", "orientation_coherence")})
        save_crops(rows, a, b, os.path.join(OUT, "crops"), 3, label)
        print(f"{label:28s} {cls:8s} windows={len(rows):3d} "
              f"best={max(scores):.4f} median={statistics.median(scores):.4f}")
    pooled.sort(key=lambda r: -r["score"])
    for i, r in enumerate(pooled):
        r["pooled_rank"] = i + 1
    print("\nPooled top 15:")
    for r in pooled[:15]:
        print(f"  #{r['pooled_rank']:3d} {r['label']:28s} {r['class']:8s} "
              f"y={r['y']:5d} x={r['x']:5d} score={r['score']:.4f} "
              f"agree={r['agreement']:.3f} letter={r['letterform']:.3f} "
              f"reg={r['regularity']:.3f}")
    pos = [r for r in pooled if r["class"] == "positive"]
    neg = [r for r in pooled if r["class"] == "negative"]
    best_neg = max(neg, key=lambda r: r["score"])
    n_pos_above_best_neg = sum(1 for r in pos if r["score"] > best_neg["score"])
    # AUC-style: P(random positive window > random negative window)
    wins = sum(1 for p in pos for n in neg if p["score"] > n["score"])
    auc = wins / (len(pos) * len(neg))
    verdict = dict(
        best_positive=max(r["score"] for r in pos),
        best_negative=best_neg["score"], best_negative_label=best_neg["label"],
        positive_windows=len(pos), negative_windows=len(neg),
        positive_windows_above_best_negative=n_pos_above_best_neg,
        pooled_top1_is_positive=pooled[0]["class"] == "positive",
        auc=round(auc, 4),
        passed=bool(pooled[0]["class"] == "positive" and auc > 0.9))
    print("\nVerdict:", json.dumps(verdict, indent=2))
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "validation.json"), "w") as f:
        json.dump(dict(per_dataset=per_dataset, verdict=verdict,
                       pooled_top25=pooled[:25]), f, indent=2)
    return 0 if verdict["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
