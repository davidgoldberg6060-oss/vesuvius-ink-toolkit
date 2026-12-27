#!/usr/bin/env python3
"""One-click Claim Verifier demo: known positive vs known negative.

Runs the verifier on two real, already-computed cases from the research
tree (no inference, no GPU, light CPU):

  POSITIVE  w035 known-ink control (PHerc0139): reader-v3 claim vs
            ink9um-s43 second family (Dec 8 R1 outputs), reader-v3
            reverse null, published 2.399um map as ground truth.
            Expected: PASS. Control bar reader-v3 Pearson 0.678 /
            Dice160 0.520.

  NEGATIVE  PHerc1203 pocket win_30118636_qtr: Studio-model claim vs
            reader-v3 second family, Studio reverse null. Best
            cross-family Dice192 observed on the five best 1203 pockets
            was 0.083 (bar 0.2); forward/reverse Pearson 0.63-0.77.
            Expected: FAIL. (studio-1203/RESULTS-2026-12-13.md)

If the research-tree files are not present (e.g. this folder was copied
out on its own), the demo falls back to clearly-labelled SYNTHETIC maps
with the same statistical signatures, so the one-click check still runs
anywhere. Synthetic results are never presented as scroll evidence.

Writes evidence/demo-evidence.json and evidence/demo-evidence.md
(--out-dir to change). Exit 0 iff positive PASSes and negative FAILs.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from claim_verifier import load_gt, load_map, render_md, sha256_file, verify_claim  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.abspath(os.path.join(HERE, "..", ".."))  # vesuvius-prize/

REAL_CASES = [
    {
        "name": "positive_w035_control",
        "expected": "PASS",
        "claim": "all-scrolls/control-tests/koine-r1/outputs/reader-v3_koine.tif",
        "second": "all-scrolls/control-tests/koine-r1/outputs/ink9um-s43-s075000_koine.tif",
        "reverse": "all-scrolls/control-tests/koine-r1/outputs/reader-v3_koine_reverse.tif",
        "gt": "control-data/w035/pub_2p399_ds8.jpg",
        "gt_mode": "w035", "claim_model": "reader-v3", "second_model": "ink9um-s43",
        "description": "w035 known ink: reader-v3 (Reader family) vs "
                       "ink9um-s43 (ink9um family), Dec 8 R1 outputs",
    },
    {
        "name": "negative_pherc1203_pocket",
        "expected": "FAIL",
        "claim": "gpu-first-run/outputs/live-v3/win_30118636_qtr_studio.tif",
        "second": "ink-outputs/win_30118636_qtr_r3.tif",
        "reverse": "gpu-first-run/outputs/live-v3/win_30118636_qtr_studio_reverse.tif",
        "gt": None, "claim_model": "studio", "second_model": "reader-v3",
        "description": "PHerc1203 pocket win_30118636_qtr: Studio claim vs "
                       "reader-v3; known texture-noise negative "
                       "(best pocket cross Dice192 0.083, bar 0.2)",
    },
]


def synthetic_cases():
    """Labelled synthetic stand-ins with positive/negative signatures."""
    rng = np.random.default_rng(20261214)
    h = w = 512
    ink = np.zeros((h, w), dtype=np.float32)
    for row in range(60, h - 40, 90):          # text-like line bands
        for _ in range(60):
            y, x = row + rng.integers(0, 36), rng.integers(30, w - 50)
            ink[y:y + rng.integers(14, 30), x:x + rng.integers(4, 12)] = 255
    pos_claim = np.clip(ink * rng.uniform(0.75, 1.0, ink.shape)
                        + rng.normal(20, 15, ink.shape), 0, 255)
    pos_second = np.clip(ink * rng.uniform(0.7, 1.0, ink.shape)
                         + rng.normal(20, 15, ink.shape), 0, 255)
    pos_rev = np.clip(rng.normal(20, 15, ink.shape), 0, 255)
    texture = np.clip(rng.normal(90, 45, (h, w)), 0, 255).astype(np.float32)
    texture = np.cumsum(texture, axis=0) % 255  # shared diffuse structure
    neg_claim = np.clip(texture + rng.normal(0, 12, ink.shape), 0, 255)
    neg_second = np.clip(texture * 0.55 + rng.normal(10, 12, ink.shape), 0, 255)
    neg_rev = np.clip(texture + rng.normal(0, 12, ink.shape), 0, 255)
    return [
        {"name": "positive_SYNTHETIC", "expected": "PASS",
         "arrays": {"claim": pos_claim, "second": pos_second,
                    "claim_model": "synthetic-a", "second_model": "synthetic-b",
                    "reverse": pos_rev, "gt": ink},
         "description": "SYNTHETIC positive (shared line-band ink); "
                        "not scroll evidence"},
        {"name": "negative_SYNTHETIC", "expected": "FAIL",
         "arrays": {"claim": neg_claim, "second": neg_second,
                    "claim_model": "synthetic-a", "second_model": "synthetic-b",
                    "reverse": neg_rev},
         "description": "SYNTHETIC negative (shared texture, reverse "
                        "mirrors forward); not scroll evidence"},
    ]


def run_real(case):
    paths = {k: os.path.join(TREE, case[k])
             for k in ("claim", "second", "reverse", "gt") if case.get(k)}
    missing = [p for p in paths.values() if not os.path.exists(p)]
    if missing:
        return None, missing
    claim = load_map(paths["claim"])
    kwargs = {"second": load_map(paths["second"]),
              "reverse": load_map(paths["reverse"]),
              "claim_model": case.get("claim_model"),
              "second_model": case.get("second_model")}
    labels = {"case": case["name"], "description": case["description"],
              "expected_verdict": case["expected"]}
    for k, p in paths.items():
        labels[k] = os.path.relpath(p, TREE)
        labels[k + "_sha256"] = sha256_file(p)
    if "gt" in paths:
        kwargs["gt"], note = load_gt(paths["gt"], case["gt_mode"], claim.shape)
        if note:
            labels["gt_note"] = note
    return verify_claim(claim, labels=labels, **kwargs), []


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default=os.path.join(HERE, "evidence"))
    ap.add_argument("--synthetic", action="store_true",
                    help="force synthetic cases (skip research tree)")
    args = ap.parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)

    reports, mode = [], "real"
    if not args.synthetic:
        for case in REAL_CASES:
            report, missing = run_real(case)
            if report is None:
                print(f"[{case['name']}] research-tree files missing: "
                      f"{missing} — falling back to SYNTHETIC demo")
                reports, mode = [], "synthetic"
                break
            reports.append(report)
    else:
        mode = "synthetic"
    if mode == "synthetic":
        for case in synthetic_cases():
            arrays = case.pop("arrays")
            claim = arrays.pop("claim")
            reports.append(verify_claim(
                claim, labels={"case": case["name"],
                               "description": case["description"],
                               "expected_verdict": case["expected"],
                               "data": "SYNTHETIC"}, **arrays))

    ok = True
    md = [f"# Claim Verifier demo evidence ({mode} data)", ""]
    for report in reports:
        expected = report["labels"]["expected_verdict"]
        match = report["verdict"] == expected
        ok = ok and match
        cf = report["legs"]["cross_family"]
        gt = report["legs"]["ground_truth"]
        print(f"{report['labels']['case']}: verdict={report['verdict']} "
              f"(expected {expected}, {'OK' if match else 'MISMATCH'}) "
              f"trust={report['trust_score_0_100']}/100 "
              f"cross_Dice192={cf.get('dice192', float('nan')):.4f} "
              + (f"GT Pearson={gt['pearson']:.3f} Dice160={gt['dice160']:.3f}"
                 if gt["status"] == "RUN" else "no GT"))
        md.append(render_md(report))
        md.append("---\n")
    pack = {"demo_mode": mode, "all_expected_verdicts_met": ok,
            "reports": reports}
    json_path = os.path.join(args.out_dir, "demo-evidence.json")
    md_path = os.path.join(args.out_dir, "demo-evidence.md")
    with open(json_path, "w") as f:
        json.dump(pack, f, indent=2)
    with open(md_path, "w") as f:
        f.write("\n".join(md))
    print(f"Evidence pack: {json_path}")
    print(f"Evidence pack: {md_path}")
    print("DEMO", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
