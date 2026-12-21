# Ink-reading toolkit for the Vesuvius Challenge — Treyvon Pattillo

Four small CPU-only tools that help find real letters faster and stop
false ink claims from eating GPU time. No GPU, no torch, no inference —
they consume the ink-probability maps your pipeline already produces.
MIT licensed. December 2026 Progress Prize submission.

**Start here (under 5 minutes):**

```sh
pip install numpy scipy Pillow
cd letter-hunter/examples && python3 make_synthetic_demo.py && cd ..
python3 letter_hunter.py --map-a examples/demo_map_a.png \
  --map-b examples/demo_map_b.png --label synthetic-demo --top-n 3
# agreed letter-like windows rank 0.99/0.98/0.97;
# the single-family noise blob ranks last (~0.03)
```

## 1. Letter Hunter — find candidate letters first (`letter-hunter/`)

Ranks sliding windows over two model families' ink maps by cross-family
agreement, letterform geometry, line regularity, and fiber-orientation
coherence, so human attention goes to the most promising patches first.
Fixed score scales (never per-dataset normalisation), letter size scaled
from `--um-per-px` (median Philodemus letter 835 µm), `--window-px 2136`
= a full 4 cm² First-Letters window at 9.362 µm/px.

**Quantitative result on real data** (773 windows: PHerc0139 w035 known
ink vs PHerc1203/PHerc0358 negative pockets/segments, reader vs ink9um
cross-family pair):

| | w035 known ink | best negative | negative median |
|---|---:|---:|---:|
| best window score | **0.825** | 0.641 | — |
| median window score | **0.631** | — | 0.069–0.100 |
| pooled ranking | top 6 of 773 all w035 | rank 7 | AUC **0.9929** (0.9970 z-score ensemble) |

Honest limits in `letter-hunter/VALIDATION.md`: agreement carries the
score by design; letterform merges into line bands at threshold 160;
one negative blob scores 0.64, so ≥0.6 alone is not proof of letters —
crops are saved for eyeballing.

## 2. Claim Verifier — is this map letters or texture? (`claim-verifier/`)

Transparent trust score + PASS/FAIL/INCONCLUSIVE with every reason
printed. Side-by-side on real computed cases:

| case | verdict | trust | cross-family Dice192 |
|---|---|---:|---:|
| w035 known ink (reader-v3 vs ink9um) | **PASS** | 98.8 | **0.572** (bar 0.2, chance 0.037) |
| PHerc1203 pocket (Studio vs reader-v3) | **FAIL** | 28.3 | **0.083**, reverse-volume texture signature |

Rules encoded from measured failures: same-family agreement never
counts; high Pearson + low Dice192 = shared texture; ink does not fire
in the reversed volume, texture does. `python3 run_demo.py` reproduces
the evidence pack (synthetic fallback, clearly labelled, if the
research TIFFs are absent); `python3 tests/test_smoke.py` runs 8 tests.

## 3. Scroll Triage — where to unwrap next (`scroll-triage/`)

Transparent ranking of 16 First-Letters-eligible scrolls from public
metadata only (resolution, published coverage, sheet existence,
not-yet-won), unknowns marked never invented, weights renormalised and
completeness reported. PHerc0800 #1 (0.958), PHerc1203 #2 (0.882),
PHerc0813 #4 (0.876). Stdlib only: `python3 triage_ranker.py`.

## 4. Negative Results Registry — don't re-spend GPU (`negative-registry/`)

52 ruled-out regions (PHerc1203 ×22, PHerc1447 ×18, PHerc0800 ×6,
PHerc0358 ×6) with method, models, every acceptance-bar leg, caveats,
and evidence pointers, under a JSON Schema with a stdlib validator:
`python3 negative-registry/validate_registry.py` → `VALID, 52 entries`.
Contributions welcome — format in its README.

## Model adoption note

November-winner models were adopted only after beating the w035 control
bar: Argus V3 Pearson 0.681 / Dice160 0.593 vs reader-v3 bar 0.678 /
0.520 (calibrated thresholds >205/>234 ≙ reader >160/>192; Argus is a
reader-family fine-tune, so it never counts as cross-family agreement).
Reader V4 scored below bar (0.651 / 0.425) and is vote-only.

## License / credit

MIT — see `LICENSE`. Author: **Treyvon Pattillo**. Public data/models
named in each tool's README are sources, not co-authors. No letters are
claimed anywhere in this toolkit; every number above is reproducible
from the bundled validation/evidence files.
