# Vesuvius Negative Results Registry

A machine-readable registry of scroll regions that have been **ruled out** —
tested for ink and found negative under a stated acceptance bar — so nobody
has to re-spend GPU hours re-discovering the same silence.

Contributor: **Treyvon Pattillo**. License: MIT (see `LICENSE`).
December 2026 Progress Prize suite.

## Why negatives matter

Ink detection on Herculaneum scrolls is expensive and the search space is
huge. A negative result with real scores is information:

- **It stops duplicated work.** A region already tested by four model
  families in both depth directions does not need a fifth identical run.
- **It calibrates the noise floor.** Diffuse texture blobs are what every
  model produces on blank papyrus; knowing their Dice192 / frac>192
  signature (here: cross-family Dice192 mostly 0.000–0.10, geo-mean
  frac>192 ≤ 0.003 vs 0.0345 on known ink) is how a real hit gets
  recognised when one appears.
- **It exposes failure modes.** Same-family agreement (e.g. ink9um
  seed42 vs seed43 Dice192 0.393 on a tiny PHerc1203 piece, cross-family
  exactly 0.0), shared-texture overlap (Dice192 0.22 with geo-mean
  essentially zero), and direction-symmetric firing (forward ≈ reverse)
  all look like ink if you only record the best number. Recording every
  leg of the bar is what keeps them from being re-reported as leads.
- **It makes negatives falsifiable.** Each entry names its method, models,
  scores, control gate, caveats, and evidence files, so a better method
  can target exactly the regions whose negatives are weakest (here: the
  ScrollFiesta-rendered PHerc1203 pieces, whose render path has never
  been validated with known ink — flagged in every such entry).

## The acceptance bar

A region counts as a hit **only if all four hold**:

1. **Control gate pass** — the same pipeline detects known ink
   (here PHerc0139 w035) and is clean in reverse.
2. **Cross-family Dice192 ≥ 0.2** — two *different* model families fire
   on the same pixels above threshold 192. Same-family agreement
   (seed siblings, reader-v3 vs reader-v4) never counts.
3. **Phase-scan p < 0.05** — candidate centroids align on a text-line grid.
4. **Letterforms** — the best window actually shows letter shapes/rows.

Every entry in `registry.json` fails at least one leg; the verdict field
says how (`negative`, `negative_dice_leg_crossed_other_legs_failed`, or
`negative_same_family_agreement_only`).

## Contents

| File | What |
|---|---|
| `registry.json` | 52 ruled-out entries: PHerc1203 ×22, PHerc1447 ×18, PHerc0800 ×6, PHerc0358 ×6 |
| `schema.json` | JSON Schema (draft 2020-12) for the registry and each entry |
| `validate_registry.py` | Stdlib-only validator + summary counts by scroll/verdict |
| `LICENSE` | MIT, Treyvon Pattillo |

Scores are copied from the source result files named in each entry's
`evidence` list — never invented. Unmeasured values are `null` with an
explanatory caveat (e.g. a phase scan with zero centroids has no p-value;
it is `null`, not `0` or `1`).

Run the validator:

```sh
python3 validate_registry.py            # validates ./registry.json
python3 validate_registry.py other.json # validate another registry file
```

## How to contribute an entry

Add one object to `entries` in `registry.json` (or submit it as a
standalone JSON file for merging). Required fields:

```json
{
  "id": "PHercXXXX-region-YYYYMMDD",
  "scroll": "PHercXXXX",
  "region": "segment / pocket / piece identifier",
  "segment": "what surface this is (published segment, survey mesh, ...)",
  "date": "2026-12-14",
  "contributor": "Your Name",
  "method": {
    "description": "render + models + scoring, enough to reproduce",
    "models": ["model-a", "model-b"],
    "directions": ["forward", "reverse"]
  },
  "scores": {
    "cross_family_dice192_max": 0.0,
    "dice192_pairs": {"model-a__model-b": 0.0},
    "geomean_frac_gt192": 0.0,
    "phase_scan_p": null,
    "letterforms_observed": false
  },
  "control_gate": {
    "passed": true,
    "control": "PHerc0139 w035",
    "note": "control scores for each model"
  },
  "verdict": "negative",
  "caveats": ["anything that weakens or qualifies this negative"],
  "evidence": ["path/or/url/to/results"]
}
```

Rules:

- **Real numbers only.** Copy scores from your result files; use `null`
  plus a caveat for anything unmeasured. Never zero-fill.
- **Report every leg**, including the embarrassing ones: if one Dice
  crossed 0.2, use verdict `negative_dice_leg_crossed_other_legs_failed`
  and explain in `caveats` why the other legs fail. If only same-family
  models agreed, use `negative_same_family_agreement_only`.
- **State the control.** A negative without a passing known-ink control
  is weak; say so (`"passed": null` + note) rather than omitting it.
- **Name the evidence** so the entry can be audited and reproduced.
- Run `python3 validate_registry.py` before submitting; it must print
  `VALID`.

## Known gaps in this edition

- PHerc1447 GPU re-check with the adopted ink9um model was staged but
  not run (rate limit); its 18 entries rest on published-TIFF scoring.
- Phase scans were only run where candidates existed; elsewhere
  `phase_scan_p` is `null`.
- ScrollFiesta resegmentation negatives for PHerc0358 (Dec 4–8) are
  recorded in the project log but not yet as registry entries.
- PHerc0211 / PHerc0343 are excluded: their First Letters prizes are
  already won, so they are calibration, not ruled-out search space.
