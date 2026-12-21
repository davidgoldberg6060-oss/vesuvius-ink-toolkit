# Claim Verifier — is this ink map letters, or texture noise?

A CPU-only falsification tool for Vesuvius Challenge ink-detection claims.
Give it a prediction TIFF — ideally plus a second model family's map of the
same surface — and it returns a transparent trust score (0–100), a
**PASS / FAIL / INCONCLUSIVE** verdict, and every reason behind it, leg by
leg. Nothing is hidden inside the score.

By Treyvon Pattillo. MIT licensed (see `LICENSE`). Part of the December
Progress Prize toolkit; built from the acceptance rules and control
benchmarks developed across the November–December scroll work.

## Run it in one command

```sh
pip install -r requirements.txt   # numpy + Pillow; tifffile optional
python3 run_demo.py
```

That scores two real, already-computed cases (no inference, no GPU) and
writes `evidence/demo-evidence.json` + `evidence/demo-evidence.md`:

| case | verdict | trust | cross-family Dice192 | ground truth | reverse null |
|---|---|---|---|---|---|
| **Positive** — w035 known ink, reader-v3 vs ink9um-s43 (Dec 8 R1) | **PASS** | 98.8 | **0.572** (bar 0.2, chance 0.037) | Pearson **0.678**, Dice160 **0.520** | fwd/rev Pearson 0.058, clean |
| **Negative** — PHerc1203 pocket `win_30118636_qtr`, Studio vs reader-v3 | **FAIL** | 28.3 | **0.083** (bar 0.2) | — (no labels exist) | fwd/rev Pearson **0.644**, texture signature |

The positive case exactly reproduces the w035 control bar (reader-v3
Pearson 0.678235 / Dice160 0.520171). The negative reproduces the recorded
PHerc1203 result: best cross-family Dice192 across the five best-gated
pockets was 0.083, less than half the bar, with the signal present in the
reversed volume — surface texture, not ink.

If the research-tree TIFFs are absent (this folder copied out alone),
`run_demo.py` falls back to clearly labelled **synthetic** maps with the
same signatures so the check still runs anywhere. Synthetic output is
never presented as scroll evidence.

## Score your own claim

```sh
python3 claim_verifier.py claim.tif --second other_family.tif \
    --reverse claim_reverse.tif --out report.json --md report.md

# with ground truth (native-size label mask):
python3 claim_verifier.py claim.tif --second other.tif --gt labels.png

# w035 control geometry (published 2.399 µm map):
python3 claim_verifier.py claim.tif --gt pub_2p399_ds8.jpg --gt-mode w035

# optional legs:
python3 claim_verifier.py claim.tif --second other.tif \
    --surface surface_slice.tif --depth-stack stack.tif   # or .npy / dir
```

Exit code 0 unless the verdict is FAIL. As a library:
`from claim_verifier import verify_claim` — arrays in, report dict out.

## Why this exists

Single-model ink maps lie, in measured ways:

- **Same-family agreement is not evidence.** On PHerc0358, reader-v3 vs
  reader-v4 (siblings) agreed at Dice192 = 0.3201 on one diffuse blob with
  zero cross-family agreement. Rule: only cross-family agreement counts
  toward the 0.2 bar.
- **Shared texture fools every family at once — sub-threshold.** On
  PHerc1203 all four model families correlated at Pearson 0.51–0.76 while
  never agreeing on a stroke (best cross Dice192 0.083). High Pearson with
  low Dice192 is the texture signature, not corroboration.
- **Texture appears in reverse; ink does not.** The 1203 pockets fired in
  the flipped volume at fwd/rev Pearson 0.63–0.77, versus −0.010 for the
  Studio model on the w035 known-ink control.

Each false alarm is caught by at least one leg below; real ink on w035
passes all of them.

## The legs

1. **Cross-family agreement** (weight 35) — Dice192 between the claim and a
   different-family map; bar **≥ 0.2**. A shifted-map null (second map
   rolled ¼ frame) gives the chance Dice192 at these ink fractions; a
   claim within 2× of chance is INCONCLUSIVE even if it clears 0.2.
   w035 positive: 0.572 vs chance 0.037 (15.5× enrichment).
2. **Ground truth** (weight 30, when labels exist) — Pearson / Dice160 /
   Dice192 vs the label map; gate Pearson ≥ 0.35, Dice160 ≥ 0.30;
   compared against the w035 bar (reader-v3: 0.678 / 0.520 / 0.248,
   frac>192 0.0254, Dec 8 R1 re-run).
3. **Reverse null** (weight 20, when supplied) — forward/reverse Pearson
   > 0.5 with reverse frac>192 ≥ ½ forward = texture signature = FAIL.
4. **Ink-fraction sanity** (weight 10) — frac>192 floor 0.005 per claim
   (w035 control models: 0.023–0.035), geometric mean across families.
5. **Periodicity / phase scan** (weight 5) — row/column profile
   autocorrelation + FFT spectral peak. Written lines have structure
   (w035 labels: row autocorr 0.445 @ lag ~500 px; the reader-v3 claim
   scores 0.474 @ 494 px). **Honest caveat:** the 1203 negative also
   scored 0.384 — weave texture is periodic too. This leg supports; it
   never carries a claim, hence the small weight.
6. **Fiber-alignment proxy** (weight **0**) — structure-tensor coherence
   of a supplied surface image inside vs outside the claimed ink. Directly
   tested on w035 and **negative** (best measure Pearson 0.033 vs known
   ink), so it is reported for the record and given no weight. Without
   `--surface` it is `NOT_RUN`, never guessed.
7. **Depth profile** (weight **0**) — per-layer correlation of the claim
   with a depth stack, peak layer, concentration. Ink lives at one depth;
   no validated bar exists yet, so record-only.

## Verdict rules

- **FAIL** — cross-family Dice192 < 0.2, or GT gate failed, or reverse-null
  texture signature, or claim frac>192 below the 0.005 floor.
- **INCONCLUSIVE** — no second-family map and no ground truth (a lone model
  cannot pass, by design), GT-only without the cross-family bar, or a
  Dice192 within 2× of chance.
- **PASS** — cross-family bar cleared beyond chance, ink floor met, and
  every supplied leg passes. PASS means *"survives every cheap
  falsification leg"*, not *"letters proven"* — letterforms still need
  human reading.

Trust score is a weighted sum over the legs that ran (weights above,
renormalised, printed in every report). It ranks claims; the rules decide.

## Inputs, outputs, provenance

- Inputs: TIFF/PNG/JPG/NPY prediction maps, 0–255 (float [0,1] and uint16
  are rescaled; RGB collapses to luminance). All maps must share one shape;
  mismatches fail loudly rather than silently resampling (GT `--gt-mode
  mask` is the one documented exception, and it is reported).
- Every report carries input SHA-256s, the bars used, per-leg numbers, and
  the verdict reasons — an evidence pack, not just a score.
- Light by design: one map at a time, FFT/tensor legs on a ≤512 px
  downsample, no GPU, no torch. The full demo (1280² + 2160² cases) runs
  in ~10 s on a shared 1.5-core box under `nice`.

## Limitations, stated plainly

- The w035 "ground truth" is the published 2.399 µm model ink map
  downsampled ×8, not hand annotation; and it is a single 1280×1280 crop —
  one control invites overfitting criticism. A second labelled control is
  the top item on the roadmap.
- Cross-family Dice192 ≥ 0.2 is necessary, not sufficient: two families can
  in principle share a bias. That is why the reverse null and chance null
  exist, and why PASS still requires reading letterforms.
- Fiber and depth legs are unvalidated (weight 0) — included so claims
  accumulate comparable numbers until a bar can be set honestly.
- This tool scores prediction maps; it does not run inference. Producing a
  map still needs a model + surface volume pipeline.

## Tests

```sh
python3 tests/test_smoke.py    # 8 tests, synthetic data, ~4 s
```

Covers metric correctness, PASS/FAIL/INCONCLUSIVE paths, shape-mismatch
failure, fiber/depth legs, the CLI round-trip, and the synthetic demo.
Captured output: `evidence/smoke-test-output.txt`.

## Files

- `claim_verifier.py` — the tool (CLI + library, ~700 lines, numpy/Pillow)
- `run_demo.py` — one-click positive-vs-negative demo → evidence pack
- `tests/test_smoke.py` — smoke tests
- `evidence/` — demo evidence pack (JSON + Markdown) and captured outputs
- `requirements.txt`, `LICENSE` (MIT, Treyvon Pattillo)
