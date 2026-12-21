# Letter Hunter — validation (2026-12-14)

`python3 validate.py`, existing ink TIFFs only, no inference. Cross-family
pair everywhere: reader (v3, or v4 for PHerc0358) vs ink9um-s42.
Windows 512 px, stride 256, 9.362 µm/px (letter ≈ 89 px). Runtime ~73 s
for 12 maps / 773 windows on this box alongside the mesh.

## Per-dataset best / median window score

| dataset | class | windows | best | median |
|---|---|---|---|---|
| w035-control | positive | 16 | **0.8250** | **0.6305** |
| pherc1203-321811_qbr | negative | 64 | 0.3293 | 0.1000 |
| pherc1203-56743_qbr | negative | 64 | 0.4772 | 0.1000 |
| pherc1203-30118636_qbl | negative | 64 | 0.3101 | 0.0848 |
| pherc1203-30118636_qbr | negative | 64 | 0.5198 | 0.1000 |
| pherc1203-30118636_qtr | negative | 64 | 0.4551 | 0.1000 |
| pherc0358-2155_3092_10319 | negative | 64 | 0.6414 | 0.0773 |
| pherc0358-2358_2561_4423 | negative | 64 | 0.2496 | 0.0727 |
| pherc0358-2549_3955_7370 | negative | 100 | 0.1358 | 0.0685 |
| pherc0358-4001_5452_7369 | negative | 64 | 0.3497 | 0.0743 |
| pherc0358-4683_5621_10320 | negative | 81 | 0.1023 | 0.0729 |
| pherc0358-5114_5317_4423 | negative | 64 | 0.2776 | 0.0778 |

## Pooled ranking (773 windows)

Top 6 windows are all w035-control (0.825, 0.712, 0.702, 0.664, 0.655,
0.648). Best negative is pherc0358-2155_3092_10319 at 0.6414 (rank 7).
6 of 16 w035 windows score above the best of 757 negative windows;
w035 median (0.6305) is ~6–9× every negative median (0.069–0.100).
AUC (P[random w035 window > random negative window]) = **0.9929**.
Verdict: PASS (top-1 positive, AUC > 0.9).

## Honest limits

- **Agreement carries the score.** Whole-map Dice160: w035 0.587 vs
  negatives ≤ 0.081 — that separation does most of the work, as designed
  (cross-family agreement is the acceptance criterion).
- **Letterform is weak on real text**: at threshold 160, w035 letters
  merge into line bands (best window: 5 components, median stroke
  24 px), so `n_plausible` saturates far below the 12-component scale
  and letterform tops out ~0.42 even on the control. It still separates
  (negatives mostly ~0), but it is not yet a strong independent signal.
  A higher component threshold was probed (180/200) and made w035
  worse, so 160 stands.
- **One negative blob window scores 0.64** (PHerc0358 2155… y768 x1024:
  agreement 0.647, letterform 0.417, regularity 0.318) — locally the two
  families genuinely agree there. Letter Hunter ranks it 7th of 773,
  below every top w035 window, but a score ≥ ~0.6 alone is **not** proof
  of letters; crops must be eyeballed (saved under `results/crops/`).
- Negative median floor ~0.07–0.10 comes from the orientation-coherence
  proxy on texture; it does not discriminate by itself.
- Fiber alignment is a structure-tensor proxy, not the true fiber field
  (see README).

Full numbers: `results/validation.json`; per-window demo output:
`results/w035-control_windows.{json,csv}`.

## Improvements validation (2026-12-14 late, validate_improvements.py)

| variant | AUC | best pos | best neg | pos windows > best neg |
|---|---|---|---|---|
| baseline geomean | 0.9929 | 0.825 | 0.6414 | 6/16 |
| product ensemble | 0.9929 | 0.825 | 0.6467 | 6/16 |
| z-score ensemble | **0.9970** | 0.825 | 0.6516 | 5/16 |
| min ensemble | 0.9949 | 0.7999 | 0.6475 | **9/16** |
| tile phases=2 | 0.9920 | 0.825 | 0.6414 | 12/32 |
| product+phases2 | 0.9919 | 0.825 | 0.6467 | 12/32 |

Honest read: z-score/min ensembles improve AUC modestly; product is
neutral for ranking (still the stricter agreement rule for claims).
Tile phase 2 does not raise AUC (more negative windows too) but doubles
positive windows above the best negative — useful for candidate recall,
not proof. Default stays geomean; zscore/min recommended for hunting.

- Segment QC: w035 PASS; 3/11 negatives REJECT as near-empty slabs.
  Speckle fraction did NOT separate (all ≤0.041) — speckle thresholds
  unvalidated, gate is empty/flooded protection only for now.
- Autofocus (SYNTHETIC depth stack from w035): correctly picked
  depth+0 (geometry 1.51, 6.1x shuffle null). Mirrored config scored
  close second (1.44) — letter geometry is near mirror-invariant, so
  autofocus picks depth, NOT polarity. Z-flip warning attached.
- Bleed-through leg (SYNTHETIC mirror): flags mirror (corr 1.0),
  unrelated map clean (0.043). No real bleed case validated; weight 0.
- Ensemble leg: product frac>100 w035 0.067 vs negative 0.0025 —
  separates; still weight 0 pending a bar.
- Percentile stretch (p60-p99 / p50-p99.5, thr 128/160): AUC DROPS to
  0.919-0.936, best negative rises to 0.79-0.86. Per-map normalisation
  destroys cross-map comparability — stretch is for single-map
  visualisation/faint-stroke hunting only, never pooled ranking.
