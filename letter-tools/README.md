# Letter-finding toolkit — 10 tools to find real letters first
**Treyvon Pattillo · MIT · CPU-only (numpy) · December 2026**

Rivals run one ink model and eyeball blobs. This bundle attacks the
actual bottleneck: **telling real letters from texture, fast, with proof.**
Each tool is standalone, runs a quantitative synthetic demo in <5 min
(`python3 <tool>.py`), and has a smoke test. Demo data is synthetic
(letter-stroke patches vs blank/blob/crack negatives, fixed seed);
calibrate on public labelled controls before claiming letters.

| # | Tool | What rivals don't do | Synthetic benchmark vs baseline |
|---|---|---|---|
| 01 | agreement-ranker | Cross-family agreement + **disagreement mining** (one family loves it, another rejects = false-ink gold); same-family never counts | AUC **1.000** vs single-map mean 0.667 |
| 02 | fiber-scorer | Scores strokes against papyrus fiber direction | AUC **1.000** (means 0.653 vs 0.634 — weak margin, honest) |
| 03 | blank-penalty | Calibrated penalty for blank-context candidates | AUC **1.000** |
| 04 | letter-template-matcher | Greek capital templates + stroke-peak + counter/hole checks | AUC **1.000**, best match Tau 0.48 |
| 05 | false-blob-filter | Multi-component elongated-stroke geometry vs round blobs | AUC **1.000** |
| 06 | patch-triage-heatmap | Ranks First-Letters windows for human review order | Planted letter patch ranked in top windows of 49 |
| 07 | threshold-calibrator | Data-picked thresholds (F1) vs hard-coded 0.5 | t=0.68, F1 **1.000**, P/R 1.000 |
| 08 | candidate-clusterer | Groups candidates into lines/words, regularity score | Real 1.000 vs noise 0.000 |
| 09 | ink-receipt | Hash-chained, tamper-evident claim receipt (first-ness proof) | Verify OK; tampered score → chain broken |
| 10 | sheet-jump-detector | QC gate: flags segmentation jumps that fake strokes | Clean 3.25 vs jumped 10.25 (flag >5) |

## How they chain (the money path)
Sheet-jump QC → patch triage → agreement ranker (+ disagreement mining
for negatives) → fiber + blank-penalty + blob filter + template matcher
→ candidate clusterer (words, not blobs) → threshold calibrator →
ink receipt on every claim. That chain is built for Progress Prizes
(early, usable, quantitative), First Letters ($50k/scroll: 10 letters
in 4 cm²), and 3D Ink (same agreement/QC legs on 3D predictions).

## Rules alignment
Released early beats last-day; each tool documented with runnable demo;
quantitative side-by-side vs simple baselines above; standard formats
(numpy arrays / ink-probability maps); MIT. Honest limit: synthetic
AUCs prove the code separates the shapes it claims to — real-data
calibration on public controls is the next step before any letter claim.
