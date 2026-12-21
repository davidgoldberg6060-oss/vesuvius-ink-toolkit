# Blank-Penalty Trainer — GPU tool

MIT (c) Treyvon Pattillo. Local package; publish only on King's exact yes.

**Prize target:** 3D Ink + First Letters
**Distinct logic:** The loss is the tool: blank-context penalty + hard-blank mining + calibration sweep picking the smallest penalty weight meeting a blank-FP budget at matched recall. Torch U-Net with bottleneck blank head.
**Data contract:** Manifest .npy slab (D,H,W) + ink label (H,W), optional blank_path.
**Smoke baseline:** plain BCE, same model/features (principle-level baseline, not a rival's weights).

## Synthetic smoke result (CPU, 2026-12-21)
`RESULT calibrated_w_blank=0.3 val_blankFP=0.1817 ours_blankFP@80rec=0.1817 baseline_BCE_blankFP@80rec=0.2617 ours_AUC=0.9721 baseline_AUC=0.9730`
Synthetic data designed so the baseline's known failure mode is present. This proves the
mechanism separates on synthetic data only — **not real-scroll performance, no SOTA /
better-than claim** until held-out public-control numbers exist.

## Rules compliance
- Reserved highest-z third of 8-9um Grand Prize volumes: **never trained on in any form** (supervised/self-supervised/distillation/pseudo-label/manual). `common.read_manifest` + `common.check_row` gate every manifest row in `train_kaggle.py`; unknown Z or ATLAS-forbidden = rejected (verified: overlap row raises).
- Same weights/settings every scroll; no per-scroll tuning.
- Teachers/inits only if provenance proves no reserved-region training; same-family agreement never counts as cross-family.
- Free GPU only (Kaggle/Colab). Principles only, no copied code. MIT Treyvon Pattillo.
- Local only: publish/submit only on King's exact yes.

## Run
CPU smoke: `python3 smoke_test.py` (imports this tool's own reference logic from `model.py`)
Manifest check without training: `python3 train_kaggle.py --manifest manifest.csv --dry-run`
Kaggle GPU: upload folder as dataset -> New Notebook -> GPU T4 -> `kaggle_notebook.ipynb` -> run all.
Fill `manifest.csv` (scroll,volume_z,z0,z1,path,label_path[,tool columns]) with public
reserved-safe rows first. Checkpoint saved every epoch (session-limit safe).
Note: torch training paths are syntax-checked and dry-run-verified here; they have NOT yet
been run on a GPU or real manifest in this environment (no torch installed locally).
