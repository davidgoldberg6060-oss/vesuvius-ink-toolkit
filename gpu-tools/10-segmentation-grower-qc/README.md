# Segmentation Grower + QC — GPU tool

MIT (c) Treyvon Pattillo. Local package; publish only on King's exact yes.

**Prize target:** Grand Prize path + Progress
**Distinct logic:** Step-limited region growing on the surface-depth map (cannot leak across a sheet jump) + jump-frontier QC flags before ink spend; torch anisotropic 3D U-Net, sheet + jump heads.
**Data contract:** Manifest .npy crop (D,H,W) + sheet/depth label.
**Smoke baseline:** grow by absolute depth tolerance (principle-level baseline, not a rival's weights).

## Synthetic smoke result (CPU, 2026-12-21)
`RESULT ours_Dice=0.9936 baseline_Dice=0.8148 ours_leak_px=0 baseline_leak_px=1280 jump_flags_on_fault=64/64 qc=REVIEW`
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
