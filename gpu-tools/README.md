# GPU Ink Tools — 10 distinct tools

MIT (c) Treyvon Pattillo. Kaggle-ready GPU companions to the CPU vesuvius-ink-toolkit.
Local only until King approves publish. Private scroll work is not mentioned or used here.

Each tool has its OWN architecture head, loss, gating and CPU reference logic
(verified: all 10 `model.py`, all 10 `train_kaggle.py`, all 10 `smoke_test.py` hash distinct;
each smoke imports its tool's reference logic). Shared code is only `common/`:
the reserved-region guard (`check_row`/`read_manifest`) and small numeric helpers.

| Dir | Tool | Prize | Distinct logic (short) |
|---|---|---|---|
| 01-3d-ink-detector | 3D Ink Detector | $150k 3D Ink (Jan 10 2027) + First Letters | Volumetric thinness gate: ink is thin in z, thick fiber/mineral brightness is not |
| 02-2d-ink-finetuner | 2D Ink Fine-Tuner | First Letters $50k/scroll + Progress | Per-tile depth sweep over a 2 |
| 03-surface-predictor | Surface Predictor | Grand Prize path + Progress | Saturating sheet evidence (cap) + continuity DP tracking, so a brighter neighbouring sheet cannot steal the track |
| 04-fiber-predictor | Fiber Predictor | Progress + segmentation quality | Structure-tensor orientation field (angle mod pi + coherence) |
| 05-depth-autofocus | Depth Autofocus | First Letters + Progress | Label-free focus score = high-frequency stroke energy x text-line regularity |
| 06-letter-detector | Letter Detector | First Letters + Progress | Stroke-template matching with background/counter penalty (ink on strokes minus ink off strokes) + word-row regularity |
| 07-blank-penalty-trainer | Blank-Penalty Trainer | 3D Ink + First Letters | The loss is the tool: blank-context penalty + hard-blank mining + calibration sweep picking the smallest penalty weight meeting a blank-FP budget at matched recall |
| 08-ensemble-distiller | Ensemble Distiller | 3D Ink + Progress | Family-collapse before averaging (duplicated checkpoints of one family = one opinion) + agreement-weighted distillation into a compact depthwise-separable student |
| 09-pseudo-labeler | Pseudo-Labeler | Progress + First Letters | Acceptance gating: pseudo-labels only where two different families agree confidently, outside the known-negative registry, in tiles passing a Dice gate |
| 10-segmentation-grower-qc | Segmentation Grower + QC | Grand Prize path + Progress | Step-limited region growing on the surface-depth map (cannot leak across a sheet jump) + jump-frontier QC flags before ink spend |

Rules: reserved highest-z third excluded from all training (common guard, tested in every
smoke + dry-run); same model all scrolls; free GPU only; principles only, no copied code.
Benchmarks: `BENCHMARKS.md` — per-tool synthetic result vs its principle baseline.
**Synthetic only so far: no better-than / SOTA claim without real-scroll proof.**
Kaggle run: see `KAGGLE-RERUN.md`. Real training loop in `common/training.py`
(synthetic reserved-safe fallback via `common/synthetic.py`, public manifest via
`common/make_manifest.py`, best checkpoint + metrics JSON). Dec 21 fix verified
locally CPU: all 10 tools train 1+ epochs synthetic and save checkpoint+metrics.
