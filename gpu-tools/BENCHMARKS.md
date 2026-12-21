# Benchmarks (synthetic, CPU, 2026-12-21)

Each smoke imports its own tool's reference logic from `model.py` and compares against a
principle-level baseline on synthetic data built to contain that baseline's failure mode.
**Synthetic != real scroll. No SOTA / better-than claim.** Torch GPU paths not yet run
(no torch in this environment); manifest guard + dry-run verified for all 10.

- **01-3d-ink-detector** vs single-plane intensity threshold: `RESULT ours_AUC=0.9878 baseline_AUC=0.9413 ours_blankFP=0.0000 baseline_blankFP=0.1542`
- **02-2d-ink-finetuner** vs fixed centre-depth intensity: `RESULT ours_AUC=0.9709 baseline_AUC=0.5610 ours_blankFP=0.0000 baseline_blankFP=0.1799 depth_exact=15/16`
- **03-surface-predictor** vs per-column argmax intensity: `RESULT ours_MAE=0.272 baseline_argmax_MAE=5.743 ours_jump_px=0 baseline_jump_px=696`
- **04-fiber-predictor** vs raw per-pixel gradient angle / gradient magnitude: `RESULT ours_angle_err_deg=6.21 baseline_rawgrad_err_deg=75.22 ours_coherence_AUC=0.8898 baseline_gradmag_AUC=0.3621`
- **05-depth-autofocus** vs max mean intensity / max variance per plane: `RESULT ours_pick=7 baseline_mean_pick=3 baseline_var_pick=3 focus@true=1.720 focus@fiber_plane=0.210`
- **06-letter-detector** vs mean ink mass in patch: `RESULT ours_AUC=0.9851 baseline_meanink_AUC=0.5411 word_regularity_demo=0.75`
- **07-blank-penalty-trainer** vs plain BCE, same model/features: `RESULT calibrated_w_blank=0.3 val_blankFP=0.1817 ours_blankFP@80rec=0.1817 baseline_BCE_blankFP@80rec=0.2617 ours_AUC=0.9721 baseline_AUC=0.9730`
- **08-ensemble-distiller** vs distill plain mean of all teachers: `RESULT ours_AUC=0.8783 baseline_meanteacher_AUC=0.8502 ours_blankFP=0.2894 baseline_blankFP=0.4296`
- **09-pseudo-labeler** vs single-model threshold pseudo-labels: `RESULT ours_precision=0.9972 baseline_precision=0.6164 ours_coverage=0.195 baseline_coverage=0.462 ours_student_AUC=0.9018 baseline_student_AUC=0.7768`
- **10-segmentation-grower-qc** vs grow by absolute depth tolerance: `RESULT ours_Dice=0.9936 baseline_Dice=0.8148 ours_leak_px=0 baseline_leak_px=1280 jump_flags_on_fault=64/64 qc=REVIEW`

Reserved guard: PASS all 10 (below-third accepted, reserved overlap + ATLAS-forbidden rejected).
Known synthetic caveats: 06 templates match the generating letter family (damage/jitter/streak
added, still optimistic); 07 trades a little AUC for blank-FP; 09 trades coverage for precision;
05 tile-shuffle collapse did NOT separate depths in synthetic and is not claimed.
Next proof for every tool: Kaggle GPU train on public reserved-safe manifest, held-out
public-control metric vs the same baseline principle, known-negative FP rate, publish either way.
