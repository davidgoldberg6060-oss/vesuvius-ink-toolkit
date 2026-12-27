#!/usr/bin/env python3
"""Claim Verifier — is this ink map letters, or texture noise?

Scores a Vesuvius ink-detection claim (one prediction TIFF, ideally plus a
second model family's prediction of the same surface) against every cheap,
CPU-only falsification leg we have, and returns a transparent trust score
with a PASS / FAIL / INCONCLUSIVE verdict and the reasons for it.

Why this exists
---------------
Single-model ink maps lie. On PHerc0358, same-family siblings agreed at
Dice192 = 0.3201 on a diffuse blob with zero cross-family agreement. On
PHerc1203, four model families all responded to the same surface texture
(sub-threshold Pearson 0.51-0.76) while never agreeing on a single stroke
(best cross-family Dice192 = 0.083, bar = 0.2), and the signal appeared in
the reversed volume too (forward/reverse Pearson 0.63-0.77, vs -0.010 on
the w035 known-ink control). Every one of those false alarms is caught by
at least one leg below; real ink on w035 passes all of them.

Legs (each reported separately; no leg is hidden inside the score)
------------------------------------------------------------------
1. Cross-family agreement (the acceptance bar): Dice192 between the claim
   and a second, *different-family* model's map of the same surface.
   Bar: >= 0.2. Same-family agreement never counts (Dec 8 rule).
   A shifted-map null (second map rolled by 1/4 frame) estimates the
   Dice192 expected by chance at these ink fractions.
2. Ground truth (when available): Pearson, Dice160, Dice192 vs the label
   map, compared with the w035 control bar (reader-v3, Dec 8 R1 re-run:
   Pearson 0.678, Dice160 0.520, Dice192 0.248, frac>192 0.0254).
   Gate: Pearson >= 0.35 and Dice160 >= 0.30.
3. Reverse null (when a reversed-volume prediction is supplied): real ink
   must not appear when the volume is flipped. Forward/reverse Pearson
   > 0.5 with reverse frac>192 >= half the forward fraction is the
   texture-response signature and fails the claim.
4. Ink-fraction sanity: frac>192 of each map and their geometric mean.
   Gate floor 0.005 (w035 control models: 0.023-0.035).
5. Periodicity / phase scan: row- and column-profile autocorrelation and
   FFT spectral peaks of the claim map. Written text has line structure
   (w035 labels: row-profile autocorrelation 0.445 at lag ~500 px on the
   1280x1280 control crop); diffuse texture usually does not. Descriptive
   leg, small weight — it can support, never carry, a claim.
6. Fiber-alignment proxy (only with --surface): structure-tensor
   coherence of the surface image inside vs outside the claimed ink mask.
   HONEST STATUS: on w035 this signal was tested directly and was
   NEGATIVE (best measure Pearson 0.033 vs known ink; see
   fiber-orientation/fiber-w035-results.json in the research tree).
   It is therefore reported for the record with weight 0 in the trust
   score. Without a surface image the leg is NOT_RUN, never guessed.
7. Depth profile (only with --depth-stack): correlation of the claim with
   each depth slice, peak layer, and concentration of |correlation|
   across layers. Ink lives at one depth; texture response smears.

Verdict rules (applied in order, all reasons listed)
----------------------------------------------------
FAIL         cross-family Dice192 < 0.2, or GT gate failed, or the
             reverse-null texture signature is present, or ink fraction
             below the 0.005 floor on the claim map.
INCONCLUSIVE no second-family map AND no ground truth (a single model
             cannot pass, by design), or cross-family Dice192 clears 0.2
             but is within 2x of the shifted-map chance level.
PASS         cross-family Dice192 >= 0.2 (and > 2x chance), ink-fraction
             floor met, and every supplied leg (GT, reverse) passes.
             PASS means "survives every cheap falsification leg", not
             "letters proven" — letterforms still need human reading.

Trust score: 0-100, weighted sum over the legs that ran (weights are in
WEIGHTS below and printed in every report). It ranks claims; the verdict
rules above decide.

Dependencies: numpy + Pillow. tifffile is used if installed (multi-page /
16-bit TIFFs), otherwise Pillow. No GPU, no torch. One map at a time;
FFT/tensor legs run on a <=512 px downsample to stay light.

Usage
-----
  python3 claim_verifier.py claim.tif --second other_family.tif \
      --reverse claim_reverse.tif --out report.json --md report.md
  python3 claim_verifier.py claim.tif --second other.tif \
      --gt pub_2p399_ds8.jpg --gt-mode w035     # w035 control geometry
  python3 claim_verifier.py claim.tif --gt labels.png --gt-mode mask
"""
import argparse
import hashlib
import json
import math
import os
import sys
from datetime import datetime, timezone

import numpy as np

try:
    import tifffile

    def _read_tiff(path):
        return tifffile.imread(path)
except ImportError:  # Pillow fallback
    tifffile = None

    def _read_tiff(path):
        from PIL import Image
        with Image.open(path) as im:
            frames = []
            try:
                while True:
                    frames.append(np.array(im))
                    im.seek(im.tell() + 1)
            except EOFError:
                pass
        return frames[0] if len(frames) == 1 else np.stack(frames)


# --- Fixed bars. Change only with a recorded decision + new validation. ---
BAR = {
    "cross_dice192_min": 0.2,        # cross-family acceptance bar
    "frac_gt192_min": 0.005,         # ink-fraction floor (control gate)
    "gt_pearson_min": 0.35,          # control gate
    "gt_dice160_min": 0.30,          # control gate
    "reverse_pearson_max": 0.5,      # above this (+ rev frac) = texture
    "chance_multiple_min": 2.0,      # cross Dice must beat 2x shifted null
}
# w035 known-ink control bar: reader-v3, Dec 8 R1 re-run (koine-r1).
# Full precision as reproduced locally by compare_w035.py / audit 2026-12-14.
W035_BAR = {
    "model": "reader-v3",
    "pearson": 0.678235,
    "dice160": 0.520171,
    "dice192": 0.248,
    "frac_gt192": 0.0254,
    "reverse_dice160": 0.011,
    "source": "all-scrolls/control-tests/koine-r1 (Dec 8 R1), "
              "reproduced exactly by compare_w035.py",
}
WEIGHTS = {  # trust-score weights; renormalised over legs that ran
    "cross_family": 35,
    "ground_truth": 30,
    "reverse_null": 20,
    "ink_fraction": 10,
    "periodicity": 5,
    "fiber_proxy": 0,   # measured negative on w035 — record only
    "depth_profile": 0,  # no validated bar yet — record only
    "ensemble": 0,       # product/zscore: descriptive until validated
    "bleed_through": 0,  # no adjacent-wrap ground truth yet — record only
    "segment_qc": 0,     # gate reported, not scored, until calibrated
}
W035_GT_BOX = (965, 1107, 1590, 1731)  # JPG crop for the 1280x1280 control

# Model-family registry (2026-12-25): cross-family agreement is the
# acceptance bar, so family identity must be declared and checked, not
# trusted. Argus V3 is a reader-v3 fine-tune average -- Argus + reader-v3
# is SAME family and must never count as cross-family agreement. ink9um
# seeds share one architecture. Unknown names form their own family only
# when declared; undeclared models cannot produce a PASS.
# Calibrated thresholds are (160-equivalent, 192-equivalent): Argus was
# recalibrated 2026-12-15 to >205/>234 where reader-v3 uses >160/>192.
MODEL_FAMILY_PREFIXES = (
    ("argus", "reader"),
    ("reader", "reader"),
    ("ink9um", "ink9um"),
    ("ink_9um", "ink9um"),
    ("ink-9um", "ink9um"),
)
MODEL_THRESHOLDS = {"argus": (205, 234)}  # prefix -> (thr160eq, thr192eq)
DEFAULT_THRESHOLDS = (160, 192)


def model_family(name):
    """Family of a declared model name, or None if undeclared/empty."""
    if not name:
        return None
    n = str(name).strip().lower()
    for prefix, family in MODEL_FAMILY_PREFIXES:
        if n.startswith(prefix):
            return family
    return n


def model_thresholds(name):
    """(160-equivalent, 192-equivalent) thresholds for a model name."""
    if name:
        n = str(name).strip().lower()
        for prefix, thr in MODEL_THRESHOLDS.items():
            if n.startswith(prefix):
                return thr
    return DEFAULT_THRESHOLDS


# ------------------------------------------------------------------ io ---
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_map(path):
    """Load a 2-D prediction map as float32 in 0..255.

    Accepts .tif/.tiff/.png/.jpg/.npy. Float maps in [0,1] are scaled by
    255; uint16 by 1/257. Multi-page TIFFs return the stack (caller
    decides); RGB collapses to luminance.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        arr = np.load(path)
    elif ext in (".tif", ".tiff"):
        arr = _read_tiff(path)
    else:
        from PIL import Image
        with Image.open(path) as im:
            arr = np.array(im)
    return normalise(arr)


def normalise(arr):
    arr = np.asarray(arr)
    if arr.ndim == 3 and arr.shape[-1] in (3, 4) and arr.shape[0] > 4:
        arr = arr[..., :3].astype(np.float32) @ np.array(
            [0.299, 0.587, 0.114], dtype=np.float32)
    if np.issubdtype(arr.dtype, np.floating):
        arr = arr.astype(np.float32)
        if arr.size and float(np.nanmax(arr)) <= 1.0:
            arr = arr * 255.0
    elif arr.dtype == np.uint16:
        arr = arr.astype(np.float32) / 257.0
    else:
        arr = arr.astype(np.float32)
    return np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)


def load_gt(path, mode, shape):
    """Ground-truth map aligned to `shape`, float32 0..255.

    mode 'w035': published 2.399um map JPG, cropped to W035_GT_BOX and
    BILINEAR-resized to the prediction shape (exact control geometry).
    mode 'mask': native-size label map; must already match `shape`
    (resized with NEAREST only if it does not, and that is reported).
    """
    from PIL import Image
    note = None
    if mode == "w035":
        with Image.open(path) as im:
            gt = im.convert("L").crop(W035_GT_BOX).resize(
                (shape[1], shape[0]), Image.BILINEAR)
        return np.array(gt).astype(np.float32), "w035 crop/resize geometry"
    arr = load_map(path)
    if arr.ndim != 2:
        arr = arr[0]
    if arr.shape != tuple(shape):
        with Image.fromarray(arr.astype(np.uint8)) as im:
            arr = np.array(im.resize((shape[1], shape[0]),
                                     Image.NEAREST)).astype(np.float32)
        note = "GT resized NEAREST to prediction shape (size mismatch)"
    return arr, note


# -------------------------------------------------------------- metrics ---
def dice(a_mask, b_mask):
    a = np.asarray(a_mask, dtype=bool)
    b = np.asarray(b_mask, dtype=bool)
    denom = int(a.sum()) + int(b.sum())
    if denom == 0:
        return 0.0
    return float(2.0 * int(np.logical_and(a, b).sum()) / denom)


def pearson(a, b):
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    x = x - x.mean()
    y = y - y.mean()
    denom = math.sqrt(float((x * x).sum() * (y * y).sum()))
    return float((x * y).sum() / denom) if denom > 0 else 0.0


def map_stats(arr):
    return {
        "shape": [int(arr.shape[0]), int(arr.shape[1])],
        "mean": float(arr.mean()),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(arr.max()),
        "frac_gt160": float(np.mean(arr > 160)),
        "frac_gt192": float(np.mean(arr > 192)),
    }


def downsample(arr, max_side=512):
    """Block-mean downsample so the longest side is <= max_side."""
    h, w = arr.shape
    f = max(1, int(math.ceil(max(h, w) / max_side)))
    if f == 1:
        return arr.astype(np.float32), 1
    hh, ww = (h // f) * f, (w // f) * f
    small = arr[:hh, :ww].reshape(hh // f, f, ww // f, f).mean(axis=(1, 3))
    return small.astype(np.float32), f


# ----------------------------------------------------------------- legs ---
def leg_cross_family(claim, second, claim_model=None, second_model=None):
    thr_a = model_thresholds(claim_model)
    thr_b = model_thresholds(second_model)
    a192, b192 = claim > thr_a[1], second > thr_b[1]
    d192 = dice(a192, b192)
    # Shifted-map chance null: roll the second mask by 1/4 frame both axes.
    shifted = np.roll(b192, (claim.shape[0] // 4, claim.shape[1] // 4),
                      axis=(0, 1))
    chance = dice(a192, shifted)
    fa, fb = float(np.mean(a192)), float(np.mean(b192))
    fam_a, fam_b = model_family(claim_model), model_family(second_model)
    declared = fam_a is not None and fam_b is not None
    same_family = declared and fam_a == fam_b
    leg = {
        "status": "SAME_FAMILY_NOT_COUNTED" if same_family else "RUN",
        "claim_model": claim_model, "second_model": second_model,
        "claim_family": fam_a, "second_family": fam_b,
        "family_verified": bool(declared and not same_family),
        "claim_thresholds_160eq_192eq": list(thr_a),
        "second_thresholds_160eq_192eq": list(thr_b),
        "dice192": d192,
        "dice160": dice(claim > thr_a[0], second > thr_b[0]),
        "pearson": pearson(claim, second),
        "chance_dice192_shifted_null": chance,
        "enrichment_over_chance": (d192 / chance) if chance > 0 else None,
        "geomean_frac_gt192": math.sqrt(fa * fb),
        "bar_dice192": BAR["cross_dice192_min"],
        "pass": bool(not same_family and declared
                     and d192 >= BAR["cross_dice192_min"]),
    }
    if same_family:
        leg["reason"] = (f"same model family ({fam_a}): {claim_model} + "
                         f"{second_model} agreement never counts as "
                         "cross-family (Argus is a reader-v3 fine-tune)")
    elif not declared:
        leg["reason"] = ("model families undeclared: declare claim_model "
                         "and second_model; undeclared agreement cannot PASS")
    return leg


def leg_ground_truth(claim, gt):
    gt_mask = gt > 128
    p = pearson(claim, gt)
    d160 = dice(gt_mask, claim > 160)
    return {
        "status": "RUN",
        "pearson": p,
        "dice160": d160,
        "dice192": dice(gt_mask, claim > 192),
        "gt_frac_gt128": float(np.mean(gt_mask)),
        "gate": {"pearson_min": BAR["gt_pearson_min"],
                 "dice160_min": BAR["gt_dice160_min"]},
        "pass": bool(p >= BAR["gt_pearson_min"]
                     and d160 >= BAR["gt_dice160_min"]),
        "vs_w035_bar": {
            "bar": W035_BAR,
            "pearson_delta": p - W035_BAR["pearson"],
            "dice160_delta": d160 - W035_BAR["dice160"],
            "beats_bar": bool(p > W035_BAR["pearson"] + 0.001
                              or d160 > W035_BAR["dice160"] + 0.001),
        },
    }


def leg_reverse_null(claim, reverse):
    p = pearson(claim, reverse)
    f_fwd = float(np.mean(claim > 192))
    f_rev = float(np.mean(reverse > 192))
    texture = bool(p > BAR["reverse_pearson_max"]
                   and f_rev >= 0.5 * f_fwd and f_fwd > 0)
    return {
        "status": "RUN",
        "fwd_rev_pearson": p,
        "fwd_rev_dice192": dice(claim > 192, reverse > 192),
        "frac_gt192_fwd": f_fwd,
        "frac_gt192_rev": f_rev,
        "texture_signature": texture,
        "pass": not texture,
        "note": "w035 control reverse Pearson ~ -0.01..0.01; PHerc1203 "
                "texture pockets 0.63-0.77",
    }


def _profile_autocorr(profile, min_lag, max_lag):
    x = profile.astype(np.float64)
    x = x - x.mean()
    denom = float((x * x).sum())
    if denom == 0 or max_lag <= min_lag:
        return None, None
    best, best_lag = -2.0, None
    for lag in range(min_lag, max_lag + 1):
        v = float((x[:-lag] * x[lag:]).sum() / denom)
        if v > best:
            best, best_lag = v, lag
    return best, best_lag


def leg_periodicity(claim):
    """Line-structure scan: profile autocorrelation + FFT spectral peak."""
    small, f = downsample(claim, 512)
    h, w = claim.shape
    # Line pitch search: 8%..60% of frame height (w035 labels peak ~39%).
    lo, hi = max(4, int(0.08 * h)), int(0.60 * h)
    row_best, row_lag = _profile_autocorr(claim.mean(axis=1), lo, hi)
    lo_c, hi_c = max(4, int(0.08 * w)), int(0.60 * w)
    col_best, col_lag = _profile_autocorr(claim.mean(axis=0), lo_c, hi_c)
    # FFT peak (excluding DC and the lowest 2 cycles/frame, i.e. vignetting)
    spec = np.abs(np.fft.rfft2(small - small.mean()))
    spec[:3, :3] = 0.0
    peak = float(spec.max())
    median = float(np.median(spec[spec > 0])) if np.any(spec > 0) else 0.0
    fy, fx = np.unravel_index(int(np.argmax(spec)), spec.shape)
    period_y = (small.shape[0] / fy * f) if fy > 0 else None
    return {
        "status": "RUN",
        "row_profile_max_autocorr": row_best,
        "row_lag_px": row_lag,
        "col_profile_max_autocorr": col_best,
        "col_lag_px": col_lag,
        "fft_peak_to_median": (peak / median) if median > 0 else None,
        "fft_dominant_row_period_px": period_y,
        "reference": "w035 known-ink labels: row autocorr 0.445 @ lag "
                     "~500px (1280px frame)",
        "note": "descriptive leg; supports, never carries, a claim",
    }


def _box_blur(a, r=2):
    """Separable box blur via cumulative sums (no scipy)."""
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (r, r)
        p = np.pad(a, pad, mode="edge")
        c = np.cumsum(p, axis=axis, dtype=np.float64)
        c = np.pad(c, [(1, 0) if axis == 0 else (0, 0),
                       (1, 0) if axis == 1 else (0, 0)])
        n = a.shape[axis]
        hi = [slice(None), slice(None)]
        lo = [slice(None), slice(None)]
        hi[axis] = slice(2 * r + 1, 2 * r + 1 + n)
        lo[axis] = slice(0, n)
        a = ((c[tuple(hi)] - c[tuple(lo)]) / (2 * r + 1)).astype(np.float32)
    return a


def leg_fiber_proxy(claim, surface):
    """Structure-tensor coherence of the surface inside/outside ink mask.

    Weight 0: measured negative on w035 (best Pearson 0.033). Reported so
    future claims accumulate comparable numbers, not as evidence.
    """
    if surface is None:
        return {"status": "NOT_RUN",
                "reason": "no --surface image supplied",
                "honest_status": "proxy only; direct w035 test was "
                                 "negative (best Pearson 0.033 vs known "
                                 "ink); weight 0 in trust score"}
    surf, f = downsample(surface, 512)
    mask_small, _ = downsample((claim > 192).astype(np.float32), 512)
    mask = mask_small > 0.25
    gy, gx = np.gradient(surf)
    jxx = _box_blur(gx * gx)
    jyy = _box_blur(gy * gy)
    jxy = _box_blur(gx * gy)
    trace = jxx + jyy
    disc = np.sqrt(np.maximum((jxx - jyy) ** 2 + 4 * jxy ** 2, 0))
    coherence = np.where(trace > 0, disc / np.maximum(trace, 1e-9), 0.0)
    inside = float(coherence[mask].mean()) if mask.any() else None
    outside = float(coherence[~mask].mean()) if (~mask).any() else None
    return {
        "status": "RUN",
        "downsample_factor": f,
        "coherence_inside_ink": inside,
        "coherence_outside_ink": outside,
        "coherence_delta_inside_minus_outside":
            (inside - outside) if inside is not None and outside is not None
            else None,
        "honest_status": "proxy only; direct w035 test was negative "
                         "(best Pearson 0.033); weight 0 in trust score",
    }


def leg_depth_profile(claim, stack):
    """Correlation of claim with each depth slice + concentration."""
    if stack is None:
        return {"status": "NOT_RUN", "reason": "no --depth-stack supplied"}
    if stack.ndim != 3:
        return {"status": "ERROR",
                "reason": f"depth stack must be (z,y,x), got {stack.shape}"}
    if stack.shape[1:] != claim.shape:
        return {"status": "ERROR",
                "reason": f"depth slice shape {stack.shape[1:]} != claim "
                          f"shape {claim.shape}; align before scoring"}
    corrs = [pearson(claim, stack[z]) for z in range(stack.shape[0])]
    abs_c = np.abs(np.array(corrs))
    total = float(abs_c.sum())
    top3 = float(np.sort(abs_c)[-3:].sum() / total) if total > 0 else None
    return {
        "status": "RUN",
        "n_layers": int(stack.shape[0]),
        "per_layer_pearson": [float(c) for c in corrs],
        "peak_layer": int(np.argmax(abs_c)),
        "peak_abs_pearson": float(abs_c.max()) if len(abs_c) else None,
        "top3_abs_corr_share": top3,
        "note": "ink should concentrate at one depth; no validated bar "
                "yet, weight 0 in trust score",
    }


def leg_ensemble(claim, second):
    """Product-of-models (306B: both must agree) and z-score ensemble
    (846A) agreement statistics. Descriptive, weight 0: the cross-family
    Dice192 bar remains the acceptance criterion; these show whether the
    stricter product rule and the calibration-free z ensemble concur."""
    if second is None:
        return {"status": "NOT_RUN", "reason": "no second-family map"}
    prod = claim * second / 255.0
    def z(x):
        return (x - x.mean()) / (x.std() + 1e-9)
    zens = 0.5 * (z(claim) + z(second))
    return {
        "status": "RUN",
        "product_frac_gt100": float(np.mean(prod > 100)),
        "product_frac_gt144": float(np.mean(prod > 144)),
        "product_dice_vs_claim192": dice(claim > 192, prod > 100),
        "zscore_ens_frac_gt1": float(np.mean(zens > 1.0)),
        "zscore_ens_frac_gt1p5": float(np.mean(zens > 1.5)),
        "note": "product>100 needs both maps hot (~160+ each); "
                "weight 0 until a validated bar exists",
    }


def leg_bleed_through(claim, adjacent):
    """Adjacent-wrap bleed-through check (ScrollFiesta Nov tools isolate
    single sheets for this reason): ink from the neighbouring wrap shows
    through mirrored/shifted. Correlation of claim with the adjacent
    wrap's map, its mirror, and shifted versions. High mirror/shift
    correlation = suspect bleed, not this sheet's ink. Weight 0: no
    adjacent-wrap ground truth in our validation set yet."""
    if adjacent is None:
        return {"status": "NOT_RUN",
                "reason": "no --adjacent wrap map supplied"}
    h, w = claim.shape
    corrs = {
        "direct": pearson(claim, adjacent),
        "mirror_lr": pearson(claim, np.fliplr(adjacent)),
        "mirror_ud": pearson(claim, np.flipud(adjacent)),
        "shift_quarter": pearson(
            claim, np.roll(adjacent, (h // 4, w // 4), axis=(0, 1))),
    }
    worst = max(corrs.values())
    return {
        "status": "RUN",
        "correlations": {k: float(v) for k, v in corrs.items()},
        "max_correlation": float(worst),
        "suspect_bleed": bool(worst > 0.5),
        "note": "suspect threshold 0.5 is a starting point, weight 0 "
                "until validated on a known bleed-through case",
    }


def leg_segment_qc(claim, second):
    """Oblique/multi-sheet slab speckle gate (846B/343 lesson), reported
    not scored. Tiny-component share of agreed ink + ink-fraction sanity.
    No scipy: component labelling via flood fill on a downsample."""
    geo = np.sqrt(claim * second) if second is not None else claim
    frac = float(np.mean(geo > 160))
    small, f = downsample((geo > 160).astype(np.float32), 512)
    mask = small > 0.25
    # BFS labelling (downsampled, light)
    seen = np.zeros_like(mask, bool)
    sizes = []
    H, W = mask.shape
    for sy in range(H):
        for sx in range(W):
            if mask[sy, sx] and not seen[sy, sx]:
                stack, seen[sy, sx], n = [(sy, sx)], True, 0
                while stack:
                    y, x = stack.pop(); n += 1
                    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < H and 0 <= nx < W and \
                                mask[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = True; stack.append((ny, nx))
                sizes.append(n)
    total = sum(sizes)
    tiny = (sum(s for s in sizes if s <= 2) / total) if total else 0.0
    verdict = "PASS"
    if frac < 0.001 or frac > 0.25:
        verdict = "REJECT"
    elif tiny > 0.60:
        verdict = "REJECT"
    elif tiny > 0.35:
        verdict = "WARN"
    return {"status": "RUN", "verdict": verdict,
            "ink_frac_gt160": frac, "speckle_frac_downsampled": float(tiny),
            "n_components_downsampled": len(sizes),
            "note": "gate reported, weight 0 until calibrated per texture"}


# ------------------------------------------------------------- verdict ---
def _clamp01(x):
    return max(0.0, min(1.0, x))


def trust_score(legs):
    """Weighted 0-100 over legs that ran; returns (score, breakdown)."""
    parts = {}
    cf = legs.get("cross_family", {})
    if cf.get("status") == "RUN" and cf.get("family_verified"):
        parts["cross_family"] = _clamp01(cf["dice192"] / 0.4)
    gt = legs.get("ground_truth", {})
    if gt.get("status") == "RUN":
        parts["ground_truth"] = _clamp01(
            0.5 * gt["pearson"] / W035_BAR["pearson"]
            + 0.5 * gt["dice160"] / W035_BAR["dice160"])
    rv = legs.get("reverse_null", {})
    if rv.get("status") == "RUN":
        parts["reverse_null"] = _clamp01(
            1.0 - max(0.0, rv["fwd_rev_pearson"]))
    ink = legs.get("ink_fraction", {})
    if ink.get("status") == "RUN":
        f = ink["geomean_frac_gt192"] or ink["claim_frac_gt192"]
        parts["ink_fraction"] = _clamp01(f / W035_BAR["frac_gt192"])
    per = legs.get("periodicity", {})
    if per.get("status") == "RUN" and per["row_profile_max_autocorr"] is not None:
        parts["periodicity"] = _clamp01(per["row_profile_max_autocorr"] / 0.445)
    total_w = sum(WEIGHTS[k] for k in parts)
    if total_w == 0:
        return None, {}
    score = 100.0 * sum(WEIGHTS[k] * v for k, v in parts.items()) / total_w
    breakdown = {k: {"subscore_0_1": round(v, 4), "weight": WEIGHTS[k]}
                 for k, v in parts.items()}
    return round(score, 1), breakdown


def verdict(legs):
    reasons, fails = [], []
    cf = legs.get("cross_family", {})
    gt = legs.get("ground_truth", {})
    rv = legs.get("reverse_null", {})
    ink = legs["ink_fraction"]
    claim_frac = ink.get("claim_frac_calibrated", ink["claim_frac_gt192"])
    if claim_frac < BAR["frac_gt192_min"]:
        fails.append(f"claim calibrated frac {claim_frac:.5f} below "
                     f"floor {BAR['frac_gt192_min']}")
    else:
        reasons.append(f"claim calibrated frac {claim_frac:.4f} "
                       f">= floor {BAR['frac_gt192_min']}")
    if cf.get("status") == "RUN":
        if cf["dice192"] < BAR["cross_dice192_min"]:
            fails.append(f"cross-family Dice192 {cf['dice192']:.4f} < bar "
                         f"{BAR['cross_dice192_min']} (chance level "
                         f"{cf['chance_dice192_shifted_null']:.4f})")
        else:
            reasons.append(f"cross-family Dice192 {cf['dice192']:.4f} "
                           f">= bar {BAR['cross_dice192_min']}")
            if (cf["chance_dice192_shifted_null"] > 0 and cf["dice192"]
                    <= BAR["chance_multiple_min"]
                    * cf["chance_dice192_shifted_null"]):
                return "INCONCLUSIVE", reasons + fails + [
                    "cross-family Dice192 within "
                    f"{BAR['chance_multiple_min']}x of shifted-map chance "
                    f"({cf['chance_dice192_shifted_null']:.4f})"]
    if gt.get("status") == "RUN":
        if gt["pass"]:
            reasons.append(f"GT gate pass (Pearson {gt['pearson']:.3f}, "
                           f"Dice160 {gt['dice160']:.3f})")
        else:
            fails.append(f"GT gate fail (Pearson {gt['pearson']:.3f} vs "
                         f"{BAR['gt_pearson_min']}, Dice160 "
                         f"{gt['dice160']:.3f} vs {BAR['gt_dice160_min']})")
    if rv.get("status") == "RUN":
        if rv["texture_signature"]:
            fails.append(f"reverse-null texture signature: fwd/rev "
                         f"Pearson {rv['fwd_rev_pearson']:.3f}, rev "
                         f"frac>192 {rv['frac_gt192_rev']:.4f} vs fwd "
                         f"{rv['frac_gt192_fwd']:.4f}")
        else:
            reasons.append(f"reverse null clean (fwd/rev Pearson "
                           f"{rv['fwd_rev_pearson']:.3f})")
    if fails:
        return "FAIL", reasons + fails
    if cf.get("status") == "SAME_FAMILY_NOT_COUNTED":
        return "INCONCLUSIVE", reasons + [cf["reason"] +
            "; supply a genuinely different-family second map"]
    if cf.get("status") == "RUN" and not cf.get("family_verified"):
        return "INCONCLUSIVE", reasons + [cf.get("reason",
            "model families undeclared; agreement cannot PASS")]
    if cf.get("status") != "RUN" and gt.get("status") != "RUN":
        return "INCONCLUSIVE", reasons + [
            "single-model claim: no second-family map and no ground "
            "truth — a lone model cannot pass, by design"]
    if cf.get("status") != "RUN":
        return "INCONCLUSIVE", reasons + [
            "ground truth passes but no second-family map: cross-family "
            "bar untested"]
    return "PASS", reasons + [
        "survives every supplied falsification leg; letterforms still "
        "require human reading"]


# ----------------------------------------------------------------- api ---
def verify_claim(claim, second=None, reverse=None, gt=None, surface=None,
                 depth_stack=None, adjacent=None, labels=None,
                 claim_model=None, second_model=None):
    """Score one claim from arrays (float, 0..255). Returns report dict.

    Declare claim_model/second_model (e.g. "reader-v3", "ink9um-s42",
    "argus-v3"): same-family pairs (Argus+reader) never count as
    cross-family agreement, undeclared pairs cannot PASS, and Argus
    maps are thresholded at their calibrated >205/>234.
    """
    claim = normalise(claim)
    if claim.ndim != 2:
        raise ValueError(f"claim must be 2-D, got shape {claim.shape}")
    for name, arr in (("second", second), ("reverse", reverse),
                      ("gt", gt), ("surface", surface),
                      ("adjacent", adjacent)):
        if arr is not None and normalise(arr).shape != claim.shape:
            raise ValueError(f"{name} shape {normalise(arr).shape} != "
                             f"claim shape {claim.shape}")
    legs = {}
    thr_claim = model_thresholds(claim_model)
    legs["ink_fraction"] = {
        "status": "RUN",
        "claim_model": claim_model,
        "claim_threshold_192eq": thr_claim[1],
        "claim_frac_gt192": float(np.mean(claim > 192)),
        "claim_frac_calibrated": float(np.mean(claim > thr_claim[1])),
        "second_frac_gt192": (float(np.mean(normalise(second) > 192))
                              if second is not None else None),
        "geomean_frac_gt192": None,
        "floor": BAR["frac_gt192_min"],
    }
    if second is not None:
        legs["cross_family"] = leg_cross_family(
            claim, normalise(second), claim_model, second_model)
        legs["ink_fraction"]["geomean_frac_gt192"] = \
            legs["cross_family"]["geomean_frac_gt192"]
    else:
        legs["cross_family"] = {"status": "NOT_RUN",
                                "reason": "no second-family map supplied"}
    legs["ground_truth"] = (leg_ground_truth(claim, normalise(gt))
                            if gt is not None else
                            {"status": "NOT_RUN",
                             "reason": "no ground truth supplied"})
    legs["reverse_null"] = (leg_reverse_null(claim, normalise(reverse))
                            if reverse is not None else
                            {"status": "NOT_RUN",
                             "reason": "no reverse-volume map supplied"})
    legs["periodicity"] = leg_periodicity(claim)
    legs["fiber_proxy"] = leg_fiber_proxy(
        claim, normalise(surface) if surface is not None else None)
    legs["depth_profile"] = leg_depth_profile(
        claim, normalise(depth_stack) if depth_stack is not None else None)
    legs["ensemble"] = leg_ensemble(
        claim, normalise(second) if second is not None else None)
    legs["bleed_through"] = leg_bleed_through(
        claim, normalise(adjacent) if adjacent is not None else None)
    legs["segment_qc"] = leg_segment_qc(
        claim, normalise(second) if second is not None else None)
    score, breakdown = trust_score(legs)
    v, reasons = verdict(legs)
    return {
        "tool": "claim-verifier",
        "version": "1.1.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "labels": labels or {},
        "claim_stats": map_stats(claim),
        "bars": BAR,
        "w035_control_bar": W035_BAR,
        "legs": legs,
        "trust_score_0_100": score,
        "trust_score_breakdown": breakdown,
        "verdict": v,
        "reasons": reasons,
    }


def render_md(report):
    legs = report["legs"]
    lines = [f"# Claim Verifier report — {report['verdict']} "
             f"(trust {report['trust_score_0_100']}/100)", ""]
    for k, v in report["labels"].items():
        lines.append(f"- **{k}**: `{v}`")
    lines += ["", "## Reasons", ""]
    lines += [f"- {r}" for r in report["reasons"]]
    lines += ["", "## Legs", "",
              "| leg | status | headline |", "|---|---|---|"]
    cf = legs["cross_family"]
    lines.append(f"| cross-family Dice192 | {cf['status']} | "
                 + (f"{cf['dice192']:.4f} (bar 0.2, chance "
                    f"{cf['chance_dice192_shifted_null']:.4f})"
                    if cf["status"] == "RUN" else cf.get("reason", "")) + " |")
    gt = legs["ground_truth"]
    lines.append(f"| ground truth | {gt['status']} | "
                 + (f"Pearson {gt['pearson']:.3f}, Dice160 {gt['dice160']:.3f} "
                    f"(w035 bar 0.678 / 0.520)"
                    if gt["status"] == "RUN" else gt.get("reason", "")) + " |")
    rv = legs["reverse_null"]
    lines.append(f"| reverse null | {rv['status']} | "
                 + (f"fwd/rev Pearson {rv['fwd_rev_pearson']:.3f}"
                    if rv["status"] == "RUN" else rv.get("reason", "")) + " |")
    ink = legs["ink_fraction"]
    lines.append(f"| ink fraction | RUN | claim frac>192 "
                 f"{ink['claim_frac_gt192']:.4f} (floor 0.005) |")
    per = legs["periodicity"]
    lines.append(f"| periodicity | RUN | row autocorr "
                 f"{per['row_profile_max_autocorr']} @ lag {per['row_lag_px']}px |")
    for name in ("fiber_proxy", "depth_profile", "ensemble",
                 "bleed_through", "segment_qc"):
        leg = legs[name]
        lines.append(f"| {name} | {leg['status']} | "
                     f"{leg.get('reason', leg.get('honest_status', ''))} |")
    lines += ["", f"Generated {report['generated_utc']} by claim-verifier "
              f"{report['version']}. PASS = survives every supplied "
              "falsification leg, not 'letters proven'."]
    return "\n".join(lines) + "\n"


def load_depth_stack(path):
    if os.path.isdir(path):
        files = sorted(f for f in os.listdir(path)
                       if os.path.splitext(f)[1].lower()
                       in (".tif", ".tiff", ".png", ".jpg"))
        if not files:
            raise ValueError(f"no slice images in {path}")
        return np.stack([load_map(os.path.join(path, f)) for f in files])
    arr = load_map(path)
    if arr.ndim == 2:
        raise ValueError("depth stack file is a single 2-D image; supply a "
                         "multi-page TIFF, .npy (z,y,x), or a slice directory")
    return arr


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("claim", help="claim prediction TIFF/PNG/NPY")
    ap.add_argument("--second", help="second-family prediction, same surface")
    ap.add_argument("--claim-model", help="claim model name, e.g. reader-v3 "
                    "(required for PASS; Argus+reader is same family)")
    ap.add_argument("--second-model", help="second model name, e.g. ink9um-s42")
    ap.add_argument("--reverse", help="reversed-volume prediction (null)")
    ap.add_argument("--gt", help="ground-truth ink map")
    ap.add_argument("--gt-mode", choices=("w035", "mask"), default="mask",
                    help="w035 = published-map crop geometry; mask = native")
    ap.add_argument("--surface", help="surface image for fiber proxy")
    ap.add_argument("--depth-stack",
                    help="multi-page TIFF / .npy (z,y,x) / slice directory")
    ap.add_argument("--adjacent",
                    help="adjacent wrap's ink map (bleed-through check)")
    ap.add_argument("--out", help="write JSON report here")
    ap.add_argument("--md", help="write Markdown report here")
    args = ap.parse_args(argv)

    claim = load_map(args.claim)
    if claim.ndim != 2:
        sys.exit(f"claim must be a single 2-D map, got shape {claim.shape}")
    labels = {"claim": args.claim, "claim_sha256": sha256_file(args.claim)}
    kwargs = {"claim_model": args.claim_model,
              "second_model": args.second_model}
    if args.second:
        kwargs["second"] = load_map(args.second)
        labels["second_family"] = args.second
        labels["second_sha256"] = sha256_file(args.second)
    if args.reverse:
        kwargs["reverse"] = load_map(args.reverse)
        labels["reverse"] = args.reverse
    if args.gt:
        gt, note = load_gt(args.gt, args.gt_mode, claim.shape)
        kwargs["gt"] = gt
        labels["ground_truth"] = args.gt
        if note:
            labels["gt_note"] = note
    if args.surface:
        kwargs["surface"] = load_map(args.surface)
        labels["surface"] = args.surface
    if args.depth_stack:
        kwargs["depth_stack"] = load_depth_stack(args.depth_stack)
        labels["depth_stack"] = args.depth_stack
    if args.adjacent:
        kwargs["adjacent"] = load_map(args.adjacent)
        labels["adjacent"] = args.adjacent
    try:
        report = verify_claim(claim, labels=labels, **kwargs)
    except ValueError as e:
        sys.exit(f"error: {e}")
    print(render_md(report))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)
        print(f"JSON report: {args.out}")
    if args.md:
        with open(args.md, "w") as f:
            f.write(render_md(report))
        print(f"Markdown report: {args.md}")
    return 0 if report["verdict"] != "FAIL" else 1


if __name__ == "__main__":
    sys.exit(main())
