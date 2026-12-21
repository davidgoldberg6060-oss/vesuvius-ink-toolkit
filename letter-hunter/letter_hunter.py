#!/usr/bin/env python3
"""Letter Hunter: rank sliding windows over ink-probability maps by how much
they look like real writing.

Score components (each 0..1, fixed saturating scales -- never normalised
per-dataset, so scores are comparable across scrolls):
  1. agreement   cross-family agreement density + Dice between two model
                 families (single-map mode: ink density, flagged as such)
  2. letterform  connected components of the agreed-ink binary whose size,
                 aspect and stroke width are in the plausible letter range
  3. regularity  row/column projection-profile autocorrelation at plausible
                 line pitch (text lines repeat; blobs do not)
  4. fiber proxy structure-tensor orientation coherence of the agreed map.
                 This is a PROXY only: true fiber alignment needs the fiber
                 orientation field from the surface volume, which ink maps
                 do not carry. Coherent stroke orientation is what writing
                 shows and diffuse texture response usually does not.

Scale handling: letter height median 835 um. At 9.362 um/px a letter is
~89 px tall and a 4 cm^2 First-Letters window (2 cm side) is ~2136 px.
Pass --um-per-px for your render; all letter-range tests scale from it.
Default window is 512 px (demo scale, ~0.23 cm^2 at 9.362 um/px) because
control/pocket maps are 1280-2268 px; use --window-px 2136 for full
4 cm^2 windows on large segment maps. If a map is smaller than the window,
the whole map becomes one window (documented in the output metadata).

Light CPU only: numpy + scipy + Pillow. No inference is run.
"""
import argparse, csv, json, math, os, sys
import numpy as np
from PIL import Image
from scipy import ndimage

LETTER_UM = 835.0  # median letter height


def load_map(path):
    a = np.asarray(Image.open(path)).astype(np.float32)
    if a.ndim == 3:
        a = a[..., 0]
    if a.max() > 255.0:  # 16-bit etc -> rescale to 0..255
        a = a / a.max() * 255.0
    return a


def sat(x, full):
    """Saturating 0..1 score: reaches 1.0 at x == full."""
    return float(min(1.0, max(0.0, x / full))) if full > 0 else 0.0


def component_stats(binary, letter_px):
    """Letterform plausibility of a binary ink mask."""
    # light opening breaks 1-px noise bridges that merge letters into blobs
    opened = ndimage.binary_opening(binary, structure=np.ones((3, 3), bool))
    lab, n = ndimage.label(opened)
    total = int(opened.sum())
    if n == 0 or total == 0:
        return dict(n_components=0, n_plausible=0, plausible_area_frac=0.0,
                    median_stroke_px=0.0, score=0.0)
    objs = ndimage.find_objects(lab)
    sizes = ndimage.sum(opened, lab, range(1, n + 1))
    # stroke width proxy: 2 * median distance-transform value inside ink
    dt = ndimage.distance_transform_edt(opened)
    stroke = 2.0 * float(np.median(dt[opened])) if total else 0.0
    plaus_area, plaus_n = 0.0, 0
    for i, sl in enumerate(objs):
        h = sl[0].stop - sl[0].start
        w = sl[1].stop - sl[1].start
        area = sizes[i]
        if (0.25 * letter_px <= h <= 1.8 * letter_px
                and 0.08 * letter_px <= w <= 1.8 * letter_px
                and area >= 0.02 * letter_px ** 2
                and area <= 1.2 * letter_px ** 2
                and 0.15 <= w / max(h, 1) <= 4.0):
            plaus_area += area
            plaus_n += 1
    frac = plaus_area / total
    stroke_ok = 1.0 if 0.03 * letter_px <= stroke <= 0.40 * letter_px else 0.4
    # need both: most ink in letter-sized components AND enough of them
    score = frac * sat(plaus_n, 12) * stroke_ok
    return dict(n_components=int(n), n_plausible=int(plaus_n),
                plausible_area_frac=round(float(frac), 4),
                median_stroke_px=round(stroke, 2), score=round(float(score), 4))


def projection_regularity(binary, letter_px):
    """Autocorrelation peak of row (and column) ink profile at line pitch
    1.2x-3.0x letter height. Text lines are periodic; blobs are not."""
    best = 0.0
    lo, hi = int(1.2 * letter_px), int(3.0 * letter_px)
    for prof in (binary.sum(axis=1).astype(float), binary.sum(axis=0).astype(float)):
        if prof.sum() < 50 or len(prof) <= hi + 2:
            continue
        p = prof - prof.mean()
        denom = float((p * p).sum())
        if denom == 0:
            continue
        ac = np.correlate(p, p, mode="full")[len(p) - 1:] / denom
        best = max(best, float(ac[lo:hi + 1].max()))
    return round(max(0.0, best), 4)


def orientation_coherence(gray):
    """Fiber-alignment proxy: structure-tensor coherence (0..1).
    High when gradients share a dominant orientation (strokes), low for
    isotropic cloud. NOT a substitute for the true fiber field."""
    gy, gx = np.gradient(gray)
    # downsample 2x for speed on large windows
    gx, gy = gx[::2, ::2], gy[::2, ::2]
    jxx = ndimage.uniform_filter(gx * gx, 9)
    jyy = ndimage.uniform_filter(gy * gy, 9)
    jxy = ndimage.uniform_filter(gx * gy, 9)
    num = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2)
    den = jxx + jyy + 1e-6
    coh = num / den
    w = den  # weight by gradient energy so flat background doesn't count
    return round(float((coh * w).sum() / max(w.sum(), 1e-9)), 4)


def percentile_stretch(a, lo=60.0, hi=99.0):
    """Percentile stretch before thresholding (Discord practitioner intel
    Dec 2026: reader-v3 median-p99.5 or p60-p99; reader-v4 p60-75-p99).
    Faint strokes live below a hard 0.5 threshold — stretching the
    p60..p99 band to full range keeps them. Render raw/near-lossless:
    compressed volumes hurt detection."""
    plo, phi = np.percentile(a, [lo, hi])
    if phi <= plo:
        return a.copy()
    return np.clip((a - plo) * 255.0 / (phi - plo), 0, 255).astype(np.float32)


def ensemble_map(a, b, mode="geomean"):
    """Combine two family maps (0..255).
    geomean: sqrt(a*b) (original). product: a*b/255 (306B rule: both must
    agree, stricter). zscore: per-map z-normalise, average, rescale to
    0..255 around 128+40z (846A ensemble). min: pixelwise minimum."""
    if mode == "geomean":
        return np.sqrt(a * b)
    if mode == "product":
        return a * b / 255.0
    if mode == "min":
        return np.minimum(a, b)
    if mode == "zscore":
        def z(x):
            return (x - x.mean()) / (x.std() + 1e-6)
        return np.clip(128.0 + 40.0 * 0.5 * (z(a) + z(b)), 0, 255)
    raise ValueError(f"unknown ensemble mode {mode!r}")


def score_window(a, b, letter_px, thr=160, ensemble="geomean"):
    """a: primary ink map window; b: second family or None."""
    if b is not None:
        A, B = a > thr, b > thr
        agreed = A & B
        dice = 2.0 * agreed.sum() / max(1, A.sum() + B.sum())
        agreed_frac = float(agreed.mean())
        # 5% agreed density / Dice 0.5 = strong (w035 control level)
        agreement = 0.5 * sat(agreed_frac, 0.04) + 0.5 * sat(dice, 0.5)
        geo = ensemble_map(a, b, ensemble)
        # product/zscore live on different scales: threshold the ensemble
        # at the equivalent operating point (thr^2/255 for product;
        # 128+40z with z of thr-ish response ~ thr for zscore is too hot,
        # use 192). Binary is only for letterform/regularity legs.
        eth = {"geomean": thr, "min": thr,
               "product": thr * thr / 255.0, "zscore": 192}[ensemble]
        binary = geo > eth
    else:
        dice, agreed_frac = None, float((a > thr).mean())
        agreement = sat(agreed_frac, 0.04)  # density only; weaker evidence
        geo = a
        binary = a > thr
    comp = component_stats(binary, letter_px)
    reg = projection_regularity(binary, letter_px)
    coh = orientation_coherence(geo)
    total = (0.45 * agreement + 0.30 * comp["score"]
             + 0.15 * sat(reg, 0.35) + 0.10 * sat(coh, 0.6))
    return dict(score=round(float(total), 4),
                agreement=round(float(agreement), 4),
                dice160=(round(float(dice), 4) if dice is not None else None),
                agreed_frac=round(agreed_frac, 5),
                letterform=comp["score"], n_plausible=comp["n_plausible"],
                n_components=comp["n_components"],
                plausible_area_frac=comp["plausible_area_frac"],
                median_stroke_px=comp["median_stroke_px"],
                regularity=reg, orientation_coherence=coh)


def _window_starts(length, win, stride, phase=0):
    """Window starts for one axis; phase 1 offsets the grid by stride//2
    (second tile phase, 343 inksweep recipe) so letters split by a tile
    boundary in phase 0 sit inside a window in phase 1."""
    off = (stride // 2) if phase else 0
    starts = list(range(off, max(length - win, 0) + 1, stride))
    if not starts or starts[0] != 0 and phase == 0:
        starts = [0] + [s for s in starts if s != 0]
    if starts[-1] != length - win:
        starts.append(length - win)
    return sorted(set(starts))


def hunt(map_a, map_b, um_per_px=9.362, window_px=512, stride_px=256,
         thr=160, label="map", ensemble="geomean", tile_phases=1,
         stretch=None):
    """stretch: None or (lo_pct, hi_pct) percentile stretch applied to
    both maps before scoring (e.g. (60, 99) reader-v3, (70, 99) v4).
    With stretch, use a soft threshold (~128) — no hard 0.5 cut."""
    a = load_map(map_a) if isinstance(map_a, str) else map_a
    b = (load_map(map_b) if isinstance(map_b, str) else map_b) \
        if map_b is not None else None
    if stretch:
        a = percentile_stretch(a, *stretch)
        if b is not None:
            b = percentile_stretch(b, *stretch)
    if b is not None:
        h, w = min(a.shape[0], b.shape[0]), min(a.shape[1], b.shape[1])
        a, b = a[:h, :w], b[:h, :w]
    H, W = a.shape
    win = min(window_px, H, W)
    letter_px = LETTER_UM / um_per_px
    rows = []
    for phase in range(max(1, tile_phases)):
        ys = _window_starts(H, win, stride_px, phase)
        xs = _window_starts(W, win, stride_px, phase)
        for y in ys:
            for x in xs:
                s = score_window(
                    a[y:y + win, x:x + win],
                    b[y:y + win, x:x + win] if b is not None else None,
                    letter_px, thr, ensemble)
                s.update(label=label, y=int(y), x=int(x), window_px=int(win),
                         tile_phase=int(phase), ensemble=ensemble,
                         area_cm2=round((win * um_per_px / 1e4) ** 2, 3))
                rows.append(s)
    rows.sort(key=lambda r: -r["score"])
    for i, r in enumerate(rows):
        r["rank"] = i + 1
    meta = dict(label=label, map_a=map_a, map_b=map_b, shape=[int(H), int(W)],
                um_per_px=um_per_px, letter_px=round(letter_px, 1),
                window_px=int(win), requested_window_px=window_px,
                stride_px=stride_px, threshold=thr, ensemble=ensemble,
                tile_phases=tile_phases,
                single_map_mode=b is None,
                note=("window clipped to map size" if win < window_px else ""))
    return rows, meta, a, b


def letter_geometry_score(a, b, letter_px, thr=160, ensemble="geomean"):
    """Autofocus objective for one depth/orientation: letterform +
    regularity of the agreed binary. Real ink at the right depth forms
    letter-sized components in periodic lines; off-depth/texture does not.
    Shuffle null: same pixels spatially shuffled destroys geometry while
    keeping ink fraction — score must beat its own shuffle."""
    geo = ensemble_map(a, b, ensemble) if b is not None else a
    eth = {"geomean": thr, "min": thr, "product": thr * thr / 255.0,
           "zscore": 192}[ensemble] if b is not None else thr
    binary = geo > eth
    comp = component_stats(binary, letter_px)
    reg = projection_regularity(binary, letter_px)
    return comp["score"] + sat(reg, 0.35), comp, reg


def autofocus(configs, um_per_px=9.362, thr=160, ensemble="geomean",
              seed=0):
    """Pick depth/orientation by letter geometry (Stichos idea).
    configs: list of dicts {name, a, b} arrays (b may be None).
    Returns ranked list with geometry score and shuffle-null ratio."""
    letter_px = LETTER_UM / um_per_px
    rng = np.random.default_rng(seed)
    out = []
    for c in configs:
        a, b = c["a"], c.get("b")
        score, comp, reg = letter_geometry_score(a, b, letter_px, thr,
                                                 ensemble)
        # shuffle null on the ensemble map
        geo = ensemble_map(a, b, ensemble) if b is not None else a
        flat = geo.ravel().copy(); rng.shuffle(flat)
        shuf = flat.reshape(geo.shape)
        s_score, _, _ = letter_geometry_score(shuf, None, letter_px, thr)
        out.append(dict(name=c["name"],
                        zflip_warning=("Z-flip hurt 9um detection in "
                                       "practitioner reports — prefer "
                                       "native orientation unless geometry "
                                       "score clearly wins"
                                       if any(k in c["name"].lower() for k in
                                              ("flip", "mirror", "reverse"))
                                       else None),
                        geometry_score=round(score, 4),
                        shuffle_score=round(s_score, 4),
                        ratio_over_shuffle=(round(score / s_score, 3)
                                            if s_score > 0 else None),
                        letterform=comp["score"], regularity=reg,
                        n_plausible=comp["n_plausible"]))
    out.sort(key=lambda r: -r["geometry_score"])
    return out


def hunt_sweep(configs, um_per_px=9.362, window_px=512, stride_px=256,
               thr=160, label="map", ensemble="geomean", tile_phases=2):
    """Depth/orientation sweep (343 inksweep recipe): score every window
    under every config (depth -15..+15, both orientations, 2 tile phases),
    keep the best config per window position. configs: [{name,a,b}].
    Returns (rows, autofocus_ranking). Best-of-many inflates negatives
    too — validate the pooled AUC, don't trust raw score alone."""
    per_pos = {}
    for c in configs:
        rows, meta, a, b = hunt(c["a"], c.get("b"), um_per_px, window_px,
                                stride_px, thr, label, ensemble, tile_phases)
        for r in rows:
            key = (r["y"], r["x"])
            if key not in per_pos or r["score"] > per_pos[key]["score"]:
                r = dict(r, config=c["name"])
                per_pos[key] = r
    rows = sorted(per_pos.values(), key=lambda r: -r["score"])
    for i, r in enumerate(rows):
        r["rank"] = i + 1
    return rows, autofocus(configs, um_per_px, thr, ensemble)


def segment_qc(a, b=None, um_per_px=9.362, thr=160):
    """Segment quality gate before ink scoring (846B/343 lesson: oblique
    or multi-sheet slabs produce speckle that mimics ink).
    Checks on the agreed/single binary: ink fraction sanity, speckle
    (share of ink in tiny <0.02 letter^2 components), component-size
    spread, orientation coherence. Verdict PASS/WARN/REJECT with reasons.
    Thresholds are starting points from w035 vs known-negative maps —
    see VALIDATION.md; recalibrate per scroll texture."""
    letter_px = LETTER_UM / um_per_px
    geo = ensemble_map(a, b, "geomean") if b is not None else a
    binary = geo > thr
    frac = float(binary.mean())
    opened = ndimage.binary_opening(binary, structure=np.ones((3, 3), bool))
    lab, n = ndimage.label(opened)
    total = int(opened.sum())
    if n and total:
        sizes = ndimage.sum(opened, lab, range(1, n + 1))
        tiny = float(sizes[sizes < 0.02 * letter_px ** 2].sum() / total)
        huge = float(sizes[sizes > 4.0 * letter_px ** 2].sum() / total)
    else:
        tiny = huge = 0.0
    coh = orientation_coherence(geo)
    reasons, verdict = [], "PASS"
    if frac < 0.001:
        verdict = "REJECT"; reasons.append(f"ink frac {frac:.4f} ~empty slab")
    if frac > 0.25:
        verdict = "REJECT"; reasons.append(f"ink frac {frac:.3f} flooded slab")
    if tiny > 0.60:
        verdict = "REJECT" if verdict == "PASS" else verdict
        reasons.append(f"speckle: {tiny:.2f} of ink in tiny components")
    elif tiny > 0.35:
        verdict = "WARN" if verdict == "PASS" else verdict
        reasons.append(f"speckle elevated: {tiny:.2f}")
    if huge > 0.70:
        verdict = "WARN" if verdict == "PASS" else verdict
        reasons.append(f"{huge:.2f} of ink in huge blobs (multi-sheet?)")
    if not reasons:
        reasons.append("no slab pathology detected")
    return dict(verdict=verdict, ink_frac=round(frac, 5),
                speckle_frac=round(tiny, 4), huge_blob_frac=round(huge, 4),
                n_components=int(n), orientation_coherence=coh,
                reasons=reasons)


def save_crops(rows, a, b, outdir, top_n, label):
    os.makedirs(outdir, exist_ok=True)
    paths = []
    for r in rows[:top_n]:
        y, x, win = r["y"], r["x"], r["window_px"]
        crop = (np.sqrt(a[y:y+win, x:x+win] * b[y:y+win, x:x+win])
                if b is not None else a[y:y+win, x:x+win])
        p = os.path.join(outdir, f"{label}_rank{r['rank']:02d}_y{y}_x{x}.png")
        Image.fromarray(np.clip(crop, 0, 255).astype(np.uint8)).save(p)
        paths.append(p)
    return paths


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--map-a", required=True, help="primary ink TIFF/PNG")
    ap.add_argument("--map-b", help="second model-family ink map (same segment)")
    ap.add_argument("--label", default="map")
    ap.add_argument("--um-per-px", type=float, default=9.362)
    ap.add_argument("--window-px", type=int, default=512,
                    help="2136 = 4 cm^2 at 9.362 um/px; 512 = demo scale")
    ap.add_argument("--stride-px", type=int, default=256)
    ap.add_argument("--threshold", type=int, default=160)
    ap.add_argument("--top-n", type=int, default=10)
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--ensemble", default="geomean",
                    choices=("geomean", "product", "zscore", "min"))
    ap.add_argument("--tile-phases", type=int, default=1,
                    help="2 = second offset tile grid (343 recipe)")
    ap.add_argument("--qc", action="store_true",
                    help="run segment QC gate first and print verdict")
    args = ap.parse_args(argv)
    if args.qc:
        print("segment QC:", json.dumps(segment_qc(
            load_map(args.map_a),
            load_map(args.map_b) if args.map_b else None,
            args.um_per_px, args.threshold), indent=2))
    rows, meta, a, b = hunt(args.map_a, args.map_b, args.um_per_px,
                            args.window_px, args.stride_px, args.threshold,
                            args.label, args.ensemble, args.tile_phases)
    os.makedirs(args.outdir, exist_ok=True)
    with open(os.path.join(args.outdir, f"{args.label}_windows.json"), "w") as f:
        json.dump(dict(meta=meta, windows=rows), f, indent=2)
    if rows:
        with open(os.path.join(args.outdir, f"{args.label}_windows.csv"), "w", newline="") as f:
            wtr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wtr.writeheader(); wtr.writerows(rows)
    crops = save_crops(rows, a, b, os.path.join(args.outdir, "crops"),
                       args.top_n, args.label)
    print(json.dumps(meta, indent=2))
    for r in rows[:args.top_n]:
        print(f"rank {r['rank']:3d} y={r['y']:5d} x={r['x']:5d} "
              f"score={r['score']:.4f} agreement={r['agreement']:.3f} "
              f"letterform={r['letterform']:.3f} regularity={r['regularity']:.3f}")
    print("crops:", *crops, sep="\n  ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
