#!/usr/bin/env python3
"""Scroll Triage Ranker — transparent readability triage for Herculaneum scrolls.

Reads scroll metadata (CSV or JSON), computes a documented weighted score
from public-metadata proxies only, and writes a ranked Markdown + CSV report.

Score components (each 0..1, weights configurable, renormalized over the
components that are KNOWN for a scroll — missing data is never invented):

  resolution        weight 0.25  min_voxel_um_in_dataset / voxel_um
                                 (finer scan -> higher; unknown if voxel missing)
  coverage          weight 0.35  mean of known sub-proxies, renormalized:
                                   - m7 whole-scroll sheet exists (1/0)
                                   - log1p(published_segments) / log1p(max)
                                   - log1p(atlas_area_cm2) / log1p(max)  [if known]
                                   - log(grid_extent_area_cm2) / log(max) [if known;
                                     grid extent includes empty grid, a size/
                                     opportunity proxy, NOT papyrus area]
  sheet_separation  weight 0.15  sheet_separation_proxy column if supplied
                                 (0..1); otherwise the weak binary proxy
                                 "an m7 whole-scroll sheet could be traced"
                                 (yes=1, no=0, unknown=missing). This is a
                                 proxy for separability, not a measurement.
  not_yet_won       weight 0.25  eligible=1, ink_found=0.25, won/read=0

Scrolls whose First Letters prize is already won (or already read / ink
found) are scored but listed separately as flagged/excluded; the headline
ranking contains only `eligible` scrolls.

`completeness` = fraction of total weight backed by known inputs. A high
score with low completeness means "promising on little evidence", not
"readable". See README.md for caveats.

Stdlib only. No downloads, no network.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

DEFAULT_WEIGHTS = {
    "resolution": 0.25,
    "coverage": 0.35,
    "sheet_separation": 0.15,
    "not_yet_won": 0.25,
}
STATUS_SCORE = {"eligible": 1.0, "ink_found": 0.25, "won": 0.0, "read": 0.0}


def num(value):
    """Parse a float; empty/unknown -> None (never invented)."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip()
    if s == "" or s.lower() in {"unknown", "none", "na", "n/a", "?"}:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def yesno(value):
    if value is None:
        return None
    s = str(value).strip().lower()
    if s in {"yes", "true", "1", "y"}:
        return 1.0
    if s in {"no", "false", "0", "n"}:
        return 0.0
    return None


def load_rows(path: Path):
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        rows = data["scrolls"] if isinstance(data, dict) else data
        return [dict(r) for r in rows]
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def score_rows(rows, weights):
    voxels = [num(r.get("voxel_um")) for r in rows]
    voxels = [v for v in voxels if v]
    min_voxel = min(voxels) if voxels else None
    max_seg = max([num(r.get("published_segments")) or 0 for r in rows] + [0])
    atlas_areas = [num(r.get("atlas_area_cm2")) for r in rows]
    max_atlas = max([a for a in atlas_areas if a] + [0])

    def grid_area(r):
        w, h = num(r.get("grid_extent_w_cm")), num(r.get("grid_extent_h_cm"))
        return w * h if w and h else None

    grid_areas = [grid_area(r) for r in rows]
    max_grid = max([g for g in grid_areas if g] + [0])

    scored = []
    for r in rows:
        comp = {}

        voxel = num(r.get("voxel_um"))
        comp["resolution"] = (min_voxel / voxel) if (voxel and min_voxel) else None

        subs = []
        m7 = yesno(r.get("m7_sheet"))
        if m7 is not None:
            subs.append(m7)
        seg = num(r.get("published_segments"))
        if seg is not None and max_seg > 0:
            subs.append(math.log1p(seg) / math.log1p(max_seg))
        atlas = num(r.get("atlas_area_cm2"))
        if atlas is not None and max_atlas > 0:
            subs.append(math.log1p(atlas) / math.log1p(max_atlas))
        ga = grid_area(r)
        if ga and max_grid > 0:
            subs.append(math.log(ga) / math.log(max_grid))
        comp["coverage"] = sum(subs) / len(subs) if subs else None
        coverage_subs_known = len(subs)

        proxy = num(r.get("sheet_separation_proxy"))
        if proxy is not None:
            comp["sheet_separation"] = min(1.0, max(0.0, proxy))
        else:
            comp["sheet_separation"] = m7  # weak binary proxy, may be None

        status = str(r.get("first_letters_status", "")).strip().lower()
        comp["not_yet_won"] = STATUS_SCORE.get(status)

        known_weight = sum(weights[k] for k, v in comp.items() if v is not None)
        total_weight = sum(weights.values())
        # Completeness also discounts coverage for unknown sub-proxies
        # (4 possible: m7, segments, ATLAS area, grid extent).
        completeness_weight = known_weight
        if comp["coverage"] is not None:
            completeness_weight -= weights["coverage"] * (1 - coverage_subs_known / 4)
        score = (
            sum(weights[k] * v for k, v in comp.items() if v is not None) / known_weight
            if known_weight > 0
            else None
        )
        scored.append(
            {
                **r,
                "status": status or "unknown",
                "score": score,
                "completeness": completeness_weight / total_weight if total_weight else 0.0,
                "coverage_subs_known": coverage_subs_known,
                **{f"score_{k}": v for k, v in comp.items()},
            }
        )
    return scored


def fmt(v, nd=3):
    return "unknown" if v is None else f"{v:.{nd}f}"


def render_md(scored, weights):
    eligible = sorted(
        [r for r in scored if r["status"] == "eligible"],
        key=lambda r: (r["score"] is None, -(r["score"] or 0), r["scroll"]),
    )
    flagged = sorted(
        [r for r in scored if r["status"] != "eligible"],
        key=lambda r: (r["score"] is None, -(r["score"] or 0), r["scroll"]),
    )
    lines = [
        "# Scroll triage ranking",
        "",
        "Generated by `triage_ranker.py` from public metadata only. "
        "Scores are triage proxies, not readability measurements. "
        "`unknown` = not in the sourced inputs, never invented; weights are "
        "renormalized over known components and `completeness` reports how "
        "much of the total weight is backed by known inputs.",
        "",
        "Weights: " + ", ".join(f"{k}={v}" for k, v in weights.items()) + ".",
        "",
        "## Eligible (First Letters not yet won)",
        "",
        "| Rank | Scroll | Score | Completeness | Resolution | Coverage | Sheet-sep proxy | Not-yet-won | Voxel µm | Segments | ATLAS cm² | m7 sheet |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for i, r in enumerate(eligible, 1):
        lines.append(
            f"| {i} | {r['scroll']} | {fmt(r['score'])} | {r['completeness']:.2f} "
            f"| {fmt(r['score_resolution'])} | {fmt(r['score_coverage'])} "
            f"| {fmt(r['score_sheet_separation'])} | {fmt(r['score_not_yet_won'])} "
            f"| {r.get('voxel_um') or 'unknown'} | {r.get('published_segments') or 'unknown'} "
            f"| {r.get('atlas_area_cm2') or 'unknown'} | {r.get('m7_sheet') or 'unknown'} |"
        )
    lines += [
        "",
        "## Flagged / excluded (won, ink found, or read)",
        "",
        "| Scroll | Status | Score | Completeness | Voxel µm | Segments |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in flagged:
        lines.append(
            f"| {r['scroll']} | {r['status']} | {fmt(r['score'])} "
            f"| {r['completeness']:.2f} | {r.get('voxel_um') or 'unknown'} "
            f"| {r.get('published_segments') or 'unknown'} |"
        )
    lines.append("")
    return "\n".join(lines), eligible, flagged


def main(argv=None):
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", default=str(here / "scrolls.csv"),
                    help="CSV or JSON scroll metadata (default: bundled scrolls.csv)")
    ap.add_argument("--out-dir", default=str(here), help="output directory")
    ap.add_argument("--weights", default=None,
                    help='JSON object overriding component weights, e.g. \'{"coverage": 0.5}\'')
    args = ap.parse_args(argv)

    weights = dict(DEFAULT_WEIGHTS)
    if args.weights:
        override = json.loads(args.weights)
        unknown = set(override) - set(weights)
        if unknown:
            ap.error(f"unknown weight keys: {sorted(unknown)}")
        weights.update({k: float(v) for k, v in override.items()})
    if any(v < 0 for v in weights.values()) or sum(weights.values()) <= 0:
        ap.error("weights must be non-negative with positive sum")

    rows = load_rows(Path(args.input))
    if not rows:
        print("no rows in input", file=sys.stderr)
        return 1
    scored = score_rows(rows, weights)
    md, eligible, flagged = render_md(scored, weights)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ranking.md").write_text(md, encoding="utf-8")
    fields = ["rank_eligible", "scroll", "status", "score", "completeness",
              "score_resolution", "score_coverage", "score_sheet_separation",
              "score_not_yet_won", "coverage_subs_known", "voxel_um",
              "published_segments", "segment_area_cm2", "atlas_patches",
              "atlas_area_cm2", "m7_sheet", "grid_extent_w_cm",
              "grid_extent_h_cm", "source_urls", "notes"]
    rank = {id(r): i for i, r in enumerate(eligible, 1)}
    ordered = eligible + flagged
    with (out / "ranking.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in ordered:
            row = {k: ("" if r.get(k) is None else r.get(k, "")) for k in fields}
            row["rank_eligible"] = rank.get(id(r), "")
            for k in ("score", "completeness", "score_resolution", "score_coverage",
                      "score_sheet_separation", "score_not_yet_won"):
                if isinstance(row[k], float):
                    row[k] = round(row[k], 4)
            w.writerow(row)

    print(f"ranked {len(eligible)} eligible, {len(flagged)} flagged -> "
          f"{out / 'ranking.md'}, {out / 'ranking.csv'}")
    for i, r in enumerate(eligible, 1):
        print(f"{i:2d}. {r['scroll']:12s} score={fmt(r['score'])} "
              f"completeness={r['completeness']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
