# Scroll Triage Ranker

Transparent triage of Herculaneum scrolls for First Letters / unwrapping
effort, from **public metadata only** — no CT downloads, no mesh work, no
ink claims. Part of the December 2026 Progress Prize suite. Author: Treyvon Pattillo. License: MIT (see `LICENSE`).

## Run

```sh
python3 triage_ranker.py                      # bundled scrolls.csv -> ranking.md + ranking.csv
python3 triage_ranker.py --input mine.json    # CSV or JSON input
python3 triage_ranker.py --weights '{"coverage": 0.6, "resolution": 0.1}'
```

Requirements: Python 3.9+, standard library only (`requirements.txt` is
intentionally empty of dependencies).

## Method

Each scroll gets component scores in [0, 1], combined with documented
weights, **renormalized over the components that are known** for that
scroll. Missing data is marked `unknown` and never invented;
`completeness` reports the fraction of total weight backed by known
inputs (coverage is further discounted for unknown sub-proxies).

| Component | Weight | Definition |
|---|---:|---|
| resolution | 0.25 | `min_voxel_um / voxel_um` over the dataset (finer scan scores higher) |
| coverage | 0.35 | Mean of known sub-proxies: m7 whole-scroll sheet exists (1/0); `log1p(published_segments)/log1p(max)`; `log1p(ATLAS area cm²)/log1p(max)` if known; `log(grid extent area)/log(max)` if known |
| sheet_separation | 0.15 | `sheet_separation_proxy` column (0–1) if supplied; otherwise the weak binary proxy "an m7 whole-scroll sheet could be traced" |
| not_yet_won | 0.25 | eligible = 1, ink_found = 0.25, won/read = 0 |

Scrolls already won/read/ink-found (PHerc0211, PHerc0343, PHerc0306B,
PHerc0846A/B, PHerc1447, PHerc1667) are scored but listed separately as
flagged/excluded; the headline ranking is 16 First-Letters-eligible
volumes from scrollprize.org/prizes (fetched 2026-12-14).

## Ranking (bundled data, default weights)

Full table with per-component scores: `ranking.md` / `ranking.csv`
(regenerated on every run). Snapshot:

| Rank | Scroll | Score | Completeness |
|---:|---|---:|---:|
| 1 | PHerc0800 | 0.958 | 0.91 |
| 2 | PHerc1203 | 0.882 | 1.00 |
| 3 | PHerc0175A | 0.879 | 0.91 |
| 4 | PHerc0813 | 0.876 | 1.00 |
| 5 | PHerc0175B | 0.873 | 0.91 |
| 6 | PHerc1218 | 0.869 | 0.91 |
| 7 | PHerc0483B | 0.865 | 0.91 |
| 8 | PHerc0191 | 0.851 | 0.91 |
| 9 | PHerc0358 | 0.849 | 0.91 |
| 10 | PHerc0257 | 0.848 | 0.91 |
| 11 | PHerc1545 | 0.847 | 0.91 |
| 12 | PHerc0268 | 0.378 | 0.66 |
| 13–16 | PHerc0125, PHerc0483A, PHerc0490A, PHerc0490B | 0.333 | 0.57 |

Reading: PHerc0800 leads because it is the only eligible scroll with
published segments (6) plus an 8.64 µm scan and an m7 sheet. PHerc0813/1203 rank high on known ATLAS traced area. The bottom
five have no m7 sheet and (except 0268) no sourced voxel size or ATLAS
counts in the fetched tables — their low scores are mostly *absence of
public tooling/coverage*, not evidence the papyrus is unreadable.

## Data sources (per-row URLs in `scrolls.csv`)

- Eligibility + volume ids: https://scrollprize.org/prizes (17 First
  Letters volumes; 13 Grand Prize volumes; fetched 2026-12-14).
- Voxel size, m7 sheet existence, grid extent:
  https://huggingface.co/datasets/broekzak/herculex_sheets (14 m7 sheets;
  7 scrolls listed as having no m7 sheet yet).
- Published segment counts/areas:
  https://huggingface.co/datasets/SharpMeow/vesuvius-segment-atlas
  (2026-12-14 build; 17 scrolls with segments — eligible scrolls absent
  from its per-scroll table are recorded as 0 published segments).
- ATLAS-15k patch counts/areas for PHerc0813/0268/1203, sourced from
  https://huggingface.co/datasets/Qualzz20/ATLAS-15k .
- Won status: local catalog + https://scrollprize.substack.com/p/first-letters-emerge-from-pherc-211
  and https://scrollprize.substack.com/p/50k-first-letters-prize-awarded-for .

## Caveats — read before acting on the ranking

- **Proxies, not measurements.** Nothing here measures ink, sheet
  separation in the CT, or text presence. The sheet-separation component
  is a binary tooling proxy unless the user supplies a real metric in
  `sheet_separation_proxy`.
- **Known-coverage bias.** ATLAS area is sourced for only a few scrolls;
  those scrolls get a coverage sub-proxy others lack (renormalization
  keeps the scale comparable, and completeness flags it, but a scroll
  with unknown ATLAS area is not a scroll with zero ATLAS area).
- **Grid extent ≠ papyrus area.** HerculeX grid extents include empty
  grid; used only as a log size/opportunity proxy.
- **Resolution range is narrow.** Sourced eligible scans are 8.64 or
  9.362 µm; the resolution component therefore separates scrolls by at
  most ~8%. Finer scans of the same scroll may exist but are not the
  prize-eligible volumes ranked here.
- **Unknowns:** voxel size for PHerc0125/0268/0483A/0490A/0490B (and
  several flagged scrolls); ATLAS counts for most eligible scrolls;
  physical scroll dimensions for all rows (grid extent is the only size
  proxy sourced). Filling these from the data browser / ATLAS-15k table
  is the obvious next step — the ranker accepts them as CSV/JSON columns
  with no code change.
- Scores move with weights: `--weights` exists so any reader can test
  sensitivity (e.g. coverage-heavy weights keep PHerc0800 first and swap
  PHerc0813/PHerc0175A).
