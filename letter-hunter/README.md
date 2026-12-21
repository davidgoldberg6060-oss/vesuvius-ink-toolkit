# Letter Hunter

Ranks sliding windows over ink-probability maps by how much they look like
real writing, so human/model attention goes to the most promising patches
first. Tool 1 of the Vesuvius December suite. Light CPU only
(numpy/scipy/Pillow); it runs **no inference** — it consumes existing ink
TIFFs from two model families.

## Score (0–1, fixed scales, comparable across scrolls)

| component | weight | what it measures |
|---|---|---|
| agreement | 0.45 | cross-family agreed-ink density (both > 160) + Dice160 between the two families. Single-map mode falls back to ink density and is flagged `single_map_mode` — weaker evidence. |
| letterform | 0.30 | connected components of the geometric-mean agreed binary (3×3 opening) with bbox height/width/area/aspect in the plausible letter range and plausible median stroke width (distance transform). |
| regularity | 0.15 | row/column projection-profile autocorrelation peak at line pitch 1.2–3.0× letter height. Text lines repeat; blobs don't. |
| fiber proxy | 0.10 | structure-tensor orientation coherence of the agreed map. **Proxy only** — true fiber alignment needs the fiber orientation field from the surface volume, which ink maps don't carry. |

Sub-scores use fixed saturating scales (e.g. agreement saturates at 4%
agreed density / Dice 0.5, the w035-control level), never per-dataset
normalisation, so a score means the same thing on every scroll.

## Scale handling

Median letter height 835 µm. At 9.362 µm/px a letter is ~89 px and a
4 cm² First-Letters window (2 cm side) is ~2136 px. Pass `--um-per-px`
for your render — every letter-range test scales from it. Default window
is 512 px (~0.23 cm² at 9.362 µm/px, demo scale for 1280–2268 px
control/pocket maps); use `--window-px 2136` for full 4 cm² windows on
large segment maps. If a map is smaller than the window, the whole map
becomes one window and the metadata says so.

## Usage

```bash
pip install -r requirements.txt
# 2-minute synthetic demo (not scroll evidence):
cd examples && python3 make_synthetic_demo.py && cd ..
python3 letter_hunter.py --map-a examples/demo_map_a.png --map-b examples/demo_map_b.png --label synthetic-demo --top-n 3
# your real maps:
python3 letter_hunter.py \
  --map-a reader-v3_koine.tif --map-b ink9um-s42_koine.tif \
  --label w035-control --um-per-px 9.362 --window-px 512 --top-n 10
python3 validate.py   # w035 positive vs PHerc1203/PHerc0358 negatives
```

Outputs: `results/<label>_windows.json` + `.csv` (ranked windows with all
sub-scores) and `results/crops/<label>_rankNN_yY_xX.png` geometric-mean
crops for the top N.

## Validation

See `VALIDATION.md`: pooled over 773 windows, the top 6 are all w035
control, AUC 0.993 vs the negative pockets/segments. Known limits are
stated there honestly (letterform components merge into line bands;
one PHerc0358 blob window scores 0.64 on locally high agreement).

## License

MIT — see `LICENSE` (Treyvon Pattillo).
