# Multi-model agreement ranker

Ranks patches by cross-family Dice + product agreement; same-family pairs never count (family tags required).

MIT licensed. Credit: Treyvon Pattillo. CPU-only, numpy only.

## Run (<5 min)
```sh
pip install numpy
python3 agreement_ranker.py          # quantitative synthetic demo
python3 test_smoke.py   # smoke verification
```

Demo data is synthetic (letter-stroke patches vs blank/blob/crack negatives, fixed seed) — no private scroll data. On real pipelines, feed ink-probability maps from your own models; calibrate thresholds on public labelled controls before claiming letters. A high score alone is not proof of letters: require cross-family agreement + eyeball crops.
