# Tutorial — 5-minute demo (paste into README under "Start here")

## Try it in 5 minutes (CPU only, no GPU, no torch)

```sh
git clone https://github.com/davidgoldberg6060-oss/vesuvius-ink-toolkit
cd vesuvius-ink-toolkit
pip install numpy scipy Pillow

# 1) Letter Hunter on synthetic demo maps (~1 min)
cd letter-hunter/examples && python3 make_synthetic_demo.py && cd ..
python3 letter_hunter.py --map-a examples/demo_map_a.png \
  --map-b examples/demo_map_b.png --label synthetic-demo --top-n 3
# Expect: agreed letter-like windows rank 0.99/0.98/0.97;
# the single-family noise blob ranks last (~0.03). That gap is the point:
# cross-family agreement separates letters from texture.

# 2) Claim Verifier demo (~1 min)
cd ../claim-verifier && python3 run_demo.py && python3 tests/test_smoke.py
# Expect: known-ink case PASS (trust 98.8), texture case FAIL (28.3), 8 tests OK.

# 3) Scroll Triage + Negative Registry (stdlib only, seconds)
cd .. && python3 scroll-triage/triage_ranker.py
python3 negative-registry/validate_registry.py   # VALID, 52 entries
```

## Run it on your own maps (the real test)

1. Produce two ink-probability maps of the **same segment** from **different
   model families** (same-family agreement never counts — see VALIDATION.md).
2. `python3 letter-hunter/letter_hunter.py --map-a A.png --map-b B.png --label my-segment --top-n 10`
3. Eyeball the saved top crops. Score ≥0.6 alone is **not** proof of letters.
4. Report what you saw — good or bad — via the **Result report** issue
   template. Negative results count; they stop the next person re-spending GPU.

## Honest limits
Agreement carries the score by design; one known negative blob scores 0.64;
synthetic demos prove shape separation, not real-scroll letters. Full numbers
and failure modes: `letter-hunter/VALIDATION.md`.
