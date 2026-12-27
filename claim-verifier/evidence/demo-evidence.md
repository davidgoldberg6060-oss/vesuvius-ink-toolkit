# Claim Verifier demo evidence (real data)

# Claim Verifier report — PASS (trust 98.8/100)

- **case**: `positive_w035_control`
- **description**: `w035 known ink: reader-v3 (Reader family) vs ink9um-s43 (ink9um family), Dec 8 R1 outputs`
- **expected_verdict**: `PASS`
- **claim**: `all-scrolls/control-tests/koine-r1/outputs/reader-v3_koine.tif`
- **claim_sha256**: `ea9b10dce27718c5f3ae0484212b51b45260bd78bcbb96ebdba368433fd9ee12`
- **second**: `all-scrolls/control-tests/koine-r1/outputs/ink9um-s43-s075000_koine.tif`
- **second_sha256**: `41b8ea884c06965c18afe17733e0bce8ad3ed2af9bed608a9b6fed8c23dd87e0`
- **reverse**: `all-scrolls/control-tests/koine-r1/outputs/reader-v3_koine_reverse.tif`
- **reverse_sha256**: `e305a3a1b492077034096e3b87d9eeda248428f8bacd1e8fcbbe16dd3aab06ab`
- **gt**: `control-data/w035/pub_2p399_ds8.jpg`
- **gt_sha256**: `98ec04265178253d9dbcfaa80446622b4d531afe4a4e773c473affffc5ed1cac`
- **gt_note**: `w035 crop/resize geometry`

## Reasons

- claim calibrated frac 0.0254 >= floor 0.005
- cross-family Dice192 0.5717 >= bar 0.2
- GT gate pass (Pearson 0.678, Dice160 0.520)
- reverse null clean (fwd/rev Pearson 0.058)
- survives every supplied falsification leg; letterforms still require human reading

## Legs

| leg | status | headline |
|---|---|---|
| cross-family Dice192 | RUN | 0.5717 (bar 0.2, chance 0.0370) |
| ground truth | RUN | Pearson 0.678, Dice160 0.520 (w035 bar 0.678 / 0.520) |
| reverse null | RUN | fwd/rev Pearson 0.058 |
| ink fraction | RUN | claim frac>192 0.0254 (floor 0.005) |
| periodicity | RUN | row autocorr 0.4744722801708556 @ lag 494px |
| fiber_proxy | NOT_RUN | no --surface image supplied |
| depth_profile | NOT_RUN | no --depth-stack supplied |
| ensemble | RUN |  |
| bleed_through | NOT_RUN | no --adjacent wrap map supplied |
| segment_qc | RUN |  |

Generated 2026-12-27T03:12:05.493941+00:00 by claim-verifier 1.1.0. PASS = survives every supplied falsification leg, not 'letters proven'.

---

# Claim Verifier report — FAIL (trust 28.3/100)

- **case**: `negative_pherc1203_pocket`
- **description**: `PHerc1203 pocket win_30118636_qtr: Studio claim vs reader-v3; known texture-noise negative (best pocket cross Dice192 0.083, bar 0.2)`
- **expected_verdict**: `FAIL`
- **claim**: `gpu-first-run/outputs/live-v3/win_30118636_qtr_studio.tif`
- **claim_sha256**: `ea8943305853ee8449882be3608c47c27eedc546a1976cc66b3f24057cba3ed1`
- **second**: `ink-outputs/win_30118636_qtr_r3.tif`
- **second_sha256**: `c4dfad1256ac07c5dfe1a1e039a291f7173e2c9f2928bc3af33da9f867695c01`
- **reverse**: `gpu-first-run/outputs/live-v3/win_30118636_qtr_studio_reverse.tif`
- **reverse_sha256**: `ded0c087c429c1462c9317710d1ae8585c51f90c9900b30480383856184e13cb`

## Reasons

- claim calibrated frac 0.0136 >= floor 0.005
- cross-family Dice192 0.0826 < bar 0.2 (chance level 0.0000)
- reverse-null texture signature: fwd/rev Pearson 0.644, rev frac>192 0.0146 vs fwd 0.0136

## Legs

| leg | status | headline |
|---|---|---|
| cross-family Dice192 | RUN | 0.0826 (bar 0.2, chance 0.0000) |
| ground truth | NOT_RUN | no ground truth supplied |
| reverse null | RUN | fwd/rev Pearson 0.644 |
| ink fraction | RUN | claim frac>192 0.0136 (floor 0.005) |
| periodicity | RUN | row autocorr 0.3837236927972947 @ lag 181px |
| fiber_proxy | NOT_RUN | no --surface image supplied |
| depth_profile | NOT_RUN | no --depth-stack supplied |
| ensemble | RUN |  |
| bleed_through | NOT_RUN | no --adjacent wrap map supplied |
| segment_qc | RUN |  |

Generated 2026-12-27T03:12:07.728275+00:00 by claim-verifier 1.1.0. PASS = survives every supplied falsification leg, not 'letters proven'.

---
