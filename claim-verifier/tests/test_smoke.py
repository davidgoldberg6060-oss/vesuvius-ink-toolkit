#!/usr/bin/env python3
"""Smoke tests for claim_verifier. Run: python3 tests/test_smoke.py
(or python3 -m unittest discover -s tests). Synthetic data only, CPU-light.
"""
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import claim_verifier as cv  # noqa: E402
import run_demo  # noqa: E402


def ink_map(seed=1, shape=(256, 256)):
    rng = np.random.default_rng(seed)
    ink = np.zeros(shape, dtype=np.float32)
    for row in range(30, shape[0] - 30, 60):
        for _ in range(40):
            y, x = row + rng.integers(0, 24), rng.integers(20, shape[1] - 40)
            ink[y:y + 16, x:x + 6] = 255
    return ink, rng


class TestMetrics(unittest.TestCase):
    def test_dice_and_pearson(self):
        a = np.array([[1, 1], [0, 0]], dtype=bool)
        b = np.array([[1, 0], [1, 0]], dtype=bool)
        self.assertAlmostEqual(cv.dice(a, b), 0.5)
        self.assertEqual(cv.dice(a, a), 1.0)
        self.assertAlmostEqual(cv.pearson(a, a), 1.0)


class TestVerdicts(unittest.TestCase):
    def test_positive_passes(self):
        ink, rng = ink_map()
        claim = np.clip(ink * 0.9 + rng.normal(15, 10, ink.shape), 0, 255)
        second = np.clip(ink * 0.85 + rng.normal(15, 10, ink.shape), 0, 255)
        reverse = np.clip(rng.normal(15, 10, ink.shape), 0, 255)
        r = cv.verify_claim(claim, second=second, reverse=reverse, gt=ink,
                            claim_model="reader-v3", second_model="ink9um-s42")
        self.assertEqual(r["verdict"], "PASS", r["reasons"])
        self.assertGreaterEqual(r["legs"]["cross_family"]["dice192"], 0.2)
        self.assertIsNotNone(r["trust_score_0_100"])

    def test_texture_negative_fails(self):
        rng = np.random.default_rng(7)
        texture = np.clip(np.cumsum(rng.normal(90, 40, (256, 256)), axis=0) % 255,
                          0, 255).astype(np.float32)
        claim = np.clip(texture + rng.normal(0, 10, texture.shape), 0, 255)
        second = np.clip(texture * 0.5 + rng.normal(5, 10, texture.shape), 0, 255)
        reverse = np.clip(texture + rng.normal(0, 10, texture.shape), 0, 255)
        r = cv.verify_claim(claim, second=second, reverse=reverse)
        self.assertEqual(r["verdict"], "FAIL", r["reasons"])

    def test_single_model_inconclusive(self):
        ink, rng = ink_map()
        claim = np.clip(ink + rng.normal(15, 10, ink.shape), 0, 255)
        r = cv.verify_claim(claim)
        self.assertEqual(r["verdict"], "INCONCLUSIVE", r["reasons"])
        self.assertEqual(r["legs"]["fiber_proxy"]["status"], "NOT_RUN")
        self.assertEqual(r["legs"]["depth_profile"]["status"], "NOT_RUN")

    def test_shape_mismatch_raises(self):
        with self.assertRaises(ValueError):
            cv.verify_claim(np.zeros((64, 64)), second=np.zeros((32, 32)))

    def test_depth_and_fiber_legs_run(self):
        ink, rng = ink_map()
        claim = np.clip(ink + rng.normal(15, 10, ink.shape), 0, 255)
        stack = np.stack([rng.normal(50, 10, ink.shape),
                          ink + rng.normal(50, 10, ink.shape),
                          rng.normal(50, 10, ink.shape)]).astype(np.float32)
        r = cv.verify_claim(claim, second=claim.copy(),
                            surface=rng.normal(100, 20, ink.shape),
                            depth_stack=stack)
        self.assertEqual(r["legs"]["depth_profile"]["status"], "RUN")
        self.assertEqual(r["legs"]["depth_profile"]["peak_layer"], 1)
        self.assertEqual(r["legs"]["fiber_proxy"]["status"], "RUN")


class TestFamilyGuard(unittest.TestCase):
    def test_argus_reader_same_family_never_passes(self):
        ink, rng = ink_map()
        claim = np.clip(ink + rng.normal(15, 10, ink.shape), 0, 255)
        r = cv.verify_claim(claim, second=claim.copy(), gt=ink,
                            claim_model="argus-v3", second_model="reader-v3")
        self.assertEqual(r["legs"]["cross_family"]["status"],
                         "SAME_FAMILY_NOT_COUNTED")
        self.assertNotEqual(r["verdict"], "PASS")
        self.assertNotIn("cross_family", r["trust_score_breakdown"])

    def test_undeclared_models_cannot_pass(self):
        ink, rng = ink_map()
        claim = np.clip(ink + rng.normal(15, 10, ink.shape), 0, 255)
        r = cv.verify_claim(claim, second=claim.copy(), gt=ink)
        self.assertEqual(r["verdict"], "INCONCLUSIVE", r["reasons"])
        self.assertFalse(r["legs"]["cross_family"]["family_verified"])

    def test_ink9um_seeds_same_family_and_argus_thresholds(self):
        self.assertEqual(cv.model_family("ink9um-s42"),
                         cv.model_family("ink9um-s43"))
        self.assertEqual(cv.model_thresholds("argus-v3"), (205, 234))
        self.assertEqual(cv.model_thresholds("reader-v3"), (160, 192))
        # Argus map at 210: above reader 192, below Argus 234 -> no ink.
        m = np.full((64, 64), 210.0, dtype=np.float32)
        leg = cv.leg_cross_family(m, m.copy(), "argus-v3", "ink9um-s42")
        self.assertEqual(leg["dice192"], 0.0)


class TestCliAndDemo(unittest.TestCase):
    def test_cli_roundtrip(self):
        from PIL import Image
        ink, rng = ink_map()
        claim = np.clip(ink + rng.normal(15, 10, ink.shape), 0, 255)
        with tempfile.TemporaryDirectory() as d:
            p1, p2 = os.path.join(d, "a.tif"), os.path.join(d, "b.tif")
            Image.fromarray(claim.astype(np.uint8)).save(p1)
            Image.fromarray(claim.astype(np.uint8)).save(p2)
            out = os.path.join(d, "r.json")
            rc = cv.main([p1, "--second", p2, "--out", out])
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.exists(out))

    def test_synthetic_demo(self):
        with tempfile.TemporaryDirectory() as d:
            rc = run_demo.main(["--synthetic", "--out-dir", d])
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.exists(os.path.join(d, "demo-evidence.json")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
