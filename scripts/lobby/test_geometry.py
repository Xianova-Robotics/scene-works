"""Regression checks for projection, registration and fixed-camera selection."""

import unittest

import cv2
import numpy as np
from geometry import C, R, camera, f, fit_inverse_depth, pp
from prepare import check_camera, reproject


class GeometryTests(unittest.TestCase):
    def test_nearest_sample_wins_even_if_far_sample_is_later(self):
        h, w = 3, 4
        image = np.arange(h * w * 3, dtype=np.uint8).reshape(h, w, 3)
        rays = camera(w, h)
        xyz = rays.copy() * 4
        for x, depth in [(0, 2.0), (1, 6.0), (2, 2.03)]:
            xyz[1, x] = rays[1, 1] * depth
        output = reproject(image, xyz, (0, 0, 0))
        np.testing.assert_array_equal(output[1, 1], image[1, 0])

    def test_rays_round_trip_and_hit_floor(self):
        W, H = 960, 540
        rays = camera(W, H)[[300, 450], [200, 600]] @ R.T
        points = C - rays * C[2] / rays[:, 2:3]
        np.testing.assert_allclose(points[:, 2], 0, atol=1e-7)
        local = (points - C) @ R
        uv = W * (local[:, :2] / local[:, 2:] * f + pp) - 0.5
        np.testing.assert_allclose(uv, [[200, 300], [600, 450]], atol=0.001)

    def test_depth_registration(self):
        disparity = np.arange(600, dtype="float32").reshape(20, 30)
        inverse = disparity * 0.0004 + 0.04
        valid = np.ones(disparity.shape, dtype=bool)
        result, quality = fit_inverse_depth(disparity, inverse, valid)
        np.testing.assert_allclose(result, inverse, atol=1e-5)
        self.assertGreater(quality, 0.99)
        with self.assertRaises(ValueError):
            fit_inverse_depth(disparity * 0, inverse, valid)

    def test_camera_gate(self):
        rng = np.random.default_rng(15)
        im = cv2.GaussianBlur(
            rng.integers(0, 256, (540, 960, 3), dtype="uint8"), (5, 5), 1.0
        )
        self.assertLess(check_camera(im, im), 0.1)
        with self.assertRaisesRegex(ValueError, "motion"):
            check_camera(im, np.roll(im, 6, axis=1))


if __name__ == "__main__":
    unittest.main()
