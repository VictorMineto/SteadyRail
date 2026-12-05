import unittest

import cv2
import numpy as np

from steadyrail.motion import corrections, crop_margins, pose, register


class MotionTests(unittest.TestCase):
    def test_constant_pan_and_angle_wrap(self):
        center = pose(80, 60, 0)
        path = [pose(i, -i/3, 0) @ center @ pose(0, 0, 3 + i/100) @
                np.linalg.inv(center) for i in range(40)]
        warps = corrections(path, 161, 121, 4)
        np.testing.assert_allclose(warps, np.tile(np.eye(3), (40, 1, 1)), atol=1e-10)

    def test_known_camera_transform(self):
        rng = np.random.default_rng(42)
        image = rng.integers(0, 256, (200, 320), np.uint8)
        expected = pose(5, -2, .013)
        other = cv2.warpAffine(image, expected[:2], (320, 200))
        fit = register(image, other)
        self.assertTrue(fit.accepted)
        for corner in ([40, 40, 1], [270, 160, 1]):
            self.assertLess(np.linalg.norm((fit.transform - expected) @ corner), .5)

    def test_untrackable_pair(self):
        blank = np.zeros((60, 100), np.uint8)
        fit = register(blank, blank)
        self.assertFalse(fit.accepted)
        np.testing.assert_array_equal(fit.transform, np.eye(3))

    def test_common_crop_contains_only_valid_samples(self):
        warps = [pose(4, -3, .05), pose(-5, 6, -.08)]
        mx, my = crop_margins(warps, 160, 120)
        white = np.full((120, 160), 255, np.uint8)
        for warp in warps:
            frame = cv2.warpAffine(white, warp[:2], (160, 120))
            self.assertEqual(frame[my:120-my, mx:160-mx].min(), 255)
        self.assertEqual(crop_margins([np.eye(3)], 160, 120), (0, 0))

    def test_no_overlap(self):
        with self.assertRaises(ValueError):
            crop_margins([pose(300, 0, 0)], 160, 120)
