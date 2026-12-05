import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from steadyrail.motion import pose
from steadyrail.video import stabilize


class VideoTests(unittest.TestCase):
    def test_cli_and_failed_retry(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            source, out = folder / "in.mp4", folder / "out.mp4"
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 24, (160, 120))
            self.assertTrue(writer.isOpened())
            rng = np.random.default_rng(25)
            frame = rng.integers(0, 256, (120, 160, 3), np.uint8)
            for i in range(25):
                warp = pose(3*np.sin(1.7*i), 3*np.sin(2*i), 0)
                writer.write(cv2.warpAffine(frame, warp[:2], (160, 120)))
            writer.release()
            subprocess.run([sys.executable, "-m", "steadyrail", str(source), str(out)], check=True,
                           capture_output=True)
            cap = cv2.VideoCapture(str(out))
            self.assertAlmostEqual(cap.get(cv2.CAP_PROP_FPS), 24)
            target = []
            while True:
                ok, image = cap.read()
                if not ok:
                    break
                self.assertEqual(image.shape, frame.shape)
                target.append(image)
            cap.release()
            self.assertEqual(len(target), 25)
            # Interior features should move less after stabilization.
            offsets = [cv2.phaseCorrelate(a[20:-20, 20:-20, 0].astype(np.float32),
                                          b[20:-20, 20:-20, 0].astype(np.float32))[0]
                       for a, b in zip(target[:-1], target[1:])]
            self.assertLess(np.mean(np.linalg.norm(offsets, axis=1)), 1.5)
            saved = out.read_bytes()
            with self.assertRaises(ValueError):
                stabilize(folder/"absent.mp4", out)
            self.assertEqual(out.read_bytes(), saved)
            with self.assertRaises(ValueError):
                stabilize(source, source)
