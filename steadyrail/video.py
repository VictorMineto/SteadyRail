"""Two-pass constant-frame-rate video processing with atomic output."""
from pathlib import Path
import tempfile

import cv2
import numpy as np

from .motion import corrections, crop_margins, register


def stabilize(source, destination, sigma_seconds=0.25):
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        raise ValueError("Choose different input and output files")
    if destination.suffix.lower() != ".mp4":
        raise ValueError("Output must be an MP4 file")
    cap = cv2.VideoCapture(str(source))
    path, rejected = [], 0
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        success, frame = cap.read()
        if not success or not np.isfinite(fps) or fps <= 0:
            raise ValueError("Could not read video or its frame rate")
        h, w = frame.shape[:2]
        if w % 2 or h % 2:
            raise ValueError("The MP4 encoder requires even image dimensions")
        previous = None
        while success:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if previous is None:
                path.append(np.eye(3))
            else:
                estimate = register(previous, gray)
                rejected += int(not estimate.accepted)
                path.append(estimate.transform @ path[-1])
            previous = gray
            success, frame = cap.read()
    finally:
        cap.release()
    warps = corrections(path, w, h, sigma_seconds * fps)
    mx, my = crop_margins(warps, w, h)
    destination.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        output = Path(temp) / "render.mp4"
        cap = cv2.VideoCapture(str(source))
        writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        try:
            if not writer.isOpened():
                raise ValueError("Could not open the MP4 encoder")
            for warp in warps:
                success, frame = cap.read()
                if not success:
                    raise ValueError("Source changed or decoding failed during rendering")
                image = cv2.warpAffine(frame, warp[:2], (w, h))
                writer.write(cv2.resize(image[my:h-my, mx:w-mx], (w, h)))
        finally:
            writer.release()
            cap.release()
        output.replace(destination)
    return {"frames": len(path), "fps": fps, "rejected_pairs": rejected,
            "retained_area": (w - 2*mx) * (h - 2*my) / (w*h),
            "crop_margins": [mx, my]}, warps
