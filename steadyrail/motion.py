"""Frame registration and offline trajectory filtering in image coordinates."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Registration:
    transform: np.ndarray
    points: np.ndarray
    inliers: np.ndarray
    accepted: bool


def register(previous, current):
    """Estimate previous -> current, retaining translation and rotation."""
    points = cv2.goodFeaturesToTrack(previous, 350, 0.012, 7)
    empty = Registration(np.eye(3), np.empty((0, 2)), np.zeros(0, bool), False)
    if points is None or len(points) < 8:
        return empty
    next_pts, ok, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None)
    if next_pts is None:
        return empty
    back, back_ok, _ = cv2.calcOpticalFlowPyrLK(current, previous, next_pts, None)
    if back is None:
        return empty
    valid = (ok.ravel() > 0) & (back_ok.ravel() > 0)
    valid &= np.linalg.norm((back - points)[:, 0], axis=1) < 1.5
    src, dst = points[valid, 0], next_pts[valid, 0]
    if len(src) < 8:
        return empty
    fit, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                            ransacReprojThreshold=2.0)
    if fit is None:
        return empty
    keep = mask.ravel().astype(bool)
    accepted = keep.sum() >= 8 and keep.mean() >= 0.45
    transform = np.eye(3)
    if accepted:
        angle = np.arctan2(fit[1, 0], fit[0, 0])
        transform = pose(0, 0, angle)
        # Refit translation after removing the similarity model's scale.
        transform[:2, 2] = np.median(dst[keep] - src[keep] @ transform[:2, :2].T, axis=0)
    return Registration(transform, dst, keep, accepted)


def pose(x, y, angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, x], [s, c, y], [0., 0., 1.]])


def corrections(path, width, height, sigma):
    """Smooth the transformed image centre and unwrapped orientation."""
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Smoothing width must be positive and finite")
    center = np.array([(width - 1) / 2, (height - 1) / 2, 1])
    path = np.asarray(path)
    centers = (path @ center)[:, :2]
    angles = np.unwrap(np.arctan2(path[:, 1, 0], path[:, 0, 0]))
    values = np.column_stack((centers, angles))
    radius = min(len(path) - 1, int(np.ceil(3 * sigma)))
    if not radius:
        return np.eye(3)[None]
    offsets = np.arange(-radius, radius + 1)
    weights = np.exp(-0.5 * (offsets / sigma) ** 2)
    # Odd reflection preserves a constant-velocity pan at the endpoints.
    padded = np.pad(values, ((radius, radius), (0, 0)), mode="reflect", reflect_type="odd")
    smooth = np.stack([np.convolve(v, weights / weights.sum(), "valid") for v in padded.T], 1)
    target = np.stack([pose(x, y, a) @ pose(-center[0], -center[1], 0) for x, y, a in smooth])
    return target @ np.linalg.inv(path)


def crop_margins(warps, width, height):
    """Largest common centred rectangle at approximately the input aspect ratio."""
    inv = np.linalg.inv(warps)
    center = np.array([(width - 1) / 2, (height - 1) / 2])
    corners = center * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    def fits(scale):
        xy = center + scale * corners
        mapped = inv @ np.column_stack((xy, np.ones(4))).T
        return np.all(mapped[:, :2] >= -1e-8) and np.all(mapped[:, :2] <= 2 * center[:, None] + 1e-8)

    if fits(1):
        return 0, 0
    if not fits(0):
        raise ValueError("No common central crop. Trim the clip into individual shots.")
    lo, hi = 0., 1.
    for _ in range(32):
        mid = (lo + hi) / 2
        if fits(mid):
            lo = mid
        else:
            hi = mid
    mx, my = np.ceil(center * (1 - lo)).astype(int)
    if width - 2 * mx < 2 or height - 2 * my < 2:
        raise ValueError("Insufficient overlap for stabilization")
    return int(mx), int(my)
