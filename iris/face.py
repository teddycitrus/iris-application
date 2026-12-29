"""Face landmarks from MediaPipe's own networks, run directly in OpenVINO.

One detector pass finds the face. After that each frame costs a single landmark
pass on a crop placed by the previous frame, so nothing but the face is looked at.
"""

from pathlib import Path

import cv2
import numpy as np

from .runtime import load

MODELS = Path(__file__).parent / "models"
SIZE = 256            # landmark network input
ROI_SCALE = 1.5       # crop side relative to the face box
MIN_PRESENCE = 0.0    # logit: 0 means the network is 50% sure this is a face
MIN_DETECTION = 0.5
RIGHT_OUTER, LEFT_OUTER = 33, 263


def _anchors():
    """SSD anchor centres of the 128 px short-range face detector."""
    out = []
    for stride, count in ((8, 2), (16, 6)):
        n = 128 // stride
        c = (np.arange(n) + 0.5) / n
        grid = np.stack(np.meshgrid(c, c), -1).reshape(-1, 1, 2)
        out.append(np.repeat(grid, count, 1).reshape(-1, 2))
    return np.concatenate(out).astype(np.float32)


def roi_matrix(center, side, angle, size=SIZE):
    """2x3 map from crop pixels to image pixels for a rotated square."""
    c, s = np.cos(angle) * side / size, np.sin(angle) * side / size
    half = size / 2
    return np.array([[c, -s, center[0] - half * c + half * s],
                     [s, c, center[1] - half * s - half * c]], np.float64)


class FaceTracker:
    def __init__(self, device="AUTO"):
        self.detector = load(MODELS / "face_detector.tflite", device)
        self.landmarker = load(MODELS / "face_landmarks_detector.tflite", device)
        self.anchors = _anchors()
        self.roi = None
        self.presence = 0.0
        self.detections = 0

    def reset(self):
        self.roi = None

    def _detect(self, frame):
        """Largest confident face as (centre, side, angle), or None."""
        self.detections += 1
        image, scale, (left, top) = frame.thumbnail(128)
        x = image.astype(np.float32) / 127.5 - 1.0
        boxes, scores = self.detector(x[None])
        scores = 1.0 / (1.0 + np.exp(-np.clip(scores.reshape(-1), -80, 80)))
        good = np.flatnonzero(scores > MIN_DETECTION)
        if not len(good):
            return None
        raw = boxes.reshape(-1, 16)[good]
        best = np.argmax(scores[good] * np.sqrt(np.maximum(raw[:, 2] * raw[:, 3], 0)))
        r, a = raw[best], self.anchors[good[best]]
        to_image = lambda p: (p + a * 128 - (left, top)) / scale
        center, (rx, ry), (lx, ly) = to_image(r[:2]), to_image(r[4:6]), to_image(r[6:8])
        box = max(r[2], r[3]) / scale
        return center, box * ROI_SCALE, float(np.arctan2(ly - ry, lx - rx))

    def _landmarks(self, frame, roi):
        m = roi_matrix(*roi)
        x = frame.warp(m, (SIZE, SIZE)).astype(np.float32) / 255.0
        pts, presence = self.landmarker(x[None])[:2]
        pts = pts.reshape(-1, 3).astype(np.float64)
        xy = pts[:, :2] @ m[:, :2].T + m[:, 2]
        return np.column_stack([xy, pts[:, 2] * roi[1] / SIZE]), float(presence.reshape(-1)[0])

    def __call__(self, frame):
        """478 landmarks as (x, y, z) in image pixels, or None when there is no face."""
        for attempt in range(2):
            fresh = self.roi is None
            if fresh:
                self.roi = self._detect(frame)
                if self.roi is None:
                    self.presence = 0.0
                    return None
            pts, self.presence = self._landmarks(frame, self.roi)
            if self.presence >= MIN_PRESENCE:
                self.roi = self._next_roi(pts)
                return pts
            self.roi = None
            if fresh:
                return None
        return None

    @staticmethod
    def _next_roi(pts):
        d = pts[LEFT_OUTER, :2] - pts[RIGHT_OUTER, :2]
        angle = float(np.arctan2(d[1], d[0]))
        c, s = np.cos(angle), np.sin(angle)
        rot = np.array([[c, s], [-s, c]])
        q = pts[:, :2] @ rot.T
        lo, hi = q.min(0), q.max(0)
        return rot.T @ ((lo + hi) / 2), float((hi - lo).max()) * ROI_SCALE, angle
