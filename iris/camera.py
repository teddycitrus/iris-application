"""Webcam capture that hands over only the newest, never-repeated frame.

Frames stay in the camera's own NV12 layout. The face takes up a small part of
the image, so colour conversion is done per crop and not per frame.
"""

import sys
import threading
import time

import cv2
import numpy as np


class Frame:
    """One camera image, stored as NV12 planes or as BGR."""

    __slots__ = ("y", "uv", "bgr", "t", "width", "height")

    def __init__(self, t, bgr=None, y=None, uv=None):
        self.t, self.bgr, self.y, self.uv = t, bgr, y, uv
        self.height, self.width = (bgr if y is None else y).shape[:2]

    @classmethod
    def from_nv12(cls, buf, width, height, t):
        buf = buf.reshape(height * 3 // 2, width)
        return cls(t, y=buf[:height], uv=buf[height:].reshape(height // 2, width // 2, 2))

    def rgb(self, x0, y0, x1, y1):
        """RGB copy of a clipped box and its real origin. The box grows to even bounds."""
        x0, y0 = max(0, int(x0) & ~1), max(0, int(y0) & ~1)
        x1 = min(self.width, (int(x1) + 1) & ~1)
        y1 = min(self.height, (int(y1) + 1) & ~1)
        if x1 - x0 < 2 or y1 - y0 < 2:
            return None, (0, 0)
        if self.y is None:
            return cv2.cvtColor(self.bgr[y0:y1, x0:x1], cv2.COLOR_BGR2RGB), (x0, y0)
        rgb = cv2.cvtColorTwoPlane(
            np.ascontiguousarray(self.y[y0:y1, x0:x1]),
            np.ascontiguousarray(self.uv[y0 // 2:y1 // 2, x0 // 2:x1 // 2]),
            cv2.COLOR_YUV2RGB_NV12,
        )
        return rgb, (x0, y0)

    def thumbnail(self, side):
        """Whole image as RGB, fitted into a black square. Also returns scale and offsets."""
        scale = side / max(self.width, self.height)
        w, h = (int(round(v * scale / 2)) * 2 for v in (self.width, self.height))
        if self.y is None:
            small = cv2.cvtColor(cv2.resize(self.bgr, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        else:       # shrink first, then convert: the full frame never becomes RGB
            small = cv2.cvtColorTwoPlane(cv2.resize(self.y, (w, h), interpolation=cv2.INTER_AREA),
                                         cv2.resize(self.uv, (w // 2, h // 2), interpolation=cv2.INTER_AREA),
                                         cv2.COLOR_YUV2RGB_NV12)
        out = np.zeros((side, side, 3), np.uint8)
        left, top = (side - w) // 2, (side - h) // 2
        out[top:top + h, left:left + w] = small
        return out, scale, (left, top)

    def mirror(self, width):
        """Whole image as a small RGB picture, flipped like a mirror."""
        square, _, (left, top) = self.thumbnail(width)
        return square[top:width - top, left:width - left][:, ::-1]

    def warp(self, matrix, size, border=cv2.BORDER_CONSTANT):
        """RGB crop of `size` (w, h). `matrix` is the 2x3 map from crop to image pixels."""
        w, h = size
        corners = np.array([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1]], np.float64) @ matrix.T
        (x0, y0), (x1, y1) = corners.min(0) - 2, corners.max(0) + 3
        rgb, origin = self.rgb(x0, y0, x1, y1)
        if rgb is None:
            return np.zeros((h, w, 3), np.uint8)
        local = matrix.copy()
        local[:, 2] -= origin
        return cv2.warpAffine(rgb, local, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=border)


class Camera:
    """Reads on its own thread; `read()` returns the newest frame, waiting if there is none."""

    RETRIES = 10

    def __init__(self, index=0, width=1280, height=720, fps=30):
        self.index, self.size, self.fps = index, (width, height), fps
        self.nv12 = False
        self._cond = threading.Condition()
        self._frame = None
        self._running = False
        self._error = None

    def _open(self):
        w, h = self.size
        want = [cv2.CAP_PROP_FRAME_WIDTH, w, cv2.CAP_PROP_FRAME_HEIGHT, h, cv2.CAP_PROP_FPS, self.fps]
        if sys.platform == "win32":
            # Raw NV12 through Media Foundation. Converted capture repeats frames in low light.
            cap = cv2.VideoCapture(self.index, cv2.CAP_MSMF, want + [cv2.CAP_PROP_CONVERT_RGB, 0])
            if cap.isOpened():
                ok, buf = cap.read()
                got = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fourcc = int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little")
                if ok and fourcc == b"NV12" and buf.size == got[0] * got[1] * 3 // 2:
                    self.nv12, self.size = True, got
                    return cap
            cap.release()
        for backend in ([cv2.CAP_MSMF, cv2.CAP_DSHOW] if sys.platform == "win32" else []) + [cv2.CAP_ANY]:
            cap = cv2.VideoCapture(self.index, backend, want)
            if cap.isOpened() and cap.read()[0]:
                return cap
            cap.release()
        raise RuntimeError(f"cannot open camera {self.index}")

    def start(self):
        self._cap = self._open()
        self._running = True
        self._thread = threading.Thread(target=self._run, name="camera", daemon=True)
        self._thread.start()
        return self

    def _run(self):
        """Read until stopped. A camera that disappears is reopened for up to RETRIES times."""
        for attempt in range(self.RETRIES + 1):
            try:
                if attempt:
                    time.sleep(2.0)
                    self._cap = self._open()
                self._pump()
            except Exception as e:
                self._reason = str(e)
            self._cap.release()
            if not self._running:
                return
        with self._cond:
            self._error = f"the camera stopped working ({self._reason})"
            self._cond.notify_all()

    def _pump(self):
        last, misses = None, 0
        while self._running:
            ok, buf = self._cap.read()
            t = time.perf_counter()
            if not ok:
                misses += 1
                if misses > 100:
                    raise RuntimeError("no more frames")
                time.sleep(0.02)
                continue
            misses = 0
            # A sparse sample is enough to spot a repeated frame: sensor noise changes every real one.
            sample = buf.reshape(-1)[::4099].copy()
            if last is not None and np.array_equal(sample, last):
                continue
            last = sample
            frame = Frame.from_nv12(buf, *self.size, t) if self.nv12 else Frame(t, bgr=buf)
            with self._cond:
                self._frame = frame
                self._cond.notify_all()

    def read(self, timeout=1.0):
        """Newest frame not seen before, or None on timeout."""
        with self._cond:
            self._cond.wait_for(lambda: self._frame is not None or self._error, timeout)
            if self._error:
                raise RuntimeError(self._error)
            frame, self._frame = self._frame, None
        return frame

    def stop(self):
        self._running = False
        if getattr(self, "_thread", None):
            self._thread.join(timeout=3.0)

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
