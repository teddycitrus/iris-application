"""Test view in a corner of the screen: the camera, the eye pictures as the network gets them, and a map of the gaze.

Nothing here is stored. The pictures are gone with the next frame, the map when Iris closes.
"""

import ctypes
from collections import deque
from ctypes import wintypes

import cv2
import numpy as np

from .desktop import gdi32
from .outline import Overlay

EYE = 176, 106              # px of one eye picture
CAMERA = 224                # px, width of the camera view
PAD, LINE = 10, 20
EVERY = 0.1                 # seconds between pictures
TRACE = 4.0                 # seconds of gaze path shown
CELL = 20                   # screen px per cell of the heat map
BACK, TEXT, DIM, ACCENT, WARN = (28, 25, 23), (223, 217, 213), (173, 157, 148), (255, 179, 95), (90, 150, 255)     # BGR
SLOW = 24                   # frames per second below which the camera lacks light


class _Header(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD), ("width", wintypes.LONG), ("height", wintypes.LONG), ("planes", wintypes.WORD),
                ("bits", wintypes.WORD), ("rest", wintypes.DWORD * 6)]


gdi32.SetDIBitsToDevice.argtypes = (wintypes.HDC, ctypes.c_int, ctypes.c_int, wintypes.DWORD, wintypes.DWORD, ctypes.c_int,
                                    ctypes.c_int, wintypes.UINT, wintypes.UINT, ctypes.c_void_p, ctypes.c_void_p, wintypes.UINT)


class Panel(Overlay):
    def __init__(self, screen):
        super().__init__(alpha=235)
        self.screen = np.array(screen)
        self.heat = np.zeros((screen[1] // CELL + 1, screen[0] // CELL + 1), np.float32)
        self.path = deque()             # (time, x, y) of the estimates
        self._times = deque(maxlen=30)
        self._drawn = 0.0
        self._blink = -10.0             # when the last blink was counted
        self._image = None
        self.width = 2 * EYE[0] + 3 * PAD
        self.map = self.width - 2 * PAD, round((self.width - 2 * PAD) * screen[1] / screen[0])

    def hide(self):
        self._image = None
        self._changed()

    def update(self, gaze, cursor, eyes, now, blinked=False, frame=None):
        """`gaze`: estimate in px or None; `eyes`: the gaze estimator, or None without a face."""
        self._times.append(now)
        self._blink = now if blinked else self._blink
        if gaze is not None:
            self.path.append((now, *gaze))
            x, y = (np.clip(gaze, 0, self.screen - 1) // CELL).astype(int)
            self.heat[y, x] += 1
        while self.path and now - self.path[0][0] > TRACE:
            self.path.popleft()
        if now - self._drawn >= EVERY:
            self._drawn = now
            self._image = np.ascontiguousarray(cv2.cvtColor(self.picture(cursor, eyes, frame), cv2.COLOR_BGR2BGRA))
            self._changed()

    def picture(self, cursor, eyes, frame=None):
        view = np.zeros((CAMERA * 9 // 16, CAMERA, 3), np.uint8) if frame is None else cv2.cvtColor(frame.mirror(CAMERA), cv2.COLOR_RGB2BGR)
        eye = PAD + view.shape[0] + PAD         # top of the eye pictures
        high = eye + EYE[1] + LINE + self.map[1] + PAD
        out = np.full((high, self.width, 3), BACK, np.uint8)
        say = lambda text, x, y, color=TEXT: cv2.putText(out, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
        out[PAD:PAD + view.shape[0], PAD:PAD + CAMERA] = view
        light = None
        if eyes is not None and len(eyes.views) == 2:
            light = float(np.mean([v.mean() for v in eyes.views]))
            # Like a mirror: the user's left eye on the left.
            for i, (view, share) in enumerate(((eyes.views[1], eyes.weight[1]), (eyes.views[0], eyes.weight[0]))):
                x = PAD + i * (EYE[0] + PAD)
                out[eye:eye + EYE[1], x:x + EYE[0]] = cv2.resize(cv2.cvtColor(view[:, ::-1], cv2.COLOR_RGB2BGR), EYE)
                if self._times and self._times[-1] - self._blink < 0.4:        # a counted blink lights up the frame
                    cv2.rectangle(out, (x, eye), (x + EYE[0] - 1, eye + EYE[1] - 1), ACCENT, 3)
                y = eye + EYE[1] + 5
                cv2.rectangle(out, (x, y), (x + round(EYE[0] * share), y + 3), ACCENT, -1)
        else:
            say("No face", PAD, eye + EYE[1] // 2, WARN)
            cv2.rectangle(out, (PAD, PAD), (PAD + CAMERA - 1, PAD + view.shape[0] - 1), WARN, 2)
        top = eye + EYE[1] + LINE
        soft = np.log1p(cv2.GaussianBlur(self.heat, (0, 0), 1.6))
        level = (255 * soft / max(float(soft.max()), 0.2)).astype(np.uint8)
        area = cv2.applyColorMap(cv2.resize(level, self.map, interpolation=cv2.INTER_LINEAR), cv2.COLORMAP_INFERNO)
        scale = np.array(self.map) / self.screen
        if len(self.path) > 1:
            line = np.round(np.clip([p[1:] for p in self.path], 0, self.screen - 1) * scale).astype(np.int32)
            cv2.polylines(area, [line], False, TEXT, 1, cv2.LINE_AA)
            cv2.circle(area, tuple(int(v) for v in line[-1]), 3, TEXT, -1, cv2.LINE_AA)
        cv2.circle(area, tuple(int(v) for v in np.round(np.array(cursor) * scale)), 6, ACCENT, 2, cv2.LINE_AA)
        out[top:top + self.map[1], PAD:PAD + self.map[0]] = area
        rate = (len(self._times) - 1) / max(self._times[-1] - self._times[0], 1e-3) if len(self._times) > 1 else 0
        x, y = PAD + CAMERA + PAD, PAD + 14
        say(f"{rate:.0f} FPS", x, y, WARN if rate < SLOW else DIM)
        if light is not None:
            say(f"light {light:.0f}", x, y + LINE, DIM)
        if len(self.path) > 10:
            p = np.array([q[1:] for q in self.path])[-30:]
            say(f"jitter {np.median(np.linalg.norm(np.diff(p, axis=0), axis=1)):.0f} px", x, y + 2 * LINE, DIM)
        return out

    def _box(self):
        if self._image is None:
            return None
        high, wide = self._image.shape[:2]
        left, bottom = 16, int(self.screen[1]) - 64         # above the taskbar
        return left, bottom - high, left + wide, bottom

    def _draw(self, dc, area):
        image = self._image
        if image is None:
            return
        high, wide = image.shape[:2]
        header = _Header(ctypes.sizeof(_Header), wide, -high, 1, 32)
        gdi32.SetDIBitsToDevice(dc, 0, 0, wide, high, 0, 0, 0, high, image.ctypes.data, ctypes.addressof(header), 0)
