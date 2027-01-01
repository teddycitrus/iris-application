"""Test view in a corner of the screen: the camera, the eye pictures as the network gets them, and a map of the gaze.

During the sample tasks, when it is known where the user should look, a graph of the error replaces
the camera picture. Nothing here is stored. The pictures are gone with the next frame, the map when
Iris closes.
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
EVERY, SMOOTH = 0.1, 0.06   # seconds between pictures, and during the sample tasks
TRACE = 4.0                 # seconds of gaze path shown
CELL = 20                   # screen px per cell of the heat map
HEAD, PLOT, AXIS = 40, 112, 30      # px: above the graph, the graph itself, and left of it
TOP, STEP = 300, 100        # px of error at the top of the graph, and between its lines
SPAN = 20.0                 # seconds of error shown
BACK, TEXT, DIM, ACCENT, WARN = (28, 25, 23), (223, 217, 213), (173, 157, 148), (255, 179, 95), (90, 150, 255)     # BGR
FAINT = (62, 53, 47)
SLOW = 24                   # frames per second below which the camera lacks light
SMALL, LARGE = 14, 30       # px, height of letters
LEFT, RIGHT = 0, 2          # which end of a text its x is


class _Header(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD), ("width", wintypes.LONG), ("height", wintypes.LONG), ("planes", wintypes.WORD),
                ("bits", wintypes.WORD), ("rest", wintypes.DWORD * 6)]


gdi32.SetDIBitsToDevice.argtypes = (wintypes.HDC, ctypes.c_int, ctypes.c_int, wintypes.DWORD, wintypes.DWORD, ctypes.c_int,
                                    ctypes.c_int, wintypes.UINT, wintypes.UINT, ctypes.c_void_p, ctypes.c_void_p, wintypes.UINT)
gdi32.CreateCompatibleDC.argtypes, gdi32.CreateCompatibleDC.restype = (wintypes.HDC,), wintypes.HDC
gdi32.DeleteDC.argtypes = (wintypes.HDC,)
gdi32.CreateDIBSection.argtypes = (wintypes.HDC, ctypes.c_void_p, wintypes.UINT, ctypes.POINTER(ctypes.c_void_p), wintypes.HANDLE, wintypes.DWORD)
gdi32.CreateDIBSection.restype = gdi32.CreateFontW.restype = wintypes.HGDIOBJ
gdi32.CreateFontW.argtypes = (ctypes.c_int,) * 5 + (wintypes.DWORD,) * 8 + (wintypes.LPCWSTR,)
gdi32.SetTextColor.argtypes, gdi32.SetBkMode.argtypes = (wintypes.HDC, wintypes.DWORD), (wintypes.HDC, ctypes.c_int)
gdi32.SetTextAlign.argtypes = (wintypes.HDC, wintypes.UINT)
gdi32.TextOutW.argtypes = (wintypes.HDC, ctypes.c_int, ctypes.c_int, wintypes.LPCWSTR, ctypes.c_int)


def write(image, words):
    """The BGR picture as BGRA with text in the font of Windows. `words`: (text, x, y of its top, size, color, end)."""
    high, wide = image.shape[:2]
    dc, bits = gdi32.CreateCompatibleDC(None), ctypes.c_void_p()
    header = _Header(ctypes.sizeof(_Header), wide, -high, 1, 32)
    bitmap = gdi32.CreateDIBSection(dc, ctypes.addressof(header), 0, ctypes.byref(bits), None, 0)
    first = gdi32.SelectObject(dc, bitmap)
    pixels = np.ctypeslib.as_array(ctypes.cast(bits, ctypes.POINTER(ctypes.c_ubyte)), (high, wide, 4))
    pixels[:] = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
    gdi32.SetBkMode(dc, 1)          # no box behind the letters
    for text, x, y, size, (b, g, r), end in words:
        font = gdi32.CreateFontW(-size, 0, 0, 0, 600 if size == LARGE else 400, 0, 0, 0, 1, 0, 0, 4, 0, "Segoe UI")
        old = gdi32.SelectObject(dc, font)
        gdi32.SetTextColor(dc, b << 16 | g << 8 | r)
        gdi32.SetTextAlign(dc, end)
        gdi32.TextOutW(dc, x, y, text, len(text))
        gdi32.SelectObject(dc, old)
        gdi32.DeleteObject(font)
    gdi32.GdiFlush()
    out = pixels.copy()
    gdi32.SelectObject(dc, first)
    gdi32.DeleteObject(bitmap)
    gdi32.DeleteDC(dc)
    return out


class Panel(Overlay):
    def __init__(self, screen, score=None):
        super().__init__(alpha=235 if score is None else 255)
        self.screen = np.array(screen)
        self.score = score              # how far off the cursor is, during the sample tasks
        self.path = deque()             # (time, x, y) of the estimates
        self._times = deque(maxlen=30)
        self._drawn = 0.0
        self._blink = -10.0             # when the last blink was counted
        self._image = None
        self.words = []                 # text that belongs on the last picture
        self.width = 2 * EYE[0] + 3 * PAD
        self.map = self.width - 2 * PAD, round((self.width - 2 * PAD) * screen[1] / screen[0])
        self.clear()

    def clear(self):
        """Forget where the user looked so far."""
        self.heat = np.zeros((self.screen[1] // CELL + 1, self.screen[0] // CELL + 1), np.float32)
        self.path.clear()

    def hide(self):
        self._image = None
        self._changed()

    @property
    def corner(self):
        """The box covered during the sample tasks."""
        return self._place(PAD + EYE[1] + LINE + HEAD + PLOT + LINE + self.map[1] + PAD)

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
        if now - self._drawn >= (EVERY if self.score is None else SMOOTH):
            self._drawn = now
            self._image = write(self.picture(cursor, eyes, frame), self.words)
            self._changed()

    def picture(self, cursor, eyes, frame=None):
        view = None
        if self.score is None:
            view = np.zeros((CAMERA * 9 // 16, CAMERA, 3), np.uint8) if frame is None else cv2.cvtColor(frame.mirror(CAMERA), cv2.COLOR_RGB2BGR)
        eye = PAD if view is None else PAD + view.shape[0] + PAD         # top of the eye pictures
        top = eye + EYE[1] + LINE + (0 if self.score is None else HEAD + PLOT + LINE)       # and of the map
        out = np.full((top + self.map[1] + PAD, self.width, 3), BACK, np.uint8)
        self.words = []
        self._eyes(out, eyes, eye)
        if view is not None:
            out[PAD:PAD + view.shape[0], PAD:PAD + CAMERA] = view
            if eyes is None:
                cv2.rectangle(out, (PAD, PAD), (PAD + CAMERA - 1, PAD + view.shape[0] - 1), WARN, 2)
            self._state(eyes, PAD + CAMERA + PAD)
        else:
            self._graph(out, eye + EYE[1] + LINE)
        self._map(out, cursor, top)
        return out

    def _say(self, text, x, y, color=TEXT, size=SMALL, end=LEFT):
        self.words.append((text, x, y, size, color, end))

    def _eyes(self, out, eyes, top):
        if eyes is None or len(eyes.views) != 2:
            self._say("No face", PAD, top + EYE[1] // 2 - 8, WARN)
            return
        # Like a mirror: the user's left eye on the left.
        for i, k in enumerate((1, 0)):
            x = PAD + i * (EYE[0] + PAD)
            out[top:top + EYE[1], x:x + EYE[0]] = cv2.resize(cv2.cvtColor(eyes.views[k][:, ::-1], cv2.COLOR_RGB2BGR), EYE)
            if self._times and self._times[-1] - self._blink < 0.4:        # a counted blink lights up the frame
                cv2.rectangle(out, (x, top), (x + EYE[0] - 1, top + EYE[1] - 1), ACCENT, 3)
            y = top + EYE[1] + 5
            cv2.rectangle(out, (x, y), (x + round(EYE[0] * eyes.weight[k]), y + 3), ACCENT, -1)

    def _state(self, eyes, x):
        rate = (len(self._times) - 1) / max(self._times[-1] - self._times[0], 1e-3) if len(self._times) > 1 else 0
        self._say(f"{rate:.0f} FPS", x, PAD, WARN if rate < SLOW else DIM)
        if eyes is not None and len(eyes.views) == 2:
            self._say(f"light {np.mean([v.mean() for v in eyes.views]):.0f}", x, PAD + LINE, DIM)
        if len(self.path) > 10:
            p = np.array([q[1:] for q in self.path])[-30:]
            self._say(f"jitter {np.median(np.linalg.norm(np.diff(p, axis=0), axis=1)):.0f} px", x, PAD + 2 * LINE, DIM)

    def _graph(self, out, top):
        """Distance of the cursor from the target over the last seconds."""
        score, unit = self.score, self.screen[0] / 1920
        left, right, low = PAD + AXIS, self.width - PAD - 6, top + HEAD + PLOT
        high = lambda v: np.round(low - np.clip(np.asarray(v, float) / (TOP * unit), 0, 1) * PLOT).astype(int)
        for v in range(0, TOP + 1, STEP):
            y = int(high(v * unit))
            cv2.line(out, (left, y), (right, y), FAINT, 1)
            self._say(f"{v * unit:.0f}", left - 6, y - 10, DIM, SMALL, RIGHT)
        trail = np.array(score.trail) if score.trail else np.zeros((0, 2))
        now = trail[-1, 0] if len(trail) else 0.0
        across = lambda t: np.round(right - (now - np.asarray(t, float)) / SPAN * (right - left)).astype(int)
        for t in score.turns:                       # each new target, where a peak is only the eyes on their way
            if left < (x := int(across(t))) < right:
                cv2.line(out, (x, low), (x, low + 4), DIM, 1)
        good = np.isfinite(trail[:, 1])
        shade = out.copy()
        for part in np.split(np.arange(len(trail)), np.flatnonzero(np.diff(good.astype(int))) + 1):
            if len(part) < 2 or not good[part[0]]:
                continue
            line = np.stack([across(trail[part, 0]), high(trail[part, 1])], 1).astype(np.int32)
            line = line[line[:, 0] >= left]
            if len(line) > 1:
                cv2.fillPoly(shade, [np.r_[line, [(line[-1, 0], low), (line[0, 0], low)]].astype(np.int32)], ACCENT)
                cv2.polylines(out, [line], False, ACCENT, 2, cv2.LINE_AA)
        area = np.s_[top + HEAD:low, left:right + 1]
        out[area] = cv2.addWeighted(shade[area], 0.12, out[area], 0.88, 0)
        self._say("Error", PAD, top + 9, DIM)
        if len(trail) and good[-1]:
            end = int(right), int(high(trail[-1, 1]))
            cv2.circle(out, end, 6, BACK, -1, cv2.LINE_AA)
            cv2.circle(out, end, 4, ACCENT, -1, cv2.LINE_AA)
            self._say(f"{trail[-1, 1]:.0f} px", PAD + 42, top - 6, TEXT, LARGE)
        if score.average is not None:
            y = int(high(score.average))
            for x in range(left, right, 10):
                cv2.line(out, (x, y), (min(x + 5, right), y), DIM, 1)
            self._say(f"Average {score.average:.0f} px", self.width - PAD, top + 9, TEXT, SMALL, RIGHT)
            for x in range(self.width - PAD - 138, self.width - PAD - 112, 10):
                cv2.line(out, (x, top + 19), (x + 5, top + 19), DIM, 1)

    def _map(self, out, cursor, top):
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

    def _place(self, high):
        left, bottom = 16, int(self.screen[1]) - (64 if self.score is None else 16)     # above the taskbar if there is one
        return left, bottom - high, left + self.width, bottom

    def _box(self):
        return None if self._image is None else self._place(self._image.shape[0])

    def _draw(self, dc, area):
        image = self._image
        if image is None:
            return
        high, wide = image.shape[:2]
        header = _Header(ctypes.sizeof(_Header), wide, -high, 1, 32)
        gdi32.SetDIBitsToDevice(dc, 0, 0, wide, high, 0, 0, 0, high, image.ctypes.data, ctypes.addressof(header), 0)
