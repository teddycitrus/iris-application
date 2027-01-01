"""Finds what can be clicked near a point, through the interface Windows offers to screen readers."""

import ctypes
import os
import queue
import sys
import threading
import time
from ctypes import wintypes

import numpy as np

from .desktop import user32
from .picker import Item

SPACING = 22            # px between the points that are tested
BUDGET = 0.45           # seconds a search may take
PATIENCE = 300          # ms before a program that does not answer is given up on
LARGEST = 0.12          # share of the screen above which something is an area, not a control
PARENTS = 3             # levels searched upwards: the text of a button sits inside the button
NEAREST = 6             # found items whose middle is tested too
SHARED = 0.5            # part of the smaller one that two rects must share to be the same place

# UI Automation: control types that are made to be clicked, and property numbers
CLICKABLE = {50000, 50002, 50003, 50004, 50005, 50007, 50011, 50013, 50015, 50016, 50019, 50024, 50031}
EDIT = 50004
RECT, PROCESS, KIND, NAME, ENABLED, OFFSCREEN, INVOKE = 30001, 30002, 30003, 30005, 30010, 30022, 30031

# Some programs draw their own title bar and tell screen readers nothing about its buttons.
# Every window answers what lies under a pixel, though, because Windows itself needs to know.
CAPTION = {8: "Minimize", 9: "Maximize", 20: "Close"}
HIT_TEST, SKIP_HUNG, WIDEST = 0x0084, 0x0002, 120

user32.WindowFromPoint.argtypes, user32.WindowFromPoint.restype = (wintypes.POINT,), wintypes.HWND
user32.GetWindowRect.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.RECT))
user32.SendMessageTimeoutW.argtypes = (wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM, wintypes.UINT,
                                       wintypes.UINT, ctypes.POINTER(ctypes.c_size_t))


def grow(hit, x, y, step=2):
    """The rect around (x, y) in which `hit` keeps giving the same answer."""
    code, reach = hit(x, y), []
    for dx, dy in ((-1, 0), (0, -1), (1, 0), (0, 1)):
        n = 0
        while n < WIDEST and hit(x + dx * (n + step), y + dy * (n + step)) == code:
            n += step
        reach.append(n)
    return x - reach[0], y - reach[1], x + reach[2] + 1, y + reach[3] + 1


def caption(spot):
    """Rect and name of the title bar button at a point, or (None, None)."""
    x, y = int(spot[0]), int(spot[1])
    window, edge = user32.WindowFromPoint(wintypes.POINT(x, y)), wintypes.RECT()
    user32.GetWindowRect(window, ctypes.byref(edge))

    def hit(x, y):
        if not (edge.left <= x < edge.right and edge.top <= y < edge.bottom):
            return 0                    # some windows answer for places they do not cover
        answer = ctypes.c_size_t()
        place = (y & 0xFFFF) << 16 | x & 0xFFFF
        user32.SendMessageTimeoutW(window, HIT_TEST, 0, place, SKIP_HUNG, 50, ctypes.byref(answer))
        return answer.value

    code = hit(x, y) if window else 0
    return (grow(hit, x, y), CAPTION[code]) if code in CAPTION else (None, None)


def same_place(a, b):
    """Whether two rects are the same control: grown under the cursor, nested, or moved a little."""
    wide, high = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    small = min((r[2] - r[0]) * (r[3] - r[1]) for r in (a, b))
    return wide > 0 and high > 0 and wide * high >= SHARED * small


def spiral(point, radius, screen):
    """Test points around a point, nearest first."""
    k = np.arange(-(radius // SPACING), radius // SPACING + 1) * SPACING
    grid = np.array([(x, y) for x in k for y in k if x * x + y * y <= radius * radius], float)
    grid = grid[np.argsort((grid ** 2).sum(1), kind="stable")] + point
    return grid[((grid >= 0) & (grid < screen)).all(1)]


class Finder:
    """Searches on its own thread, so a slow program never holds up the cursor."""

    def __init__(self, screen, log=print):
        self.screen, self.log = np.asarray(screen, float), log
        self._jobs, self._found = queue.Queue(), queue.Queue()
        self._latest = 0
        self.ready = threading.Event()
        self.failed = False
        self._thread = threading.Thread(target=self._run, name="elements", daemon=True)

    def start(self):
        self._thread.start()
        return self

    def ask(self, point, radius):
        self._latest += 1
        self._jobs.put((self._latest, np.array(point, float), float(radius)))

    def poll(self):
        """Items of the newest search once it is finished, else None."""
        out = None
        while not self._found.empty():
            number, items = self._found.get()
            if number == self._latest:
                out = items
        return out

    def still_there(self, item, wait=0.25):
        """False when something else has taken the item's place since it was found."""
        answer = queue.Queue()
        self._jobs.put((None, item, answer))
        try:
            return answer.get(timeout=wait)
        except queue.Empty:
            return True

    def stop(self):
        self._jobs.put(None)
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _run(self):
        try:
            sys.coinit_flags = 0        # comtypes sets up the thread that imports it; 0 is free threading
            import comtypes
            import comtypes.client
            comtypes.CoInitializeEx(comtypes.COINIT_MULTITHREADED)
            comtypes.client.GetModule("UIAutomationCore.dll")
            from comtypes.gen import UIAutomationClient as api
            self._api, self._error = api, comtypes.COMError
            self._uia = comtypes.client.CreateObject(api.CUIAutomation8, interface=api.IUIAutomation2)
            self._uia.ConnectionTimeout = self._uia.TransactionTimeout = PATIENCE
            self._cache = self._uia.CreateCacheRequest()
            for number in (RECT, PROCESS, KIND, NAME, ENABLED, OFFSCREEN, INVOKE):
                self._cache.AddProperty(number)
            self._walk = self._uia.ControlViewWalker
            self._all = self._uia.CreateTrueCondition()
        except Exception as e:          # without it Iris still points and clicks
            self.failed = True
            self.log(f"Buttons cannot be found: {e}")
            return
        self.ready.set()
        while (job := self._jobs.get()) is not None:
            number, what, extra = job
            try:
                if number is None:
                    extra.put(self._same(what))
                elif number == self._latest:            # the eyes have not moved on
                    self._found.put((number, self._search(what, extra)))
            except Exception as e:
                self.log(f"Looking for buttons failed: {e}")

    def _at(self, point):
        return self._uia.ElementFromPointBuildCache(self._api.tagPOINT(int(point[0]), int(point[1])), self._cache)

    def _clickable(self, e):
        """The element's rect if it is a control of another program that can be clicked, else None."""
        kind = e.CachedControlType
        if kind not in CLICKABLE and not e.GetCachedPropertyValue(INVOKE):
            return None
        r = e.CachedBoundingRectangle
        wide, high = r.right - r.left, r.bottom - r.top
        if wide < 6 or high < 6 or not e.CachedIsEnabled or e.CachedIsOffscreen or e.CachedProcessId == os.getpid():
            return None
        if kind != EDIT and wide * high > LARGEST * self.screen.prod():
            return None
        return r.left, r.top, r.right, r.bottom

    def _climb(self, e):
        for _ in range(PARENTS):
            if not e:
                break
            if rect := self._clickable(e):
                return e, rect
            e = self._walk.GetParentElementBuildCache(e, self._cache)
        return None, None

    def _search(self, point, radius):
        found, dull, end = {}, set(), time.perf_counter() + BUDGET
        for spot in spiral(point, radius, self.screen):
            if time.perf_counter() > end:
                break
            if any(r[0] <= spot[0] < r[2] and r[1] <= spot[1] < r[3] for r in found):
                continue
            try:
                e = self._at(spot)
                r = e.CachedBoundingRectangle
                area = e.CachedControlType, r.left, r.top, r.right, r.bottom
                # The same empty area again: its parents are known to be no use.
                e, rect = (None, None) if area in dull else self._climb(e)
            except self._error:         # the window closed or does not answer
                continue
            name = rect and (e.CachedName or "")
            if not rect:
                dull.add(area)
                rect, name = caption(spot)
            if rect:
                found[rect] = Item(rect, name, spot)
        for item in list(found.values())[:NEAREST]:         # the nearest were found first
            if time.perf_counter() > end:
                break
            middle = np.add(item.rect[:2], item.rect[2:]) / 2
            try:
                item.hollow = not self._holds(middle, item.rect, exact=True)
            except self._error:
                pass
        return list(found.values())

    def _holds(self, point, rect, exact=False):
        """Whether a click at this point would land on the control with this rect."""
        now = self._climb(self._at(point))[1] or caption(point)[0]
        if now is None:
            return False
        return max(abs(a - b) for a, b in zip(now, rect)) <= 6 if exact else same_place(now, rect)

    def _same(self, item):
        try:
            return self._holds(item.target, item.rect)
        except self._error:
            return False
