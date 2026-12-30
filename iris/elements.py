"""Finds what can be clicked near a point, through the interface Windows offers to screen readers."""

import os
import queue
import sys
import threading
import time

import numpy as np

from .picker import Item

SPACING = 22            # px between the points that are tested
BUDGET = 0.45           # seconds a search may take
PATIENCE = 300          # ms before a program that does not answer is given up on
LARGEST = 0.12          # share of the screen above which something is an area, not a control
PARENTS = 3             # levels searched upwards: the text of a button sits inside the button

# UI Automation: control types that are made to be clicked, and property numbers
CLICKABLE = {50000, 50002, 50003, 50004, 50005, 50007, 50011, 50013, 50015, 50016, 50019, 50024, 50031}
EDIT = 50004
RECT, PROCESS, KIND, NAME, ENABLED, OFFSCREEN, INVOKE = 30001, 30002, 30003, 30005, 30010, 30022, 30031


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
        found, end = {}, time.perf_counter() + BUDGET
        for spot in spiral(point, radius, self.screen):
            if time.perf_counter() > end:
                break
            if any(r[0] <= spot[0] < r[2] and r[1] <= spot[1] < r[3] for r in found):
                continue
            try:
                e, rect = self._climb(self._at(spot))
            except self._error:         # the window closed or does not answer
                continue
            if rect:
                found[rect] = Item(rect, e.CachedName or "")
        return list(found.values())

    def _same(self, item):
        try:
            _, rect = self._climb(self._at(item.target))
        except self._error:
            return False
        return rect is not None and max(abs(a - b) for a, b in zip(rect, item.rect)) <= 6
