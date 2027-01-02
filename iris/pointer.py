"""Moves the real cursor smoothly toward the current gaze point."""

import threading
import time
from collections import deque

import numpy as np

from . import desktop
from .smoothing import Glide

RATE = 120              # cursor updates per second while it is moving
STILL = 0.4             # px; closer than this the cursor rests and the thread sleeps
TAKEOVER = 1.5          # seconds gaze stays quiet after the real mouse moves
TAKEOVER_PX = 4
LATE = 4                # own positions Windows may still report; it can be a step or so behind


class Pointer:
    """Runs on its own thread so motion is even at any camera frame rate."""

    def __init__(self, screen, move=desktop.move, where=desktop.cursor):
        self.limit = np.asarray(screen, float) - 1
        self._move, self._where = move, where
        self._glide = Glide()
        self._target = None
        self._last = None           # where this class last put the cursor
        self._path = deque(maxlen=LATE)     # and the places before that
        self._hands_off = 0.0
        self._wake = threading.Condition()
        self._running = False

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._run, name="pointer", daemon=True)
        self._thread.start()
        return self

    def stop(self):
        with self._wake:
            self._running = False
            self._wake.notify()
        self._thread.join(timeout=1.0)

    def aim(self, xy):
        with self._wake:
            self._target = np.clip(np.asarray(xy, float), 0, self.limit)
            self._wake.notify()

    def heading(self):
        """Where the cursor is going, or where it is when it rests."""
        with self._wake:
            return self._where() if self._target is None else tuple(self._target)

    def rest(self):
        """Stop where the cursor is."""
        with self._wake:
            self._target = None

    def jump(self, xy):
        """Put the cursor exactly here, now."""
        with self._wake:
            xy = np.clip(np.asarray(xy, float), 0, self.limit)
            self._glide.reset(xy)
            self._place(xy)
            self._target = None

    @property
    def mouse_in_use(self):
        return time.perf_counter() < self._hands_off

    def check_mouse(self):
        """Notice the real mouse and give it priority. Called once per camera frame."""
        with self._wake:        # or the thread may move the cursor between reading and comparing
            now = self._where()
            if self._last is not None and now not in self._path \
                    and max(abs(now[0] - self._last[0]), abs(now[1] - self._last[1])) > TAKEOVER_PX:
                self._hands_off = time.perf_counter() + TAKEOVER
                self._target = None
                self._last = now
                self._path.clear()
        return self.mouse_in_use

    def _place(self, xy):
        self._path.append(self._last or self._where())
        self._move(*xy)
        self._last = int(round(xy[0])), int(round(xy[1]))

    def _run(self):
        last = time.perf_counter()
        while True:
            with self._wake:
                moving = self._target is not None and (
                    self._glide.pos is None or np.abs(self._target - self._glide.pos).max() > STILL)
                if self._running and not moving:
                    self._wake.wait()
                    last = time.perf_counter() - 1 / RATE
                if not self._running:
                    return
                if self._target is not None and not self.mouse_in_use:
                    now = time.perf_counter()
                    if self._last is None or self._glide.pos is None or np.abs(self._glide.pos - self._last).max() > 1:
                        self._glide.reset(self._where())
                    self._place(self._glide(self._target, min(now - last, 0.05)))
                    last = now
            time.sleep(1 / RATE)
