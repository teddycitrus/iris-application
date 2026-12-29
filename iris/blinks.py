"""Turns lid movement into blinks, winks and long closures."""

from collections import deque

import numpy as np

CLOSE = 0.40        # an eye counts as closed below this share of its usual opening; looking down is 0.5
REOPEN = 0.50
DROOP = 0.80        # below this share of the recent opening the gaze estimate is not trusted
DROOP_MAX = 0.10    # seconds; a longer partial droop means the user is looking down
AFTER = 0.10        # seconds the gaze needs to recover once the lids are back up
GAP = 0.35          # longest pause between the blinks of one gesture
SHORTEST = 0.10     # natural blinks are often shorter, deliberate ones rarely are
SHORT = 0.50        # a closure up to this long is a blink


class Lids:
    """Follows how open each eye is, relative to how open it usually is."""

    MEMORY = 30     # open-eye readings kept, one every EVERY seconds
    EVERY = 0.1

    def __init__(self, usual=None):
        self.usual = None if usual is None else np.asarray(usual, float)
        self.reset()

    def reset(self):
        self.past = deque(maxlen=self.MEMORY)
        self._sampled = -1.0
        self.closed = np.array([False, False])
        self.ratio = np.ones(2)
        self._droop = None
        self._hold = -1.0

    def update(self, openness, t):
        openness = np.asarray(openness, float)
        seen = np.array(self.past) if self.past else openness[None]
        ref = np.sort(seen, 0)[int(0.7 * len(seen))]
        if self.usual is not None:      # squinting for long must not redefine open
            ref = np.maximum(ref, 0.75 * self.usual)
        self.ratio = openness / np.maximum(ref, 1e-6)
        self.closed = np.where(self.closed, self.ratio < REOPEN, self.ratio < CLOSE)

        # Is the gaze estimate usable on this frame?
        level = openness.mean() / max(np.median(seen[-10:].mean(1)), 1e-6)
        lowered = level < DROOP
        if lowered:
            if self._droop is None or self.closed.any():
                self._droop = t         # after a closure the lids pass half-open again on the way up
            if t - self._droop < DROOP_MAX or self.closed.any():
                self._hold = t + AFTER
            else:                       # lids settled lower: looking down, not blinking
                self.past.clear()
                self._droop = None
        else:
            self._droop = None
        if not self.closed.any() and t - self._sampled >= self.EVERY:
            self.past.append(openness)
            self._sampled = t
        return self

    def steady(self, t):
        return t >= self._hold


class Gestures:
    """Counts blinks. `update` returns the names of what just finished or started.

    blink-1 ... blink-4         a finished run of blinks
    long                        one closure between LONG[0] and LONG[1] seconds
    wink-left, wink-right       one eye closed on its own for WINK seconds
    """

    WINK = 0.20
    HOLD = 2.0              # seconds; the longest natural closure in 83 minutes was 1.55
    LONG = (0.40, 1.00)

    def __init__(self):
        self.reset()

    def reset(self):
        self._count = 0
        self._void = False      # the run holds a flicker or a hold, so it means nothing
        self._since = None      # both eyes closed since
        self._opened = -10.0
        self._solo = None       # [eye, since, reported]

    @property
    def idle(self):
        return self._count == 0 and self._since is None and self._solo is None

    @property
    def wink(self):
        """Eye held in a wink (0 right, 1 left), or None."""
        return self._solo[0] if self._solo and self._solo[2] else None

    def update(self, closed, t):
        out = []
        if closed.all():
            if self.wink is not None:       # the open eye blinks during a held wink
                return out
            if self._since is None:
                self._since = t
            self._solo = None
            return out
        if self._since is not None:         # the closure ends when the first lid opens
            shut = t - self._since
            self._since, self._opened = None, t
            self._count += 1
            self._void |= not SHORTEST <= shut <= SHORT
            if self._count == 1 and self.LONG[0] <= shut <= self.LONG[1]:
                out.append("long")
        if not closed.any():
            self._solo = None
        elif t - self._opened > GAP:        # a lid that is a little slow to open is not a wink
            eye = int(closed[1])
            if self._solo is None or self._solo[0] != eye:
                self._solo = [eye, t, False]
            elif not self._solo[2] and t - self._solo[1] >= self.WINK:
                self._solo[2] = True
                self._count, self._void = 0, False
                out.append(("wink-right", "wink-left")[eye])
        if self._count and t - self._opened > GAP:
            if not self._void:
                out.append(f"blink-{min(self._count, 4)}")
            self._count, self._void = 0, False
        return out
