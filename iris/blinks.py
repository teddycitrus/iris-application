"""Turns lid movement into blinks, winks and long closures.

A natural blink is over in a tenth of a second, and between two quick ones the eye hardly opens. The camera sees it in two or three frames, often
without one in which the eye is shut. So blinks are told by the quick dip and rise of both lids,
and only winks and long closures by how far shut an eye is.

Looking at the bottom of the screen lowers the lids to about half, which leaves half as much to close.
A dip is therefore measured against where the lids were just before, never against wide open.
"""

from collections import deque

import numpy as np

CLOSE = 0.40        # an eye counts as closed below this share of its usual opening; looking down is 0.5
REOPEN = 0.50
DROOP = 0.80        # below this share of the recent opening the gaze estimate is not trusted
DROOP_MAX = 0.10    # seconds; a longer partial droop means the user is looking down
AFTER = 0.10        # seconds the gaze needs to recover once the lids are back up
GAP = 0.35          # longest pause between the blinks of one gesture
SHORT = 0.50        # a dip up to this long is a blink
FALL = 0.30         # drop that starts a dip, as a share of the opening just before
OPEN = 0.60         # share of the drop that has to come back before the dip is over
DEPTH = 0.50        # least drop of a blink, average of both eyes
EACH = 0.25         # and of either eye alone
RECENT = 0.25       # seconds of opening a drop is measured from
BOUNCE = 0.09       # rise and new fall inside a dip that make it two blinks: quick ones hardly open the eye between
WITHIN = 0.75       # a dip with several blinks may last this long
LEAST = 0.45        # share of the usual opening below which drops are no longer scaled up: it would be noise
REST = 0.14         # seconds of even lids inside a dip that mean looking down, not blinking
EVEN = 0.07         # movement that still counts as even
SHUT = 0.20         # shut for this long with a HINT of opening in the middle is two blinks: a slow camera
HINT = 0.02         # shows hardly more than that of the moment between them
LEDGE = 0.08        # lids that stop this long on their way down and fall again blinked twice: seconds,
FLAT = 0.16         # the most they move in that time and
STEP = 0.20         # the least they fall after it, as shares of the dip


class Lids:
    """Follows how open each eye is, relative to how open it usually is."""

    MEMORY = 30     # open-eye readings kept, one every EVERY seconds
    EVERY = 0.1

    def __init__(self, usual=None):
        self.depth = DEPTH
        self.usual = None if usual is None else np.asarray(usual, float)
        self.reset()

    def reset(self):
        self.past = deque(maxlen=self.MEMORY)
        self._sampled = -1.0
        self.closed = np.array([False, False])
        self.ratio = np.ones(2)
        self._droop = None
        self._hold = -1.0
        self.dip = False            # both lids are on their way down or up again
        self.blinked = 0.0          # how deep the blink was that ended on this frame, or 0
        self.times = 0              # and how many blinks there were in that dip
        self._levels = deque()      # (time, right, left) of the last moments
        self._wide = deque(maxlen=self.MEMORY)      # openings outside of dips: what a drop is measured in
        self._noted = -1.0
        self._top = self._low = None
        self._dipped = 0.0
        self._turn = self._parts = 0        # last turning point inside the dip, and minima so far
        self._falling = True

    def update(self, openness, t):
        openness = np.asarray(openness, float)
        seen = np.array(self.past) if self.past else openness[None]
        ref = np.sort(seen, 0)[int(0.7 * len(seen))]
        if self.usual is not None:      # squinting for long must not redefine open
            ref = np.maximum(ref, 0.75 * self.usual)
        self.ratio = openness / np.maximum(ref, 1e-6)
        self.closed = np.where(self.closed, self.ratio < REOPEN, self.ratio < CLOSE)
        if self.closed.any():           # with low lids one eye passes the limit before the other: no wink
            self.closed = self.ratio < REOPEN
        self._follow(openness, t)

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

    def _follow(self, openness, t):
        """Watch for a dip of both lids, relative to where they were just before."""
        self.blinked, self.times = 0.0, 0
        if not self.dip:
            # Its own reference: the one above starts over when the lids seem to have settled lower,
            # which happens between two quick blinks.
            if not self._wide or t - self._noted >= self.EVERY:
                self._wide.append(openness)
                self._noted = t
            self._unit = np.sort(self._wide, 0)[int(0.7 * len(self._wide))]
            if self.usual is not None:
                self._unit = np.maximum(self._unit, 0.75 * self.usual)
            self._unit = np.maximum(self._unit, 1e-6)
        level = np.minimum(openness / self._unit, 1.1)
        if not self.dip:
            while self._levels and t - self._levels[0][0] > RECENT:
                self._levels.popleft()
            if self._levels:
                top = np.max([v for _, v in self._levels], 0)
                scale = np.maximum(top, LEAST)
                if ((top - level) / scale).mean() > FALL:
                    self.dip, self._top, self._low, self._dipped = True, top / scale, level / scale, t
                    self._scale, self._path = scale, [(t, (level / scale).mean())]
                    self._falling, self._turn, self._parts = True, self._path[0][1], 1
            self._levels.append((t, level.copy()))
            return
        part = level / self._scale
        self._low = np.minimum(self._low, part)
        now = part.mean()
        self._path.append((t, now))
        if self._falling:
            self._turn = min(self._turn, now)
            if now > self._turn + BOUNCE:
                self._falling, self._turn = False, now
        else:
            self._turn = max(self._turn, now)
            if now < self._turn - BOUNCE:
                self._falling, self._turn, self._parts = True, now, self._parts + 1
        if self._parts == 1 and self._rests(t):     # a blink may follow at once, measured from here
            self._over(level, t)
            return
        drop, short = self._top - self._low, SHORT if self._parts == 1 else WITHIN
        if (part - self._low).mean() >= OPEN * drop.mean():
            if self._parts == 1 and self._double(drop.mean()):
                self._parts, short = 2, WITHIN
            if drop.mean() >= self.depth and drop.min() >= EACH * self.depth / DEPTH and t - self._dipped <= short:
                self.blinked, self.times = float(drop.mean()), self._parts
        elif t - self._dipped <= short:
            return
        self._over(level, t)        # up again, or down for so long that the user is looking down

    def _over(self, level, t):
        self.dip = False
        self._levels.clear()
        self._levels.append((t, level.copy()))

    def _rests(self, t):
        """The lids have come to rest lower than before, but not shut."""
        last = [v for at, v in self._path if at >= t - REST]
        return t - self._path[0][0] >= REST and len(last) >= 3 and max(last) - min(last) < EVEN \
            and min(last) > 0.5 * self._top.mean()

    def _double(self, drop):
        """Two blinks in one dip: a second fall on the way down, or shut for long with a trace of the eye opening between."""
        at, v = np.array(self._path).T
        for i in range(int(v.argmin())):
            if v[i] - v[i + 1] > STEP * drop and (v[:i][at[i] - at[:i] >= LEDGE] - v[i] < FLAT * drop).any():
                return True
        shut = np.flatnonzero(v < v.min() + 0.35 * drop)
        if len(shut) < 4 or at[shut[-1]] - at[shut[0]] < SHUT:
            return False
        v = v[shut[0]:shut[-1] + 1]
        return max(min(v[i] - v[:i].min(), v[i] - v[i + 1:].min()) for i in range(1, len(v) - 1)) >= HINT


class Practice:
    """Learns from a few double blinks how deep and how close together this user's blinks are."""

    LOOSE = 0.28            # depth accepted while learning
    APART = 0.60            # longest pause accepted while learning

    def __init__(self):
        self.pairs = []         # (shallower depth, pause) of each double blink
        self._run = []          # (start, end, depth) of blinks that belong together
        self._start = None

    def update(self, dip, blinked, t, times=1):
        if dip and self._start is None:
            self._start = t
        if blinked:
            self._run += [(self._start or t, t, blinked)] * times
        if not dip:
            self._start = None
            if self._run and t - self._run[-1][1] > self.APART:
                if len(self._run) == 2:
                    (_, end, a), (start, _, b) = self._run
                    self.pairs.append((min(a, b), max(0.0, start - end)))
                self._run = []
        return len(self.pairs)

    def result(self):
        """{"depth", "gap"} that fit these blinks with some room, or None after too few."""
        if len(self.pairs) < 3:
            return None
        depth, pause = np.array(self.pairs).T
        return {"depth": float(np.clip(0.75 * np.percentile(depth, 20), 0.30, 0.55)),
                "gap": float(np.clip(1.3 * np.percentile(pause, 80) + 0.05, 0.30, 0.50))}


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
        self.gap = GAP
        self.reset()

    def reset(self):
        self._count = 0
        self._void = False      # the run holds a long closure, so it means nothing
        self._ended = -10.0     # when the last blink of the run was over
        self._dip = False
        self._since = None      # both eyes closed since
        self._opened = -10.0
        self._solo = None       # [eye, since, reported]

    @property
    def idle(self):
        return self._count == 0 and not self._dip and self._since is None and self._solo is None

    @property
    def wink(self):
        """Eye held in a wink (0 right, 1 left), or None."""
        return self._solo[0] if self._solo and self._solo[2] else None

    def update(self, closed, t, dip=False, blinked=0.0, times=1):
        """`closed`: per eye; `dip`, `blinked`, `times`: from Lids."""
        out = []
        if blinked and self.wink is None:
            self._count += times
            self._ended = t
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
            if shut > SHORT:
                self._void, self._ended = True, t
            if self._count <= 1 and self.LONG[0] <= shut <= self.LONG[1]:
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
        self._dip = dip
        if (self._count or self._void) and not dip and t - self._ended > self.gap:
            if not self._void:
                out.append(f"blink-{min(self._count, 4)}")
            self._count, self._void = 0, False
        return out
