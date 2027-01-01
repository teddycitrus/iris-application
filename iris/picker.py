"""Chooses between the buttons near the gaze, because gaze alone cannot.

Once the eyes rest, the things that can be clicked nearby are outlined. A single one is
selected at once. Several take turns: the cursor stops on each for a moment and goes round a few
times. A click goes to the selected one. Looking away ends it.
"""

import numpy as np

WAIT = 0.35         # seconds the eyes must rest before anything is looked up
STEP = 1.25         # seconds on each item
LOOPS = 3           # rounds before giving up
LIMIT = 6           # items at most, the nearest ones
GRACE = 0.30        # a blink this soon after a step was meant for the item before it
LEAVE = 0.6         # radii outside the group's box at which the gaze has left it
AGAIN = 2.0         # seconds after a click before the same place is looked up again
APART = 14          # px; items whose centres are closer than this are the same thing
INSET = 12          # px kept from the edge of an item too large to aim at its middle


class Item:
    """Something clickable: rect is (left, top, right, bottom) in pixels."""

    __slots__ = ("rect", "name", "spot", "element", "window", "target", "distance")

    def __init__(self, rect, name="", spot=None):
        self.rect, self.name, self.target, self.distance = tuple(rect), name, None, 0.0
        self.spot = spot            # where to click when its middle belongs to something else
        self.element = self.window = None       # what Windows knows it as, for the search

    def aim(self, point, radius):
        """Set where to click: the middle, or on large items the spot nearest to the gaze."""
        low, high = np.array(self.rect[:2], float), np.array(self.rect[2:], float)
        self.distance = float(np.linalg.norm(point - np.clip(point, low, high)))
        inset = np.minimum(INSET, (high - low) / 2)
        self.target = np.where(high - low > 2 * radius, np.clip(point, low + inset, high - inset), (low + high) / 2)
        if self.spot is not None:
            self.target = np.array(self.spot, float)
        return self

    @property
    def small(self):
        """Small enough that a click on it says where the user looked."""
        return max(self.rect[2] - self.rect[0], self.rect[3] - self.rect[1]) <= 200


class Picker:
    def __init__(self, radius, step=STEP, loops=LOOPS):
        self.radius, self.step, self.loops = radius, step, loops
        self.reset()

    def reset(self):
        self.items, self.at = [], 0
        self.wanted = None          # point to look up, or None
        self._rest = None           # when the eyes came to rest
        self._asked = None          # where the running or last lookup was made
        self._blocked = None        # (point, until): nothing is looked up near here for now
        self._since = self._shown = self._offered = 0

    @property
    def busy(self):
        """Whether a rest is being timed or a search is under way."""
        return self._rest is not None

    @property
    def current(self):
        return self.items[self.at] if self.items else None

    def __call__(self, point, jumped, t, hold=False):
        """Where the cursor belongs, or None to follow the gaze. `hold`: a blink is under way."""
        point = np.asarray(point, float)
        if self.items:
            if hold:
                self._since = t             # a blink that led nowhere starts the turn again
            elif self._outside(point) > LEAVE * self.radius:
                self._stop(None)
            else:
                self._advance(t)
            if self.items:
                return self.current.target
        if jumped or self._rest is None:
            self._rest, self._asked = t, None
        if self._blocked:
            place, until = self._blocked
            if t < until and np.linalg.norm(point - place) < self.radius:
                return None
            self._blocked = None
        if self._asked is None and t - self._rest >= WAIT and not hold:
            self._asked = self.wanted = point.copy()
        return None

    def offer(self, items, t):
        """Items found around the point that was asked for."""
        if self._asked is None or self.items:
            return
        near = []
        for item in sorted((i.aim(self._asked, self.radius) for i in items), key=lambda i: i.distance):
            if item.distance <= self.radius and all(np.linalg.norm(item.target - o.target) > APART for o in near):
                near.append(item)
        near = near[:LIMIT]
        if not near:
            return
        # Reading order, entered at the nearest one: what the user most likely means comes first.
        height = np.median([i.rect[3] - i.rect[1] for i in near])
        order = sorted(near, key=lambda i: (round(i.target[1] / max(height, 1)), i.target[0]))
        first = order.index(near[0])
        self.items, self.at, self._shown, self._since = order[first:] + order[:first], 0, 0, t
        self._offered = t

    def selected_for(self, t):
        """Seconds since the outlines appeared."""
        return t - self._offered if self.items else 0.0

    def choose(self, t):
        """The item meant by a blink that starts now."""
        if not self.items:
            return None
        if len(self.items) > 1 and t - self._since < GRACE and self._shown > 0:
            self.at, self._shown = (self.at - 1) % len(self.items), self._shown - 1
        self._since = t
        return self.current

    def done(self, t):
        """The click was made: back to following the gaze."""
        self._stop(t + AGAIN)

    def _stop(self, until):
        place = self.current.target if self.items else self._asked
        self.items, self.wanted = [], None
        self._blocked = None if until is None or place is None else (np.array(place), until)
        self._rest = self._asked = None

    def _outside(self, point):
        box = np.array([i.rect for i in self.items], float)
        return float(np.linalg.norm(point - np.clip(point, box[:, :2].min(0), box[:, 2:].max(0))))

    def _advance(self, t):
        if len(self.items) == 1 or t - self._since < self.step:
            return
        self._shown += 1
        if self._shown >= self.loops * len(self.items):
            self._stop(np.inf)          # nothing was chosen: quiet until the eyes go elsewhere
            return
        self.at, self._since = (self.at + 1) % len(self.items), t
