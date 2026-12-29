"""Fine control: the eyes choose the place, a slight turn of the head corrects the last bit.

Webcam gaze is off by one or two degrees, more than a small button. The head can be read ten
times more precisely. Once the eyes rest, turning the head a little past a dead angle moves
the cursor slowly in that direction, while the gaze estimate itself is held.
"""

import numpy as np

GAIN = 20.0         # px per degree on a 1920 px wide screen
SLACK = 1.5         # degrees of natural head sway that do nothing
SETTLE = 0.5        # seconds after a look before the head counts; heads trail the eyes
FORGET = 3.0        # seconds over which slow posture drift is absorbed
RELEASE = 220.0     # px (at 1920) the gaze must jump to leave a nudged spot
NEUTRAL = 0.4       # seconds back inside the slack that end a nudge


class Nudge:
    def __init__(self, width=1920):
        self.unit = width / 1920
        self.reset()

    def reset(self):
        self.active = False
        self._since = None      # start of the current fixation
        self._head = self._rest = self._anchor = self._gaze = self._calm = None

    def __call__(self, point, jumped, head, t):
        """Cursor for this frame, from the gaze point, whether it just jumped, and (yaw, pitch)."""
        head = np.asarray(head, float)
        dt = 0.0 if self._since is None else max(0.0, min(0.1, t - self._t))
        self._t = t
        self._head = head if self._head is None else self._head + 0.45 * (head - self._head)
        if self.active and np.linalg.norm(point - self._gaze) > RELEASE * self.unit:
            self.active, jumped = False, True
        if self._since is None or (jumped and not self.active):
            self._since, self._rest = t, None
        if t - self._since < SETTLE:
            return point
        if self._rest is None:
            self._rest = self._head.copy()
        turn = self._head - self._rest
        size = float(np.hypot(*turn))
        if size <= SLACK:
            if not self.active:
                self._rest += (self._head - self._rest) * dt / FORGET
                return point
            self._calm = self._calm or t
            if t - self._calm > NEUTRAL:
                self.active, self._since = False, t
                self._rest = None
                return point
            return self._anchor
        self._calm = None
        if not self.active:
            self.active, self._anchor, self._gaze = True, point.copy(), point.copy()
        return self._anchor + turn * (1 - SLACK / size) * GAIN * self.unit
