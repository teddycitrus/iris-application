"""Turns noisy gaze samples into a cursor path.

Eyes do not glide. They rest on a point (fixation) and then jump (saccade), so a
low-pass filter is always wrong: slow enough to hide noise means slow to arrive.
Instead the resting point is averaged for as long as the eyes rest, and a
likelihood-ratio test decides when they have moved.
"""

import math

import numpy as np


def _mean_variance(n, corr):
    """Variance of the mean of n samples whose noise carries over from frame to frame."""
    k = np.arange(1, n + 1)
    return ((1 + corr) / (1 - corr) - 2 * corr * (1 - corr ** k) / (k * (1 - corr) ** 2)) / k


class FixationFilter:
    """Average of the current fixation, restarted when recent samples disagree with older ones.

    noise   spread of the gaze estimate while the eye rests, (x, y) in pixels
    jump    evidence needed to accept a new resting point; higher is steadier and slower
    """

    MEMORY = 75         # samples averaged at most, so slow drift is followed
    RECENT = 6          # longest run of new samples tested against the older ones
    CORR = 0.6          # frame-to-frame correlation of webcam gaze noise, measured
    AGREE = 0.5         # the two newest samples must both reach this share of a jump
    SETTLED = 15        # samples after which a fixation counts as settled
    BAND = 0.30         # once settled, wander smaller than this share of the noise is not shown
    GAP = 0.5           # seconds without samples after which the past is dropped
    STARE = 60          # samples into a fixation after which the point no longer sinks: lids droop, eyes do not

    def __init__(self, noise=(50.0, 50.0), jump=24.0):
        self.base = np.asarray(noise, float)
        self.jump = jump
        self.var = np.r_[np.inf, _mean_variance(self.MEMORY, self.CORR)]
        self.reset()

    def reset(self):
        self.buf = np.zeros((0, 2))
        self.t = None
        self.saccade = False        # True on the frame where a new fixation was accepted
        self.point = None
        self.age = 0                # samples in the current fixation

    def __call__(self, z, t):
        z = np.asarray(z, float)
        if self.t is not None and t - self.t > self.GAP:
            self.reset()
        self.t = t
        self.buf = np.vstack([self.buf, z])[-self.MEMORY:]
        n = len(self.buf)
        k = self._changed(n)
        self.saccade = k > 0
        self.age += 1
        if k:
            self.buf = self.buf[-k:]
            n = self.age = k
        before = self.point
        w = np.arange(1.0, n + 1)       # newer samples count more: the first may be mid-flight
        mean = w @ self.buf / w.sum()
        if n <= self.SETTLED:
            self.point = mean
        else:
            # Like slack in a gear: rest inside the band, get pushed smoothly at its edge. Unlike
            # a deadzone there is never a hop.
            pull = mean - self.point
            size = math.hypot(*pull)
            band = self.BAND * self.base.mean()
            if size > band:
                self.point = self.point + pull * (1 - band / size)
        if self.age > self.STARE and before is not None:
            self.point = np.array([self.point[0], min(self.point[1], before[1])])
        return self.point.copy()

    def _changed(self, n):
        """Length of the newest run that belongs to a new resting point, or 0."""
        if n < 3:
            return 0
        x = self.buf / self.base
        total = np.cumsum(x[::-1], 0)               # sums of the newest 1, 2, 3 ... samples
        k = np.arange(2, min(self.RECENT, n - 1) + 1)
        new = total[k - 1] / k[:, None]
        old = (total[-1] - total[k - 1]) / (n - k)[:, None]
        step = new - old
        size = (step ** 2).sum(1)
        score = size / (self.var[k] + self.var[n - k])
        # One wild sample among good ones also shifts the mean, so both newest must agree.
        for sample in x[-2:]:
            score[((sample - old) * step).sum(1) < self.AGREE * size] = 0
        best = int(score.argmax())
        return int(k[best]) if score[best] > self.jump else 0


class Glide:
    """Critically damped follower that draws the path between targets at display rate."""

    def __init__(self, tau=0.035):
        self.tau = tau
        self.reset()

    def reset(self, pos=None):
        self.pos = None if pos is None else np.asarray(pos, float).copy()
        self.vel = np.zeros(2)

    def __call__(self, target, dt):
        target = np.asarray(target, float)
        if self.pos is None:
            self.pos = target.copy()
            return self.pos.copy()
        w = 1.0 / self.tau
        e = math.exp(-w * dt)
        d = self.pos - target
        a = self.vel + w * d
        self.pos = target + (d + a * dt) * e
        self.vel = (self.vel - w * a * dt) * e
        return self.pos.copy()
