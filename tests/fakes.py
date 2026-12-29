"""A simulated person and a simulated desktop, so the app can be tested without a camera."""

import time

import numpy as np

from iris.calibration import NAMES
from iris.tracker import Sample

PERSON = np.zeros(len(NAMES))
PERSON[:] = 0.04, -0.03, 0.12, -0.2, 0.01, 0.8, -1.0, 0.05, -0.06, 0.0, 0.05, 0.25


def look_at(target_cm, pose, params=PERSON):
    """Gaze ray that this person's eyes produce when they look at a screen point (cm)."""
    kx, ky, lens, ax, ay, ox, oy, gx, gy, size, hx, hy = params
    x, y = np.asarray(target_cm) * np.exp(-size) - [ox, oy]
    point = x * np.array([np.cos(ay), 0, np.sin(ay)]) + y * np.array([0, np.cos(ax), np.sin(ax)])
    turn = np.radians(pose[3:])
    d = point - np.asarray(pose[:3]) * [1, 1, np.exp(lens)]
    yaw = (np.arctan2(d[0], -d[2]) - kx) / (1 + gx) - hx * turn[0]
    pitch = (np.arctan2(d[1], np.hypot(d[0], d[2])) - ky) / (1 + gy) - hy * turn[1]
    return np.array([np.sin(yaw) * np.cos(pitch), np.sin(pitch), -np.cos(yaw) * np.cos(pitch)])


class FakeTracker:
    """Looks at whatever `target()` returns (px), 200 ms late, with realistic noise."""

    def __init__(self, target, px, cm, fps=30, noise_deg=0.8, seed=0, params=PERSON):
        self.target, self.px, self.cm, self.fps = target, np.array(px, float), np.array(cm), fps
        self.noise, self.rng, self.params = np.radians(noise_deg), np.random.default_rng(seed), params
        self.past, self.ar = [], np.zeros(2)

    def read(self, timeout=1.0):
        time.sleep(1 / self.fps)
        t = time.perf_counter()
        self.past.append((t, np.array(self.target(), float)))
        old = [p for s, p in self.past if t - s >= 0.2]
        aim = old[-1] if old else self.past[0][1]
        pose = np.array([np.sin(t) * 1.5, -8 + np.cos(t * 0.7), 52 + np.sin(t * 0.3) * 2, 4 * np.sin(t), 4 * np.cos(t)])
        cm = (self.px[0] / 2 - aim[0]) * self.cm[0] / self.px[0], aim[1] * self.cm[1] / self.px[1]
        d = look_at(cm, pose, self.params)
        self.ar = 0.6 * self.ar + 0.8 * self.rng.normal(0, self.noise, 2)
        d = d + [self.ar[0], self.ar[1], 0]
        return Sample(t, d / np.linalg.norm(d), pose, np.array([0.9, 0.9]), np.array([False, False]), True, 0.0)


class FakeDesktop:
    """Records what the app does instead of doing it."""

    def __init__(self, at=(960, 600)):
        self.at, self.log, self.button = tuple(at), [], False

    def move(self, x, y):
        self.at = int(round(x)), int(round(y))

    def cursor(self):
        return self.at

    def click(self, button):
        self.log.append(("click", button, self.at))

    def press(self, down):
        self.log.append(("press", down, self.at))

    def scroll(self, amount):
        self.log.append(("scroll", amount))

    def alt_tab(self):
        self.log.append(("alt_tab",))

    def type_text(self, text):
        self.log.append(("type", text))

    def tone(self, *notes):
        self.log.append(("tone",))

    def left_button_down(self):
        return self.button
