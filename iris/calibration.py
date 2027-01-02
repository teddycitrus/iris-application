"""Per-user screen model: turns a gaze ray into a point on the screen.

The gaze ray is intersected with the screen plane, so moving the head is handled by
geometry. What differs between people and desks is a handful of physical numbers (how the
eye's true axis sits, camera tilt, lens, offsets, and how much a turned head misleads the
gaze network). Those are fitted from calibration samples, starting from sensible values and
moving away only as far as the data insists.

A `pose` is five numbers: eye position in cm (x, y, z), head yaw and pitch in degrees.
"""

import json
import time

import numpy as np

from .runtime import data_dir

VERSION = 4             # raise when the gaze networks or the parameters change: old fits are then wrong
#          eye axis    lens   tilt        offset cm   gain        size    head turn
NAMES = ("kx", "ky", "lens", "ax", "ay", "ox", "oy", "gx", "gy", "size", "hx", "hy")
SPREAD = np.array([0.05, 0.05, 0.25, 0.20, 0.05, 3.0, 3.0, 0.12, 0.12, 0.05, 0.20, 0.20])
SIZE = NAMES.index("size")
SAMPLE_NOISE = 4.0      # cm; one dot is wrong by about 2 cm, but trusting dots less extrapolates better
KNOWN_NOISE = 2.5       # cm; the same once earlier calibrations say how this user looks from other seats
MEMORY_NOISE = 7.5      # cm; dots of those earlier calibrations. Trusted more, they pull the cursor to where it was then
MEMORY_DOTS = 80        # more dots than this count less each, so old sittings never outvote the new one
SESSIONS = 6            # calibrations remembered
WORTH = 150.0           # px at 1920; one that came out worse is not remembered
SHIFT = 2.0             # cm; how far a way of sitting may move the cursor beyond what the geometry explains
SHIFT_NOISE = 2.5       # cm; how much of a dot's miss is chance and not the way of sitting
POSTURE = np.array([0.2, 4.0, 12.0])    # log distance, eye height in cm and head pitch that make it another way of sitting
TURNED = 10.0           # degrees; dots seen with the head turned this far say nothing about sitting
CLICK_NOISE = 1.2       # cm; clicks are recent, so they outweigh the original calibration
FLATTEST = 0.4          # cosine; a screen is not looked at from a flatter angle than this
HUBER = 1.0             # samples further off than this many deviations lose influence
MAX_CLICKS = 40
MAX_MEMORY = 600        # rows of earlier sittings kept in a calibration, the newest


def project(p, direction, pose):
    """Screen point in cm (x right as the camera sees it, y down) for each gaze ray."""
    kx, ky, lens, ax, ay, ox, oy, gx, gy, size, hx, hy = p
    turn = np.radians(pose[:, 3:])
    yaw = np.arctan2(direction[:, 0], -direction[:, 2]) + hx * turn[:, 0]
    pitch = np.arctan2(direction[:, 1], np.hypot(direction[:, 0], direction[:, 2])) + hy * turn[:, 1]
    yaw, pitch = yaw * (1 + gx) + kx, pitch * (1 + gy) + ky
    yaw, pitch = np.clip(yaw, -1.2, 1.2), np.clip(pitch, -1.0, 1.0)
    ray = np.stack([np.sin(yaw) * np.cos(pitch), np.sin(pitch), -np.cos(yaw) * np.cos(pitch)], 1)
    eye = pose[:, :3] * [1, 1, np.exp(lens)]
    right = np.array([np.cos(ay), 0, np.sin(ay)])
    down = np.array([0, np.cos(ax), np.sin(ax)])
    normal = np.cross(right, down)
    along = np.minimum(ray @ normal, -FLATTEST) # never let a stray ray run parallel to the screen
    hit = eye - ray * (eye @ normal / along)[:, None]
    return np.stack([hit @ right + ox, hit @ down + oy], 1) * np.exp(size)


def solve(direction, pose, target, noise, start=None, spread=None):
    """Maximum a posteriori fit: Levenberg-Marquardt with a Huber loss and a zero-mean prior.

    A step is only taken when it improves the fit, so bad data can end in a poor model but
    never in one that is worse than the starting values.
    """
    spread = SPREAD if spread is None else spread
    noise = np.broadcast_to(np.asarray(noise, float), (len(target),))

    def residuals(p):
        r = target - project(p, direction, pose)
        return r, np.linalg.norm(r, axis=1) / noise

    def cost(p):
        e = residuals(p)[1]
        return np.where(e < HUBER, e * e / 2, HUBER * (e - HUBER / 2)).sum() + ((p / spread) ** 2).sum() / 2

    p = np.zeros(len(NAMES))
    if start is not None and cost(start) < cost(p):
        p = start.copy()
    best, damping, nudges = cost(p), 1e-3, 1e-4 * np.eye(len(p))
    for _ in range(60):
        r, e = residuals(p)
        jac = np.stack([(project(p + d, direction, pose) - project(p - d, direction, pose)) / 2e-4
                        for d in nudges], 2)
        w = np.minimum(1, HUBER / np.maximum(e, 1e-9)) / noise ** 2
        a = np.einsum("nik,nij,n->kj", jac, jac, w) + np.diag(1 / spread ** 2)
        b = np.einsum("nik,ni,n->k", jac, r, w) - p / spread ** 2
        while damping < 1e8:
            step = np.linalg.solve(a + damping * np.diag(np.diag(a)), b)
            now = cost(p + step)
            if now < best:
                break
            damping *= 5
        else:
            break
        p, gain, best, damping = p + step, best - now, now, damping / 5
        if gain < 1e-6 * best:
            break
    return p


def posture(pose):
    pose = np.asarray(pose, float)
    return np.stack([np.log(pose[:, 2]), pose[:, 1], pose[:, 4]], 1) / POSTURE


class ScreenModel:
    """Fitted mapping for one user, one screen and one camera position."""

    def __init__(self, screen_px, screen_cm, memory=()):
        self.px = np.asarray(screen_px, float)
        self.cm = np.asarray(screen_cm, float)
        self.params = np.zeros(len(NAMES))
        self.facing = np.zeros(5)       # how the head was turned during calibration
        self.samples = []       # (direction, pose, target cm, noise)
        self._remember(memory)
        self.clicks = []
        self.seats = None       # (posture, screen point, weight) of the dots, see `shift`
        self.noise_px = np.array([60.0, 60.0])
        self.error_px = None
        self.eyes_open = None   # usual lid gap of each eye, cm
        self.distance = None
        self.blink = None       # how this user blinks: {"depth", "gap"}
        self.network = None     # which gaze network the samples came from
        self.made = time.time()     # when the user last looked at dots for it

    def _remember(self, rows):
        noise = MEMORY_NOISE * max(1.0, len(rows) / MEMORY_DOTS) ** 0.5
        self.memory = [(*r[:3], noise) for r in rows]       # samples from earlier calibrations

    def to_cm(self, px):
        px = np.atleast_2d(np.asarray(px, float))
        return np.stack([(self.px[0] / 2 - px[:, 0]) * self.cm[0] / self.px[0],
                         px[:, 1] * self.cm[1] / self.px[1]], 1)

    def to_px(self, cm):
        return np.stack([self.px[0] / 2 - cm[:, 0] * self.px[0] / self.cm[0],
                         cm[:, 1] * self.px[1] / self.cm[1]], 1)

    def __call__(self, direction, pose):
        single = np.ndim(direction) == 1
        pose = np.atleast_2d(pose)
        out = project(self.params, np.atleast_2d(direction), pose - self.facing)
        out = self.to_px(out + self.shift(out, pose))
        return out[0] if single else out

    def shift(self, cm, pose):
        """What the geometry gets wrong for this way of sitting: the misses of the dots, those seen from a
        similar seat counting most. It fades from one posture to the next, so nothing ever jumps."""
        return 0.0 if self.seats is None else self._alike(posture(pose), cm, *self.seats[:2]) @ self.seats[2]

    def _alike(self, seat, cm, seats, cms):
        near = np.exp(-((seat[:, None] - seats[None]) ** 2).sum(2) / 2)
        half = self.cm / 2
        spot = lambda c: (c - [0, half[1]]) / half
        return SHIFT ** 2 * near * (1 + spot(cm) @ spot(cms).T)

    def _learn_shift(self):
        self.seats = None
        rows = [r for r in self.samples + self.clicks if abs(r[1][3] - self.facing[3]) < TURNED]
        if not rows:
            return
        d, o, t = (np.array([r[i] for r in rows]) for i in range(3))
        cm, seat = project(self.params, d, o - self.facing), posture(o)
        noise = np.array([min(r[3], SHIFT_NOISE) for r in rows])
        noise *= np.maximum(1, np.linalg.norm(t - cm, axis=1) / (2 * noise)) ** 2       # a dot far off was not looked at
        self.seats = seat, cm, np.linalg.solve(self._alike(seat, cm, seat, cm) + np.diag(noise ** 2), t - cm)

    def fit(self, samples=None):
        """`samples` holds (direction, pose, target px); clicks learned later are kept apart."""
        if samples is not None:
            self.facing[3:] = np.median([o[3:] for _, o, _ in samples], 0)
            noise = KNOWN_NOISE if self.memory else SAMPLE_NOISE
            self.samples = [(np.asarray(d, float), np.asarray(o, float), self.to_cm(t)[0], noise)
                            for d, o, t in samples]
            self.clicks = []
        rows = self.samples + self.clicks + self.memory
        d, o, t = (np.array([r[i] for r in rows]) for i in range(3))
        self.params = solve(d, o - self.facing, t, [r[3] for r in rows], start=self.params)
        self._learn_shift()
        return self

    def next_sitting(self, samples):
        """Start over from a few dots, with everything known so far as memory."""
        self._remember((self.memory + self.samples + self.clicks)[-MAX_MEMORY:])
        return self.fit(samples)

    def add_click(self, direction, pose, px, limit_px=350.0):
        """Learn from a click made with the real mouse, where the user was surely looking."""
        if np.linalg.norm(self(direction, pose) - px) > limit_px:
            return False
        self.clicks.append((np.asarray(direction, float), np.asarray(pose, float),
                            self.to_cm(px)[0], CLICK_NOISE))
        self.clicks = self.clicks[-MAX_CLICKS:]
        self.fit()
        return True

    def save(self, path=None):
        pack = lambda rows: [[r[0].tolist(), r[1].tolist(), r[2].tolist(), r[3]] for r in rows]
        data = {
            "version": VERSION, "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "made": self.made,
            "px": self.px.tolist(), "cm": self.cm.tolist(), "params": self.params.tolist(),
            "facing": self.facing.tolist(),
            "noise_px": np.asarray(self.noise_px).tolist(), "error_px": self.error_px,
            "eyes_open": None if self.eyes_open is None else np.asarray(self.eyes_open).tolist(),
            "distance": self.distance, "network": self.network, "blink": self.blink, "samples": pack(self.samples), "clicks": pack(self.clicks),
            "memory": pack(self.memory),
        }
        path = path or default_path()
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, screen_px, path=None, network=None):
        """The saved model, or None when there is none for this screen and gaze network."""
        path = path or default_path()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if data["version"] != VERSION or data["px"] != [float(v) for v in screen_px] or data["network"] != network:
                return None
            m = cls(data["px"], data["cm"])
            unpack = lambda rows: [(np.array(d), np.array(o), np.array(t), n) for d, o, t, n in rows]
            m.params, m.facing = np.array(data["params"]), np.array(data["facing"])
            m.noise_px = np.array(data["noise_px"])
            m.error_px, m.distance, m.network = data["error_px"], data["distance"], network
            m.blink = data.get("blink")
            m.made = data.get("made", 0.0)
            m.eyes_open = None if data["eyes_open"] is None else np.array(data["eyes_open"])
            m.samples, m.clicks = unpack(data["samples"]), unpack(data["clicks"])
            m.memory = unpack(data.get("memory", []))
            m._learn_shift()
            return m
        except (OSError, ValueError, KeyError, TypeError):
            return None


def default_path():
    return data_dir() / "calibration.json"


def recall(screen_px, network, path=None):
    """Dots of earlier calibrations with this screen and gaze network. One calibration sees one way of
    sitting; together they show how the head, the camera and the eyes of this user play together."""
    path = path or data_dir() / "history.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["network"] != network or data["px"] != [float(v) for v in screen_px]:
            return []
        return [(np.array(d), np.array(o), np.array(t)) for s in data["sessions"] for d, o, t in s["samples"]]
    except (OSError, ValueError, KeyError, TypeError):
        return []


def remember(model, network, path=None):
    """Keep a good calibration for the ones to come."""
    path = path or data_dir() / "history.json"
    if model.error_px is None or model.error_px > WORTH * model.px[0] / 1920:
        return False
    sessions, px = [], [float(v) for v in model.px]
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["network"] == network and data["px"] == px:
            sessions = data["sessions"]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    kept = [s for s in sessions if s.get("keep")]           # recordings made on purpose are never pushed out
    new = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "error_px": model.error_px,
           "samples": [[r[0].tolist(), r[1].tolist(), r[2].tolist()] for r in model.samples]}
    sessions = kept + ([s for s in sessions if not s.get("keep")] + [new])[-SESSIONS:]
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"network": network, "px": px, "sessions": sessions}), encoding="utf-8")
    tmp.replace(path)
    return True


def condense(rows):
    """One robust (direction, pose) from many frames at one target, and which frames it used."""
    d = np.array([r[0] for r in rows])
    o = np.array([r[1] for r in rows])
    mid = np.median(d, 0)
    off = np.linalg.norm(d - mid, axis=1)
    keep = off <= 2.5 * np.median(off) + 1e-9
    mean = d[keep].mean(0)
    return mean / np.linalg.norm(mean), o[keep].mean(0), keep
