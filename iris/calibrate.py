"""Fullscreen calibration: follow a moving dot, look at a few still ones, circle the head, lean, check."""

import copy
import time
import tkinter as tk
from collections import deque

import numpy as np

from .blinks import Practice
from .calibration import ScreenModel, condense
from .tracker import TrackerThread

LOOP = [(0.05, 0.06), (0.95, 0.06), (0.95, 0.94), (0.05, 0.94), (0.05, 0.06)]
DOTS = [(0.27, 0.28), (0.73, 0.28), (0.5, 0.5), (0.73, 0.72), (0.27, 0.72)]
CHECKS = [(0.3, 0.45), (0.82, 0.2), (0.62, 0.8), (0.16, 0.22), (0.86, 0.6)]
REFRESH = [(0.5, 0.5), (0.14, 0.18), (0.86, 0.18), (0.86, 0.82), (0.14, 0.82)]

TRAVEL = 0.40           # seconds the dot takes to move
SETTLE = 0.40           # seconds ignored after it lands, while the eyes catch up
COLLECT = 0.70          # shortest time samples are taken for
SAMPLES = 12            # and the fewest samples accepted
PATIENCE = 4.0          # seconds after which a dot without enough samples is skipped
BLINKS, BLINK_TIME = 5, 20.0     # double blinks to practise, and seconds after which it goes on without
HEAD_TIME = 7.0
LEAN_TIME = 8.0         # people sit back after calibrating, and that shifts everything unless it was seen
SPEED = 300             # px per second of the moving dot on a 1920 px wide screen
LAGS = np.arange(0.0, 0.31, 0.05)       # seconds the eyes and the camera may trail the dot
GIVE_UP = 60.0          # seconds without a face after which the window closes instead of covering the screen
DIM = 24.0              # frames per second; the camera slows down below this when it lacks light
GOOD_PX, POOR_PX = 130, 220     # on a 1920 px wide screen

BG, DOT, RING, HINT, TEXT, ACCENT = "#17191c", "#ffffff", "#4f5661", "#949dab", "#d5d9df", "#5fb3ff"


def rows_of(visits):
    """One robust (direction, pose, target) per visit that has enough samples."""
    return [(*condense([(s.direction, s.pose) for s in seen])[:2], xy) for xy, seen in visits if len(seen) >= 5]


def fit_session(px, cm, track, followed, visits, moves, checks, memory=()):
    """Fit everything, measure the error on the check dots before they are added.

    track: (time, x, y) of the moving dot; followed: samples taken meanwhile; visits and checks:
    (target, samples) per still dot; moves: the same for the head circle and the leaning.
    Returns (model, [(check dot, estimate)]) or None when too little was seen.
    """
    still = rows_of(visits) + rows_of([(xy, seen[i:i + 15]) for xy, seen in moves for i in range(0, len(seen), 15)])
    check, model, best = rows_of(checks), None, np.inf
    if len(followed) < 60 or len(still) < 4 or len(check) < 3:
        return None
    track = np.array(track)
    chunk = max(5, round(0.8 * len(followed) / (followed[-1].t - followed[0].t)))
    for lag in LAGS:
        moving = []
        for i in range(0, len(followed) - chunk + 1, chunk):
            part = followed[i:i + chunk]
            d, o, keep = condense([(s.direction, s.pose) for s in part])
            t = np.array([s.t for s in part])[keep] - lag
            moving.append((d, o, np.array([np.interp(t, track[:, 0], track[:, k]).mean() for k in (1, 2)])))
        trial = ScreenModel(px, cm, memory).fit(moving + still)
        off = np.median([np.linalg.norm(trial(d, o) - xy) for d, o, xy in moving])
        if off < best:
            model, best, rows = trial, off, moving + still
    found = [(xy, model(d, o)) for d, o, xy in check]
    model.error_px = float(np.mean([np.linalg.norm(p - xy) for xy, p in found]))
    model.fit(rows + check)
    spread = []
    for _, seen in visits + checks:
        if len(seen) >= 5:
            p = model(np.array([s.direction for s in seen]), np.array([s.pose for s in seen]))
            spread.append(np.clip(p - np.median(p, 0), -250, 250))
    model.noise_px = np.clip(np.sqrt((np.concatenate(spread) ** 2).mean(0)), 15, 150)
    everyone = followed + [s for _, seen in visits + checks for s in seen]
    model.eyes_open = np.median([s.openness for s in everyone], 0)
    model.distance = float(np.median([s.pose[2] for s in everyone]))
    model.rate = 1 / float(np.median(np.diff([s.t for s in followed])))
    return model, found


def refreshed(model, rows, worst):
    """A copy of the model that also learned the refresh dots, or None if they make no sense."""
    if len(rows) < 3:
        return None
    fresh = copy.deepcopy(model)
    for d, o, xy in rows:
        fresh.add_click(d, o, xy, limit_px=np.inf)
    error = np.mean([np.linalg.norm(fresh(d, o) - xy) for d, o, xy in rows])
    return fresh if error < worst else None


class CalibrationWindow:
    def __init__(self, tracker, screen_px, screen_cm, log=print, memory=()):
        self.tracker, self.log, self.memory = tracker, log, memory
        self.px, self.cm = np.array(screen_px, float), screen_cm
        self.scale = screen_px[1] / 1080
        self.inbox = deque(maxlen=600)
        self.latest = None
        self.lids = deque(maxlen=300)   # (dip, blinked, time, times) of every frame
        self.seen = 0.0
        self.key = None
        self.model = None

    # Each step below is a generator; every `yield` hands control back to the window for one frame.

    def run(self, refresh=None):
        """Returns a ScreenModel, or None if the user pressed Esc. `refresh` updates that model."""
        self.root = tk.Tk()
        self.root.configure(bg=BG, cursor="none")
        self.root.attributes("-fullscreen", True, "-topmost", True)
        self.root.bind("<Key>", lambda e: setattr(self, "key", e.keysym.lower()))
        self.canvas = tk.Canvas(self.root, bg=BG, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.root.after(50, self.root.focus_force)
        self.at = self.px / 2
        steps = self._refresh(refresh) if refresh else self._full()
        thread = TrackerThread(self.tracker, self._receive)

        failure = []

        def tick():
            # tkinter swallows exceptions from callbacks, which would leave a dead fullscreen window.
            try:
                if thread.error:
                    raise RuntimeError(thread.error)
                if self.key == "escape":
                    self.model = None
                else:
                    next(steps)
                    self.root.after(8, tick)
                    return
            except StopIteration:
                pass
            except Exception as e:
                failure.append(e)
            self.root.destroy()

        self.root.after(100, tick)
        try:
            self.root.mainloop()
        finally:
            thread.stop()
            self.root = self.canvas = None
        if failure:
            raise failure[0]
        return self.model

    def _receive(self, sample):
        if sample is None:
            self.latest = None
            return
        self.latest, self.seen = sample, time.perf_counter()
        self.lids.append((sample.dip, sample.blinked, sample.t, sample.times))
        if sample.steady:
            self.inbox.append(sample)

    # Drawing

    def _text(self, text, y, size=20, color=TEXT):
        self.canvas.create_text(self.px[0] / 2, y, text=text, fill=color, justify="center",
                                font=("Segoe UI", -int(size * 1.4 * self.scale)), width=self.px[0] * 0.7)

    def _dot(self, xy, fill=0.0):
        r, ring = 5 * self.scale, (30 - 20 * fill) * self.scale
        x, y = xy
        self.canvas.create_oval(x - ring, y - ring, x + ring, y + ring, outline=RING, width=3 * self.scale)
        self.canvas.create_oval(x - r, y - r, x + r, y + r, fill=DOT, outline="")

    # Steps

    def _wait_for_face(self, message):
        steady_since, alone_since = None, time.perf_counter()
        while True:
            now = time.perf_counter()
            visible = self.latest is not None and now - self.seen < 0.3
            if visible:
                alone_since = now
            elif now - alone_since > GIVE_UP and self.key != "escape":
                self.log("No face in view for a minute; calibration closed")
                self.key = "escape"
            steady_since = (steady_since or now) if visible else None
            held = now - steady_since if steady_since else 0
            self.canvas.delete("all")
            self._dot(self.at, min(1, held / 1.5))
            self._text(message if visible else "Your face is not visible to the camera", self.px[1] * 0.62)
            if held > 1.5:
                return
            yield

    def _visit(self, spot):
        """Move the dot to a spot and return the steady samples taken there."""
        start, goal, t0 = self.at.copy(), np.array(spot) * self.px, time.perf_counter()
        while (p := (time.perf_counter() - t0) / TRAVEL) < 1:
            self.at = start + (goal - start) * (p * p * (3 - 2 * p))
            self.canvas.delete("all")
            self._dot(self.at)
            yield
        self.at, landed, rows = goal, time.perf_counter(), []
        self.inbox.clear()
        while True:
            now = time.perf_counter() - landed
            while self.inbox:
                s = self.inbox.popleft()
                if s.t > landed + SETTLE:
                    rows.append(s)
            need = min(len(rows) / SAMPLES, (now - SETTLE) / COLLECT)
            self.canvas.delete("all")
            self._dot(self.at, float(np.clip(need, 0, 1)))
            if need >= 1 or now > PATIENCE:
                return goal, rows
            yield

    def _move(self, text, seconds):
        """Eyes on the centre while the head moves: teaches the model to tell the two apart."""
        yield from self._visit((0.5, 0.5))
        self.inbox.clear()
        t0, rows = time.perf_counter(), []
        while (now := time.perf_counter() - t0) < seconds:
            rows += [self.inbox.popleft() for _ in range(len(self.inbox))]
            self.canvas.delete("all")
            self._dot(self.at, now / seconds)
            self._text(text, self.px[1] * 0.62)
            yield
        return self.at.copy(), [r for r in rows if r.t > t0 + 1.0]

    def _follow(self):
        """The dot runs around the edge of the screen once."""
        yield from self._visit(LOOP[0])
        corners = np.array(LOOP) * self.px
        ends = np.r_[0, np.cumsum(np.linalg.norm(np.diff(corners, axis=0), axis=1))] / (SPEED * self.px[0] / 1920)
        self.inbox.clear()
        t0, track, rows = time.perf_counter(), [], []
        while (now := time.perf_counter() - t0) < ends[-1]:
            self.at = np.array([np.interp(now, ends, corners[:, k]) for k in (0, 1)])
            track.append((t0 + now, *self.at))
            rows += [self.inbox.popleft() for _ in range(len(self.inbox))]
            self.canvas.delete("all")
            self._dot(self.at, 0.6)
            yield
        return track, [r for r in rows if r.t > t0 + 0.6]

    def _full(self):
        yield from self._wait_for_face("Follow the dot with your eyes")
        while True:
            track, followed = yield from self._follow()
            visits, checks = [], []
            for spot in DOTS:
                visits.append((yield from self._visit(spot)))
            moves = [(yield from self._move("Keep your eyes on the dot and slowly turn your head in a circle", HEAD_TIME)),
                     (yield from self._move("Keep your eyes on the dot and slowly lean back, then forward", LEAN_TIME))]
            for spot in CHECKS:
                checks.append((yield from self._visit(spot)))
            result = fit_session(self.px, self.cm, track, followed, visits, moves, checks, self.memory)
            if result:
                model = result[0]
                self.log(f"Calibration: {model.error_px:.0f} px mean error on {len(result[1])} unseen dots, "
                         f"scatter {model.noise_px[0]:.0f} x {model.noise_px[1]:.0f} px")
            if not (yield from self._result(result)):
                self.model.blink = yield from self._practice()
                return

    def _practice(self):
        """A few double blinks, so that the ones to come are recognised the way this user makes them."""
        practice, lids = Practice(), getattr(self.tracker, "lids", None)
        usual = lids and lids.depth
        if lids:
            lids.depth = Practice.LOOSE
        self.at, self.key, done, t0 = self.px / 2, None, 0, time.perf_counter()
        self.lids.clear()
        while done < BLINKS and time.perf_counter() - t0 < BLINK_TIME and self.key not in ("space", "return"):
            while self.lids:
                done = practice.update(*self.lids.popleft())
            self.canvas.delete("all")
            self._dot(self.at, done / BLINKS)
            self._text("Double blink the way you naturally would, a few times", self.px[1] * 0.62)
            self._text(f"{done} of {BLINKS}", self.px[1] * 0.69, 30)
            self._text("Space  skip", self.px[1] * 0.77, 16, HINT)
            yield
        if lids:
            lids.depth = usual
        found = practice.result()
        self.log(f"Blinks: learned from {done}, depth {found['depth']:.2f}, pause up to {found['gap']:.2f} s" if found
                 else f"Blinks: only {done} double blinks seen, using the usual settings")
        return found

    def _why(self, model):
        """The most likely physical reason for a poor result."""
        across = abs(np.degrees(np.median([np.arctan2(o[0], o[2]) for _, o, _, _ in model.samples])))
        if model.rate < DIM:
            return "Your face is too dark for the camera. Put a light in front of you, not behind."
        if model.distance > 85:
            return "You are far from the camera. Move closer."
        if across > 15:
            return "The camera sees you from the side. Sit in front of it."
        return "More light on your face, or less glare on glasses, usually helps."

    def _result(self, result):
        """Show the check dots and what was estimated. Returns True to run again."""
        t0, self.key = time.perf_counter(), None
        width = self.px[0] / 1920
        if result is None:
            good, lines = False, ["Too few usable samples", "Keep your face in view and your eyes open."]
        else:
            model, found = result
            error, good = model.error_px, model.error_px <= POOR_PX * width
            lines = [f"Average error {error:.0f} px"]
            if error > GOOD_PX * width:
                lines.append(self._why(model))
        wait = 4.0 if good else 9.0
        while True:
            left = wait - (time.perf_counter() - t0)
            self.canvas.delete("all")
            if result is not None:
                for xy, p in found:
                    self.canvas.create_line(*xy, *p, fill=RING, width=2 * self.scale)
                    for q, c, r in ((xy, DOT, 5), (p, ACCENT, 7)):
                        r *= self.scale
                        self.canvas.create_oval(q[0] - r, q[1] - r, q[0] + r, q[1] + r, fill=c, outline="")
            self._text(lines[0], self.px[1] * 0.44, 30)
            if len(lines) > 1:
                self._text(lines[1], self.px[1] * 0.51)
            hint = f"Starting in {max(0, left):.0f}    R  repeat" if good else \
                f"Repeating in {max(0, left):.0f}" + ("    Space  use anyway" if result else "") + "    Esc  quit"
            self._text(hint, self.px[1] * 0.58, 16, HINT if good else TEXT)
            if self.key in ("space", "return") and result or (good and left <= 0):
                self.model = result[0]
                return False
            if self.key == "r" or (not good and left <= 0):
                return True
            yield

    def _refresh(self, model):
        """Five quick dots that correct an existing calibration for how the user sits now."""
        yield from self._wait_for_face("Look at the dot")
        visits = []
        for spot in REFRESH:
            visits.append((yield from self._visit(spot)))
        fresh = refreshed(model, rows_of(visits), POOR_PX * self.px[0] / 1920)
        self.log("Refreshed the calibration" if fresh else "Refresh did not fit your gaze; kept the old calibration")
        self.model = fresh
