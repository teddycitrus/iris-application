"""Fullscreen calibration: still dots in three ways of sitting, a moving dot, a head circle, then a check."""

import copy
import time
import tkinter as tk
from collections import deque

import numpy as np

from .blinks import Practice
from .calibration import ScreenModel, condense
from .tracker import TrackerThread

LOOP = [(0.05, 0.06), (0.95, 0.06), (0.95, 0.94), (0.05, 0.94), (0.05, 0.06)]
# For each way of sitting, nearest first: what to say, then the dots on a dark and on a bright screen.
# The last dot of each list only tests.
POSTURES = [
    ("Crouch forward, the way you do to look at something closely",
     [(0.05, 0.06), (0.95, 0.06), (0.5, 0.5), (0.05, 0.94), (0.95, 0.94), (0.28, 0.25)],
     [(0.5, 0.9), (0.1, 0.5), (0.5, 0.1), (0.9, 0.5), (0.7, 0.7)]),
    ("Sit back against your chair, with the chair pulled in",
     [(0.7, 0.7), (0.3, 0.7), (0.5, 0.5), (0.3, 0.3), (0.7, 0.3), (0.85, 0.45)],
     [(0.95, 0.06), (0.05, 0.06), (0.05, 0.94), (0.95, 0.94), (0.25, 0.6)]),
    ("Sit back, with the chair where it usually is",
     [(0.95, 0.94), (0.2, 0.94), (0.4, 0.55), (0.05, 0.1), (0.9, 0.4), (0.65, 0.3)],
     [(0.95, 0.06), (0.4, 0.08), (0.05, 0.6), (0.6, 0.9), (0.3, 0.35)]),
]
SHIFTED = 90            # px at 1920; when the refresh dots are off together by more, the old dots are from another sitting
REFRESH = [(0.5, 0.5), (0.14, 0.18), (0.86, 0.18), (0.86, 0.82), (0.14, 0.82)]     # on a dark screen, then
ENOUGH = 10             # rows that can stand for a sitting of their own, with the older ones as memory
SWEEP = 12.0            # seconds of a moving dot on a bright one: the estimate is lower there, by 50 px on average

TRAVEL = 0.40           # seconds the dot takes to move
SETTLE = 0.40           # seconds ignored after it lands, while the eyes catch up
COLLECT = 0.70          # shortest time samples are taken for
SAMPLES = 12            # and the fewest samples accepted
PATIENCE = 4.0          # seconds after which a dot without enough samples is skipped
JUMPED = 4.0            # degrees; gaze that moved further while a dot was measured came from somewhere else
BLINKS, BLINK_TIME = 5, 20.0     # double blinks to practise, and seconds after which it goes on without
BLINK_SPOTS = [(0.5, 0.5), (0.5, 0.97), (0.04, 0.05), (0.96, 0.92), (0.96, 0.05)]      # buttons live at the edges
HEAD_TIME = 7.0
FURTHER = 1.12          # each way of sitting is this many times further away than the one before
MOVE_TIME = 20.0        # seconds after which it goes on even if the user did not move that far
ADAPT = 1.2             # seconds the eyes get when the screen turns bright or dark
HOLD = 1.0              # seconds of sitting still before the dots start
SPEED = 300             # px per second of the moving dot on a 1920 px wide screen
LAGS = np.arange(0.0, 0.31, 0.05)       # seconds the eyes and the camera may trail the dot
GIVE_UP = 60.0          # seconds without a face after which the window closes instead of covering the screen
VIEW, VIEW_EVERY = 480, 0.1     # width of the camera view while the user gets into place, and seconds between pictures
DIM = 24.0              # frames per second; the camera slows down below this when it lacks light
GOOD_PX, POOR_PX = 130, 220     # on a 1920 px wide screen

BG, DOT, RING, HINT, TEXT, ACCENT = "#17191c", "#ffffff", "#4f5661", "#949dab", "#d5d9df", "#5fb3ff"
BRIGHT, INK = "#eceef1", "#17191c"      # most pages are bright, which narrows pupils and lids


def sweep(p):
    """Where the moving dot of a refresh is at the share p of its way: one smooth line past every part of the screen."""
    return 0.5 + 0.45 * np.sin(2 * np.pi * (p + 0.375)), 0.5 + 0.44 * np.sin(2 * np.pi * (1.5 * p + 0.875))


def arrived(seen):
    """The samples since the eyes last jumped: some dots are only looked at halfway through."""
    if len(seen) < 6:
        return seen
    d = np.array([s.direction for s in seen])
    return seen[-3:] if np.linalg.norm(np.median(d[-3:], 0) - np.median(d[:-3], 0)) > np.radians(JUMPED) else seen


def rows_of(visits):
    """One robust (direction, pose, target) per visit that has enough samples."""
    return [(*condense([(s.direction, s.pose) for s in seen])[:2], xy) for xy, seen in visits if len(seen) >= 5]


def follow_rows(px, cm, track, followed, still, memory=()):
    """The moving dot as rows, with the delay of eyes and camera that fits best."""
    if len(followed) < 60:
        return []
    track, best, rows = np.array(track), np.inf, []
    chunk = max(5, round(0.8 * len(followed) / (followed[-1].t - followed[0].t)))
    parts = [followed[i:i + chunk] for i in range(0, len(followed) - chunk + 1, chunk)]
    looks = [condense([(s.direction, s.pose) for s in part]) for part in parts]
    for lag in LAGS:
        moving = []
        for part, (d, o, keep) in zip(parts, looks):
            t = np.array([s.t for s in part])[keep] - lag
            moving.append((d, o, np.array([np.interp(t, track[:, 0], track[:, k]).mean() for k in (1, 2)])))
        trial = ScreenModel(px, cm, memory).fit(moving + still)
        off = np.median([np.linalg.norm(trial(d, o) - xy) for d, o, xy in moving])
        if off < best:
            best, rows = off, moving
    return rows


def fit_session(px, cm, track, followed, visits, circle, checks, memory=()):
    """Fit everything, measure the error on the check dots before they are added.

    track: (time, x, y) of the moving dot; followed: samples taken meanwhile; visits and checks:
    (target, samples) per still dot, in all postures; circle: the same for the head circle.
    Returns (model, [(check dot, estimate, distance in cm)]) or None when too little was seen.
    """
    still, check = rows_of(visits), rows_of(checks)
    if len(still) < 9 or len(check) < 3:
        return None
    xy, seen = circle
    turning = rows_of([(xy, seen[i:i + 15]) for i in range(0, len(seen), 15)])
    rows = still + turning
    rows += follow_rows(px, cm, track, followed, rows, memory)
    model = ScreenModel(px, cm, memory).fit(rows)
    found = [(xy, model(d, o), float(o[2])) for d, o, xy in check]
    model.error_px = float(np.mean([np.linalg.norm(p - xy) for xy, p, _ in found]))
    model.fit(rows + check)
    spread = []
    for _, seen in visits + checks:
        if len(seen) >= 5:
            p = model(np.array([s.direction for s in seen]), np.array([s.pose for s in seen]))
            spread.append(np.clip(p - np.median(p, 0), -250, 250))
    model.noise_px = np.clip(np.sqrt((np.concatenate(spread) ** 2).mean(0)), 15, 150)
    everyone = [s for _, seen in visits + checks for s in seen]
    model.eyes_open = np.median([s.openness for s in everyone], 0)
    model.distance = float(np.median([s.pose[2] for s in everyone]))
    model.rate = 1 / float(np.median([np.median(np.diff([s.t for s in seen])) for _, seen in visits if len(seen) >= 5]) or 1)
    return model, found


def light_effect(model, visits, lit):
    """How much lower, in px, the estimate is while the screen is bright."""
    off = {True: [], False: []}
    for visit, bright in zip(visits, lit):
        for d, o, xy in rows_of([visit]):
            off[bright].append((model(d, o) - xy)[1])
    return float(np.mean(off[True]) - np.mean(off[False])) if off[True] and off[False] else 0.0


def refreshed(model, rows, worst):
    """A copy of the model that also learned the rows of a refresh, or None if they make no sense."""
    if len(rows) < 3:
        return None
    fresh = copy.deepcopy(model)
    shift = np.median([model(d, o) - xy for d, o, xy in rows], 0)
    if len(rows) >= ENOUGH or np.linalg.norm(shift) > SHIFTED * model.px[0] / 1920:
        fresh.next_sitting(rows)
    else:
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
        self.view, self.viewed = None, 0.0
        self.bright = False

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
            self.root = self.canvas = self.view = None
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
        self.canvas.create_text(self.px[0] / 2, y, text=text, fill=INK if self.bright else color, justify="center",
                                font=("Segoe UI", -int(size * 1.4 * self.scale)), width=self.px[0] * 0.7)

    def _dot(self, xy, fill=0.0):
        r, ring = 5 * self.scale, (30 - 20 * fill) * self.scale
        x, y = xy
        self.canvas.create_oval(x - ring, y - ring, x + ring, y + ring, outline=RING, width=3 * self.scale)
        self.canvas.create_oval(x - r, y - r, x + r, y + r, fill=INK if self.bright else DOT, outline="")

    def _camera(self):
        """What the camera sees, so that the user can check light and position. Never shown during the dots."""
        frame, now = getattr(self.tracker, "frame", None), time.perf_counter()
        if frame is None:
            return
        if self.view is None or now - self.viewed > VIEW_EVERY:
            rgb = frame.mirror(int(VIEW * self.scale) & ~1)
            self.view, self.viewed = tk.PhotoImage(data=b"P6 %d %d 255\n" % rgb.shape[1::-1] + rgb.tobytes()), now
        self.canvas.create_image(self.px[0] / 2, self.px[1] * 0.84, image=self.view)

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
            self._camera()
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
                    rows = arrived(rows + [s])
            need = min(len(rows) / SAMPLES, (now - SETTLE) / COLLECT)
            self.canvas.delete("all")
            self._dot(self.at, float(np.clip(need, 0, 1)))
            if self.latest is None:
                self._text("Your face is not visible to the camera", self.px[1] * 0.62)
            if need >= 1 or now > PATIENCE:
                return goal, rows
            yield

    def _light(self, bright):
        """Fade the screen and give the pupils time to follow."""
        if bright == self.bright:
            return
        ends, t0 = [[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in ((BG, BRIGHT) if bright else (BRIGHT, BG))], time.perf_counter()
        while (p := (time.perf_counter() - t0) / ADAPT) < 1:
            f = min(1.0, 2 * p)
            self.bright = bright if f > 0.5 else not bright
            self.canvas.configure(bg="#%02x%02x%02x" % tuple(round(a + (b - a) * f) for a, b in zip(*ends)))
            self.canvas.delete("all")
            self._dot(self.at)
            yield
        self.bright = bright
        self.canvas.configure(bg=BRIGHT if bright else BG)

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
        return (yield from self._trail(lambda now: [np.interp(now, ends, corners[:, k]) for k in (0, 1)], ends[-1]))

    def _trail(self, where, seconds):
        """The dot moves to where(time). Returns its track and the samples taken meanwhile."""
        self.inbox.clear()
        t0, track, rows = time.perf_counter(), [], []
        while (now := time.perf_counter() - t0) < seconds:
            self.at = np.array(where(now))
            track.append((t0 + now, *self.at))
            rows += [self.inbox.popleft() for _ in range(len(self.inbox))]
            self.canvas.delete("all")
            self._dot(self.at, 0.6)
            yield
        return track, [r for r in rows if r.t > t0 + 0.6]

    def _sit(self, text, further_than=0.0):
        """Ask for a way of sitting and wait until the user is there and holds still. Returns the distance."""
        yield from self._light(False)
        self.at, self.key, t0, past = self.px / 2, None, time.perf_counter(), deque()
        while True:
            now, sample = time.perf_counter(), self.latest
            if sample is None:
                yield from self._wait_for_face(text)
                t0, past = time.perf_counter(), deque()
                continue
            past.append((now, sample.pose[2]))
            while now - past[0][0] > HOLD:
                past.popleft()
            z = [p for _, p in past]
            there = now - t0 > 2.0 and (min(z) > FURTHER * further_than or now - t0 > MOVE_TIME or self.key == "space")
            still = max(z) < 1.05 * min(z)
            self.canvas.delete("all")
            self._dot(self.at, 1.0 if there and still else 0.0)
            self._text(text, self.px[1] * 0.4, 30)
            if further_than:
                self._text("Space  go on", self.px[1] * 0.62, 16, HINT)
            self._camera()
            if there and (still or now - t0 > 1.5 * MOVE_TIME):
                return float(np.median(z))
            yield

    def _full(self):
        yield from self._wait_for_face("Look at each dot with your eyes")
        while True:
            visits, checks, lit, distance = [], [], [], 0.0
            for text, dark, bright in POSTURES:
                distance = yield from self._sit(text, distance)
                yield from self._visit((0.5, 0.5))      # the eyes come from the text; this one does not count
                for light, dots in ((False, dark), (True, bright)):
                    yield from self._light(light)
                    for spot in dots[:-1]:
                        visits.append((yield from self._visit(spot)))
                        lit.append(light)
                    checks.append((yield from self._visit(dots[-1])))
            yield from self._light(False)
            track, followed = yield from self._follow()
            circle = yield from self._move("Keep your eyes on the dot and slowly turn your head in a circle", HEAD_TIME)
            result = fit_session(self.px, self.cm, track, followed, visits, circle, checks, self.memory)
            if result:
                model, found = result
                self.log(f"Calibration: {model.error_px:.0f} px mean error on {len(found)} unseen dots, "
                         f"scatter {model.noise_px[0]:.0f} x {model.noise_px[1]:.0f} px")
                self.log(f"  a bright screen moves the estimate {light_effect(model, visits, lit):+.0f} px down")
                for xy, p, z in found:
                    self.log(f"  from {z:.0f} cm: {np.linalg.norm(p - xy):.0f} px, {abs(p[1] - xy[1]):.0f} px {'low' if p[1] > xy[1] else 'high'}")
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
            self.at = np.array(BLINK_SPOTS[done % len(BLINK_SPOTS)]) * self.px
            self.canvas.delete("all")
            self._dot(self.at, done / BLINKS)
            self._text("Look at the dot and double blink the way you naturally would", self.px[1] * 0.62)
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
                for xy, p, _ in found:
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
        """Fits an existing calibration to how the user sits now: dots on a dark screen, a moving dot on a bright one."""
        yield from self._wait_for_face("Look at the dot")
        visits = []
        for spot in REFRESH:
            visits.append((yield from self._visit(spot)))
        yield from self._light(True)
        visits.append((yield from self._visit(sweep(0))))
        track, followed = yield from self._trail(lambda now: np.array(sweep(now / SWEEP)) * self.px, SWEEP)
        rows = rows_of(visits)
        rows += follow_rows(self.px, self.cm, track, followed, rows, model.memory + model.samples)
        fresh = refreshed(model, rows, POOR_PX * self.px[0] / 1920)
        self.log("Refreshed the calibration" if fresh else "Refresh did not fit your gaze; kept the old calibration")
        self.model = fresh
