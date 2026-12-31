"""Accuracy of the whole app on recorded webcam video of 16 people it has never seen.

Data: Saxena et al. 2023, https://osf.io/qh8kx (CC BY 4.0). Download
https://osf.io/download/n4v59/ (2 GB) and pass the zip:

    python -m bench.replay path/to/osf.zip [--people s3 s53] [--cache DIR]

Each person first follows calibration dots, then looks at 13 fixed points several times over
about half an hour. The video goes through the real tracker, calibration, filter, controller
and cursor glide; the score is where the cursor would have been. The same landmarks also drive
the algorithm of Iris 2.0 for comparison.
"""

import argparse
import csv
import io
import pickle
import re
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np

from iris import calibration
from iris.app import Controller
from iris.blinks import Lids
from iris.calibration import ScreenModel, condense
from iris.camera import Frame
from iris.smoothing import Glide
from iris.tracker import Tracker

csv.field_size_limit(10 ** 9)
PX, CM = (1920, 1080), (36.0, 20.25)        # the 1600x900 stimulus frame; real size is unknown
SCALE = PX[0] / 1600
POINTS = np.array([(16, 16), (16, 450), (16, 884), (539, 305), (539, 595), (800, 16), (800, 884), (1061, 305),
                   (1061, 595), (1584, 16), (1584, 450), (1584, 884), (800, 450)]) * SCALE


def series(cell):
    times, values = cell.strip('"').split("---values=")
    return list(zip((float(t) for t in times.replace("times=", "").split(";")), values.split(";")))


def numbers(cell):
    return np.array([(t, float(v)) for t, v in series(cell) if v not in ("", "undefined", "NaN")])


class Iris2:
    """The previous gaze algorithm: head + iris offset from a neutral pose, fixed gain, One Euro."""

    def __init__(self):
        self.neutral, self.x, self.dx, self.t = [], None, np.zeros(2), 0.0

    def __call__(self, points, size, t):
        p = points[:, :2] / size * [-1, 1]
        mean = lambda i: p[i].mean(0)
        middle, width = (p[33] + p[263]) / 2, np.linalg.norm(p[263] - p[33])
        iris = (mean([469, 470, 471, 472]) - mean([33, 133, 160, 159, 145, 163])
                + mean([474, 475, 476, 477]) - mean([362, 263, 385, 386, 374, 380])) / 2
        raw = ((p[1] - middle) * 1.5 + iris) / width
        raw *= min(1, 1.6 / np.linalg.norm(raw))
        if len(self.neutral) < 20:
            self.neutral.append(raw)
            return np.array(PX) / 2
        z = np.array(PX) / 2 + (raw - np.mean(self.neutral, 0)) * PX
        if self.x is None:
            self.x, self.t = z, t
        dt, self.t = max(t - self.t, 1e-3), t
        smooth = lambda cutoff: 1 / (1 + 1 / (2 * np.pi * cutoff * dt))
        self.dx = self.dx + smooth(1.0) * ((z - self.x) / dt - self.dx)
        self.x = self.x + smooth(0.4 + 0.06 * np.abs(self.dx)) * (z - self.x)
        return np.clip(self.x, 0, np.array(PX) - 1)


class Clip:
    """One recording and where the person was asked to look."""

    def __init__(self, kind, row, video):
        self.kind, self.block, self.video, self.old = kind, int(row["Block_Nr"]), video, []
        self.moving = kind == "dot"
        if self.moving:
            x, y = numbers(row["sp_x"]), numbers(row["sp_y"])
            t = np.union1d(x[:, 0], y[:, 0])
            self.on = t - t[0]
            self.xy = np.stack([np.interp(t, *x.T), np.interp(t, *y.T)], 1) * SCALE
            self.end = self.on[-1]
            return
        if kind == "grid":
            order = [int(i) - 1 for i in row["seq_calib"].split(";")]
            x, y = ([float(v) for v in row[k].split(";")] for k in ("points_x", "point_y"))
            self.xy = np.array([(x[i], y[i]) for i in order]) * SCALE
            events = series(row["target_display_time"])
        else:
            self.xy = POINTS[[int(i) - 1 for i in row["fix_seq"].split(";")]]
            events = series(row["positionChange"])
        t = np.array([a for a, v in events if v != ""])
        self.on, self.end = t[:len(self.xy)] - t[0], (t[len(self.xy)] if len(t) > len(self.xy) else t[-1] + 3000) - t[0]

    def target(self, ms):
        """Target per time and how long it has been there (ms)."""
        if self.moving:
            xy = np.stack([np.interp(ms, self.on, self.xy[:, i]) for i in (0, 1)], 1)
            return xy, np.where((ms > 800) & (ms < self.end), 1e4, -1), (ms // 1000).astype(int)
        i = np.searchsorted(self.on, ms, side="right") - 1
        j = np.clip(i, 0, len(self.xy) - 1)
        since = np.where((i >= 0) & (ms < self.end), ms - self.on[j], -1)
        return self.xy[j], since, i


def clips(z, person):
    rows = csv.DictReader(io.StringIO(z.read(f"{person}/data.csv").decode("utf8")))
    names = {n.split("/")[-1]: n for n in z.namelist() if n.startswith(person + "/")}
    seen, out = {}, []
    for row in rows:
        for column, kind in (("video_calib", "grid"), ("calib_sp_record", "dot"), ("FixRec", "fix")):
            if row.get(column) and row[column] in names:
                out.append((int(row["Block_Nr"]), int(row["Trial_Nr"]), Clip(kind, row, names[row[column]])))
    result = []
    for block, trial, clip in sorted(out, key=lambda c: c[:2]):
        seen[(clip.kind, block)] = seen.get((clip.kind, block), 0) + 1
        if seen[(clip.kind, block)] <= 2:
            result.append(clip)
    return result


def samples(z, clip, tracker):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "clip.webm"
        path.write_bytes(z.read(clip.video))
        video = cv2.VideoCapture(str(path))
        tracker.face.reset(), tracker.gaze.reset(), tracker.lids.reset()
        out, old = [], Iris2()
        while True:
            ok, image = video.read()
            if not ok:
                break
            t = video.get(cv2.CAP_PROP_POS_MSEC) / 1000
            out.append((t, tracker.process(Frame(t, bgr=image))))
            if tracker.points is not None:
                clip.old.append((t, *old(tracker.points, image.shape[1::-1], t)))
        video.release()
    return out


def lag(clip, rows):
    """Milliseconds between video time and stimulus time, from the best linear fit."""
    good = [(t, s) for t, s in rows if s is not None and s.steady]
    t = np.array([a for a, _ in good]) * 1000
    ray = np.array([s.direction for _, s in good])
    eye = np.array([s.pose for _, s in good])
    hit = eye[:, :2] - ray[:, :2] * (eye[:, 2] / ray[:, 2])[:, None]
    a = np.column_stack([hit, np.ones(len(hit))])
    best = np.inf, 0
    for shift in (range(-4500, 1000, 50) if clip.moving else range(-1200, 1500, 33)):
        xy, since, _ = clip.target(t + shift)
        k = since >= 0
        if k.sum() > 100:
            w = np.linalg.lstsq(a[k], xy[k], rcond=None)[0]
            best = min(best, (np.abs(a[k] @ w - xy[k]).mean(), shift))
    return best[1]


def calibrate(pairs):
    """Same steps as the calibration window: one condensed row per dot, then the fit."""
    fit, spread, opening = [], [], []
    for clip, rows in pairs:
        good = [(t, s) for t, s in rows if s is not None and s.steady]
        t = np.array([a for a, _ in good]) * 1000 + clip.lag
        xy, since, index = clip.target(t)
        opening += [s.openness for _, s in good]
        for i in np.unique(index):
            k = np.flatnonzero((index == i) & (since > 350))
            if len(k) >= 6:
                d, o, _ = condense([(good[j][1].direction, good[j][1].pose) for j in k])
                fit.append((d, o, xy[k].mean(0)))
                if not clip.moving:
                    spread.append([(good[j][1].direction, good[j][1].pose) for j in k])
    model = ScreenModel(PX, CM).fit(fit)
    off = [model(np.array([a for a, _ in s]), np.array([b for _, b in s])) for s in spread]
    off = np.concatenate([np.clip(p - np.median(p, 0), -250, 250) for p in off])
    model.noise_px = np.clip(np.sqrt((off ** 2).mean(0)), 15, 150)
    model.eyes_open = np.median(opening, 0)
    return model


class Screen:
    """Stands in for the desktop and draws the cursor glide in video time."""

    def __init__(self):
        self.at, self.glide, self.goal, self.clicks, self.mouse_in_use = (PX[0] / 2, PX[1] / 2), Glide(), None, [], False

    aim = lambda self, xy: setattr(self, "goal", np.clip(xy, 0, np.array(PX) - 1))
    rest = lambda self: setattr(self, "goal", None)
    cursor = lambda self: self.at
    heading = lambda self: self.at if self.goal is None else tuple(self.goal)
    click = lambda self, button: self.clicks.append(button)
    check_mouse = left_button_down = lambda self: False
    tone = scroll = alt_tab = press = lambda self, *a: None

    def jump(self, xy):
        self.glide.reset(xy)

    def draw(self, seconds):
        path = []
        for _ in range(max(1, round(seconds * 120))):
            if self.goal is not None:
                self.at = tuple(self.glide(self.goal, 1 / 120))
            path.append(self.at)
        return path


def rest_periods(clip, times):
    """Index ranges during which the person had been resting on one target for a while."""
    xy, since, index = clip.target(np.asarray(times) * 1000 + clip.lag)
    for i in range(len(clip.xy)):
        k = np.flatnonzero((index == i) & (since > 700))
        k = k[times[k] < times[k[-1]] - 0.25] if len(k) else k
        if len(k) and times[k[-1]] - times[k[0]] > 1.0:
            yield k, clip.xy[i]


def measure(clip, path):
    """Error and steadiness of a (time, x, y) path while the person rests on each target."""
    out = []
    path = path[np.isfinite(path[:, 1])]
    for k, goal in rest_periods(clip, path[:, 0]):
        t, p = path[k, 0], path[k, 1:]
        middle, speed = np.median(p, 0), np.linalg.norm(np.diff(p, axis=0), axis=1) / np.diff(t)
        out.append((np.linalg.norm(p - goal, axis=1).mean(), np.linalg.norm(middle - goal),
                    np.sqrt(((p - p.mean(0)) ** 2).sum(1).mean()), speed.mean(), (speed < 15).mean() * 100))
    return np.mean(out, 0).tolist()


def run(clip, rows, model):
    """Cursor path (120 Hz), raw estimate per frame, and number of clicks the app made."""
    screen, path, raw, last = Screen(), [], [], rows[0][0]
    control = Controller(model, screen, out=screen)
    for t, s in rows:
        control.update(s, t)
        steps = screen.draw(t - last or 1 / 30)
        path += [(last + (i + 1) * (t - last) / len(steps), *p) for i, p in enumerate(steps) if t > last]
        raw.append((t, *(model(s.direction, s.pose) if s is not None and s.steady else (np.nan, np.nan))))
        last = t
    return np.array(path), np.array(raw), len(screen.clicks)


def watch(z, name, tracker, cache):
    """Run the tracker over everything one person recorded, or load it from an earlier run."""
    path = cache and Path(cache) / f"{name}.pkl"
    if path and path.exists():
        return pickle.loads(path.read_bytes())
    pairs = [(c, samples(z, c, tracker)) for c in clips(z, name) if c.kind == "fix" or c.block <= 4]
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(pairs))
    return pairs


def relid(rows, usual=None):
    """Lid states from the current rules, so that a cached run never shows old ones."""
    lids, out = Lids(usual), []
    for t, s in rows:
        if s is not None:
            lids.update(s.openness, t)
            s = s._replace(closed=lids.closed.copy(), steady=lids.steady(t), dip=lids.dip, blinked=lids.blinked, times=lids.times)
        out.append((t, s))
    return out


def person(pairs):
    pairs = [(c, relid(rows)) for c, rows in pairs]
    for c, rows in pairs:
        c.lag = lag(c, rows)
    model = calibrate([p for p in pairs if p[0].kind != "fix"])
    tests = [(c, relid(rows, model.eyes_open)) for c, rows in pairs if c.kind == "fix"]
    result = {"new": [], "raw": [], "old": [], "late": [], "clicks": 0, "minutes": 0.0}
    for clip, rows in tests:
        path, raw, clicks = run(clip, rows, model)
        result["new"].append(measure(clip, path)), result["raw"].append(measure(clip, raw))
        result["old"].append(measure(clip, np.array(clip.old)))
        result["clicks"] += clicks
        result["minutes"] += rows[-1][0] / 60
    # Learning: ordinary mouse clicks during the first late clip, tested on the last one.
    source, rows = tests[-2]
    good = [(t * 1000 + source.lag, s) for t, s in rows if s is not None and s.steady]
    _, since, index = source.target(np.array([t for t, _ in good]))
    result["late"].append(result["new"][-1])
    rng, order = np.random.default_rng(0), np.random.default_rng(0).permutation(len(source.xy))
    for n, i in enumerate(order, 1):
        k = np.flatnonzero((index == i) & (since > 700))[:12]
        if len(k) >= 4:
            d, o, _ = condense([(good[j][1].direction, good[j][1].pose) for j in k])
            model.add_click(d, o, source.xy[i] + rng.normal(0, 15, 2))
        if n in (4, len(order)):
            result["late"].append(measure(tests[-1][0], run(*tests[-1], model)[0]))
    return result


def summary(results):
    minutes, clicks = (sum(r[k] for r in results.values()) for k in ("minutes", "clicks"))
    print(f"\n{len(results)} people, {minutes:.0f} minutes. Median (mean) over people, pixels on a 1920 px wide screen")
    print(f"{'':26s}{'error':>12s}{'offset':>12s}{'jitter':>12s}{'px/s at rest':>14s}{'% still':>11s}")
    for label, key in (("Iris 2.0 cursor", "old"), ("new raw estimate", "raw"), ("new cursor", "new")):
        v = np.array([np.mean(r[key], 0) for r in results.values()])
        print(f"{label:26s}" + "".join(f"{np.median(c):{w}.0f} ({c.mean():.0f})" for c, w in zip(v.T, (6, 6, 7, 8, 6))))
    late = np.array([[c[1] for c in r["late"]] for r in results.values()])
    print("offset half an hour later, after 0, 4 and 13 mouse clicks: "
          + ", ".join(f"{np.median(c):.0f} ({c.mean():.0f})" for c in late.T))
    print(f"false clicks per hour: {clicks / minutes * 60:.1f}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data"), p.add_argument("--people", nargs="*")
    p.add_argument("--cache", help="folder for tracker output, so that a second run only takes a minute")
    args = p.parse_args()
    calibration.SPREAD[calibration.SIZE] = 0.25       # this dataset does not say how large the screens were
    z = zipfile.ZipFile(args.data)
    names = args.people or sorted({m[1] for n in z.namelist() if (m := re.match(r"(s\d+)/", n))}, key=lambda s: int(s[1:]))
    tracker, results = Tracker(camera=object(), personal=False), {}
    for name in names:
        r = results[name] = person(watch(z, name, tracker, args.cache))
        new, old = np.mean(r["new"], 0), np.mean(r["old"], 0)
        print(f"{name:5s} error {new[0]:4.0f}  jitter {new[2]:3.0f}   Iris 2.0: error {old[0]:4.0f}  jitter {old[2]:3.0f}",
              flush=True)
    summary(results)


if __name__ == "__main__":
    main()
