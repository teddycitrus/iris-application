import time

import numpy as np
import pytest

from fakes import PERSON, look_at
from iris import calibration
from iris.blinks import Gestures, Lids
from iris.calibration import ScreenModel, condense
from iris.camera import Frame
from iris.smoothing import FixationFilter, Glide

PX, CM = (1920, 1200), (30.1, 18.8)
OPEN, BOTH = np.array([False, False]), np.array([True, True])
RIGHT, LEFT = np.array([True, False]), np.array([False, True])


def cm(px):
    return (PX[0] / 2 - px[0]) * CM[0] / PX[0], px[1] * CM[1] / PX[1]


def seen(px, origin=(0, -8, 52), noise=0.0, rng=None, head=(0, 0)):
    pose = np.array([*origin, *head], float)
    d = look_at(cm(px), pose)
    if noise:
        d = d + rng.normal(0, noise, 3)
    return d / np.linalg.norm(d), pose, np.array(px, float)


def grid(n, **k):
    return [seen((x, y), **k) for y in np.linspace(80, 1120, n) for x in np.linspace(80, 1840, n)]


# Calibration

def test_calibration_recovers_a_person_and_survives_head_movement():
    model = ScreenModel(PX, CM).fit(grid(4))
    for origin in ((0, -8, 52), (6, -5, 60), (-7, -10, 45)):
        errors = [np.linalg.norm(model(d, o) - xy) for d, o, xy in grid(3, origin=origin)]
        assert np.mean(errors) < 60, origin


def test_one_bad_dot_does_not_ruin_the_fit():
    rows = grid(4)
    rows[5] = (rows[5][0], rows[5][1], np.array([1900.0, 1150.0]))
    model = ScreenModel(PX, CM).fit(rows)
    good = [np.linalg.norm(model(d, o) - xy) for i, (d, o, xy) in enumerate(rows) if i != 5]
    assert np.mean(good) < 60


def test_noisy_data_cannot_push_the_model_far_from_sensible_values():
    rng = np.random.default_rng(0)
    rows = [(*seen((960, 600), noise=0.05, rng=rng)[:2], rng.uniform((0, 0), PX)) for _ in range(12)]
    model = ScreenModel(PX, CM).fit(rows)
    assert (np.abs(model.params) < 4 * calibration.SPREAD).all()


def test_contradictory_dots_end_in_a_bounded_model():
    # Eyes seen from the side with no vertical signal, head moving: plain Gauss-Newton ran away here.
    rng = np.random.default_rng(3)
    rows = []
    for y in np.linspace(80, 1120, 5):
        for x in np.linspace(80, 1840, 6):
            d, _, xy = seen((x, 600), origin=(12, 0, 60))
            d = d + [-0.25, 0.2, 0] + rng.normal(0, 0.03, 3)
            rows.append((d / np.linalg.norm(d), np.array([3 + rng.normal(0, 4), -10.0, 45 + rng.normal(0, 6), 0, 0]), xy))
    model = ScreenModel(PX, CM)
    error = lambda: np.median([np.linalg.norm(model(d, o) - xy) for d, o, xy in rows])
    before = error()
    model.fit(rows)
    assert error() < before and (np.abs(model.params) < 8 * calibration.SPREAD).all()
    further = [np.linalg.norm(model(d, o + [0, 0, 17, 0, 0]) - xy) for d, o, xy in rows]
    assert np.max(further) < 3000


def test_clicks_correct_drift():
    model = ScreenModel(PX, CM).fit(grid(3))
    turn = np.array([0.03, -0.04, 0])

    def drifted(px):
        d, o, xy = seen(px)
        d = d + turn
        return d / np.linalg.norm(d), o, xy

    spots = [(400, 300), (1500, 900), (960, 600), (1500, 300), (400, 900)]
    before = np.mean([np.linalg.norm(model(d, o) - xy) for d, o, xy in map(drifted, spots)])
    for d, o, xy in map(drifted, [(300, 500), (1600, 700), (900, 200), (1000, 1000)]):
        assert model.add_click(d, o, xy)
    after = np.mean([np.linalg.norm(model(d, o) - xy) for d, o, xy in map(drifted, spots)])
    assert after < 0.6 * before


def test_a_click_far_from_the_gaze_is_ignored():
    model = ScreenModel(PX, CM).fit(grid(3))
    d, o, _ = seen((200, 200))
    assert not model.add_click(d, o, np.array([1700.0, 1000.0]))
    assert model.clicks == []


def test_model_survives_a_save_and_is_refused_for_another_screen(tmp_path):
    model = ScreenModel(PX, CM).fit(grid(3))
    model.eyes_open, model.error_px, model.distance = np.array([0.9, 0.8]), 71.0, 52.0
    d, o, _ = seen((700, 300))
    model.add_click(d, o, np.array([705.0, 310.0]))
    model.save(tmp_path / "c.json")
    again = ScreenModel.load(PX, tmp_path / "c.json")
    assert np.allclose(again(d, o), model(d, o)) and len(again.clicks) == 1
    assert ScreenModel.load((1280, 800), tmp_path / "c.json") is None
    assert ScreenModel.load(PX, tmp_path / "c.json", network="another") is None
    (tmp_path / "c.json").write_text("{broken")
    assert ScreenModel.load(PX, tmp_path / "c.json") is None


def test_wild_rays_stay_finite():
    model = ScreenModel(PX, CM).fit(grid(3))
    for d in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (0, -1, 0.01)):
        assert np.isfinite(model(np.array(d, float), np.array([0, -8, 52.0, 0, 0]))).all()


def session(rng, noise, lag=0.15, blind=False, lean=True):
    """What the calibration window collects from a simulated person who trails the dot by `lag`."""
    from iris.calibrate import LOOP, POSTURES
    from iris.tracker import Sample

    def look(t, px, origin=(0, -8, 52), head=(0, 0)):
        d, o, _ = seen(px, origin, noise, rng, head)
        return Sample(t, d, o, np.array([0.9, 0.9]), np.array([False, False]), True)

    times = np.arange(0, 18, 1 / 60)
    path = np.array([[np.interp(t, np.linspace(0, 18, 5), np.array(LOOP)[:, k] * PX[k]) for k in (0, 1)] for t in times])
    at = lambda t: [np.interp(t - lag, times, path[:, k]) for k in (0, 1)]
    followed = [] if blind else [look(t, at(t)) for t in np.arange(0.6, 18, 1 / 30)]
    seats = [(0, -5, 38), (0, -8, 52), (0, -12, 72)] if lean else [(0, -8, 52)] * 3
    still = lambda which: [(np.array(s) * PX, [look(0, np.array(s) * PX, seat) for _ in range(20 if not blind else 2)])
                           for seat, p in zip(seats, POSTURES) for part in p[1:] for s in (part[:-1] if which == 1 else part[-1:])]
    circle = [look(0, (960, 600), (3 * np.cos(a), -8 + 2 * np.sin(a), 52), (9 * np.cos(a), 8 * np.sin(a))) for a in np.linspace(0, 6.3, 180)]
    return np.column_stack([times, path]), followed, still(1), (np.array([960.0, 600.0]), circle), still(2)


def test_a_calibration_session_gives_an_accurate_model_despite_lag():
    from iris.calibrate import fit_session
    model, found = fit_session(PX, CM, *session(np.random.default_rng(0), 0.012))
    assert model.error_px < 70 and len(found) == 6
    assert 25 < model.noise_px.mean() < 70 and model.distance == pytest.approx(52)
    # The head circle taught it how much a turned head misleads the gaze estimate.
    turned = [np.linalg.norm(model(d, o) - xy) for d, o, xy in grid(3, head=(6, 8))]
    model.params[-2:] = 0
    unaware = [np.linalg.norm(model(d, o) - xy) for d, o, xy in grid(3, head=(6, 8))]
    assert np.mean(turned) < 0.6 * np.mean(unaware)


def test_a_dot_that_is_looked_at_late_counts_from_when_the_eyes_arrive():
    from types import SimpleNamespace
    from iris.calibrate import arrived
    rng, rows = np.random.default_rng(0), []
    angle = np.radians([(8.0, 9.0)] * 9 + [(0.0, 0.0)] * 10) + np.radians(0.9) * rng.standard_normal((19, 2))
    for i, (x, y) in enumerate(angle):
        rows = arrived(rows + [SimpleNamespace(direction=np.array([np.sin(x), np.sin(y), -1.0]), t=i)])
    assert 8 <= len(rows) <= 11 and rows[-1].t == 18
    still = []
    for x, y in np.radians(0.9) * rng.standard_normal((60, 2)):
        still = arrived(still + [SimpleNamespace(direction=np.array([np.sin(x), np.sin(y), -1.0]), t=0)])
    assert len(still) == 60


def test_the_whole_calibration_runs_and_knows_three_ways_of_sitting(monkeypatch):
    from iris import calibrate
    from iris.tracker import Sample
    clock, rng, said, texts = [0.0], np.random.default_rng(0), [], []
    monkeypatch.setattr(calibrate, "time", type("Clock", (), {"perf_counter": staticmethod(lambda: clock[0])}))
    window = calibrate.CalibrationWindow(type("Tracker", (), {"lids": Lids()})(), PX, CM, said.append)
    window.canvas = type("Canvas", (), {"__getattr__": lambda self, name: lambda *a, text="", **k: texts.append(text)})()
    window.at, steps, z, past = window.px / 2, window._full(), 52.0, []
    try:
        while clock[0] < 200:
            next(steps)
            clock[0] += 1 / 30
            text = " ".join(texts[-4:])
            goal = 36 if "Crouch" in text else 52 if "pulled in" in text else 72 if "usually" in text else z
            z += np.clip(goal - z, -1, 1)
            past.append(window.at.copy())
            head = np.radians(60 * clock[0])
            turn = (12 * np.cos(head), 8 * np.sin(head)) if "circle" in text else (0, 0)
            d, o, _ = seen(past[max(0, len(past) - 5)], (0, -8, z), 0.012, rng, turn)
            window._receive(Sample(clock[0], d, o, np.array([0.9, 0.9]), np.array([False, False]), True))
            texts.clear() if len(texts) > 500 else None
    except StopIteration:
        pass
    model = window.model
    assert model is not None and model.error_px < 80 and clock[0] < 130
    seats = np.exp(model.seats[0][:, 0] * calibration.POSTURE[0])       # distances of the dots
    assert all((np.abs(seats - z) < 4).sum() >= 9 for z in (36, 52, 72))
    assert len([s for s in said if "from" in s and "cm" in s]) == 6
    for z in (36, 52, 72):
        assert np.mean([np.linalg.norm(model(*seen(xy, (0, -8, z))[:2]) - xy) for _, _, xy in grid(3)]) < 90, z


def test_it_measures_what_a_bright_screen_does_to_the_gaze():
    from iris.calibrate import light_effect
    from iris.tracker import Sample
    lit = [i % 2 == 0 for i in range(16)]
    look = lambda xy, low: Sample(0, *seen((xy[0], xy[1] + low))[:2], np.array([0.9, 0.9]), np.array([False, False]), True)
    visits = [(xy, [look(xy, 60 * on)] * 10) for (_, _, xy), on in zip(grid(4), lit)]
    model = ScreenModel(PX, CM).fit(grid(4))
    assert light_effect(model, visits, lit) == pytest.approx(60, abs=12)
    assert light_effect(model, visits, [False] * 16) == 0


def test_each_way_of_sitting_gets_its_own_correction():
    # The gaze network reads too low from afar and too high from close up, which no geometry explains.
    def wrong(xy, z):
        d, o, _ = seen(xy, (0, -8, z))
        d = d + [0, 0.03 if z > 55 else -0.03, 0]
        return d / np.linalg.norm(d), o, np.array(xy, float)
    model = ScreenModel(PX, CM).fit([wrong(xy, z) for z in (36, 70) for _, _, xy in grid(3)])
    low = {z: np.mean([(model(d, o) - xy)[1] for d, o, xy in (wrong(s[2], z) for s in grid(4))]) for z in (36, 70)}
    shift, model.seats = model.seats, None
    plain = {z: np.mean([(model(d, o) - xy)[1] for d, o, xy in (wrong(s[2], z) for s in grid(4))]) for z in (36, 70)}
    model.seats = shift
    assert all(abs(low[z]) < 0.5 * abs(plain[z]) for z in low)
    # On the way from one to the other the cursor moves smoothly.
    d, o, _ = seen((960, 600), (0, -8, 50))
    path = np.array([model(d, o * [1, 1, 0, 1, 1] + [0, 0, z, 0, 0]) for z in np.arange(36, 70, 0.5)])
    assert np.linalg.norm(np.diff(path, axis=0), axis=1).max() < 25


def test_leaning_during_calibration_keeps_it_right_after_sitting_back():
    from iris.calibrate import fit_session
    error = {}
    for lean in (False, True):
        for seed in range(4):
            model, _ = fit_session(PX, CM, *session(np.random.default_rng(seed), 0.012, lean=lean))
            rows = [seen(xy, (0, -12, 76)) for xy in ((300, 200), (1600, 200), (300, 1000), (1600, 1000), (960, 600))]
            error.setdefault(lean, []).append(np.mean([np.linalg.norm(model(d, o) - xy) for d, o, xy in rows]))
    assert np.mean(error[True]) < 0.8 * np.mean(error[False])


def test_the_calibration_closes_when_nobody_is_there(monkeypatch):
    from iris import calibrate
    monkeypatch.setattr(calibrate, "GIVE_UP", 0.05)
    said = []
    window = calibrate.CalibrationWindow(None, PX, CM, said.append)
    window.at = window.px / 2
    window.canvas = type("Canvas", (), {"__getattr__": lambda self, name: lambda *a, **k: None})()
    steps, end = window._full(), time.perf_counter() + 2
    while window.key != "escape" and time.perf_counter() < end:
        next(steps)
    assert window.key == "escape" and len(said) == 1


def test_earlier_calibrations_help_in_a_seat_this_one_never_saw(tmp_path):
    from iris import calibration as c
    rng, path = np.random.default_rng(1), tmp_path / "history.json"
    look = lambda xy, seat: seen(xy, seat, 0.02, rng)
    spots = [(x, y) for x in (200, 960, 1720) for y in (100, 600, 1100)]
    assert c.recall(PX, "a", path) == []
    for seat in ((0, -8, 70), (0, -3, 36), (4, -14, 58)):
        m = ScreenModel(PX, CM).fit([look(s, seat) for s in spots])
        m.error_px = 80.0
        assert c.remember(m, "a", path)
    test = [seen(s, (0, -2, 38)) for s in spots]
    off = lambda m: np.mean([np.linalg.norm(m(d, o) - xy) for d, o, xy in test])
    memory = c.recall(PX, "a", path)
    assert len(memory) == 27
    tries = [[look(s, (0, -8, 66)) for s in spots] for _ in range(8)]
    with_it, without = (np.mean([off(ScreenModel(PX, CM, m).fit(now)) for now in tries]) for m in (memory, ()))
    assert with_it < 0.85 * without
    assert c.recall(PX, "another network", path) == [] and c.recall((1280, 800), "a", path) == []
    m.error_px = 400.0
    assert not c.remember(m, "a", path)
    for _ in range(9):
        m.error_px = 80.0
        c.remember(m, "a", path)
    assert len(c.recall(PX, "a", path)) == 9 * c.SESSIONS


def test_an_offset_of_earlier_sittings_does_not_move_the_cursor():
    spots = [(x, y) for x in (200, 960, 1720) for y in (100, 600, 1100)]
    now = [seen(s) for s in spots]
    earlier = [(d, o, cm(xy - [0, 80])) for d, o, xy in now]        # the same looks, 80 px higher
    low = lambda m: np.mean([(m(d, o) - xy)[1] for d, o, xy in now])
    pull = [abs(low(ScreenModel(PX, CM, earlier * n).fit(now)) - low(ScreenModel(PX, CM).fit(now))) for n in (3, 9, 30)]
    assert pull[0] < 40 and pull[2] < pull[1] + 5


def test_a_session_without_a_face_is_refused():
    from iris.calibrate import fit_session
    assert fit_session(PX, CM, *session(np.random.default_rng(0), 0.012, blind=True)) is None


def test_refresh_helps_when_followed_and_is_rejected_when_ignored():
    from iris.calibrate import REFRESH, refreshed
    model = ScreenModel(PX, CM).fit(grid(4))
    before = model.params.copy()
    spots = [np.array(s) * PX for s in REFRESH]
    turn = np.array([0.03, -0.03, 0])
    moved = [(seen(s)[0] + turn, seen(s)[1], s) for s in spots]
    fresh = refreshed(model, moved, 220)
    off = lambda m: np.mean([np.linalg.norm(m(d, o) - xy) for d, o, xy in moved])
    assert off(fresh) < 0.5 * off(model)
    assert refreshed(model, [(*seen((960, 600))[:2], s) for s in spots], 220) is None
    assert np.array_equal(model.params, before) and model.clicks == []


def test_refresh_dots_start_a_new_sitting_when_they_are_all_off_the_same_way():
    from iris.calibrate import REFRESH, refreshed
    model = ScreenModel(PX, CM).fit(grid(5))
    model.error_px, model.blink = 50.0, {"depth": 0.5, "gap": 0.3}
    spots = [np.array(s) * PX for s in REFRESH]
    later = lambda rows, turn: [(d + turn, o, xy) for d, o, xy in rows]
    off = lambda m, rows: np.mean([np.linalg.norm(m(d, o) - xy) for d, o, xy in rows])
    far, near = np.array([0, -0.07, 0]), np.array([0, -0.01, 0])
    fresh = refreshed(model, later([seen(s) for s in spots], far), 220)
    assert len(fresh.samples) == 5 and len(fresh.memory) == 25 and not fresh.clicks
    assert off(fresh, later(grid(4), far)) < 0.3 * off(model, later(grid(4), far))
    assert fresh.error_px == 50.0 and fresh.blink == model.blink and len(model.samples) == 25
    same = refreshed(model, later([seen(s) for s in spots], near), 220)
    assert len(same.samples) == 25 and len(same.clicks) == 5


def test_a_whole_refresh_shows_both_brightnesses_and_fits_the_new_sitting(monkeypatch):
    from iris import calibrate
    from iris.tracker import Sample
    clock, rng, said, turn, past, light = [0.0], np.random.default_rng(0), [], np.array([0.02, -0.07, 0]), [], []
    monkeypatch.setattr(calibrate, "time", type("Clock", (), {"perf_counter": staticmethod(lambda: clock[0])}))
    window = calibrate.CalibrationWindow(type("Tracker", (), {"lids": Lids()})(), PX, CM, said.append)
    window.canvas = type("Canvas", (), {"__getattr__": lambda self, name: lambda *a, **k: None})()
    window.at, model = window.px / 2, ScreenModel(PX, CM).fit(grid(5))
    steps = window._refresh(model)
    with pytest.raises(StopIteration):
        while clock[0] < 60:
            next(steps)
            clock[0] += 1 / 20
            past.append(window.at.copy())
            light.append(window.bright)
            d, o, _ = seen(past[max(0, len(past) - 4)], noise=0.01, rng=rng)
            window._receive(Sample(clock[0], d + turn, o, np.array([0.9, 0.9]), np.array([False, False]), True))
    fresh, spots = window.model, np.array(past)[np.array(light)] / PX
    assert clock[0] < 30 and light.count(True) > 200 and light.count(False) > 120
    assert (spots.min(0) < 0.1).all() and (spots.max(0) > 0.9).all()
    off = lambda m: np.mean([np.linalg.norm(m(d + turn, o) - xy) for d, o, xy in grid(4)])
    assert off(model) > 150 and off(fresh) < 40
    assert len(fresh.samples) >= calibrate.ENOUGH and len(fresh.memory) == 25 and "Refreshed" in said[-1]


def test_a_new_sitting_remembers_what_clicks_taught_and_forgets_the_oldest(monkeypatch):
    model = ScreenModel(PX, CM).fit(grid(3))
    assert model.add_click(*seen((700, 500)))
    model.next_sitting(grid(4))
    assert len(model.samples) == 16 and len(model.memory) == 10 and not model.clicks
    assert np.allclose(model.memory[-1][2], cm((700, 500)))
    monkeypatch.setattr(calibration, "MAX_MEMORY", 20)
    model.next_sitting(grid(2))
    assert len(model.memory) == 20 and np.allclose(model.memory[-1][2], cm((1840, 1120)))


def test_a_camera_that_dies_is_reopened_and_then_reported(monkeypatch):
    from iris import camera

    class Dead:
        opened = 0

        def read(self):
            raise RuntimeError("unplugged")

        def release(self):
            pass

    def reopen(self):
        Dead.opened += 1
        return Dead()

    monkeypatch.setattr(camera.Camera, "_open", reopen)
    monkeypatch.setattr(camera.Camera, "RETRIES", 2)
    monkeypatch.setattr(camera.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError, match="unplugged"):
        with camera.Camera() as c:
            c.read(5.0)
            c.read(5.0)
    assert Dead.opened == 3


def test_condense_drops_outliers():
    rows = [(np.array([0.0, 0.1, -1.0]), np.zeros(3))] * 20 + [(np.array([0.5, 0.5, -1.0]), np.zeros(3))] * 3
    d, _, keep = condense([(d / np.linalg.norm(d) + 1e-4 * i, o) for i, (d, o) in enumerate(rows)])
    assert keep[:20].all() and not keep[20:].any()
    assert abs(d[0]) < 0.01


# Filter

def noisy(rng, n, sd=50.0, corr=0.6):
    out, e = np.zeros((n, 2)), np.zeros(2)
    for i in range(n):
        e = corr * e + np.sqrt(1 - corr ** 2) * rng.normal(0, sd, 2)
        out[i] = e
    return out


def test_filter_is_steady_at_rest():
    rng = np.random.default_rng(1)
    z = noisy(rng, 900) + 500
    f = FixationFilter((50, 50))
    p = np.array([f(v, i / 30) for i, v in enumerate(z)])[30:]
    assert p.std(0).max() < 0.55 * z.std(0).min()
    assert np.linalg.norm(np.diff(p, axis=0), axis=1).mean() < 0.2 * np.linalg.norm(np.diff(z, axis=0), axis=1).mean()


@pytest.mark.parametrize("fps", [15, 30])
def test_filter_follows_a_look_within_three_frames(fps):
    rng = np.random.default_rng(2)
    late = []
    for _ in range(40):
        z = noisy(rng, 60) + 400
        z[30:] += (700, 300)
        f = FixationFilter((50, 50))
        p = np.array([f(v, i / fps) for i, v in enumerate(z)])
        late.append(next(i for i in range(30, 60) if np.linalg.norm(p[i] - (1100, 700)) < 150) - 30)
    assert np.median(late) <= 1 and np.percentile(late, 90) <= 3


def test_one_glitch_does_not_move_the_cursor_far():
    f = FixationFilter((40, 40))
    for i in range(30):
        f((500, 500), i / 30)
    f((1500, 900), 1.0)
    assert not f.saccade and np.linalg.norm(f.point - 500) < 100
    f((500, 500), 1.03)
    assert not f.saccade


def test_filter_restarts_after_a_gap():
    f = FixationFilter()
    f((100, 100), 0.0)
    assert np.allclose(f((900, 900), 5.0), 900)


def test_glide_arrives_without_overshoot_at_any_rate():
    for dt in (1 / 240, 1 / 60, 1 / 20):
        g = Glide()
        g.reset((0, 0))
        path = np.array([g((800, 0), dt) for _ in range(int(0.4 / dt))])
        assert path[:, 0].max() <= 800.001 and path[-1, 0] > 799 and (np.diff(path[:, 0]) >= -1e-9).all()


# Lids and gestures

def play(script, fps=30, **k):
    """Runs (which lids are shut, seconds) through the real lid tracker. Returns (time, event)."""
    lids, g, out, t = Lids(), Gestures(), [], 0.0
    for closed, seconds in script:
        for _ in range(round(seconds * fps)):
            lids.update(np.where(closed, 0.1, 0.9), t)
            out += [(t, e) for e in g.update(lids.closed, t, lids.dip, lids.blinked, lids.times)]
            t += 1 / fps
    return out


def names(script, **k):
    return [e for _, e in play(script, **k)]


@pytest.mark.parametrize("fps", [15, 30])
def test_blinks_are_counted(fps):
    blink, pause = (BOTH, 0.2), (OPEN, 0.2)
    assert names([(OPEN, 1), blink, (OPEN, 1)], fps=fps) == ["blink-1"]
    assert names([(OPEN, 1), blink, pause, blink, (OPEN, 1)], fps=fps) == ["blink-2"]
    assert names([(OPEN, 1), blink, pause, blink, pause, blink, (OPEN, 1)], fps=fps) == ["blink-3"]


def test_double_blink_is_reported_quickly():
    t, e = play([(OPEN, 1), (BOTH, 0.2), (OPEN, 0.2), (BOTH, 0.2), (OPEN, 1)])[0]
    assert e == "blink-2" and t < 1.6 + 0.45


def natural(times, lowest=0.2, fps=30, wide=0.055, end=3.0, base=1.0):
    """Events for blinks at these times that look like real ones: a smooth dip, seldom fully shut."""
    x, g, out = Lids(), Gestures(), []
    for i in range(round(end * fps)):
        t = i / fps
        level = base * (1 - (1 - lowest) * max(np.exp(-((t - c) / wide) ** 2) for c in times))
        x.update((0.8 * level, 0.76 * level), t)
        out += g.update(x.closed, t, x.dip, x.blinked, x.times)
    return out


@pytest.mark.parametrize("fps", [20, 30])
def test_quick_natural_double_blinks_count_at_any_camera_speed(fps):
    for start in np.arange(1.5, 1.55, 0.01):        # wherever the frames happen to fall
        for pause in (0.25, 0.32, 0.40):
            assert natural([start, start + pause], fps=fps) == ["blink-2"], (start, pause)
    assert natural([1.5], fps=fps) == ["blink-1"]
    assert natural([1.5, 1.8, 2.1], fps=fps) == ["blink-3"]


@pytest.mark.parametrize("fps", [20, 30])
def test_double_blinks_count_when_the_eye_hardly_opens_in_between(fps):
    for start in np.arange(1.5, 1.55, 0.01):
        assert natural([start, start + 0.18], lowest=0.15, wide=0.075, fps=fps) == ["blink-2"], start
        assert natural([start], lowest=0.15, wide=0.12, fps=fps) == ["blink-1"], start      # one slow blink stays one


@pytest.mark.parametrize("fps", [20, 30])
@pytest.mark.parametrize("lowered", [0.85, 0.7, 0.55])
def test_double_blinks_count_wherever_the_eyes_look(fps, lowered):
    """A glance at the edge lowers the lids; the blinks follow at once or after a while."""
    for wait in (0.4, 0.6, 2.5):
        x, g, out = Lids(), Gestures(), []
        x.depth = 0.55                              # learned from deep blinks at the middle of the screen
        for i in range(round((5 + wait) * fps)):
            t = i / fps
            level = 1 - (1 - lowered) * min(1, max(0, t - 2) / 0.1)
            level -= (level - 0.12) * max(np.exp(-((t - 2 - wait - d) / 0.055) ** 2) for d in (0, 0.3))
            x.update(np.array([0.8, 0.76]) * level, t)
            out += g.update(x.closed, t, x.dip, x.blinked, x.times)
        assert out == ["blink-2"], wait


def test_a_slow_camera_hardly_sees_the_eye_open_between_two_blinks():
    """As recorded from a user at 20 pictures a second; the second row is one slow blink."""
    for dip, times in (([.97, .17, .15, .22, .15, .12, .26, .86, .93], 2), ([.97, .3, .12, .11, .11, .12, .3, .86, .93], 1)):
        x, g, out = Lids(), Gestures(), []
        for i, v in enumerate([1.0] * 40 + dip + [1.0] * 20):
            x.update(np.array([0.85, 0.85]) * v, i / 20)
            out += g.update(x.closed, i / 20, x.dip, x.blinked, x.times)
        assert out == [f"blink-{times}"]


def dip_of(before, right, left, after, fps):
    """What one dip of both lids, as recorded from a user, is taken for."""
    x, g, out = Lids([.78, .82]), Gestures(), []
    x.depth, g.gap = .48, .30
    for i, v in enumerate([before] * 30 + list(zip(right, left)) + [after] * 20):
        x.update(np.array(v), i / fps)
        out += g.update(x.closed, i / fps, x.dip, x.blinked, x.times)
    return out


def test_a_second_blink_on_the_way_down_of_the_first_counts():
    assert dip_of((.73, .74), [.29, .22, .21, .08, .08, .12, .46, .67], [.38, .30, .27, .10, .06, .18, .45, .68], (.75, .75), 20.8) == ["blink-2"]
    assert dip_of((.98, 1.02), [.46, .40, .40, .25, .37, .71, .85], [.68, .70, .62, .36, .49, .82, .87], (.97, .99), 15.6) == ["blink-2"]
    # one slow blink falls all the way at once
    assert dip_of((.73, .74), [.48, .31, .19, .08, .08, .12, .46, .67], [.50, .33, .20, .10, .06, .18, .45, .68], (.75, .75), 20.8) == ["blink-1"]


def test_a_double_blink_with_low_lids_is_no_wink():
    """One lid is past the limit for shut, the other just above it."""
    assert dip_of((.66, .71), [.25, .29, .26, .19, .20, .38, .69], [.40, .41, .37, .34, .33, .47, .67], (.78, .77), 15.5) == ["blink-2"]


def test_small_dips_and_looking_down_are_no_blinks():
    assert natural([1.5, 1.8], lowest=0.72) == []
    x, g, out = Lids(), Gestures(), []
    for i in range(150):                            # down for a second, as when reading the taskbar
        x.update(np.array([0.8, 0.8]) * (0.55 if 60 <= i < 90 else 1), i / 30)
        out += g.update(x.closed, i / 30, x.dip, x.blinked, x.times)
    assert out == []


def test_practice_learns_how_deep_and_how_close_the_blinks_are():
    from iris.blinks import DEPTH, Practice
    x, p = Lids(), Practice()
    x.depth = Practice.LOOSE
    centers = [1.5 + 1.5 * k + d for k in range(5) for d in (0, 0.42)]
    for i in range(300):
        level = 1 - 0.55 * max(np.exp(-((i / 30 - c) / 0.055) ** 2) for c in centers)
        x.update(np.array([0.8, 0.8]) * level, i / 30)
        done = p.update(x.dip, x.blinked, i / 30, x.times)
    r = p.result()
    assert done == 5 and 0.30 <= r["depth"] <= 0.42 and 0.3 < r["gap"] <= 0.5
    assert Practice().result() is None


def test_the_practice_step_counts_and_restores_the_tracker(monkeypatch):
    from iris import calibrate
    from iris.blinks import DEPTH
    fake = type("Tracker", (), {"lids": Lids()})()
    window = calibrate.CalibrationWindow(fake, PX, CM, lambda m: None)
    window.canvas = type("Canvas", (), {"__getattr__": lambda self, name: lambda *a, **k: None})()
    steps, x, found = window._practice(), Lids(), None
    next(steps)
    assert fake.lids.depth < DEPTH
    try:
        for i in range(400):
            level = 1 - 0.8 * max(np.exp(-((i / 30 - c) / 0.055) ** 2) for k in range(6) for c in (1.5 + 1.5 * k, 1.8 + 1.5 * k))
            x.update(np.array([0.8, 0.8]) * level, i / 30)
            window.lids.append((x.dip, x.blinked, i / 30, x.times))
            next(steps)
    except StopIteration as e:
        found = e.value
    assert found and fake.lids.depth == DEPTH
    model = ScreenModel(PX, CM).fit(grid(3))
    model.blink = found
    monkeypatch.setattr(calibrate, "BLINK_TIME", 0.0)       # nobody blinks: go on with the usual settings
    with pytest.raises(StopIteration) as stop:
        next(window._practice())
    assert stop.value.value is None


def test_slow_pairs_do_not_click():
    assert names([(OPEN, 1), (BOTH, 0.2), (OPEN, 0.8), (BOTH, 0.2), (OPEN, 1)]) == ["blink-1", "blink-1"]


def test_long_blink_and_rest():
    assert names([(OPEN, 1), (BOTH, 0.6), (OPEN, 1)]) == ["long"]
    assert names([(OPEN, 1), (BOTH, 2.0), (OPEN, 1)]) == []


def test_winks():
    assert names([(OPEN, 1), (LEFT, 0.5), (OPEN, 1)]) == ["wink-left"]
    assert names([(OPEN, 1), (RIGHT, 0.5), (OPEN, 1)]) == ["wink-right"]
    # one lid leading or trailing in a normal blink is not a wink
    assert names([(OPEN, 1), (LEFT, 0.07), (BOTH, 0.2), (RIGHT, 0.1), (OPEN, 1)]) == ["blink-1"]
    assert not any("wink" in e for e in names([(OPEN, 1), (LEFT, 0.07), (BOTH, 0.2), (RIGHT, 0.3), (OPEN, 1)]))


def lids(levels, fps=30):
    x, out = Lids(), []
    for i, v in enumerate(levels):
        x.update(np.array([v, v]) * 0.9, i / fps)
        out.append((x.closed.all(), x.steady(i / fps)))
    return np.array(out)


def test_blink_closes_and_freezes_the_gaze():
    r = lids([1.0] * 60 + [0.55, 0.2, 0.15, 0.2, 0.6, 0.85] + [1.0] * 30)
    assert r[61:64, 0].all() and not r[70:, 0].any()
    assert not r[60:67, 1].any() and r[72:, 1].all()


def test_looking_down_lowers_the_lids_but_keeps_tracking():
    r = lids([1.0] * 60 + [0.7] * 60)
    assert not r[:, 0].any() and r[70:, 1].all()


def test_staring_does_not_let_the_cursor_sink_but_a_look_down_still_moves_it():
    f = FixationFilter((20, 20))
    y = [f((500, 500 + max(0, i - 30) / 3), i / 30)[1] for i in range(210)]        # the estimate sinks by 10 px/s
    assert y[-1] - 500 < 25
    for i in range(210, 225):
        p = f((500, 760), i / 30)
    assert abs(p[1] - 760) < 5


# Picking buttons

ROW = [(100, 100, 140, 140), (150, 100, 190, 140), (200, 100, 240, 140)]


def picking(point=(170, 160), rects=ROW, **k):
    from iris.picker import Item, Picker
    p = Picker(120, **k)
    for i in range(12):
        p(point, i == 0, i / 30)
    assert p.wanted is not None
    p.offer([Item(r) for r in rects], 0.4)
    return p


def test_items_take_turns_for_three_rounds_and_then_leave_it():
    p, seen = picking(), []
    for i in range(12, 600):
        if p((170, 160), False, i / 30) is not None:
            seen.append(p.at)
    turns = [a for a, b in zip(seen, seen[1:] + [None]) if a != b]
    assert turns == [0, 1, 2] * 3 and len(seen) / 30 == pytest.approx(9 * 1.25, abs=0.5)
    assert p.wanted is None and not p.items                 # quiet while the eyes stay
    for i in range(600, 620):
        p((600, 600), i == 600, i / 30)
    assert p.wanted is not None


def test_a_blink_just_after_a_step_means_the_item_before():
    p = picking()
    t = 0.4
    while p.at == 0:
        t += 1 / 30
        p((170, 160), False, t)
    assert p.choose(t + 0.1).rect == ROW[1]
    p = picking()
    while p.at == 0:
        t += 1 / 30
        p((170, 160), False, t)
    assert p.choose(t + 0.6).rect == ROW[2]


def test_large_items_are_clicked_near_the_gaze_and_far_ones_ignored():
    p = picking((500, 300), [(0, 280, 1900, 330), (900, 100, 940, 140)])
    assert len(p.items) == 1 and tuple(p.current.target) == (500, 305) and not p.current.small


def test_a_button_that_grew_or_holds_another_is_still_the_same():
    from iris.elements import same_place
    button = (100, 100, 200, 140)
    assert same_place(button, (92, 92, 208, 148)) and same_place(button, (130, 105, 170, 135))      # hovered, nested
    assert same_place(button, (100, 110, 200, 150))                                                 # moved a little
    assert not same_place(button, (100, 145, 200, 185)) and not same_place(button, (100, 130, 200, 170))


def test_a_link_whose_middle_is_not_its_own_is_clicked_where_it_is():
    from iris.picker import Item
    gaze = np.array([300.0, 120.0])
    assert tuple(Item((100, 100, 500, 140), "read more").aim(gaze, 300).target) == (300, 120)
    assert tuple(Item((100, 100, 500, 140), "read more", (480, 110)).aim(gaze, 300).target) == (480, 110)


def test_bars_that_only_hold_buttons_are_left_out():
    from iris.elements import without_areas
    from iris.picker import Item
    bar, code, issues = Item((100, 200, 1700, 350)), Item((125, 297, 235, 345), "Code"), Item((246, 297, 428, 345), "Issues")
    card, play, doubled = Item((400, 640, 790, 880), "Card"), Item((560, 740, 620, 780), "Play"), Item((125, 297, 235, 357))
    assert without_areas([bar, code, issues, card, play, doubled]) == [code, issues, card, play, doubled]


def test_distance_to_a_button():
    from iris.elements import gap
    assert gap((100, 100, 200, 140), np.array([150.0, 120.0])) == 0
    assert gap((100, 100, 200, 140), np.array([230.0, 180.0])) == 50


def test_the_search_starts_at_the_gaze_and_stays_on_the_screen():
    from iris.elements import spiral
    s = spiral(np.array([10.0, 600.0]), 100, np.array([1920, 1080]))
    assert tuple(s[0]) == (10, 600) and (s >= 0).all() and np.linalg.norm(s - [10, 600], axis=1).max() <= 100


def test_title_bar_buttons_are_measured_by_what_lies_under_each_pixel():
    from iris.elements import grow
    hit = lambda x, y: 20 if 1748 <= x < 1794 and 77 <= y < 117 else 9 if 1702 <= x < 1748 and 77 <= y < 117 else 0
    for x, y in ((1771, 107), (1750, 78), (1792, 115)):
        assert np.abs(np.subtract(grow(hit, x, y), (1748, 77, 1794, 117))).max() <= 2


def test_settings_are_checked_and_written_once(tmp_path):
    from iris import settings
    path, said = tmp_path / "settings.json", []
    assert settings.load(path) == settings.DEFAULTS and path.exists()
    path.write_text('{"left_click": "long blink", "rounds": 99, "drag": "long blink", "wat": 1}')
    s = settings.load(path, said.append)
    assert s["left_click"] == "long blink" and s["rounds"] == 3 and len(said) == 2
    b = settings.bindings(s, said.append)
    assert b == {"long": "left_click", "blink-3": "right_click", "wink-left": "alt_tab"} and len(said) == 3
    path.write_text("{broken")
    assert settings.load(path, said.append) == settings.DEFAULTS


# Test view

def test_the_panel_maps_the_gaze_and_says_when_nobody_is_there():
    from iris.panel import CELL, Panel
    p = Panel((1920, 1200))
    eyes = type("Eyes", (), {"views": [np.full((96, 160, 3), 90, np.uint8)] * 2, "weight": np.array([0.3, 0.7])})()
    for i in range(300):
        p.update((1500, 300), (1480, 310), eyes, i / 30)
    assert p.heat[300 // CELL, 1500 // CELL] == 300 and len(p.path) <= 122
    p.update((-500, 9000), (0, 0), eyes, 10.0)          # outside the screen
    with_face, without = p.picture((1480, 310), eyes), p.picture((1480, 310), None)
    assert with_face.shape == without.shape and (with_face != without).any()
    bright = np.zeros((720, 1280, 3), np.uint8)
    bright[:, :640] = 255                               # the left of the image is the user's right
    seen = p.picture((1480, 310), eyes, Frame(0.0, bgr=bright))
    assert seen.shape == with_face.shape and seen[60, 30].max() < 10 and seen[60, 200].min() > 245
    p.hide()
    assert p._box() is None


def test_the_panel_shows_the_error_during_the_sample_tasks():
    from iris.demo import Score
    from iris.panel import LARGE, Panel
    score = Score()
    p = Panel((1920, 1200), score)
    score.aim((500, 500), "look", 0.0)
    for i in range(90):
        score.update((500, 560), (580, 500), i / 30)
    score.aim((900, 500), "look", 3.0)
    score.update(None, (900, 560), 3.1)
    out = p.picture((900, 560), None)
    left, top, right, bottom = p.corner                     # what the tasks keep free is what the panel covers
    assert out.shape[:2] == (bottom - top, right - left)
    said = {w[0]: w[3] for w in p.words}
    assert said["60 px"] == LARGE and "Average 80 px" in said
    score.aim(None, "rest", 4.0)
    score.update(None, (900, 560), 4.1)
    p.picture((900, 560), None)
    assert not [w for w in p.words if w[3] == LARGE]


def test_text_is_drawn_onto_the_picture():
    from iris.panel import write
    plain = np.zeros((40, 120, 3), np.uint8)
    out = write(plain, [("62 px", 5, 5, 20, (255, 255, 255), 0)])
    assert out.shape == (40, 120, 4) and out[5:30, 5:60, :3].max() > 200 and out[:, 80:, :3].max() == 0


# Sample tasks

def test_the_score_counts_rectangles_once_the_eyes_have_arrived():
    from iris.demo import SETTLED, Score
    s = Score()
    s.update((0, 0), (0, 0), 0.0)
    assert np.isnan(s.trail[-1][1]) and s.average is None       # nothing to look at yet
    assert s.aim((100, 100), "look", 1.0) is None
    s.update((900, 100), (900, 100), 1.0 + SETTLED / 2)         # still on the way
    s.update((100, 150), (130, 100), 1.1 + SETTLED)
    s.update(None, (150, 100), 1.2 + SETTLED)                   # a blink
    assert s.aim((700, 100), "press", 4.0) == ("look", (100.0, 100.0), 40.0, 50.0)
    s.update((700, 400), (700, 100), 6.0)
    assert s.aim(None, "rest", 7.0)[2] == 0.0 and s.average == 40.0     # a picked button is no measurement
    s.update(None, (0, 0), 60.0)
    assert len(s.trail) == 1 and not s.turns


@pytest.mark.parametrize("px", [(1920, 1200), (1366, 768), (2560, 1440), (3840, 2160)])
def test_sample_tasks_stay_on_the_screen_and_clear_of_the_panel(px):
    from iris.demo import PRESS, SPOTS, Score, places, route, tiles
    from iris.panel import Panel
    corner = Panel(px, Score()).corner
    rects = route(tiles(px, corner), px)
    assert len(set(rects)) == len(SPOTS)
    buttons = [r for group in places(px) for r in group]
    for a in rects + buttons:
        assert 0 <= a[0] < a[2] <= px[0] and 0 <= a[1] < a[3] <= px[1]
        assert a[2] <= corner[0] or a[0] >= corner[2] or a[3] <= corner[1] or a[1] >= corner[3]
    for i, a in enumerate(buttons):
        assert not any(a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3] for b in buttons[i + 1:])
    assert all(places(px)[g][k] for g, k in PRESS)


def test_the_tasks_tell_iris_what_to_look_at_and_end_with_it():
    import sys
    from iris.demo import Demo, Score
    said, score = [], Score()
    child = "import sys; print('{\"say\": \"begin\"}'); print('{\"say\": \"look\", \"at\": [300, 200]}', flush=True); sys.stdin.read()"
    demo = Demo((0, 0, 1, 1), score, said.append, [sys.executable, "-c", child])
    begun, end = False, time.perf_counter() + 10
    while score.target is None and time.perf_counter() < end:
        begun |= demo.update(None, (300, 260), time.perf_counter())
        time.sleep(0.01)
    assert begun and tuple(score.target) == (300, 200) and score.trail[-1][1] == 60 and demo.running
    demo.stop()
    assert not demo.running and not said


# Images

def test_nv12_crop_matches_bgr():
    import cv2
    rng = np.random.default_rng(0)
    bgr = cv2.resize(rng.integers(0, 255, (18, 32, 3), np.uint8), (1280, 720), interpolation=cv2.INTER_CUBIC)
    i420 = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420).ravel()
    n = 1280 * 720
    uv = np.stack([i420[n:n + n // 4], i420[n + n // 4:]], 1).ravel()
    frame = Frame.from_nv12(np.r_[i420[:n], uv], 1280, 720, 0.0)
    m = np.array([[0.9, -0.1, 300], [0.1, 0.9, 200]])
    a, b = frame.warp(m, (128, 128)), Frame(0.0, bgr=bgr).warp(m, (128, 128))
    assert np.abs(a.astype(int) - b).mean() < 3


def test_crops_outside_the_image_are_safe():
    frame = Frame(0.0, bgr=np.zeros((720, 1280, 3), np.uint8))
    assert frame.warp(np.array([[1, 0, 5000.0], [0, 1, 5000.0]]), (64, 64)).shape == (64, 64, 3)
    assert frame.rgb(-50, -50, 40, 40)[1] == (0, 0)


# Networks

def test_a_mirrored_strip_looks_the_other_way():
    from iris.runtime import MODELS, load
    net = load(MODELS / "gaze_eyes.xml", "CPU")
    image = np.random.default_rng(0).integers(60, 200, (64, 256, 3), np.uint8)
    yaw, pitch = net(image[None])[0].ravel()
    other_yaw, other_pitch = net(np.ascontiguousarray(image[:, ::-1])[None])[0].ravel()
    assert other_yaw == pytest.approx(-yaw, abs=1e-3) and other_pitch == pytest.approx(pitch, abs=1e-3)
    assert abs(yaw) < 1.2 and abs(pitch) < 1.2


def test_mirroring_the_person_swaps_the_eyes():
    from iris.runtime import MODELS, load
    net = load(MODELS / "gaze_eye.xml", "CPU")
    eyes = np.random.default_rng(0).integers(60, 200, (2, 96, 160, 3), np.uint8)
    head = np.array([[0.2, -0.1], [0.1, -0.1]], np.float32)
    a = net(eyes, head)[0].copy()
    b = net(np.ascontiguousarray(eyes[::-1, :, ::-1]), np.ascontiguousarray(head[::-1] * [-1, 1]).astype(np.float32))[0]
    assert np.allclose(b[::-1] * [-1, 1, 1], a, atol=2e-3)
    assert a[:, 2].sum() == pytest.approx(1, abs=1e-3) and (a[:, 2] > 0).all()


def test_a_network_trained_on_the_user_is_preferred(tmp_path, monkeypatch):
    import shutil
    from iris import gaze
    monkeypatch.setattr(gaze, "data_dir", lambda: tmp_path)
    shipped = gaze.GazeEstimator("CPU")
    for kind in ("xml", "bin"):
        shutil.copy(gaze.MODELS / f"gaze_eye.{kind}", tmp_path)
    with open(tmp_path / "gaze_eye.bin", "ab") as f:
        f.write(b"other")
    own = gaze.GazeEstimator("CPU")
    assert own.personal and not shipped.personal and own.name != shipped.name
    assert gaze.GazeEstimator("CPU", personal=False).name == shipped.name


def test_the_virtual_camera_points_at_its_target():
    from iris.gaze import STRIP, straight_view, to_camera
    camera = np.array([[1000, 0, 640], [0, 1000, 360], [0, 0, 1.0]])
    target = np.array([12.0, -6.0, 55.0])
    bgr = np.zeros((720, 1280, 3), np.uint8)
    u, v = (camera @ target)[:2] / target[2]
    bgr[int(v) - 2:int(v) + 3, int(u) - 2:int(u) + 3] = 255
    view, turn = straight_view(Frame(0.0, bgr=bgr), np.eye(3), target, camera, *STRIP)
    y, x = (np.array(np.nonzero(view[:, :, 0] > 100)).mean(1))
    assert abs(x - 128) < 3 and abs(y - 32) < 3
    # Looking straight into that camera means looking back along the line from the target to it.
    assert np.allclose(to_camera((0.0, 0.0), turn), -target / np.linalg.norm(target))


def test_both_networks_can_be_the_users_own(tmp_path, monkeypatch):
    from iris import gaze
    loaded = []
    net = type("Net", (), {"device": "NPU"})
    monkeypatch.setattr(gaze, "load", lambda path, device: loaded.append(path.parent) or net())
    monkeypatch.setattr(gaze, "data_dir", lambda: tmp_path)
    names = [gaze.GazeEstimator().name]
    for name in ("gaze_eye", "gaze_eyes"):
        (tmp_path / f"{name}.xml").write_text("x")
        (tmp_path / f"{name}.bin").write_bytes(name.encode())
        g = gaze.GazeEstimator()
        names.append(g.name)
        assert g.personal and g.share == (gaze.SHARE if name == "gaze_eye" else gaze.OWN_SHARE)
    assert len(set(names)) == 3                         # a calibration made with other networks is not used
    assert loaded == [gaze.MODELS] * 2 + [tmp_path, gaze.MODELS] + [tmp_path] * 2
    assert gaze.GazeEstimator(personal=False).name == names[0]
