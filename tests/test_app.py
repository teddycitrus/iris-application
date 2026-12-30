import re
import time
from pathlib import Path

import numpy as np
import pytest

from fakes import PERSON, FakeDesktop, look_at
from iris import settings
from iris.app import Controller
from iris.calibration import ScreenModel
from iris.picker import Item, Picker
from iris.pointer import Pointer
from iris.tracker import Sample

PX, CM = (1920, 1200), (30.1, 18.8)
ROOT = Path(__file__).resolve().parent.parent


class FakePointer:
    def __init__(self, desk):
        self.desk, self.mouse_in_use, self.rested = desk, False, False

    def aim(self, xy):
        self.desk.at, self.rested = tuple(np.round(xy).astype(int)), False

    def rest(self):
        self.rested = True

    def jump(self, xy):
        self.desk.at = tuple(xy)

    def heading(self):
        return self.desk.at

    def check_mouse(self):
        return self.mouse_in_use


class FakeFinder:
    """A screen with fixed buttons. `gone` buttons have moved away since they were found."""

    def __init__(self, rects):
        self.rects, self.gone, self.asked, self._new = rects, False, 0, None

    def ask(self, point, radius):
        self.asked, self._new = self.asked + 1, [Item(r) for r in self.rects]

    def poll(self):
        new, self._new = self._new, None
        return new

    def still_there(self, item):
        return not self.gone


class FakeOutline:
    shown = None

    def show(self, rects, selected):
        self.shown = rects, selected

    def hide(self):
        self.shown = None


class FakeSpeech:
    available = True

    def __init__(self):
        import queue
        self.texts, self.recording, self.busy = queue.Queue(), False, False

    def toggle(self):
        self.recording = self.busy = not self.recording
        return self.recording


class Rig:
    """The controller with a person who does exactly what the test says."""

    def __init__(self, click="double", nudge=False, buttons=None):
        self.model = ScreenModel(PX, CM)
        self.model.params = PERSON.copy()
        self.desk, self.speech, self.t = FakeDesktop(), FakeSpeech(), 0.0
        self.pointer = FakePointer(self.desk)
        self.control = Controller(self.model, self.pointer, self.speech, out=self.desk, nudge=nudge,
                                  actions=settings.bindings({**settings.DEFAULTS, "left_click": f"{click} blink"}))
        if buttons is not None:
            self.control.picker, self.control.finder = Picker(120), FakeFinder(buttons)
            self.control.outline = self.outline = FakeOutline()

    def do(self, at=(960, 600), seconds=0.5, closed=(False, False), mouth=0.0, face=True, head=(0, 0)):
        o = np.array([0, -8, 52.0, *head])
        cm = (PX[0] / 2 - at[0]) * CM[0] / PX[0], at[1] * CM[1] / PX[1]
        for _ in range(round(seconds * 30)):
            closed = np.array(closed)
            s = Sample(self.t, look_at(cm, o), o, np.ones(2), closed, not closed.any(), mouth) if face else None
            self.control.update(s, self.t)
            self.t += 1 / 30
        return self

    def blinks(self, n, **k):
        for _ in range(n):
            self.do(seconds=0.2, closed=(True, True), **k).do(seconds=0.2, **k)
        return self.do(seconds=0.6, **k)

    def made(self, kind):
        return [e for e in self.desk.log if e[0] == kind]


def test_cursor_goes_where_the_person_looks():
    r = Rig().do((300, 200))
    assert np.linalg.norm(np.subtract(r.desk.at, (300, 200))) < 5
    r.do((1700, 1000))
    assert np.linalg.norm(np.subtract(r.desk.at, (1700, 1000))) < 5


def test_double_blink_clicks_left_where_the_eyes_were():
    r = Rig().do((500, 400), 1).do((800, 700), 0.2, closed=(True, True)).do((800, 700), 0.2)
    r.do((800, 700), 0.2, closed=(True, True)).do((800, 700), 0.6)
    (_, button, at), = r.made("click")
    assert button == (0x0002, 0x0004) and np.linalg.norm(np.subtract(at, (500, 400))) < 5


def test_triple_blink_clicks_right_only():
    r = Rig().do(seconds=1).blinks(3)
    assert [b for _, b, _ in r.made("click")] == [(0x0008, 0x0010)]


def test_four_blinks_drag_and_a_double_blink_drops():
    r = Rig().do((400, 400), 1).blinks(4, at=(400, 400)).do((1400, 800), 1)
    assert [e[1] for e in r.made("press")] == [True] and not r.made("click")
    r.blinks(2, at=(1400, 800))
    (_, _, start), (_, down, end) = r.made("press")
    assert not down and not r.made("click")
    assert np.linalg.norm(np.subtract(start, (400, 400))) < 5 and np.linalg.norm(np.subtract(end, (1400, 800))) < 5


def test_pausing_lets_go_of_a_drag():
    r = Rig().do(seconds=1).blinks(4).do(seconds=2.4, closed=(True, True)).do()
    assert r.control.paused and [e[1] for e in r.made("press")] == [True, False]


def test_single_blink_does_nothing_unless_long_clicks_are_on():
    assert not Rig().do(seconds=1).blinks(1).made("click")
    long = lambda style: Rig(style).do(seconds=1).do(seconds=0.6, closed=(True, True)).do(seconds=1).made("click")
    assert len(long("long")) == 1 and not long("double")


def test_winks_switch_windows_and_scroll():
    assert len(Rig().do(seconds=1).do(seconds=0.5, closed=(False, True)).do().made("alt_tab")) == 1
    r = Rig().do((960, 60), 1).do((960, 60), 1.2, closed=(True, False)).do()
    assert len(r.made("scroll")) >= 3 and all(a > 0 for _, a in r.made("scroll")) and not r.made("alt_tab")
    assert not Rig().do((960, 600), 1).do((960, 600), 1.2, closed=(True, False)).made("scroll")


def test_eyes_closed_pauses_and_resumes():
    r = Rig().do(seconds=1).do(seconds=2.4, closed=(True, True)).do((300, 300), 1)
    assert r.control.paused and r.pointer.rested and not r.made("click")
    r.blinks(2)
    assert not r.made("click")
    r.do(seconds=2.4, closed=(True, True)).do((300, 300), 1)
    assert not r.control.paused and np.linalg.norm(np.subtract(r.desk.at, (300, 300))) < 5


def test_a_blink_during_a_held_wink_neither_pauses_nor_stops_scrolling():
    r = Rig().do((960, 60), 1).do((960, 60), 0.07, closed=(True, True)).do((960, 60), 2.5, closed=(True, False))
    before = len(r.made("scroll"))
    r.do((960, 60), 0.15, closed=(True, True)).do((960, 60), 2, closed=(True, False)).do((960, 60), 1)
    assert not r.control.paused and r.control.wants is None
    assert before >= 5 and len(r.made("scroll")) >= before + 4


def test_walking_away_lets_go_of_a_drag():
    r = Rig().do(seconds=1).blinks(4).do(seconds=0.5, face=False)
    assert r.control.dragging
    r.do(seconds=1, face=False)
    assert [e[1] for e in r.made("press")] == [True, False]


def test_eyes_closed_while_dictating_does_nothing_and_one_lost_frame_does_not_stop_it():
    r = Rig().do(seconds=1).do(seconds=1.7, mouth=0.4)
    r.do(seconds=0.04, face=False).do(seconds=3, mouth=0.4)
    assert r.speech.recording
    r.do(seconds=0.5).do(seconds=2.4, closed=(True, True)).do().do(seconds=4.4, closed=(True, True)).do()
    assert r.speech.recording and not r.control.paused and r.control.wants is None


def test_turning_the_head_does_not_move_the_cursor():
    r = Rig().do((900, 600), 1.5)
    for head in ((12, 0), (-12, 8), (0, -15), (25, 10)):
        r.do((900, 600), 1.5, head=head)
        assert np.linalg.norm(np.subtract(r.desk.at, (900, 600))) < 10


def test_coming_back_with_the_head_turned_does_not_nudge():
    r = Rig(nudge=True).do((900, 600), 2).do(seconds=5, face=False).do((900, 600), 2, head=(8, 4))
    assert np.linalg.norm(np.subtract(r.desk.at, (900, 600))) < 10


def test_hotkey_pause_waits_for_the_next_frame():
    r = Rig().do(seconds=1)
    r.control.request_pause()
    assert not r.control.paused
    assert r.do(seconds=0.04).control.paused


def test_eyes_closed_longer_asks_for_a_refresh():
    r = Rig().do(seconds=1).do(seconds=4.4, closed=(True, True)).do()
    assert r.control.wants == "refresh" and not r.control.paused


def test_mouth_starts_and_stops_dictation_and_locks_the_rest():
    r = Rig().do((400, 400), 1).do((400, 400), 1.7, mouth=0.4)
    assert r.speech.recording
    at = r.desk.at
    r.do((1500, 900), 1).blinks(2)
    assert r.desk.at == at and not r.made("click")
    r.do(seconds=4, mouth=0.4)          # one toggle per opening
    assert not r.speech.recording
    r.speech.texts.put("caf\u00e9")
    assert r.do().made("type") == [("type", "caf\u00e9 ")]


class FakeHex:
    """Answers like hex.exe. `state` is what it is doing."""

    def __init__(self, state="idle"):
        self.state, self.calls = state, []

    def __call__(self, *args):
        self.calls.append(args)
        if args[0] == "status":
            out = '{"capture": {"state": "%s"}}' % self.state
        else:
            self.state, out = ("recording", "") if args[1] == "start" else ("idle", "hello")
        return type("Result", (), {"returncode": 0, "stdout": out, "stderr": ""})()


def hex_speech(monkeypatch, state="idle"):
    from iris import speech
    monkeypatch.setattr(speech, "CHECK", 0.1)
    s = speech.Speech(backend="none", log=lambda m: None)
    s.name, s._hex, s._run_hex = "Hex", "hex", FakeHex(state)
    return s


def test_dictation_ended_in_hex_frees_the_cursor(monkeypatch):
    s = hex_speech(monkeypatch)
    assert s.toggle()
    time.sleep(0.3)
    assert s.busy
    s._run_hex.state = "idle"               # cancelled with Hex's own shortcut
    s._thread.join(2)
    assert not s.busy and s.texts.empty()


def test_dictation_still_types_and_never_takes_over_a_running_one(monkeypatch):
    s = hex_speech(monkeypatch)
    s.toggle()
    time.sleep(0.3)
    s.toggle()
    s._thread.join(2)
    assert s.texts.get(timeout=1) == "hello"
    other = hex_speech(monkeypatch, "recording")
    other.toggle()
    other._thread.join(2)
    assert not other.busy and all(c[0] == "status" for c in other._run_hex.calls)


CORNER = [(1700, 0, 1770, 44), (1775, 0, 1845, 44), (1850, 0, 1920, 44)]       # minimize, maximize, close


def test_the_cursor_steps_through_close_buttons_and_a_double_blink_clicks_the_selected_one():
    r = Rig(buttons=CORNER).do((400, 700), 1).do((1800, 70), 0.6)
    assert r.desk.at == (1810, 22)                          # the nearest one first
    seen = [r.desk.at]
    for _ in range(80):
        r.do((1800, 70), 1 / 30)
        if r.desk.at != seen[-1]:
            seen.append(r.desk.at)
    assert seen == [(1810, 22), (1885, 22), (1735, 22)]
    r.do((1800, 70), 0.5).blinks(2, at=(1800, 70))
    assert r.made("click") == [("click", (0x0002, 0x0004), (1735, 22))]
    assert r.outline.shown is None


def test_a_single_button_is_selected_at_once_and_the_click_teaches():
    r = Rig(buttons=[(900, 500, 960, 540)]).do((400, 700), 1).do((870, 580), 1.5)
    assert r.desk.at == (930, 520) and r.outline.shown == ([(900, 500, 960, 540)], 0)
    r.blinks(2, at=(870, 580))
    assert len(r.made("click")) == 1 and r.control.learned == 1
    r.control.picker = None
    before = np.linalg.norm(np.subtract((870, 580), (930, 520)))
    r.do((400, 700), 1).do((870, 580), 1.5)
    assert np.linalg.norm(np.subtract(r.desk.at, (930, 520))) < 0.7 * before


def test_nothing_is_clicked_when_the_button_has_moved():
    r = Rig(buttons=CORNER).do((400, 700), 1).do((1800, 70), 0.8)
    r.control.finder.gone = True
    r.blinks(2, at=(1800, 70))
    assert not r.made("click") and r.control.learned == 0


def test_looking_away_mouse_and_pause_end_the_picking():
    r = Rig(buttons=CORNER).do((400, 700), 1).do((1800, 70), 0.8)
    assert r.outline.shown
    r.do((600, 700), 0.3)
    assert r.outline.shown is None and r.desk.at[0] < 700
    r.do((1800, 70), 0.8)
    r.pointer.mouse_in_use = True
    assert r.do((1800, 70), 0.1).outline.shown is None
    r.pointer.mouse_in_use = False
    r.do((400, 700), 1).do((1800, 70), 0.8)
    r.control.request_pause()
    assert r.do((1800, 70), 0.1).outline.shown is None


def test_losing_the_face_or_looking_away_freezes_the_cursor():
    r = Rig().do((500, 500), 1)
    at = r.desk.at
    assert r.do(face=False).pointer.rested and r.desk.at == at
    r.do((500, 2600), 1)
    assert r.pointer.rested and r.desk.at == at


def test_with_nudge_on_a_slight_head_turn_fine_tunes_the_cursor():
    r = Rig(nudge=True).do((900, 600), 1.5)
    start = np.array(r.desk.at)
    r.do((900, 600), 1, head=(1.2, 0.5))            # natural sway
    assert np.linalg.norm(r.desk.at - start) < 6
    r.do((900, 600), 1, head=(5, 0))                # turned to the right
    moved = r.desk.at - start
    assert 40 < moved[0] < 90 and abs(moved[1]) < 10
    r.do((960, 640), 0.5, head=(5, 0))              # the gaze estimate wobbles: the spot is held
    assert np.linalg.norm(r.desk.at - start - moved) < 6
    r.do((1700, 200), 0.6, head=(5, 0))             # a real look away takes over at once
    assert np.linalg.norm(np.subtract(r.desk.at, (1700, 200))) < 10


def test_clicking_a_nudged_spot_teaches_and_a_plain_blink_click_does_not():
    r = Rig(nudge=True)
    r.model.params[5] += 1.5                        # the calibration has drifted by 96 px
    r.do((900, 600), 1.5).blinks(2, at=(900, 600))
    assert len(r.made("click")) == 1 and r.control.learned == 0
    before = abs(r.desk.at[0] - 900)
    # The user sees the cursor beside the button and turns the head until it is on it.
    r.do((900, 600), 1.5)
    turn = -np.sign(r.desk.at[0] - 900) * (1.5 + before / 20)
    r.do((900, 600), 1.0, head=(turn, 0))
    assert abs(r.desk.at[0] - 900) < 12
    r.blinks(2, at=(900, 600), head=(turn, 0))
    assert len(r.made("click")) == 2 and r.control.learned == 1
    r.do((1500, 300), 1.5).do((900, 600), 1.5)
    assert abs(r.desk.at[0] - 900) < 0.5 * before


def test_head_turning_along_with_a_look_does_not_nudge():
    r = Rig(nudge=True).do((300, 600), 1.5)
    for i in range(12):
        r.do((1600, 600), 1 / 30, head=(i, 0))
    r.do((1600, 600), 1.5, head=(12, 0))
    assert np.linalg.norm(np.subtract(r.desk.at, (1600, 600))) < 10


def test_learns_from_real_mouse_clicks_only():
    r = Rig().do((500, 500), 1)
    r.desk.button = True
    r.do((500, 500), 0.1)
    assert r.control.learned == 0           # nobody touched the mouse
    r.desk.button, r.pointer.mouse_in_use = False, True
    r.do((500, 500), 0.5)
    r.desk.at, r.desk.button = (560, 540), True
    r.do((500, 500), 0.3)
    assert r.control.learned == 1 and len(r.model.clicks) == 1


def test_own_movement_is_never_taken_for_the_mouse():
    desk = FakeDesktop((0, 0))
    p = Pointer(PX, move=desk.move, where=desk.cursor).start()
    rng, phantom = np.random.default_rng(0), 0
    for _ in range(12):
        p.aim(rng.uniform((0, 0), PX))
        for _ in range(60):
            phantom += p.check_mouse()
            time.sleep(0.001)
    p.stop()
    assert phantom == 0


def test_a_click_right_after_a_look_goes_to_the_target_not_to_the_way_there():
    desk = FakeDesktop((300, 300))
    p = Pointer(PX, move=desk.move, where=desk.cursor).start()
    p.aim((1500, 900))
    time.sleep(0.03)
    assert p.heading() == (1500, 900) and np.linalg.norm(np.subtract(desk.at, (1500, 900))) > 50
    p.stop()


def test_pointer_glides_then_sleeps_and_yields_to_the_mouse():
    desk, path = FakeDesktop((0, 0)), []
    p = Pointer(PX, move=lambda x, y: (path.append((time.perf_counter(), x, y)), desk.move(x, y)), where=desk.cursor).start()
    p.aim((1000, 600))
    time.sleep(0.5)
    assert np.linalg.norm(np.subtract(desk.at, (1000, 600))) < 2
    steps = np.linalg.norm(np.diff([(x, y) for _, x, y in path], axis=0), axis=1)
    assert len(path) > 20 and steps.max() < 350
    n = len(path)
    time.sleep(0.2)
    assert len(path) == n                   # no work while resting
    desk.at = (200, 200)                    # someone moves the mouse
    assert p.check_mouse()
    p.aim((1500, 900))
    time.sleep(0.1)
    assert desk.at == (200, 200)
    p.stop()


@pytest.mark.parametrize("path", sorted(p for g in ("iris/*.py", "bench/*.py", "tests/*.py", "*.md", "main.py")
                                        for p in ROOT.glob(g)), ids=lambda p: p.name)
def test_plain_ascii(path):
    bad = re.findall(r"[^\x00-\x7f]", path.read_text(encoding="utf-8"))
    assert not bad, sorted(set(bad))
