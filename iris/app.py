"""Iris: gaze moves the cursor, blinks click."""

import argparse
import gc
import sys
import time
from collections import deque

import numpy as np

from . import desktop, settings
from .blinks import DEPTH, GAP, Gestures
from .calibrate import CalibrationWindow
from .calibration import ScreenModel, condense, recall, remember
from .camera import Camera
from .demo import Demo, Score
from .elements import Finder
from .nudge import Nudge
from .outline import Outline
from .picker import WAIT, Picker
from .panel import Panel
from .pointer import Pointer
from .runtime import data_dir
from .smoothing import FixationFilter
from .tracker import Tracker

REFRESH_HOLD = 4.0          # eyes closed this long: refresh the calibration instead of pausing
CLICK_COOLDOWN = 0.6
RESTED = 0.4                # seconds on one spot before a blink counts as a click; people blink while looking around
SELECTED = 0.3              # the same for an outlined item
FACE_GONE = 1.0             # seconds without a face after which a drag is let go
SCROLL_ZONE = 0.30          # top and bottom share of the screen where a right wink scrolls
SCROLL_STEP, SCROLL_EVERY = 100, 0.3
LOOK_AWAY = 0.20            # gaze further outside the screen than this share freezes the cursor
PAUSE, QUIT, REFRESH, CALIBRATE = "E", "Q", "R", "C"      # with Ctrl+Alt
SITTING = 3600.0            # seconds; a calibration older than this is from another sitting and needs a refresh
REACH = 1.6, 100, 220       # buttons are looked for within this many calibration errors, and px limits at 1920


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


class Controller:
    """Decides what each gaze sample does. Holds no camera, window or network."""

    def __init__(self, model, pointer, out=desktop, actions=None, nudge=False,
                 picker=None, finder=None, outline=None):
        self.model, self.pointer, self.out = model, pointer, out
        self.actions = actions or settings.bindings(settings.DEFAULTS)
        self.picker, self.finder, self.outline = picker, finder, outline
        self.filter = FixationFilter(model.noise_px)
        self.nudge = Nudge(model.px[0]) if nudge else None
        self.gestures = Gestures()
        self.paused = False
        self.wants = None           # "refresh" or "calibrate", handled by the main loop
        self._rays = deque(maxlen=40)
        self._latched = None
        self._placed = None         # gaze rays from just before a click on a nudged spot
        self._chosen = None         # the outlined item a blink was made on
        self._looked = []           # gaze rays from when the buttons around them were looked up
        self._last_click = self._last_scroll = -10.0
        self._closed_since = None
        self._arrived = 0.0         # when the eyes came to rest where they are
        self._meant = False         # the blinks under way began after a rest, so they are on purpose
        self.gaze = None            # estimate of this frame before any smoothing, for the test view
        self._stage = 0
        self._lost = None           # no face since
        self._flip = False
        self._pressed = False
        self.dragging = False
        self.learned = 0

    def request_pause(self):
        """Pause or resume at the next frame. Safe to call from any thread."""
        self._flip = True

    def toggle_pause(self):
        self.paused = not self.paused
        self.drop()
        self.pointer.rest()
        self.release()
        self.filter.reset()
        if self.nudge:
            self.nudge.reset()
        self.out.tone((440, 90), (330, 120)) if self.paused else self.out.tone((330, 90), (440, 120))
        log("Paused" if self.paused else "Resumed")
        if self.paused and self.learned:
            self.model.save()

    def update(self, sample, t):
        if self._flip:
            self._flip = False
            self.toggle_pause()
        self.gaze = None
        in_use = self.pointer.check_mouse()
        if sample is None:
            self._lost = self._lost or t
            self.gestures.reset()
            self._closed_since = self._latched = self._chosen = None
            self.pointer.rest()
            self.release()
            if t - self._lost > FACE_GONE:
                self.drop()
            return
        self._lost = None
        self._long_closure(sample, t)
        events = self.gestures.update(sample.closed, t, sample.dip, sample.blinked, sample.times)
        if self.paused:
            self.drop()
            self.pointer.rest()
            self.release()
            return
        if (sample.dip or sample.closed.any()) and self._latched is None:
            self._meant = self.picker.selected_for(t) >= SELECTED if self.picker and self.picker.current \
                else t - self._arrived >= RESTED
            self._chosen = self.picker.choose(t) if self.picker else None
            # where the user was aiming before the lids moved
            self._latched = tuple(self._chosen.target) if self._chosen else self.pointer.heading()
            self._placed = self._recent(t) if self.nudge and self.nudge.active else None
        if sample.steady:
            self._rays.append((t, sample.direction, sample.pose))
        self._learn(t, in_use)
        if not in_use:
            self._point(sample, t)
            self._act(events, t)
        else:
            self.release()
        if self.gestures.idle:
            self._latched = self._chosen = None

    def _point(self, sample, t):
        if not sample.steady or self.gestures.wink is not None:
            return
        self.gaze = xy = self.model(sample.direction, sample.pose)
        away = self.model.px * LOOK_AWAY
        if (xy < -away).any() or (xy > self.model.px + away).any():
            self.pointer.rest()
            self.release()
            return
        if self.nudge and (self.filter.t is None or t - self.filter.t > self.filter.GAP):
            self.nudge.reset()
        # A miss past the edge is still a look at the edge, and the buttons there are not to be left for it.
        point = np.clip(self.filter(xy, t), 0, self.model.px - 1)
        if self.filter.saccade or self.filter.age == 1:
            self._arrived = t
        if self.nudge:
            point = self.nudge(point, self.filter.saccade, sample.pose[3:], t)
        spot = self._pick(point, t) if self.picker and not self.dragging else None
        self.pointer.aim(point if spot is None else spot)

    def _pick(self, point, t):
        """The outlined item the cursor belongs on, or None."""
        spot = self.picker(point, self.filter.saccade, t, hold=not self.gestures.idle)
        if self.picker.wanted is not None:
            self._looked = [(d, o) for s, d, o in self._rays if t - s < WAIT]
            self.finder.ask(self.picker.wanted, self.picker.radius)
            self.picker.wanted = None
        found = self.finder.poll()
        if found is not None:
            self.picker.offer(found, t)
            spot = self.picker.current.target if self.picker.current else spot
        if self.outline:
            if self.picker.current:
                self.outline.show([i.rect for i in self.picker.items], self.picker.at)
            else:
                self.outline.hide()
        return spot

    def release(self):
        """Forget the outlined items."""
        if self.picker and (self.picker.items or self.picker.busy):
            self.picker.reset()
        if self.outline:
            self.outline.hide()

    def _act(self, events, t):
        ready = t - self._last_click > CLICK_COOLDOWN
        for e in events:
            action = self.actions.get(e)
            if self.dragging:
                if e in ("blink-2", "blink-3", "blink-4", "long"):
                    self._return()
                    self.drop()
                    self._last_click = t
            elif action == "drag" and ready:
                self._return()
                self.release()
                self.out.press(True)
                self.dragging = True
                self.out.tone((660, 60))
                log("Picked up; a double blink drops")
            elif action in ("left_click", "right_click") and not self._meant:
                pass
            elif action == "left_click" and ready:
                self._click(desktop.LEFT, "Left click", t)
            elif action == "right_click" and ready:
                self._click(desktop.RIGHT, "Right click", t)
            elif action == "alt_tab" and ready:
                self.out.alt_tab()
                self._last_click = t
                log("Alt+Tab")
        if self.gestures.wink == 0 and t - self._last_scroll > SCROLL_EVERY:
            y = self.out.cursor()[1] / self.model.px[1]
            if y < SCROLL_ZONE or y > 1 - SCROLL_ZONE:
                self.out.scroll(SCROLL_STEP if y < SCROLL_ZONE else -SCROLL_STEP)
                self._last_scroll = t

    def _return(self):
        """Back to where the user was aiming before the lids moved."""
        if self._latched is not None:
            self.pointer.jump(self._latched)

    def drop(self):
        """Let go of the mouse button if a drag is under way."""
        if self.dragging:
            self.dragging = False
            self.out.press(False)
            log("Dropped")

    def _click(self, button, name, t):
        self._return()
        self._last_click = t
        item = self._chosen
        if item:
            self.picker.done(t)
            if self.outline:
                self.outline.hide()
            if not self.finder.still_there(item):
                self.out.tone((300, 120))
                log("The button has moved; nothing was clicked")
                return
        self.out.click(button)
        # Picking an item says where the eyes were when they came to rest, whatever the gaze estimate was.
        if item and item.small:
            self._teach(self._looked, item.target)
        # The user put the cursor on this spot by hand, or rather by head, so they looked at it.
        # A click without a nudge teaches nothing: it would only confirm its own error.
        if self._placed and self._latched is not None:
            self._teach(self._placed, self._latched)
        x, y = self.out.cursor()
        log(f"{name} at {x:.0f}, {y:.0f}" + (", picked" if item else ""))

    def _long_closure(self, sample, t):
        """Both eyes closed: past HOLD pauses or resumes, past REFRESH_HOLD refreshes. Acts on opening."""
        if sample.closed.all():
            if self._closed_since is None:
                self._closed_since, self._stage = t, 0
            held = t - self._closed_since
            stage = 2 if held >= REFRESH_HOLD else 1 if held >= Gestures.HOLD else 0
            if stage > self._stage:
                self._stage = stage
                self.out.tone((520 if stage == 1 else 780, 80))
        elif self._closed_since is not None and (self._stage == 0 or not sample.closed.any()):
            if self._stage == 1:
                self.toggle_pause()
            elif self._stage == 2 and not self.paused:
                self.wants = "refresh"
            self._closed_since = None

    def _learn(self, t, in_use):
        """A click with the real mouse shows where the user is looking: use it to stay calibrated."""
        down = self.out.left_button_down() and not self.dragging
        clicked, self._pressed = down and not self._pressed, down
        if clicked and in_use:
            self._teach(self._recent(t), self.out.cursor())

    def _recent(self, t):
        return [(d, o) for s, d, o in self._rays if 0.0 < t - s < 0.5]

    def _teach(self, rays, spot):
        if len(rays) < 4:
            return
        d, o, _ = condense(rays)
        if self.model.add_click(d, o, np.array(spot, float)):
            self.learned += 1
            if self.learned % 5 == 0:
                self.model.save()


def calibrate(tracker, px, cm, model=None):
    network = tracker.gaze.name
    result = CalibrationWindow(tracker, px, cm, log, recall(px, network)).run(refresh=model)
    gc.collect()        # Tcl aborts the process if its window is collected on another thread
    if result is not None:
        result.network, result.made = network, time.time()
        result.save()
        if model is None:
            remember(result, network)
    return result


def ready(tracker, px, cm, model):
    """The calibration to start with: a new one, or the saved one brought up to date for this sitting."""
    if model is None:
        return calibrate(tracker, px, cm)
    if time.time() - model.made < SITTING:
        return model
    log("The calibration is over an hour old: follow the dot for 25 s, or press Esc to go on without")
    return calibrate(tracker, px, cm, model) or model


def run(args):
    desktop.be_dpi_aware()
    desktop.full_speed()
    px, cm = desktop.screen_size()
    log(f"Screen {px[0]}x{px[1]} px, {cm[0]:.0f}x{cm[1]:.0f} cm")
    tracker = Tracker(Camera(args.camera))
    model = None if args.calibrate else ScreenModel.load(px, network=tracker.gaze.name)
    log(f"Networks on {tracker.gaze.device}{', trained on you' if tracker.gaze.personal else ''}")
    tracker.start()
    try:
        model = ready(tracker, px, cm, model)
        if model is None:
            return 0
        loop(tracker, model, px, cm, args)
        return 0
    finally:
        tracker.stop()


def know_lids(tracker, control, model):
    """Use what the calibration learned about this user's eyes and blinks."""
    tracker.lids.usual = model.eyes_open
    blink = model.blink or {"depth": DEPTH, "gap": GAP}
    tracker.lids.depth, control.gestures.gap = blink["depth"], blink["gap"]


def reach(model):
    """How far around the gaze to look for buttons, from how wrong the calibration was."""
    unit = model.px[0] / 1920
    return float(np.clip(REACH[0] * (model.error_px or 0), REACH[1] * unit, REACH[2] * unit))


def loop(tracker, model, px, cm, args):
    pointer = Pointer(px).start()
    chosen = settings.load(log=log)
    if args.click == "long":
        chosen["left_click"] = "long blink"
    picker = finder = outline = None
    if chosen["pick_buttons"] and not args.no_pick:
        picker = Picker(reach(model), chosen["seconds_per_button"], chosen["rounds"])
        finder, outline = Finder(px, log).start(), Outline().start()
    control = Controller(model, pointer, actions=settings.bindings(chosen, log), nudge=args.nudge,
                         picker=picker, finder=finder, outline=outline)
    know_lids(tracker, control, model)
    score = Score() if args.demo else None
    panel = Panel(px, score).start() if args.show or args.demo else None
    demo = Demo(panel.corner, score, log) if args.demo else None
    quit_now = []
    keys = desktop.Hotkeys({
        PAUSE: control.request_pause,
        QUIT: lambda: quit_now.append(True),
        REFRESH: lambda: setattr(control, "wants", "refresh"),
        CALIBRATE: lambda: setattr(control, "wants", "calibrate"),
    }).start()
    if keys.failed:
        log("Another program already uses Ctrl+Alt+" + ", ".join(keys.failed))
    log("Running. Ctrl+Alt+E pause, Ctrl+Alt+R refresh, Ctrl+Alt+C calibrate, Ctrl+Alt+Q quit")
    report = time.perf_counter()
    cpu = time.process_time()
    tracker.frames, tracker.busy = 0, 0.0
    try:
        while not quit_now and (demo is None or demo.running):
            sample = tracker.read()
            now = time.perf_counter()
            control.update(sample, sample.t if sample else now)
            if demo and demo.update(control.gaze, desktop.cursor(), now):
                panel.clear()
            if panel:
                panel.update(control.gaze, desktop.cursor(), tracker.gaze if sample else None, now,
                             bool(sample and sample.blinked), tracker.frame)
            if control.wants:
                if panel:
                    panel.hide()
                control.drop()
                control.release()
                pointer.rest()
                fresh = calibrate(tracker, px, cm, model if control.wants == "refresh" else None)
                if fresh is not None:
                    model = control.model = fresh
                    control.filter = FixationFilter(model.noise_px)
                    if picker:
                        picker.radius = reach(model)
                    know_lids(tracker, control, model)
                control.wants = None
                report, cpu = time.perf_counter(), time.process_time()
                tracker.frames, tracker.busy = 0, 0.0
            elif args.verbose and now - report >= 5:
                used = time.process_time()
                log(f"{tracker.frames / (now - report):.0f} FPS, {tracker.busy / max(1, tracker.frames) * 1e3:.1f} ms "
                    f"per frame, {100 * (used - cpu) / (now - report):.0f}% of one core")
                report, cpu = now, used
                tracker.frames, tracker.busy = 0, 0.0
    except KeyboardInterrupt:
        pass
    finally:
        control.drop()
        if demo:
            demo.stop()
        keys.stop()
        pointer.stop()
        if panel:
            panel.stop()
        if picker:
            finder.stop()
            outline.stop()
        if control.learned:
            model.save()
            log(f"Learned from {control.learned} clicks")


def main(argv=None):
    p = argparse.ArgumentParser(prog="iris", description="Control the computer with your eyes.")
    p.add_argument("--calibrate", action="store_true", help="calibrate again before starting")
    p.add_argument("--camera", type=int, default=0, help="camera number")
    p.add_argument("--click", choices=("double", "long"), default="double",
                   help="left click with a double blink or with one long blink")
    p.add_argument("--nudge", action="store_true", help="fine-tune the resting cursor by turning the head")
    p.add_argument("--no-pick", action="store_true", help="do not outline and step through nearby buttons")
    p.add_argument("--show", action="store_true", help="show the eye pictures and a map of the gaze in a corner")
    p.add_argument("--demo", action="store_true", help="run sample tasks with a graph of the error, then quit")
    p.add_argument("--verbose", action="store_true", help="print frame rate and CPU load every 5 s")
    args = p.parse_args(argv)
    if sys.stdout is None:      # started without a console
        sys.stdout = sys.stderr = open(data_dir() / "iris.log", "w", buffering=1, encoding="utf-8")
    try:
        return run(args)
    except (RuntimeError, OSError) as e:
        log(f"Stopped: {e}")
        desktop.tone((400, 150), (300, 150), (200, 300))
        time.sleep(0.8)
        return 1


if __name__ == "__main__":
    sys.exit(main())
