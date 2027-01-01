"""Sample tasks that show what Iris does: look at lit rectangles, then double blink on lit buttons.

The tasks run in a process of their own, because Iris finds buttons of every program but itself. That
process prints what the user is asked to look at, one line of JSON per change, and ends when Iris does.
"""

import json
import os
import queue
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

from . import desktop

LOOK = 2.5              # seconds per rectangle
SAY = 2.2               # seconds an instruction stays
REST = 0.6              # seconds without a target between two buttons
TRY = 15.0              # seconds after which a button that was not clicked is skipped
FLASH = 0.5             # seconds a clicked button stays green or red
CLOSE = 30.0            # seconds the result stays before the tasks close
SETTLED = 1.0           # seconds the eyes and the cursor get to arrive before a target counts for the average
TRAIL = 20.0            # seconds of error kept for the graph

GRID = 6, 5             # rectangles across and down
SPOTS = [(0.5, 0.5), (0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.5, 0.9), (0.3, 0.3), (0.75, 0.7), (0.1, 0.3), (0.6, 0.1), (0.9, 0.5)]
# Where the middle of each group of buttons lies, whether it runs down instead of across, and the names.
GROUPS = [((0.5, 0.5), False, ("Reply", "Forward", "Archive")), ((0.14, 0.05), False, ("Back", "Reload", "Home")),
          ((0.94, 0.5), True, ("Cut", "Copy", "Paste", "Undo")), ((0.55, 0.95), False, ("Previous", "Play", "Next")),
          ((0.86, 0.05), False, ("Share", "Settings", "Sign in"))]
PRESS = [(0, 1), (1, 0), (2, 1), (3, 2), (4, 2), (0, 2)]        # group and button, in this order
BUTTON, GAP = (140, 52), 12         # px on a screen 1200 px high

BG, TILE, EDGE, GLOW = "#17191c", "#20242a", "#2f353e", "#24507a"
TEXT, HINT, ACCENT, INK, PLAIN, RIGHT, WRONG = "#d5d9df", "#949dab", "#5fb3ff", "#17191c", "#2b3038", "#3fb37f", "#d9534f"


class Score:
    """How far the cursor is from the spot the user was asked to look at."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.trail = deque()        # (time, px from the target, nan without one)
        self.turns = deque()        # when the target changed
        self.target, self.kind, self.since = None, None, 0.0
        self.looks = []             # mean error of every finished rectangle
        self._seen = []             # (cursor, gaze) errors on this target once the eyes have arrived

    def aim(self, target, kind, now):
        """A new target, or None. Returns (kind, target, cursor error, gaze error) of the one before."""
        done = None
        if self.target is not None and self._seen:
            cursor, gaze = np.array(self._seen).T
            gaze = gaze[np.isfinite(gaze)]
            done = self.kind, tuple(self.target), float(cursor.mean()), float(gaze.mean()) if len(gaze) else float("nan")
            if self.kind == "look":
                self.looks.append(done[2])
        self.target = None if target is None else np.array(target, float)
        self.kind, self.since, self._seen = kind, now, []
        self.turns.append(now)
        return done

    def update(self, gaze, cursor, now):
        away = lambda p: float("nan") if p is None or self.target is None else float(np.linalg.norm(self.target - p))
        self.trail.append((now, away(cursor)))
        if self.target is not None and now - self.since >= SETTLED:
            self._seen.append((away(cursor), away(gaze)))
        while now - self.trail[0][0] > TRAIL:
            self.trail.popleft()
        while self.turns and now - self.turns[0] > TRAIL:
            self.turns.popleft()

    @property
    def average(self):
        """Over the rectangles so far. Buttons do not count: the cursor is put on those."""
        return float(np.mean(self.looks)) if self.looks else None


class Demo:
    """Iris' side: starts the tasks and keeps the score up to date. `corner` is the box the panel covers."""

    def __init__(self, corner, score, log=print, command=None):
        self.score, self.log = score, log
        self._said = queue.Queue()
        self._process = subprocess.Popen(
            command or [sys.executable, "-m", "iris.demo", *(str(int(v)) for v in corner)], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, text=True, cwd=Path(__file__).resolve().parent.parent)
        self._reader = threading.Thread(target=self._read, name="demo", daemon=True)
        self._reader.start()

    def _read(self):
        for line in self._process.stdout:
            self._said.put(json.loads(line))

    @property
    def running(self):
        return self._process.poll() is None or not self._said.empty()

    def update(self, gaze, cursor, now):
        """Once per frame. True when the tasks begin, so that old pictures can go."""
        begun = False
        while not self._said.empty():
            what = self._said.get()
            if what["say"] == "begin":
                self.score.clear()
                begun = True
            elif what["say"] == "end":
                self.log(f"Tasks: {what['looks']}, {what['presses']}"
                         + ("" if self.score.average is None else f", cursor {self.score.average:.0f} px from the rectangles on average"))
            elif done := self.score.aim(what["at"], what["say"], now):
                kind, (x, y), far, gaze_far = done
                self.log(f"  {kind} at {x:.0f}, {y:.0f}: cursor {far:.0f} px away, gaze before smoothing {gaze_far:.0f} px")
        self.score.update(gaze, cursor, now)
        return begun

    def stop(self):
        try:
            self._process.stdin.close()         # the tasks close when this ends
            self._process.wait(2.0)
        except (OSError, subprocess.TimeoutExpired):
            self._process.kill()
        self._reader.join(1.0)
        if self._process.returncode:
            self.log("The sample tasks stopped with an error")


def tiles(px, corner):
    """Rectangles in a grid over the screen, without those the panel would cover."""
    (nx, ny), out = GRID, []
    wide, high, gap = px[0] / nx, px[1] / ny, 0.012 * px[0]
    for j in range(ny):
        for i in range(nx):
            r = i * wide + gap / 2, j * high + gap / 2, (i + 1) * wide - gap / 2, (j + 1) * high - gap / 2
            if r[2] <= corner[0] or r[0] >= corner[2] or r[3] <= corner[1] or r[1] >= corner[3]:
                out.append(tuple(round(v) for v in r))
    return out


def middle(rect):
    return (rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2


def route(rects, px):
    """The rectangle nearest to each of SPOTS, none of them twice."""
    left, out = list(rects), []
    for spot in SPOTS:
        out.append(min(left, key=lambda r: np.linalg.norm(np.subtract(middle(r), np.multiply(spot, px)))))
        left.remove(out[-1])
    return out


def places(px):
    """Rects of the buttons, one list per group."""
    unit, out = px[1] / 1200, []
    size, gap = np.array(BUTTON) * unit, GAP * unit
    for spot, down, names in GROUPS:
        step = np.array([0, size[1] + gap]) if down else np.array([size[0] + gap, 0])
        first = np.multiply(spot, px) - step * (len(names) - 1) / 2 - size / 2
        out.append([tuple(int(round(v)) for v in (*(first + k * step), *(first + k * step + size))) for k in range(len(names))])
    return out


def ring(size, width, color):
    """PNG of a smooth circle; those tkinter draws have steps."""
    import cv2
    out = np.zeros((size, size, 4), np.uint8)
    out[..., :3] = [int(color[i:i + 2], 16) for i in (5, 3, 1)]
    mask = np.zeros((4 * size, 4 * size), np.uint8)
    cv2.circle(mask, (2 * size, 2 * size), 2 * size - 2 * width - 4, 255, 4 * width)
    out[..., 3] = cv2.resize(mask, (size, size), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".png", out)[1].tobytes()


def mix(a, b, share):
    pair = [[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in (a, b)]
    return "#%02x%02x%02x" % tuple(round(x + (y - x) * share) for x, y in zip(*pair))


class Tasks:
    """The window. Every step is a generator that hands control back once per picture, as in calibrate.py."""

    def __init__(self, px, corner, out=None, cursor=desktop.cursor, place=None):
        import tkinter as tk
        self.px, self.unit, self.out, self.cursor = px, px[1] / 1200, out or sys.stdout, cursor
        self.root = tk.Tk()
        self.root.title("Iris sample tasks")
        self.root.configure(bg=BG)
        if place:
            self.root.overrideredirect(True)
            self.root.geometry(place)
        else:
            self.root.attributes("-fullscreen", True, "-topmost", True)
            self.root.after(50, self.root.focus_force)
        self.canvas = tk.Canvas(self.root, bg=BG, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.root.bind("<Key>", lambda e: setattr(self, "key", e.keysym.lower()))
        self.key = self.clicked = None
        self.tiles = tiles(px, corner)
        self.ring = tk.PhotoImage(data=ring(round(56 * self.unit) | 1, 3, ACCENT))
        self.button = lambda text: tk.Button(
            self.canvas, text=text, relief="flat", bd=0, highlightthickness=0, bg=PLAIN, fg=TEXT, activebackground=PLAIN,
            activeforeground=TEXT, font=("Segoe UI", -round(21 * self.unit)), takefocus=0)

    def run(self):
        steps, failed = self._steps(), []

        def tick():
            try:
                if self.key == "escape":
                    raise StopIteration
                next(steps)
                self.canvas.coords("ring", *self.cursor())
                self.canvas.tag_raise("ring")
                self.root.after(12, tick)
                return
            except StopIteration:
                pass
            except Exception as e:      # tkinter would swallow it and leave the window standing
                failed.append(e)
            self.root.destroy()

        tick()
        self.root.mainloop()
        if failed:
            raise failed[0]

    def _tell(self, say, **more):
        print(json.dumps({"say": say, **more}), file=self.out, flush=True)

    def _clear(self):
        self.canvas.delete("all")
        for w in self.canvas.winfo_children():
            w.destroy()
        self.canvas.create_image(-999, -999, image=self.ring, tags="ring")

    def _text(self, text, y, size=34, color=TEXT):
        self.canvas.create_text(self.px[0] / 2, y * self.px[1], text=text, fill=color, justify="center",
                                font=("Segoe UI", -round(size * self.unit)))

    def _put(self, rect, text):
        b = self.button(text)
        b.configure(command=lambda: setattr(self, "clicked", b))
        self.canvas.create_window(rect[0], rect[1], window=b, width=rect[2] - rect[0], height=rect[3] - rect[1], anchor="nw")
        return b

    @staticmethod
    def _paint(button, back, ink=INK):
        button.configure(bg=back, activebackground=back, fg=ink, activeforeground=ink)

    def _wait(self, seconds):
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            yield

    def _steps(self):
        yield from self._start()
        while True:
            self._tell("begin")
            yield from self._say("Look at the lit rectangle")
            looked = yield from self._look()
            yield from self._say("Look at the lit button and double blink")
            pressed = yield from self._press()
            done = f"{looked} of {len(SPOTS)} rectangles", f"{pressed} of {len(PRESS)} buttons"
            self._tell("end", looks=done[0], presses=done[1])
            if not (yield from self._result(done)):
                return

    def _start(self):
        """Waits, so that a screen recorder can be started first."""
        self._clear()
        x, y, (w, h) = self.px[0] / 2, self.px[1] / 2, np.array(BUTTON) * self.unit * 1.3
        b = self._put([round(v) for v in (x - w / 2, y - h / 2, x + w / 2, y + h / 2)], "Start")
        self._paint(b, ACCENT)
        self._text("Double blink on Start", 0.4)
        self._text("Space  start    Esc  quit", 0.6, 20, HINT)
        self.key = self.clicked = None
        while self.clicked is None and self.key not in ("space", "return"):
            yield

    def _say(self, text):
        self._clear()
        self._text(text, 0.5, 44)
        yield from self._wait(SAY)

    def _look(self):
        """Returns on how many rectangles the cursor was when their time was up."""
        self._clear()
        shapes = {r: self.canvas.create_rectangle(*r, fill=TILE, outline=EDGE, width=2) for r in self.tiles}
        hits = 0
        for rect in route(self.tiles, self.px):
            shape, (x, y), r = shapes[rect], middle(rect), 6 * self.unit
            self.canvas.itemconfigure(shape, outline=ACCENT, width=round(5 * self.unit))
            self.canvas.tag_raise(shape)
            dot = self.canvas.create_oval(x - r, y - r, x + r, y + r, fill=TEXT, outline="")
            self._tell("look", at=(x, y))
            glow, inside, last = 0.0, False, time.perf_counter()
            end = last + LOOK
            while (now := time.perf_counter()) < end:
                cx, cy = self.cursor()
                inside = rect[0] <= cx < rect[2] and rect[1] <= cy < rect[3]
                glow, last = float(np.clip(glow + (now - last) / (0.35 if inside else -0.35), 0, 1)), now
                self.canvas.itemconfigure(shape, fill=mix(TILE, GLOW, glow))
                yield
            hits += inside
            self.canvas.delete(dot)
            self.canvas.itemconfigure(shape, fill=mix(TILE, GLOW, 0.35 * inside), outline=EDGE, width=2)
        self._tell("rest", at=None)
        return hits

    def _press(self):
        """Returns how many of the lit buttons were clicked."""
        self._clear()
        buttons = [[self._put(r, name) for r, name in zip(rects, names)] for rects, (_, _, names) in zip(places(self.px), GROUPS)]
        spots, hits = places(self.px), 0
        for group, k in PRESS:
            self._tell("rest", at=None)
            yield from self._wait(REST)
            want = buttons[group][k]
            self._paint(want, ACCENT)
            self._tell("press", at=middle(spots[group][k]))
            self.clicked, end = None, time.perf_counter() + TRY
            while time.perf_counter() < end and self.clicked is not want:
                if wrong := self.clicked:
                    self.clicked = None
                    self._paint(wrong, WRONG)
                    self.root.after(round(1000 * FLASH), lambda b=wrong: b.winfo_exists() and self._paint(b, PLAIN, TEXT))
                yield
            if self.clicked is want:
                hits += 1
                self._paint(want, RIGHT)
                yield from self._wait(FLASH)
            self._paint(want, PLAIN, TEXT)
        self._tell("rest", at=None)
        return hits

    def _result(self, lines):
        """True to run again."""
        self._clear()
        for i, line in enumerate(lines):
            self._text(line, 0.42 + 0.07 * i, 44)
        self._text("Space  again    Esc  quit", 0.6, 20, HINT)
        self.key, end = None, time.perf_counter() + CLOSE
        while time.perf_counter() < end:
            if self.key in ("space", "return"):
                return True
            yield
        return False


def main():
    def follow():                   # Iris closed or crashed: do not stay behind and cover the screen
        sys.stdin.read()
        os._exit(0)

    threading.Thread(target=follow, daemon=True).start()
    desktop.be_dpi_aware()
    desktop.full_speed()
    Tasks(desktop.screen_size()[0], tuple(int(v) for v in sys.argv[1:5])).run()


if __name__ == "__main__":
    main()
