"""Camera frame in, gaze sample out. The one place that runs the networks."""

import threading
import time
from collections import namedtuple

from .blinks import Lids
from .camera import Camera
from .face import FaceTracker
from .gaze import GazeEstimator

# t: capture time; steady: False around blinks, when the gaze is not to be trusted; the rest as in Gaze
Sample = namedtuple("Sample", "t direction pose openness closed steady dip blinked times", defaults=(False, 0.0, 1))


AWAY = 2.0              # seconds without a face after which the app only checks now and then
AWAY_PAUSE = 0.15       # seconds between those checks


class Tracker:
    def __init__(self, camera=None, device="AUTO", usual_opening=None, personal=True):
        self.camera = camera or Camera()
        self.face = FaceTracker(device)
        self.gaze = GazeEstimator(device, personal)
        self.lids = Lids(usual_opening)
        self.frames = 0
        self.busy = 0.0         # seconds of work, for the load readout
        self.points = None      # landmarks of the last frame
        self.frame = None       # and the frame itself, for the camera view
        self._seen = 0.0

    def start(self):
        self.camera.start()
        return self

    def stop(self):
        self.camera.stop()

    def read(self, timeout=1.0):
        """Next Sample, or None when no frame came or no face is visible."""
        if time.perf_counter() - self._seen > AWAY:
            time.sleep(AWAY_PAUSE)
        frame = self.camera.read(timeout)
        if frame is None:
            return None
        begin = time.perf_counter()
        sample = self.process(frame)
        self.busy += time.perf_counter() - begin
        self.frames += 1
        return sample

    def process(self, frame):
        self.frame = frame
        self.points = points = self.face(frame)
        gaze = self.gaze(frame, points) if points is not None else None
        if gaze is None:
            self.gaze.reset()
            return None
        self._seen = time.perf_counter()
        self.lids.update(gaze.openness, frame.t)
        return Sample(frame.t, gaze.direction, gaze.pose, gaze.openness, self.lids.closed.copy(),
                      self.lids.steady(frame.t), self.lids.dip, self.lids.blinked, self.lids.times)


class TrackerThread:
    """Feeds samples to `sink` from a worker thread, for code that owns the main thread."""

    def __init__(self, tracker, sink):
        self.tracker, self.sink = tracker, sink
        self.error = None
        self._running = True
        self._thread = threading.Thread(target=self._run, name="tracker", daemon=True)
        self._thread.start()

    def _run(self):
        try:
            while self._running:
                self.sink(self.tracker.read(0.5))
        except Exception as e:      # a dead tracker must not look like a missing face
            self.error = str(e) or type(e).__name__

    def stop(self):
        self._running = False
        self._thread.join(timeout=2.0)
