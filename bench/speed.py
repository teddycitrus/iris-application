"""Cost of every stage: latency, CPU time and memory.

    python -m bench.speed             all stages on a synthetic camera frame of a real photo
    python -m bench.speed --app       the whole app at 30 frames per second (moves no cursor)
    python -m bench.speed --camera    also the live camera for 5 seconds (no frame is stored)

CPU load is what the whole app would use at 30 frames per second, as a share of one core.
"""

import argparse
import ctypes
import time
import urllib.request

import cv2
import numpy as np

from iris.app import Controller
from iris.blinks import Lids
from iris.calibration import ScreenModel
from iris.camera import Camera, Frame
from iris.face import FaceTracker
from iris.gaze import GazeEstimator
from iris.pointer import Pointer
from iris.runtime import data_dir
from iris.smoothing import FixationFilter, Glide
from iris.tracker import Tracker

PHOTO = "https://storage.googleapis.com/mediapipe-assets/portrait.jpg"


def photo_frame(width=1280, height=720):
    path = data_dir() / "bench.jpg"
    if not path.exists():
        urllib.request.urlretrieve(PHOTO, path)
    face = cv2.imread(str(path))
    face = cv2.resize(face, None, fx=height / face.shape[0], fy=height / face.shape[0])
    side = (width - face.shape[1]) // 2
    bgr = cv2.copyMakeBorder(face, 0, 0, side, width - face.shape[1] - side, cv2.BORDER_REPLICATE)
    flat = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420).ravel()
    n = width * height
    uv = np.stack([flat[n:n + n // 4], flat[n + n // 4:]], 1).ravel()
    return Frame.from_nv12(np.concatenate([flat[:n], uv]), width, height, 0.0)


def memory_mb():
    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("faults", ctypes.c_ulong)] + [(f"v{i}", ctypes.c_size_t) for i in range(8)]
    c = Counters()
    handle = ctypes.windll.kernel32.GetCurrentProcess
    handle.restype = ctypes.c_void_p
    ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(handle()), ctypes.byref(c), ctypes.sizeof(c))
    return c.v1 / 1e6


def bench(name, work, n=300, pause=0.004):
    for _ in range(10):
        work()
    took, cpu = [], time.process_time()
    for _ in range(n):
        t = time.perf_counter()
        work()
        took.append(time.perf_counter() - t)
        time.sleep(pause)
    cpu = (time.process_time() - cpu) / n
    print(f"{name:34s}{np.median(took) * 1e3:8.2f}{np.percentile(took, 95) * 1e3:8.2f}{cpu * 1e3:9.2f}"
          f"{cpu * 30 * 100:9.1f}%", flush=True)
    return cpu


class PhotoCamera:
    """A webcam at 30 frames per second that sees the photo wobble a little."""

    def __init__(self, frame):
        self.frames = [np.concatenate([np.roll(frame.y, (k % 3, 2 * k), (0, 1)).ravel(),
                                       np.roll(frame.uv, (k % 3 // 2, k), (0, 1)).ravel()]) for k in range(8)]
        self.n, self.start = 0, time.perf_counter()

    def read(self):
        self.n += 1
        time.sleep(max(0.0, self.start + self.n / 30 - time.perf_counter()))
        return True, self.frames[self.n % 8]

    def release(self):
        pass


def whole_app(device, frame, seconds=12):
    camera = Camera()
    camera.nv12, camera.size, camera._open = True, (1280, 720), lambda: PhotoCamera(frame)
    tracker, model = Tracker(camera, device), ScreenModel((1920, 1200), (30, 19))
    at = [(960, 600)]
    pointer = Pointer((1920, 1200), move=lambda x, y: at.__setitem__(0, (int(round(x)), int(round(y)))),
                      where=lambda: at[0]).start()
    control = Controller(model, pointer)
    tracker.start()

    def run(duration):
        end, n = time.perf_counter() + duration, 0
        while time.perf_counter() < end:
            sample = tracker.read()
            control.update(sample, sample.t if sample else time.perf_counter())
            n += 1
        return n

    run(3)
    cpu, start = time.process_time(), time.perf_counter()
    n = run(seconds)
    took = time.perf_counter() - start
    print(f"{device}: {n / took:.0f} frames/s, {100 * (time.process_time() - cpu) / took:.0f}% of one core, "
          f"{memory_mb():.0f} MB", flush=True)
    pointer.stop(), tracker.stop()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera", action="store_true")
    p.add_argument("--devices", nargs="*", help="NPU, GPU, CPU (default: all present)")
    p.add_argument("--app", action="store_true")
    args = p.parse_args()
    frame = photo_frame()
    if args.app:
        for device in args.devices or ("NPU", "GPU", "CPU"):
            whole_app(device, frame)
        return
    header = f"{'':34s}{'p50 ms':>8s}{'p95 ms':>8s}{'CPU ms':>9s}{'at 30/s':>10s}"
    for device in args.devices or ("NPU", "GPU", "CPU"):
        try:
            face, gaze = FaceTracker(device), GazeEstimator(device)
        except RuntimeError:
            print(f"\nNo {device} here")
            continue
        points = face(frame)
        print(f"\nNetworks on {device}\n{header}")
        bench("find a face (only when lost)", lambda: (face.reset(), face._detect(frame)))
        total = bench("landmarks", lambda: face(frame))
        total += bench("head pose, eye strip and gaze", lambda: gaze(frame, points))
        print(f"{'both':34s}{'':16s}{total * 1e3:9.2f}{total * 3000:9.1f}%\nmemory so far {memory_mb():.0f} MB")
    print(f"\nEverything after the networks\n{header}")
    clock = iter(np.arange(0, 1e6, 1 / 30))
    lids, smooth, glide, rng = Lids(), FixationFilter(), Glide(), np.random.default_rng(0)
    model, sample = ScreenModel((1920, 1200), (30, 19)), gaze(frame, points)
    bench("lid tracking", lambda: lids.update(sample.openness + rng.normal(0, 0.01, 2), next(clock)), 2000, 0)
    bench("screen model", lambda: model(sample.direction, sample.pose), 2000, 0)
    bench("fixation filter", lambda: smooth(rng.normal(500, 50, 2), next(clock)), 2000, 0)
    bench("one glide step (120/s when moving)", lambda: glide(rng.normal(500, 50, 2), 1 / 120), 2000, 0)
    if args.camera:
        for size in ((1280, 720), (1920, 1080)):
            t = time.perf_counter()
            with Camera(0, *size) as camera:
                camera.read(5.0)
                opened, n, cpu, start = time.perf_counter() - t, 0, time.process_time(), time.perf_counter()
                while time.perf_counter() - start < 5:
                    n += camera.read(1.0) is not None
                cpu = (time.process_time() - cpu) / 5
                print(f"Camera {camera.size[0]}x{camera.size[1]} {'NV12' if camera.nv12 else 'BGR'}: open {opened:.1f} s, "
                      f"{n / 5:.1f} new frames/s, {cpu * 100:.0f}% of one core")


if __name__ == "__main__":
    main()
