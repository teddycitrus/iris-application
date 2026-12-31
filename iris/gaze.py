"""Gaze ray and eye state from one frame. Only pictures of the eyes decide the direction.

Each eye is cut out on its own, so a turned head hides at most one of them and never puts the
nose in its place. The head pose serves to cut the pictures and to cancel head movement out.
"""

import zlib
from collections import namedtuple

import cv2
import numpy as np

from .runtime import MODELS, data_dir, load

# Resting-face positions in cm (x image right, y down, z away from the camera) of points
# that do not move with expression, from MediaPipe's canonical face model.
RIGID = {
    33: (-4.446, -2.664, -3.173), 133: (-1.856, -2.585, -3.758),        # right eye corners
    362: (1.856, -2.585, -3.758), 263: (4.446, -2.664, -3.173),         # left eye corners
    168: (0.0, -3.271, -5.236), 6: (0.0, -2.473, -5.789), 197: (0.0, -1.728, -6.317),
    195: (0.0, -1.059, -6.775), 5: (0.0, -0.366, -7.243), 4: (0.0, 0.463, -7.587),
    1: (0.0, 1.127, -7.476), 2: (0.0, 2.089, -6.058),                   # nose ridge
    98: (-1.406, 1.714, -5.241), 327: (1.406, 1.714, -5.241),
    129: (-1.786, 0.978, -4.850), 358: (1.786, 0.978, -4.850),          # nostrils
}
INDEX = np.array(list(RIGID))
MODEL = np.array(list(RIGID.values()), np.float64)
EYE_CENTER = MODEL[:4].mean(0)
LIDS = (((160, 159, 158), (144, 145, 153)), ((385, 386, 387), (380, 374, 373)))

FOCAL = 1.39                # focal length over image height; calibration absorbs the error

# The networks look through a virtual camera that faces its target straight on, level with the
# head, from 60 cm: (focal length, size)
DISTANCE = 60.0
EYE = (1920.0, (160, 96))       # 5 x 3 cm around one eye
STRIP = (1300.0, (256, 64))     # both eyes, 12 x 3 cm
CORNERS = ((33, 133), (362, 263))                       # landmarks: the user's right eye, left eye
CENTERS = (MODEL[:2].mean(0), MODEL[2:4].mean(0))       # the same two eyes on the head model
SHARE = 0.4                     # weight of the strip network in the average
OWN_SHARE = 0.6                 # the same once it was trained on the user too

# direction: unit gaze vector; pose: point between the eyes in cm, then head yaw to the user's
# right and pitch down in degrees; openness: lid gap of the user's right and left eye, cm;
# Camera frame, x image right.
Gaze = namedtuple("Gaze", "direction pose openness")


def head_pose(points, camera, guess=None):
    image = points[INDEX, :2].astype(np.float64)
    if guess is None:
        _, r, t = cv2.solvePnP(MODEL, image, camera, None, flags=cv2.SOLVEPNP_SQPNP)
    else:
        r, t = guess
    _, r, t = cv2.solvePnP(MODEL, image, camera, None, r.copy(), t.copy(), True,
                           flags=cv2.SOLVEPNP_ITERATIVE)
    return r, t


def straight_view(frame, rotation, target, camera, focal, size):
    """RGB view of a head point as seen from straight ahead, and the rotation into that view."""
    distance = np.linalg.norm(target)
    forward = target / distance
    down = np.cross(forward, rotation[:, 0])
    down /= np.linalg.norm(down)
    turn = np.stack([np.cross(down, forward), down, forward])
    w, h = size
    virtual = np.array([[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1]])
    warp = virtual @ np.diag([1, 1, DISTANCE / distance]) @ turn @ np.linalg.inv(camera)
    corners = np.linalg.inv(warp) @ np.array([[0, w, 0, w], [0, 0, h, h], [1] * 4], float)
    corners = corners[:2] / corners[2]
    rgb, (x0, y0) = frame.rgb(*(corners.min(1) - 2), *(corners.max(1) + 3))
    if rgb is None:
        return None, turn
    warp = warp @ np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1]], float)
    return cv2.warpPerspective(rgb, warp, size, flags=cv2.INTER_LINEAR), turn


def equalized(rgb):
    luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    luma[:, :, 0] = cv2.equalizeHist(luma[:, :, 0])
    return cv2.cvtColor(luma, cv2.COLOR_YCrCb2RGB)


def to_camera(angles, turn):
    """Unit vector in the camera frame from a network's (yaw, pitch) in its own view."""
    yaw, pitch = np.asarray(angles, np.float64).ravel()
    return np.array([np.sin(yaw) * np.cos(pitch), np.sin(pitch), -np.cos(yaw) * np.cos(pitch)]) @ turn


class GazeEstimator:
    """`personal`: prefer networks trained on this user, `gaze_eye.xml` and `gaze_eyes.xml` in the data folder."""

    def __init__(self, device="AUTO", personal=True):
        own, second = data_dir() / "gaze_eye.xml", data_dir() / "gaze_eyes.xml"
        self.personal = personal and own.exists()
        path = own if self.personal else MODELS / "gaze_eye.xml"
        self.eye = load(path, device)
        self.device = self.eye.device
        code = zlib.crc32(path.with_suffix(".bin").read_bytes())
        # The second network is free on an NPU or GPU and too slow without one.
        both = self.personal and second.exists() and self.device != "CPU"
        self.strip = None if self.device == "CPU" else load(second if both else MODELS / "gaze_eyes.xml", self.device)
        self.share = OWN_SHARE if both else SHARE
        if both:
            code = zlib.crc32(second.with_suffix(".bin").read_bytes(), code)
        self.name = f"{code:08x}"       # a calibration only fits the networks it was made with
        self.pose = None
        self.views, self.weight = [], np.zeros(2)       # what the network saw last, for the test view

    def reset(self):
        self.pose = None

    def __call__(self, frame, points):
        f = FOCAL * frame.height
        camera = np.array([[f, 0, frame.width / 2], [0, f, frame.height / 2], [0, 0, 1]])
        self.pose = head_pose(points, camera, self.pose)
        rotation, shift = cv2.Rodrigues(self.pose[0])[0], self.pose[1].ravel()
        origin = rotation @ EYE_CENTER + shift
        if not 10 < origin[2] < 300:        # the fit ran away: start clean next frame
            self.pose = None
            return None
        head = np.array([np.arctan2(rotation[0, 2], rotation[2, 2]), np.arcsin(np.clip(-rotation[1, 2], -1, 1))])
        places, views, turns, seen = [], [], [], []
        for corners, center in zip(CORNERS, CENTERS):
            # Where the image shows the eye, at the depth the head model gives it.
            u, v = (points[list(corners), :2].mean(0) - camera[:2, 2]) / f
            place = np.array([u, v, 1.0]) * (rotation @ center + shift)[2]
            view, turn = straight_view(frame, rotation, place, camera, *EYE)
            if view is None:
                return None
            places.append(place), views.append(view), turns.append(turn)
            seen.append(head - [np.arctan2(turn[2, 0], turn[2, 2]), -np.arcsin(turn[2, 1])])
        out = self.eye(np.stack(views), np.array(seen, np.float32))[0]
        # The network says how much each eye counts; ray and starting point are mixed alike.
        weight = out[:, 2].astype(float)
        self.views, self.weight = views, weight
        direction = sum(w * to_camera(o[:2], turn) for w, o, turn in zip(weight, out, turns))
        start = weight @ np.array(places)
        if self.strip:
            view, turn = straight_view(frame, rotation, origin, camera, *STRIP)
            if view is not None:
                direction = (1 - self.share) * direction + self.share * to_camera(self.strip(equalized(view)[None])[0], turn)
                start = (1 - self.share) * start + self.share * origin
        direction /= np.linalg.norm(direction)
        gaps = [np.linalg.norm(points[list(a), :2] - points[list(b), :2], axis=1).mean() for a, b in LIDS]
        return Gaze(direction, np.r_[start, np.degrees(head)], np.array(gaps) * origin[2] / f)
