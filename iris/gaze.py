"""Gaze ray and eye state from one frame, using only the eyes and the nose."""

from collections import namedtuple

import cv2
import numpy as np

from . import weights
from .runtime import load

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
STRIP = (256, 64)           # network input: both eyes seen from straight ahead at 60 cm
STRIP_FOCAL, STRIP_DISTANCE = 1300.0, 60.0

# direction: unit gaze vector; pose: point between the eyes in cm, then head yaw to the user's
# right and pitch down in degrees; openness: lid gap of the user's right and left eye, cm;
# mouth: lip gap over mouth width. Camera frame, x image right.
Gaze = namedtuple("Gaze", "direction pose openness mouth")


def head_pose(points, camera, guess=None):
    image = points[INDEX, :2].astype(np.float64)
    if guess is None:
        _, r, t = cv2.solvePnP(MODEL, image, camera, None, flags=cv2.SOLVEPNP_SQPNP)
    else:
        r, t = guess
    _, r, t = cv2.solvePnP(MODEL, image, camera, None, r.copy(), t.copy(), True,
                           flags=cv2.SOLVEPNP_ITERATIVE)
    return r, t


def eye_strip(frame, rotation, origin, camera):
    """Both eyes warped to a camera that looks straight at them, level with the head."""
    distance = np.linalg.norm(origin)
    forward = origin / distance
    down = np.cross(forward, rotation[:, 0])
    down /= np.linalg.norm(down)
    turn = np.stack([np.cross(down, forward), down, forward])
    virtual = np.array([[STRIP_FOCAL, 0, STRIP[0] / 2], [0, STRIP_FOCAL, STRIP[1] / 2], [0, 0, 1]])
    warp = virtual @ np.diag([1, 1, STRIP_DISTANCE / distance]) @ turn @ np.linalg.inv(camera)
    back = np.linalg.inv(warp)
    corners = back @ np.array([[0, STRIP[0], 0, STRIP[0]], [0, 0, STRIP[1], STRIP[1]], [1] * 4], float)
    corners = corners[:2] / corners[2]
    rgb, (x0, y0) = frame.rgb(*(corners.min(1) - 2), *(corners.max(1) + 3))
    if rgb is None:
        return None, turn
    warp = warp @ np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1]], float)
    strip = cv2.warpPerspective(rgb, warp, STRIP, flags=cv2.INTER_LINEAR)
    luma = cv2.cvtColor(strip, cv2.COLOR_RGB2YCrCb)
    luma[:, :, 0] = cv2.equalizeHist(luma[:, :, 0])
    return cv2.cvtColor(luma, cv2.COLOR_YCrCb2RGB), turn


class GazeEstimator:
    def __init__(self, device="AUTO"):
        try:
            self.net = load(weights.gaze_model(), device)
        except RuntimeError:        # damaged file on disk
            weights.forget()
            self.net = load(weights.gaze_model(), device)
        self.pose = None

    def reset(self):
        self.pose = None

    def __call__(self, frame, points):
        f = FOCAL * frame.height
        camera = np.array([[f, 0, frame.width / 2], [0, f, frame.height / 2], [0, 0, 1]])
        self.pose = head_pose(points, camera, self.pose)
        rotation = cv2.Rodrigues(self.pose[0])[0]
        origin = rotation @ EYE_CENTER + self.pose[1].ravel()
        if not 10 < origin[2] < 300:        # the fit ran away: start clean next frame
            self.pose = None
            return None
        strip, turn = eye_strip(frame, rotation, origin, camera)
        if strip is None:
            return None
        direction = -(self.net(strip[None])[0][0].astype(np.float64) @ turn)
        direction /= np.linalg.norm(direction)
        gaps = [np.linalg.norm(points[list(a), :2] - points[list(b), :2], axis=1).mean() for a, b in LIDS]
        lips = np.linalg.norm(points[13, :2] - points[14, :2])
        width = np.linalg.norm(points[61, :2] - points[291, :2]) + 1e-6
        head = np.degrees([np.arctan2(rotation[0, 2], rotation[2, 2]), np.arcsin(np.clip(-rotation[1, 2], -1, 1))])
        return Gaze(direction, np.r_[origin, head], np.array(gaps) * origin[2] / f, lips / width)
