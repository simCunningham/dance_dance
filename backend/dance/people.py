"""Finds the players in a camera frame: everyone's pose, and how each of them looks. The game (POST /people)
and the recording tools (tools/detect_recording.py) both use this, so recordings test the real thing."""
import base64
import threading

import numpy as np
from ultralytics import YOLO

from .reid import Looks
from .tracking import BODY_URL, DEVICE, fetch

CONF = 0.4
SIZE = 640
MOST = 8
# Pets are sometimes taken for people. Anyone found without a clear face and shoulders, or found
# with little certainty, is checked with a model that knows animals too.
ANIMALS_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11m.pt"
PERSON, ANIMALS = 0, list(range(14, 24))
CERTAIN = 0.7
# The model's joints in the game's order (see JOINTS in api.py): nose, then right/left pairs down
# the body. Left and right are as the player's mirror image shows them.
BODY = [0, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
EARS = [4, 3]


def to_pose(points, width, height):
    p = points.copy()
    p[:, 0] = 1 - p[:, 0] / width
    p[:, 1] /= height
    pose = [p[j] for j in BODY]
    # The model has no fingers: point the hands along the forearms.
    for along, across in ((0.4, 0.1), (0.45, -0.06), (0.25, -0.16)):
        for elbow, wrist, side in ((8, 10, 1), (7, 9, -1)):
            arm = (p[wrist][:2] - p[elbow][:2]) * (width, height)
            tip = p[wrist][:2] + (arm * along + np.array([-arm[1], arm[0]]) * across * side) / (width, height)
            pose.append(np.array([*tip, min(p[wrist][2], p[elbow][2])]))
    pose += [p[j] for j in EARS]
    return [[round(float(v), 4) for v in q] for q in pose]


def overlap(box, boxes):
    """How well a box fits the best of some others, 0 to 1."""
    if not len(boxes):
        return 0.0
    w = np.clip(np.minimum(boxes[:, 2], box[2]) - np.maximum(boxes[:, 0], box[0]), 0, None)
    h = np.clip(np.minimum(boxes[:, 3], box[3]) - np.maximum(boxes[:, 1], box[1]), 0, None)
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return float((w * h / (area + (box[2] - box[0]) * (box[3] - box[1]) - w * h)).max())


class People:
    def __init__(self):
        self.body = YOLO(fetch(BODY_URL))
        self.kinds = YOLO(fetch(ANIMALS_URL))
        self.looks = Looks(DEVICE)
        self.lock = threading.Lock()

    def human(self, frame, result):
        """Which of the people found are people, not animals."""
        boxes, points = result.boxes.xyxy.cpu().numpy(), result.keypoints.data.cpu().numpy()
        certain = (result.boxes.conf.cpu().numpy() > CERTAIN) & (points[:, [0, 5, 6], 2] > 0.5).all(1) if len(boxes) else np.zeros(0, bool)
        if certain.all():
            return certain
        seen = self.kinds.predict(frame, conf=0.25, imgsz=320, device=DEVICE, classes=[PERSON, *ANIMALS], verbose=False)[0].boxes
        kinds, where = seen.cls.cpu().numpy(), seen.xyxy.cpu().numpy()
        animal = [overlap(b, where[kinds != PERSON]) for b in boxes]
        person = [overlap(b, where[kinds == PERSON]) for b in boxes]
        return certain | np.array([a < 0.5 or a < p for a, p in zip(animal, person)])

    def __call__(self, frames):
        """BGR frames of one size -> for each, a list of {pose, box, look}; x is mirrored, 0 to 1."""
        with self.lock:
            results = self.body.predict(frames, conf=CONF, imgsz=SIZE, device=DEVICE, max_det=MOST, verbose=False)
            found, crops = [], []
            for frame, r in zip(frames, results):
                h, w = frame.shape[:2]
                people = []
                human = self.human(frame, r)
                for box, points in zip(r.boxes.xyxy.cpu().numpy()[human], r.keypoints.data.cpu().numpy()[human]):
                    x1, y1, x2, y2 = np.clip(box, 0, [w, h, w, h]).round().astype(int)
                    if x2 - x1 < 8 or y2 - y1 < 16:
                        continue
                    crops.append(frame[y1:y2, x1:x2])
                    people.append({"pose": to_pose(points, w, h), "box": [round(float(v), 4) for v in (1 - x2 / w, y1 / h, 1 - x1 / w, y2 / h)]})
                found.append(people)
            looks = iter(self.looks(crops)) if crops else iter(())
        for people in found:
            for person in people:
                # One signed byte per number keeps this small enough to send and remember.
                look = next(looks)
                person["look"] = base64.b64encode((look / np.abs(look).max() * 127).round().astype(np.int8).tobytes()).decode()
        return found
