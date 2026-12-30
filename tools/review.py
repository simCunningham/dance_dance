"""Draws a replay's identities over a recording as a contact sheet, to review the tape by eye.
Run tools/replay.sh first. Give a start, end and step in seconds, or a list of times.

    backend/.venv/bin/python tools/review.py recordings/<name> OUT.jpg START:END:STEP
    backend/.venv/bin/python tools/review.py recordings/<name> OUT.jpg 73.1,104.4
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

COLORS = [(160, 160, 160), (143, 79, 255), (255, 208, 53), (63, 210, 255), (117, 230, 107), (0, 120, 255), (255, 90, 170)]
BONES = ((1, 2), (1, 7), (2, 8), (7, 8), (1, 3), (3, 5), (2, 4), (4, 6), (7, 9), (9, 11), (8, 10), (10, 12))


def main(folder, out, times):
    folder = Path(folder)
    if ":" in times:
        start, end, step = map(float, times.split(":"))
        times = np.arange(start, end, step)
    else:
        times = [float(t) for t in times.split(",")]
    people = json.loads((folder / "people.json").read_text())
    replay = json.loads((folder / "replay.json").read_text())
    stamps = np.array([r["t"] for r in people])
    wanted = {people[k]["t"]: k for k in (int(np.abs(stamps - t * 1000).argmin()) for t in times)}
    cap = cv2.VideoCapture(str(next(folder.glob("camera.*"))))
    tiles = []
    while cap.grab() and len(tiles) < len(wanted):
        k = wanted.get(round(cap.get(cv2.CAP_PROP_POS_MSEC)))
        if k is None:
            continue
        image = cv2.flip(cap.retrieve()[1], 1)
        size = np.array(image.shape[1::-1])
        for person, who in zip(people[k]["people"], replay[k]["ids"]):
            color = COLORS[who % len(COLORS)]
            pose = person["pose"]
            for a, b in BONES:
                if min(pose[a][2], pose[b][2]) > 0.5:
                    cv2.line(image, *[tuple((np.array(pose[j][:2]) * size).astype(int).tolist()) for j in (a, b)], color, 4)
            x, y = (np.array(person["box"][:2]) * size).astype(int)
            cv2.putText(image, f"#{who}", (int(x) + 10, max(45, int(y) - 8)), 0, 1.6, color, 5)
        cv2.putText(image, f"{people[k]['t'] / 1000:.1f}s", (10, size[1] - 15), 0, 1.4, (255, 255, 255), 4)
        tiles.append(cv2.resize(image, (480, 270)))
    while len(tiles) % 4:
        tiles.append(np.zeros((270, 480, 3), np.uint8))
    cv2.imwrite(out, np.vstack([np.hstack(tiles[i : i + 4]) for i in range(0, len(tiles), 4)]))


if __name__ == "__main__":
    main(*sys.argv[1:4])
