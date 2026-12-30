"""Draws a replay's identities over a recording as a contact sheet, to review the tape by eye.
Give a start, end and step in seconds, or a list of times. Shows what tools/replay.sh last made
of the recording, or with --live what the game itself saw and decided while recording.

    backend/.venv/bin/python tools/review.py recordings/<name> OUT.jpg START:END:STEP [--live]
    backend/.venv/bin/python tools/review.py recordings/<name> OUT.jpg 73.1,104.4
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

COLORS = [(160, 160, 160), (143, 79, 255), (255, 208, 53), (63, 210, 255), (117, 230, 107), (0, 120, 255), (255, 90, 170)]
BONES = ((1, 2), (1, 7), (2, 8), (7, 8), (1, 3), (3, 5), (2, 4), (4, 6), (7, 9), (9, 11), (8, 10), (10, 12))


def replayed(folder):
    people = json.loads((folder / "people.json").read_text())
    ids = json.loads((folder / "replay.json").read_text())
    return [(r["t"], [p["pose"] for p in r["people"]], i["ids"]) for r, i in zip(people, ids)]


def seen_live(folder):
    log = json.loads((folder / "log.json").read_text())
    frames = [e for e in log if e["kind"] == "frame"]
    return [(e["t"] - e.get("ms", 0), [p["pose"] for p in e["people"]] if "people" in e else e["found"], e["ids"]) for e in frames]


def main(folder, out, times, live=None):
    folder = Path(folder)
    if ":" in times:
        start, end, step = map(float, times.split(":"))
        times = np.arange(start, end, step)
    else:
        times = [float(t) for t in times.split(",")]
    frames = (seen_live if live == "--live" else replayed)(folder)
    stamps = np.array([t for t, _, _ in frames])
    wanted = sorted({int(np.abs(stamps - t * 1000).argmin()) for t in times})
    cap = cv2.VideoCapture(str(next(folder.glob("camera.*"))))
    tiles = []
    while len(tiles) < len(wanted) and cap.grab():
        t, poses, ids = frames[wanted[len(tiles)]]
        if cap.get(cv2.CAP_PROP_POS_MSEC) < t - 5:
            continue
        image = cv2.flip(cap.retrieve()[1], 1)
        size = np.array(image.shape[1::-1])
        for pose, who in zip(poses, ids):
            color = COLORS[who % len(COLORS)]
            for a, b in BONES:
                if min(pose[a][2], pose[b][2]) > 0.5:
                    cv2.line(image, *[tuple((np.array(pose[j][:2]) * size).astype(int).tolist()) for j in (a, b)], color, 4)
            x, y = (np.array(pose[0][:2]) * size).astype(int)
            cv2.putText(image, f"#{who}", (int(x) - 40, max(45, int(y) - 50)), 0, 1.6, color, 5)
        cv2.putText(image, f"{t / 1000:.1f}s", (10, size[1] - 15), 0, 1.4, (255, 255, 255), 4)
        tiles.append(cv2.resize(image, (480, 270)))
    while len(tiles) % 4:
        tiles.append(np.zeros((270, 480, 3), np.uint8))
    cv2.imwrite(out, np.vstack([np.hstack(tiles[i : i + 4]) for i in range(0, len(tiles), 4)]))


if __name__ == "__main__":
    main(*sys.argv[1:5])
