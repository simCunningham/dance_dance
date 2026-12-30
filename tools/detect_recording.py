"""Finds everyone in a camera recording with the game's own detector (backend/dance/people.py) and
saves it as people.json next to the recording, for tools/replay.ts to test the identity code on.
About 15 frames a second are used, like the live game.

    backend/.venv/bin/python tools/detect_recording.py recordings/<name>
"""
import json
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from dance.people import People  # noqa: E402

GAP = 66


def main(folder):
    folder = Path(folder)
    cap = cv2.VideoCapture(str(next(folder.glob("camera.*"))))
    people, out, batch, last, began = People(), [], [], -GAP, time.time()

    def flush():
        if batch:
            for (t, _), found in zip(batch, people([image for _, image in batch])):
                out.append({"t": t, "people": found})
            batch.clear()

    while cap.grab():
        t = round(cap.get(cv2.CAP_PROP_POS_MSEC))
        if t - last < GAP - 5:
            continue
        last = t
        batch.append((t, cap.retrieve()[1]))
        if len(batch) == 8:
            flush()
    flush()
    (folder / "people.json").write_text(json.dumps(out, separators=(",", ":")))
    print(f"{len(out)} frames in {time.time() - began:.0f}s -> {folder / 'people.json'}")


if __name__ == "__main__":
    main(sys.argv[1])
