import argparse
import json
import pickle
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .tracking import Scanner, identities

MIN_VISIBILITY = 0.5
FLOOR_BAND = 0.06
SQUASH_RATIO = 0.65
SQUASH_WINDOW = 30
SQUASH_GAP = 1.0
BOX_MARGIN = 0.1
BOX_SPAN = 0.6
JUMP = 0.15
JUMP_WINDOW = 4
STRETCH = 1.4
BLEND_GAP = 0.3
EDGE = 0.25
EDGE_POSES = 7
UNISON_SPAN = 2.0
UNISON_MAX = 0.45
UNISON_FRAMES = 10
CORE = list(range(11, 29))
BONES = [(11, 13, [15, 17, 19, 21]), (13, 15, [17, 19, 21]), (12, 14, [16, 18, 20, 22]), (14, 16, [18, 20, 22]), (23, 25, [27, 29, 31]), (25, 27, [29, 31]), (24, 26, [28, 30, 32]), (26, 28, [30, 32])]
def scan(video_path, fps, on_progress=None):
    cache = video_path.with_name("scan.pkl")
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    size = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scanner = Scanner()
    times, people = [], []
    next_t, index = 0.0, 0
    while cap.grab():
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        index += 1
        if t + 1e-6 < next_t:
            continue
        next_t += 1 / fps
        _, frame = cap.retrieve()
        found = scanner(frame)
        for p in found:
            p["emb"] = p["emb"].astype(np.float16)
            p["look"] = p["look"].astype(np.float32)
        times.append(t)
        people.append(found)
        if on_progress and total:
            on_progress(min(index / total, 1) * 0.95)
    cap.release()
    result = times, people, size
    cache.write_bytes(pickle.dumps(result))
    return result


def outside(person, t, ignore, width, height):
    x, y = (person["box"][0] + person["box"][2]) / 2 / width, (person["box"][1] + person["box"][3]) / 2 / height
    return not any(x0 <= x <= x1 and y0 <= y <= y1 and (not span or span[0] <= t <= span[1]) for x0, y0, x1, y1, *span in ignore)


def reflected(person, mirrors, width, height):
    # A mirror's floor line is where the mirror wall meets the floor. Anyone whose feet are on
    # the far side of it from the room is standing inside the mirror, so it is a reflection.
    x, y = (person["box"][0] + person["box"][2]) / 2 / width, person["box"][3] / height
    for mirror in mirrors:
        (x1, y1), (x2, y2) = mirror["floor"]
        if not min(x1, x2) <= x <= max(x1, x2):
            continue
        side = lambda px, py: (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)
        if side(x, y) * side(*mirror["room"]) < 0:
            return True
    return False


def detect(video_path, fps, dancers, on_progress=None, ignore=(), mirrors=()):
    times, people, (width, height) = scan(video_path, fps, on_progress)
    people = [[p for p in found if outside(p, t, ignore, width, height) and not reflected(p, mirrors, width, height)] for t, found in zip(times, people)]
    owner = identities(times, people, dancers)
    frames = [[None if j is None else people[f][j]["pose"] for j in row] for f, row in enumerate(owner)]
    boxes = [[None if j is None else people[f][j]["box"] / [width, height, width, height] for j in row] for f, row in enumerate(owner)]
    repaired, anchors = repair(times, frames, boxes, dancers, height / width)
    clamp_limbs(frames, dancers, height / width)
    spare = [[((p["box"][0] + p["box"][2]) / 2 / width, p["box"][3] / height, p["pose"]) for j, p in enumerate(found) if j not in row] for found, row in zip(people, owner)]
    frames, estimated = fill(times, frames, dancers, height / width, spare, anchors)
    clamp_limbs(frames, dancers, height / width)
    for f, d in repaired:
        estimated[f].append(d)
    return times, frames, estimated, width, height


def clamp_limbs(frames, dancers, aspect):
    scale = np.array([1 / aspect, 1])
    for d in range(dancers):
        seen = [f for f in range(len(frames)) if frames[f][d] is not None]
        if not seen:
            continue
        poses = np.stack([frames[f][d] for f in seen])
        for parent, child, rest in BONES:
            length = np.linalg.norm((poses[:, child, :2] - poses[:, parent, :2]) * scale, axis=1)
            limit = STRETCH * np.median(length)
            for i in np.flatnonzero(length > limit):
                shift = (poses[i, child, :2] - poses[i, parent, :2]) * (limit / length[i] - 1)
                poses[i, [child, *rest], :2] += shift
        for f, pose in zip(seen, poses):
            frames[f][d] = pose


def misplaced(pose, box):
    x0, y0, x1, y1 = box
    mx, my = (x1 - x0) * BOX_MARGIN, (y1 - y0) * BOX_MARGIN
    torso = pose[[11, 12, 23, 24], :2]
    inside = (torso[:, 0] > x0 - mx) & (torso[:, 0] < x1 + mx) & (torso[:, 1] > y0 - my) & (torso[:, 1] < y1 + my)
    return inside.sum() < 3 or not x0 < torso[:, 0].mean() < x1


def onto(pose, box):
    pose = pose.copy()
    low, high = pose[:, :2].min(0), pose[:, :2].max(0)
    pose[:, 0] += (box[0] + box[2]) / 2 - (low[0] + high[0]) / 2
    pose[:, 1] += box[3] - high[1]
    return pose


def repair(times, frames, boxes, dancers, aspect):
    repaired, anchors = [], {}
    for d in range(dancers):
        seen = [f for f in range(len(times)) if frames[f][d] is not None]
        span = np.array([frames[f][d][[27, 28], 1].mean() - frames[f][d][[11, 12], 1].mean() for f in seen])
        legs = np.array([frames[f][d][25:29, 2].min() for f in seen])
        usual = np.array([np.median(span[max(0, i - SQUASH_WINDOW):i + SQUASH_WINDOW + 1]) for i in range(len(seen))])
        off = np.array([misplaced(frames[f][d], boxes[f][d]) for f in seen], bool)
        hips = np.array([frames[f][d][[23, 24], :2].mean(0) for f in seen]) / [aspect, 1]
        path = np.array([np.median(hips[max(0, i - JUMP_WINDOW):i + JUMP_WINDOW + 1], axis=0) for i in range(len(seen))])
        hop = np.linalg.norm(hips - path, axis=1) > JUMP * usual
        short = np.array([np.ptp(frames[f][d][:, 1]) < BOX_SPAN * (boxes[f][d][3] - boxes[f][d][1]) for f in seen], bool)
        bad = (span < SQUASH_RATIO * usual) & (legs < MIN_VISIBILITY) | short | off | hop
        shift = dict(zip(seen, off))
        good = [f for f, b in zip(seen, bad) if not b]
        for f in (f for f, b in zip(seen, bad) if b):
            k = int(np.searchsorted(good, f))
            if 0 < k < len(good) and times[good[k]] - times[good[k - 1]] <= SQUASH_GAP:
                a, b = good[k - 1], good[k]
                w = (times[f] - times[a]) / (times[b] - times[a])
                frames[f][d] = frames[a][d] * (1 - w) + frames[b][d] * w
                if shift[f]:
                    frames[f][d] = onto(frames[f][d], boxes[f][d])
                repaired.append((f, d))
            else:
                frames[f][d] = None
                anchors[f, d] = boxes[f][d]
    return repaired, anchors


def behind(x, feet, shown, spare, reach, claimed):
    # Where a hidden dancer most likely is: on a nearby person nobody was matched to (often this
    # very dancer, partly covered), or else right behind the nearest visible dancer.
    near = [(abs(sx - x), i) for i, (sx, sy, _) in enumerate(spare) if abs(sx - x) < reach and i not in claimed]
    if near:
        gap, i = min(near)
        return spare[i][0], spare[i][1], i if gap < reach / 2 else None
    hips = [(abs(p[[23, 24], 0].mean() - x), p[[23, 24], 0].mean(), feet) for p in shown]
    return (*min(hips)[1:], None) if hips else (x, feet, None)


def usable(pose, span):
    # A pose read from a partly hidden person is kept only if the body is there and the right size.
    if pose is None or (pose[[11, 12, 23, 24], 2] < MIN_VISIBILITY).any():
        return False
    return 0.6 * span < pose[[27, 28], 1].mean() - pose[[11, 12], 1].mean() < 1.5 * span


def torso(pose):
    return max(np.linalg.norm(pose[[11, 12], :2].mean(0) - pose[[23, 24], :2].mean(0)), 1e-3)


def shape(pose):
    # The pose with its hips at the origin and its torso one unit long, so poses from dancers at
    # different spots and depths can be blended or swapped.
    out = pose.copy()
    out[:, :2] = (pose[:, :2] - pose[[23, 24], :2].mean(0)) / torso(pose)
    return out


def unison(times, real, shapes, d, a, b, dancers):
    # The other dancers ranked by how closely they moved like this one just before and after it
    # was hidden, for borrowing their moves while it can't be seen.
    near = [g for g in range(len(times)) if real[g][d] and ((a is not None and 0 <= times[a] - times[g] <= UNISON_SPAN) or (b is not None and 0 <= times[g] - times[b] <= UNISON_SPAN))]
    ranked = []
    for c in range(dancers):
        both = [g for g in near if c != d and real[g][c]]
        if len(both) >= UNISON_FRAMES:
            gap = np.mean([np.abs(shapes[g][d][CORE, :2] - shapes[g][c][CORE, :2]).mean() for g in both])
            if gap < UNISON_MAX:
                ranked.append((gap, c))
    return [c for _, c in sorted(ranked)]


def together(shapes, real, f):
    # The move most of the visible dancers are doing right now, when enough of them agree on it,
    # such as everyone walking round in a circle doing the same step.
    shown = [shapes[f][c] for c in range(len(real[f])) if real[f][c]]
    if len(shown) < 3:
        return None
    middle = np.median(np.stack(shown), 0)
    spread = np.median([np.abs(s[CORE, :2] - middle[CORE, :2]).mean() for s in shown])
    return middle if spread < UNISON_MAX else None


def fill(times, frames, dancers, aspect, spare, anchors):
    estimated = [[] for _ in times]
    shown = [[p for p in row if p is not None] for row in frames]
    real = [[p is not None for p in row] for row in frames]
    shapes = [[None if p is None else shape(p) for p in row] for row in frames]
    spans = [p[[27, 28], 1].mean() - p[[11, 12], 1].mean() for row in frames for p in row if p is not None]
    typical = np.median(spans) if spans else 0
    local = [np.median([p[[27, 28], 1].mean() - p[[11, 12], 1].mean() for p in row if p is not None]) if sum(p is not None for p in row) >= 3 else None for row in frames]
    local = [np.median([v for v in local[max(0, f - 15):f + 16] if v] or [0]) for f in range(len(times))]
    floor = [np.median([p[[27, 28], 1].mean() for p in row if p is not None]) if any(p is not None for p in row) else None for row in frames]
    claimed = [set() for _ in times]
    for d in range(dancers):
        seen = [f for f in range(len(times)) if real[f][d]]
        if not seen:
            continue
        spot = np.array([[frames[f][d][[23, 24], 0].mean(), frames[f][d][[27, 28], 1].mean(), frames[f][d][[27, 28], 1].mean() - frames[f][d][[11, 12], 1].mean()] for f in seen])
        ratio = np.median([torso(frames[f][d]) / max(s, 1e-3) for f, s in zip(seen, spot[:, 2])])
        sources = {}
        for f in range(len(times)):
            if real[f][d]:
                continue
            tall = (local[f] or min(np.median(spot[:, 2]), typical)) / 0.8
            x, feet = (np.interp(times[f], [times[g] for g in seen], spot[:, i]) for i in (0, 1))
            if floor[f] is not None:
                feet = np.clip(feet, floor[f] - FLOOR_BAND, floor[f] + FLOOR_BAND)
            feet += 0.06 * tall
            x, feet, found = behind(x, feet, shown[f], spare[f], tall * aspect, claimed[f])
            if (f, d) in anchors:
                x0, y0, x1, y1 = anchors[f, d]
                x, feet, tall, found = (x0 + x1) / 2, y1, (y1 - y0) * 0.95, None
            if found is not None and usable(spare[f][found][2], tall * 0.8):
                claimed[f].add(found)
                frames[f][d] = spare[f][found][2].copy()
            else:
                frames[f][d] = posed(times, shapes, real, seen, d, f, x, feet, tall * 0.8 * ratio, sources, dancers)
            estimated[f].append(d)
    return frames, estimated


def settled(shapes, seen, d, k, step):
    # The last pose before a dancer is hidden (or the first after) is often half covered and
    # warped, so use the middle of the few poses leading up to it (or following it).
    run = seen[k::step][:EDGE_POSES] if step > 0 else seen[k::-1][:EDGE_POSES]
    return np.median(np.stack([shapes[g][d] for g in run]), 0)


def posed(times, shapes, real, seen, d, f, x, feet, size, sources, dancers):
    # While a dancer is hidden (often behind another), blend from the pose they were last seen
    # in to the pose they reappear in. Over a longer hide, take the moves of a dancer who was
    # dancing in unison with them, or else the move most of the group is doing together, easing
    # in and out at the ends so the figure never jumps.
    k = int(np.searchsorted(seen, f))
    a = seen[k - 1] if k > 0 else None
    b = seen[k] if k < len(seen) else None
    ends = {g: settled(shapes, seen, d, k - 1 if g == a else k, -1 if g == a else 1) for g in (a, b) if g is not None}
    if a is not None and b is not None:
        w = (times[f] - times[a]) / (times[b] - times[a])
        out = ends[a] * (1 - w) + ends[b] * w
    else:
        out = ends[a if a is not None else b].copy()
    span = (times[b] if b is not None else np.inf) - (times[a] if a is not None else -np.inf)
    if span > BLEND_GAP:
        if (a, b) not in sources:
            sources[a, b] = unison(times, real, shapes, d, a, b, dancers)
        c = next((c for c in sources[a, b] if real[f][c]), None)
        move = shapes[f][c] if c is not None else together(shapes, real, f)
        if move is not None:
            edge = min(times[f] - times[a] if a is not None else np.inf, times[b] - times[f] if b is not None else np.inf)
            mix = min(1, edge / EDGE)
            out = out * (1 - mix) + move * mix
    pose = out.copy()
    pose[:, :2] *= size
    pose[:, 0] += x
    pose[:, 1] += feet - pose[[27, 28], 1].mean()
    # Hands keep their blended visibility so a guessed figure only shows hands that were seen.
    hands = pose[17:23, 2].copy()
    pose[:, 2] = 1
    pose[17:23, 2] = hands
    return pose


def segments(poses):
    start = None
    for i, p in enumerate(poses + [None]):
        if p is not None and start is None:
            start = i
        elif p is None and start is not None:
            yield start, i
            start = None


def smooth(poses, alpha):
    poses = list(poses)
    for a, b in segments(poses):
        held = np.stack(poses[a:b])
        core = held[:, [11, 12, 23, 24], :2].mean(1)
        for i in range(1, len(held)):
            low = held[i, :, 2] < MIN_VISIBILITY
            held[i, low, :2] = held[i - 1, low, :2] + core[i] - core[i - 1]
        out = held.copy()
        for i in range(1, len(out)):
            out[i, :, :2] = alpha * held[i, :, :2] + (1 - alpha) * out[i - 1, :, :2]
        for i in range(len(out) - 2, -1, -1):
            out[i, :, :2] = alpha * out[i, :, :2] + (1 - alpha) * out[i + 1, :, :2]
        poses[a:b] = list(out)
    return poses


def frame(t, tracks, i, estimated):
    out = {"t": round(t, 3), "d": [None if tr[i] is None else np.round(tr[i], 4).tolist() for tr in tracks]}
    if estimated:
        out["e"] = estimated
    return out


def build(song_id, times, frames, estimated, width, height, fps, dancers, alpha):
    tracks = [smooth([f[d] for f in frames], alpha) for d in range(dancers)]
    return {
        "song_id": song_id,
        "version": 2,
        "fps": fps,
        "width": width,
        "height": height,
        "min_visibility": MIN_VISIBILITY,
        "landmarks": 33,
        "dancers": dancers,
        "frames": [frame(t, tracks, i, estimated[i]) for i, t in enumerate(times)],
    }


def name_dancers(times, frames, members, width, height):
    row = frames[int(np.argmin(np.abs(np.array(times) - members["t"])))]
    boxes = np.array(members["boxes"]) / [width, height, width, height]
    spots = np.array([[p[[23, 24], 0].mean(), p[[11, 12, 23, 24], 1].mean()] for p in row])
    centers = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 1] * 0.6 + boxes[:, 3] * 0.4], 1)
    cost = np.linalg.norm(spots[:, None] - centers[None], axis=2)
    names = [None] * len(row)
    for d, b in zip(*linear_sum_assignment(cost)):
        names[d] = members["names"][b]
    return names


def extract(video_path, out_path=None, fps=30, dancers=1, alpha=0.5, on_progress=None, members=None, ignore=(), mirrors=()):
    video_path = Path(video_path)
    out_path = Path(out_path or video_path.with_name("choreography.json"))
    times, frames, estimated, width, height = detect(video_path, fps, dancers, on_progress, ignore, mirrors)
    data = build(video_path.parent.name, times, frames, estimated, width, height, fps, dancers, alpha)
    if members:
        data["names"] = name_dancers(times, frames, members, width, height)
    out_path.write_text(json.dumps(data, separators=(",", ":")))
    tracked = [sum(f[d] is not None for f in frames) for d in range(dancers)]
    guessed = [sum(d in e for e in estimated) for d in range(dancers)]
    return {"frames": len(frames), "tracked": tracked, "estimated": guessed, "names": data.get("names"), "duration": round(times[-1], 3) if times else 0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video")
    parser.add_argument("-o", "--out")
    parser.add_argument("--fps", type=float, default=30)
    parser.add_argument("--dancers", type=int, default=1)
    parser.add_argument("--alpha", type=float, default=0.5)
    args = parser.parse_args()
    last = [-1]

    def progress(p):
        pct = int(p * 100)
        if pct != last[0]:
            last[0] = pct
            print(f"\r{pct}%", end="", flush=True)

    print(f"\n{extract(args.video, args.out, args.fps, args.dancers, args.alpha, progress)}")


if __name__ == "__main__":
    main()
