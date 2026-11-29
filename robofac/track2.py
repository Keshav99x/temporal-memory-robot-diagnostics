"""Tracker v2: the gripper (overhead camera) and the cube's height (side camera).

Overhead camera: the red cube (as in track.py) and the gripper tip, taken as
the point of the white arm farthest from where the arm enters the image (the
top edge). Side camera (right-front): the red cube's image position; when the
cube is lifted it rises in the image.

Frames are analysed at half resolution, every third frame. Distances are in
cube widths, measured from the cube's size in the first frame of each camera.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from robofac.track import blob, largest, masks, solid

STRIDE = 3
SCALE = 2   # downsample factor


def frames_of(video: str) -> tuple[list[np.ndarray], list[float]]:
    import av
    frames, times = [], []
    with av.open(video) as container:
        stream = container.streams.video[0]
        for index, frame in enumerate(container.decode(stream)):
            if index % STRIDE == 0:
                image = frame.to_image()
                image = image.resize((image.width // SCALE, image.height // SCALE), Image.BILINEAR)
                frames.append(np.asarray(image))
                times.append(round(float(frame.pts * stream.time_base), 2))
    return frames, times


def white(frame: np.ndarray) -> np.ndarray:
    channels = frame.astype(int)
    return (channels.min(axis=2) > 170) & (channels.max(axis=2) - channels.min(axis=2) < 45)


def track_overhead(video: str) -> dict:
    frames, times = frames_of(video)
    first = masks(frames[0])
    rows, cols = np.nonzero(first["grey"])
    on_mat = np.zeros(first["grey"].shape, bool)
    on_mat[rows.min():rows.max(), cols.min():cols.max()] = True
    base = np.array([(cols.min() + cols.max()) / 2, 0.0])
    states = []
    for t, frame in zip(times, frames):
        m = masks(frame)
        red = blob(largest(solid(m["red"] & on_mat, 3)))
        arm = largest(solid(white(frame) & on_mat, 3))   # restrict first: the image edge has a white strip
        tip = None
        ys, xs = np.nonzero(arm)
        if len(xs) > 30:
            far = np.argmax((xs - base[0]) ** 2 + (ys - base[1]) ** 2)
            tip = [float(xs[far]), float(ys[far])]
        states.append({"t": t, "red": red, "tip": tip})
    start = next((s["red"] for s in states if s["red"]), None)
    return {"states": states, "cube_width_px": float(np.sqrt(start[2])) if start else 10.0}


def track_side(video: str) -> dict:
    frames, times = frames_of(video)
    states = [{"t": t, "red": blob(largest(solid(masks(f)["red"], 3)))} for t, f in zip(times, frames)]
    start = next((s["red"] for s in states if s["red"]), None)
    return {"states": states, "cube_width_px": float(np.sqrt(start[2])) if start else 10.0}


def features2(overhead: dict, side: dict) -> dict:
    """Gripper approach and cube lift, in cube widths."""
    width = overhead["cube_width_px"]
    states = overhead["states"]
    visible = [s for s in states if s["red"]]
    area0 = visible[0]["red"][2] if visible else 1
    cube0 = np.array(visible[0]["red"][:2]) if visible else np.zeros(2)
    # the cube's last fully visible position before it is first disturbed
    first_moved = next((i for i, s in enumerate(states)
                        if s["red"] is None or s["red"][2] < 0.6 * area0 or np.linalg.norm(np.array(s["red"][:2]) - cube0) > 0.3 * width),
                       len(states) - 1)
    approach = [np.linalg.norm(np.array(s["tip"]) - cube0) / width for s in states[:first_moved + 3] if s["tip"]]
    closest = float(min(approach)) if approach else float("nan")
    tip_at = next((s["tip"] for s in states[first_moved:first_moved + 3] if s["tip"]), None)
    offset = (np.array(tip_at) - cube0) / width if tip_at else np.array([np.nan, np.nan])

    sw = side["cube_width_px"]
    side_visible = [s for s in side["states"] if s["red"]]
    rest_y = float(np.median([s["red"][1] for s in side_visible[:5]])) if side_visible else float("nan")
    side_area0 = side_visible[0]["red"][2] if side_visible else 1
    rises = [(rest_y - s["red"][1]) / sw for s in side_visible if s["red"][2] >= 0.25 * side_area0]
    lift = float(max(rises)) if rises else 0.0
    end_rise = float(np.median([(rest_y - s["red"][1]) / sw for s in side_visible[-5:]])) if side_visible else 0.0
    return {"tip_closest": round(closest, 2), "tip_offset_x": round(float(offset[0]), 2), "tip_offset_y": round(float(offset[1]), 2),
            "lift": round(lift, 2), "side_end_rise": round(end_rise, 2), "side_seen_at_end": bool(side["states"][-1]["red"])}


def main() -> None:
    """Track every labelled run on both cameras -> robofac_tracks2.json."""
    import json
    from robofac.realworld import DATA, labelled_runs
    from tmem.paths import RESULTS
    out = {}
    for run in labelled_runs(DATA):
        side = run["video"].replace("observation.images.above", "observation.images.rightfront")
        out[run["run_id"]] = {"overhead": track_overhead(run["video"]), "side": track_side(side)}
    (RESULTS / "robofac_tracks2.json").write_text(json.dumps(out), encoding="utf-8")
    print(len(out), "runs tracked")


if __name__ == "__main__":
    main()
