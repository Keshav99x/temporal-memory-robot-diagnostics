"""Features of a tracked real-robot run, and the episodic memory built from them.

From the per-frame colour tracks (robofac/track.py):
  start / end         where the red cube rested at the start and at the end
  moved               distance between them, in cube widths
  covered             the cube was hidden or partly hidden (under the gripper) at some point
  hidden_from / to    when that happened
  to_target           distance from the cube's final position to the target, in cube widths
  on_target           the cube ended inside the box / on the green cube

Each tracked event becomes an observation line in a timestamped episode, so the
LLM explains from measured positions rather than from captions.
"""

from __future__ import annotations

from datetime import timedelta

import numpy as np

from tmem.memory import Episode, Observation
from robofac.realworld import START


def features(task: str, track: dict) -> dict:
    states = track["states"]
    width = track["cube_width_px"]
    visible = [s for s in states if s["red"]]
    area0 = visible[0]["red"][2] if visible else 1
    full = [s for s in visible if s["red"][2] >= 0.6 * area0]
    start = np.array(full[0]["red"][:2]) if full else np.zeros(2)
    tail = [np.array(s["red"][:2]) for s in full[-5:]] or [start]
    end = np.median(np.array(tail), axis=0)
    hidden = [s["t"] for s in states if not s["red"] or s["red"][2] < 0.5 * area0]
    if "stack" in task:
        greens = [s["green"] for s in states if s["green"]]
        target = np.array(greens[0][:2]) if greens else end
        green_end = np.median([s["green"][2] for s in states[-5:] if s["green"]] or [0])
        on_target = green_end < 0.5 * greens[0][2] and np.linalg.norm(end - target) / width < 1.0 if greens else False
        label = "the green cube"
    else:
        box = track["box"]
        target = np.array(box[:2]) if box else end
        x0, y0, x1, y1 = track["box_extent"] or [0, 0, 0, 0]
        margin = 0.5 * width
        on_target = bool(x0 + margin <= end[0] <= x1 - margin and y0 + margin <= end[1] <= y1 - margin)
        label = "the box"
    return {
        "start": start.round(1).tolist(), "end": end.round(1).tolist(),
        "moved": round(float(np.linalg.norm(end - start) / width), 2),
        "covered": bool(hidden), "hidden_from": hidden[0] if hidden else None, "hidden_to": hidden[-1] if hidden else None,
        "to_target": round(float(np.linalg.norm(end - target) / width), 2),
        "start_to_target": round(float(np.linalg.norm(start - target) / width), 2),
        "on_target": bool(on_target), "target": label, "duration": states[-1]["t"],
    }


def episodes(run_id: str, f: dict) -> list[Episode]:
    """Three timestamped episodes: the start scene, the time the cube was handled, the end scene."""
    def ep(n, seconds, lines):
        episode_id = f"{run_id}/t{n}"
        stamp = (START + timedelta(seconds=seconds)).isoformat()
        return Episode(episode_id, run_id, "observe", "unknown", stamp,
                       tuple(Observation(f"{episode_id}/obs-{i}", text) for i, text in enumerate(lines, start=1)))
    out = [ep(1, 0.0, [f"At 0.0 s the red cube rested on the mat, {f['start_to_target']:.1f} cube widths from {f['target']}."])]
    if f["covered"]:
        out.append(ep(2, f["hidden_from"], [
            f"From {f['hidden_from']:.1f} s to {f['hidden_to']:.1f} s the red cube was hidden or partly hidden under the gripper."]))
    else:
        out.append(ep(2, f["duration"] / 2, ["The red cube was never hidden under the gripper."]))
    if "lift" in f:   # tracker v2: side camera and gripper tip
        out[-1] = ep(2, f["hidden_from"] or f["duration"] / 2, [observation.text for observation in out[-1].observations] + [
            f"The side camera saw the red cube rise at most {f['lift']:.1f} cube widths above where it rested.",
            f"The gripper tip came within {f['tip_closest']:.1f} cube widths of the cube's centre before the cube was disturbed."])
    end_lines = [f"At {f['duration']:.1f} s the red cube rested {f['moved']:.1f} cube widths from where it started.",
                 f"It ended {f['to_target']:.1f} cube widths from {f['target']}, "
                 f"{'on' if f['on_target'] else 'not on'} {'the green cube' if 'green' in f['target'] else 'the inside of the box'}."]
    out.append(ep(3, f["duration"], end_lines))
    return out
