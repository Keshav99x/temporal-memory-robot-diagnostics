"""Turn RoboFAC (ManiSkill) robot recordings into episodic memory.

Each recorded run stores, per control step, the Panda arm's joint state and the
pose of every object. Rule-based detectors turn that state stream into events
(gripper closed, object lifted, object slipped, object pushed, released) and
group the events into subtask phases: reach, grasp, lift, move, place, push,
pull, end. Every phase becomes one memory Episode whose observation lines quote
the recorded numbers. A rule-based outcome ("ok", "failed", "unclear") is given
per phase.

Ground truth comes from the dataset: the folder name encodes the subtask where
the failure was injected and the error type (e.g. grasp_view0_gripper_error).

Assumption: one control step = 0.05 s (ManiSkill's default 20 Hz control rate
for these tasks); times are reported in seconds from the start of the run.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import h5py
import numpy as np

from memory import Episode, Observation
from robofac.kinematics import gripper_width, tcp_pose

DT = 0.05
OPEN_WIDTH = 0.07      # fingers wider than this: open
EMPTY_WIDTH = 0.005    # fingers closed further than this: nothing between them
HOLD_DISTANCE = 0.03   # object centre within 3 cm of the tool tip: in the hand
NEAR_DISTANCE = 0.06   # tool tip within 6 cm of an object: in contact range
OFFSET_LIMIT = 0.015   # sideways offset above 1.5 cm at closing: misaligned
YAW_LIMIT = 15.0       # degrees between finger axis and object face

TASKS = {
    "PickCube": "pick up the cube and move it to the goal position",
    "StackCube": "pick up cube A and stack it on cube B",
    "PushCube": "push the cube into the goal region",
    "PullCube": "pull the cube into the goal region",
    "PullCubeTool": "grasp the L-shaped tool and use it to pull the cube",
    "LiftPegUpright": "lift the peg and stand it upright",
}
ERROR_TYPES = ["Position deviation", "Orientation deviation", "Grasping error", "Timing error"]
FOLDER_ERRORS = {"position_offset": "Position deviation", "rotation_offset": "Orientation deviation",
                 "gripper_error": "Grasping error", "speed_offset": "Grasping error", "close_late": "Timing error"}
FOLDER_SUBTASKS = {"reach": "reach", "grasp": "grasp", "close_gripper": "grasp", "lift_tool": "lift",
                   "lift_peg": "lift", "lower_tool": "place", "stack": "place", "pull": "pull", "push": "push"}
START = datetime(2027, 3, 1, 9, 0, tzinfo=timezone.utc)


@dataclass
class Run:
    run_id: str
    task: str
    folder: str
    success: bool
    subtask: str | None          # ground-truth failing subtask (canonical phase name)
    error_type: str | None       # ground-truth error type
    split: str = "dev"           # "dev" (even episode id) or "test" (odd)
    unique_id: str = ""          # the dataset's recording id (names the video and the QA labels)
    episodes: list[Episode] = field(default_factory=list)
    phases: list[dict] = field(default_factory=list)   # phase name, steps, outcome, rule finding
    raw_table: list[str] = field(default_factory=list)  # downsampled numeric log for the raw baseline


def cm(value: float) -> str:
    return f"{value * 100:.1f} cm"


def seconds(step: int) -> str:
    return f"{step * DT:.2f} s"


def yaw(quaternion: np.ndarray) -> float:
    w, x, y, z = quaternion
    return math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def face_misalignment(finger_yaw: float, object_yaw: float) -> float:
    """Angle between the finger axis and the nearest object face, 0–45 degrees (box-shaped objects)."""
    difference = (finger_yaw - object_yaw) % 90.0
    return min(difference, 90.0 - difference)


def parse_folder(folder: str) -> tuple[str | None, str | None]:
    """'grasp_view0_gripper_error' -> ('grasp', 'Grasping error'); 'view0' -> (None, None)."""
    name = folder.split("/")[-1]
    if "_view" not in name:
        return None, None
    subtask, rest = name.split("_view", 1)
    error = rest.split("_", 1)[1] if "_" in rest else ""
    return FOLDER_SUBTASKS.get(subtask, subtask), FOLDER_ERRORS.get(error)


from robofac.events import describe_run  # noqa: E402  (rules live in events.py)


def load_runs(root: Path, failed_only: bool = True, labelled_only: bool = True) -> list[Run]:
    runs = []
    for meta in sorted(root.glob("simulation_data/*/*/*.json")):
        folder = meta.parent.relative_to(root / "simulation_data").as_posix()
        task = folder.split("/")[0].split("-")[0]
        subtask, error = parse_folder(folder)
        if labelled_only and subtask is None:
            continue
        info = json.loads(meta.read_text(encoding="utf-8"))
        with h5py.File(meta.with_suffix(".h5"), "r") as h5:
            for episode in info["episodes"]:
                if failed_only and episode["success"]:
                    continue
                group = h5[f"traj_{episode['episode_id']}"]
                art = list(group["env_states/articulations"].values())[0][:]
                actors = {k: v[:] for k, v in group["env_states/actors"].items()}
                phases, raw = describe_run(task, art, actors)
                run_id = f"{task}-{episode['unique_id'][:8]}-e{episode['episode_id']}"   # ids repeat across episodes
                split = "dev" if episode["episode_id"] % 2 == 0 else "test"
                run = Run(run_id, task, folder, bool(episode["success"]), subtask, error, split, episode["unique_id"],
                          phases=phases, raw_table=raw)
                for number, phase in enumerate(phases, start=1):
                    episode_id = f"{run_id}/p{number}"
                    lines = tuple(Observation(f"{episode_id}/obs-{i}", text) for i, text in enumerate(phase["lines"], start=1))
                    stamp = (START + timedelta(seconds=phase["first"] * DT)).isoformat()
                    run.episodes.append(Episode(episode_id, run_id, phase["phase"], phase["outcome"] or "unknown", stamp, lines))
                runs.append(run)
    return runs
