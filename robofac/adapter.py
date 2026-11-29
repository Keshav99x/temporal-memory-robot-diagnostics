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
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import h5py

from robofac.events import DT, describe_run
from tmem.memory import Episode, Observation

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


def parse_folder(folder: str) -> tuple[str | None, str | None]:
    """'grasp_view0_gripper_error' -> ('grasp', 'Grasping error'); 'view0' -> (None, None)."""
    name = folder.split("/")[-1]
    if "_view" not in name:
        return None, None
    subtask, rest = name.split("_view", 1)
    error = rest.split("_", 1)[1] if "_" in rest else ""
    return FOLDER_SUBTASKS.get(subtask, subtask), FOLDER_ERRORS.get(error)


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
