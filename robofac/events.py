"""Rule-based event detection: recorded robot state stream -> subtask phases.

Three task families behave differently:
  grasp-and-carry  (StackCube, PickCube, LiftPegUpright, PullCubeTool's tool):
                   reach -> grasp -> lift -> move -> place
  push / pull      (PushCube, PullCube): close the gripper first, line up on the
                   cube-goal line opposite the goal, then move the cube
  tool use         (PullCubeTool): grasp and lift the tool, lower it behind the
                   cube, then pull the cube with it

Each phase has observation lines that quote recorded numbers, a rule outcome
("ok", "failed", "unclear") and, when failed, a short rule finding.
"""

from __future__ import annotations

import math

import numpy as np

from robofac.kinematics import gripper_width, tcp_pose

DT = 0.05
OPEN_WIDTH = 0.07
EMPTY_WIDTH = 0.005
HOLD_DISTANCE = 0.03
OFFSET_LIMIT = 0.015
YAW_LIMIT = 15.0
# Thresholds below were set from the dev half of the runs (even episode ids) only.
CUBE_SIZE = 0.04          # ManiSkill cubes are 4 cm wide; a firm grip squeezes below this
TOOL_YAW_LIMIT = 5.0      # degrees; the L-shaped tool is normally gripped square (about 1 degree)
FAST_LIFT = 0.45          # m/s; normal lifts peak near 0.2-0.3 m/s
TOOL_NOMINAL = (0.108, 0.057)   # cube position relative to the tool centre after a correct lowering
TOOL_LOWER_LIMIT = 0.03

TASKS = {
    "PickCube": "pick up the cube and move it to the goal position",
    "StackCube": "pick up cube A and stack it on cube B",
    "PushCube": "push the cube into the goal region",
    "PullCube": "pull the cube into the goal region",
    "PullCubeTool": "grasp the L-shaped tool and use it to pull the cube",
    "LiftPegUpright": "lift the peg and stand it upright",
}


def cm(value: float) -> str:
    return f"{value * 100:.1f} cm"


def seconds(step: int) -> str:
    return f"{step * DT:.2f} s"


def yaw(quaternion: np.ndarray) -> float:
    w, x, y, z = quaternion
    return math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def face_misalignment(finger_yaw: float, object_yaw: float) -> float:
    """Angle between the finger axis and the nearest face of a box-shaped object, 0-45 degrees."""
    difference = (finger_yaw - object_yaw) % 90.0
    return min(difference, 90.0 - difference)


def gripper_intervals(width: np.ndarray) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """(closing intervals, opening intervals) as (first step, last step)."""
    steps = len(width)
    delta = np.diff(width, prepend=width[0])
    closes, opens = [], []
    state, begin, step = ("open" if width[0] > OPEN_WIDTH else "closed"), 0, 1
    while step < steps:
        if state != "closing" and delta[step] < -0.001:
            state, begin = "closing", step
        elif state == "closing" and abs(delta[step]) < 0.0005:
            closes.append((begin, step))
            state = "closed"
        elif state in ("closed", "closing") and delta[step] > 0.001:
            if state == "closing":
                closes.append((begin, step))
            first_open = step
            while step < steps - 1 and delta[step + 1] > 0.0005:
                step += 1
            opens.append((first_open, step))
            state = "open"
        step += 1
    if state == "closing":
        closes.append((begin, steps - 1))
    return closes, opens


class Timeline:
    """State stream of one run plus a list of detected phases."""

    def __init__(self, task: str, art: np.ndarray, actors: dict[str, np.ndarray]):
        self.task = task
        self.steps = len(art)
        poses = [tcp_pose(row) for row in art]
        self.tip = np.array([position for position, _ in poses])
        self.finger_yaw = np.array([math.degrees(math.atan2(r[1, 0], r[0, 0])) for _, r in poses])
        self.width = np.array([gripper_width(row) for row in art])
        self.goals = {k: v for k, v in actors.items() if "goal" in k}
        self.objects = {k: v for k, v in actors.items() if "goal" not in k and "table" not in k}
        self.closes, self.opens = gripper_intervals(self.width)
        self.phases: list[dict] = []

    def add(self, name: str, first: int, last: int, lines: list[str], outcome: str, finding: str = "") -> None:
        self.phases.append({"phase": name, "first": int(first), "last": int(max(first, last)), "lines": lines,
                            "outcome": outcome, "finding": finding})

    def distance(self, name: str, step: int) -> float:
        return float(np.linalg.norm(self.objects[name][step, :3] - self.tip[step]))

    def start_lines(self) -> list[str]:
        lines = [f"At 0.00 s the task was to {TASKS.get(self.task, self.task)}."]
        for name, pose in self.objects.items():
            lines.append(f"At 0.00 s {name} was at ({cm(pose[0, 0])}, {cm(pose[0, 1])}) on the table, height {cm(pose[0, 2])}.")
        for name, pose in self.goals.items():
            lines.append(f"The {name} was at ({cm(pose[0, 0])}, {cm(pose[0, 1])}).")
        return lines


def describe_run(task: str, art: np.ndarray, actors: dict[str, np.ndarray]) -> tuple[list[dict], list[str]]:
    """Detect phases from the state stream. Returns (phases, raw_table)."""
    t = Timeline(task, art, actors)
    if task in ("PushCube", "PullCube"):
        push_pull(t)
    else:
        grasp_carry(t)
    t.phases.sort(key=lambda p: (p["first"], p["last"]))

    end = t.steps - 1
    lines = [f"At {seconds(end)} {name} was at ({cm(pose[end, 0])}, {cm(pose[end, 1])}), height {cm(pose[end, 2])}."
             for name, pose in t.objects.items()]
    for name, pose in t.goals.items():
        mover = t.objects.get("cube", next(iter(t.objects.values())))
        lines.append(f"At the end the cube was {cm(float(np.linalg.norm(mover[end, :2] - pose[end, :2])))} from the {name}.")
    if "cubeA" in t.objects:
        a, b = t.objects["cubeA"], t.objects["cubeB"]
        lines.append(f"At the end cubeA was {cm(float(np.linalg.norm(a[end, :2] - b[end, :2])))} sideways from cubeB, at height {cm(a[end, 2])}.")
    t.add("end", end, end, lines, "")

    header = "t_s, tip_x_cm, tip_y_cm, tip_z_cm, finger_width_cm, " + ", ".join(
        f"{k}_x_cm, {k}_y_cm, {k}_z_cm" for k in t.objects) + "".join(f", {k}_x_cm, {k}_y_cm" for k in t.goals)
    raw = [header]
    stride = max(5, -(-t.steps // 60))   # every 5th step, at most about 60 rows (fits the 8K context)
    for s in range(0, t.steps, stride):
        values = [s * DT, *(t.tip[s] * 100), t.width[s] * 100]
        values += [v for k in t.objects for v in t.objects[k][s, :3] * 100]
        values += [v for k in t.goals for v in t.goals[k][s, :2] * 100]
        raw.append(", ".join(f"{v:.2f}" if i == 0 else f"{v:.1f}" for i, v in enumerate(values)))
    return t.phases, raw


# ---------------------------------------------------------------- push / pull
def push_pull(t: Timeline) -> None:
    cube, goal, tip, width, steps = t.objects["cube"], next(iter(t.goals.values())), t.tip, t.width, t.steps
    verb = "pull" if t.task == "PullCube" else "push"
    to_goal = goal[0, :2] - cube[0, :2]
    axis = to_goal / (np.linalg.norm(to_goal) + 1e-9)
    moved = np.linalg.norm(cube[:, :2] - cube[0, :2], axis=1)
    contact = next((s for s in range(steps) if moved[s] > 0.002), None)
    low_near = [s for s in range(steps) if tip[s, 2] < 0.04 and np.linalg.norm(tip[s, :2] - cube[s, :2]) < 0.06]
    arrive = low_near[0] if low_near else (contact if contact is not None else steps - 1)
    closed_at = next((s for s in range(steps) if width[s] < 0.01), None)

    first_close = t.closes[0][0] if t.closes else (closed_at if closed_at is not None else steps - 1)
    last_close = t.closes[0][1] if t.closes else first_close
    lines = [f"The fingers were {cm(width[0])} apart at the start."]
    outcome, finding = "ok", ""
    if closed_at is None:
        lines.append("The fingers never closed fully during the run.")
        outcome, finding = "failed", "gripper never closed"
    else:
        lines.append(f"The fingers closed fully (below 1 cm) at {seconds(closed_at)}.")
    lines.append(f"The tool tip first came low and within 6 cm of the cube at {seconds(arrive)}; the fingers were then {cm(width[arrive])} apart.")
    if width[arrive] > 0.02:
        lines.append(f"At {seconds(arrive)} the open fingers straddled the cube instead of a closed gripper touching it.")
        outcome, finding = "failed", "gripper still open when the tool tip reached the cube"
        first_close = min(first_close, arrive)   # the fault shows at arrival, before the late closing
    t.add("grasp", first_close, last_close, lines, outcome, finding)

    at = contact if contact is not None else arrive
    rel = tip[at, :2] - cube[at, :2]
    lateral = float(axis[0] * rel[1] - axis[1] * rel[0])
    behind = float(-np.dot(rel, axis))
    lines = t.start_lines() + [
        f"At {seconds(at)} the tool tip was {cm(abs(lateral))} to the {'left' if lateral > 0 else 'right'} of the cube-goal line "
        f"and {cm(behind)} {'behind' if behind > 0 else 'in front of'} the cube centre, at height {cm(tip[at, 2])}."]
    bad = abs(lateral) > OFFSET_LIMIT
    t.add("reach", 0, at - 1, lines, "failed" if bad else "ok", "contact point off the cube-goal line" if bad else "")

    if contact is None:
        t.add(verb, arrive, steps - 1, [f"The cube never moved; it stayed at ({cm(cube[0, 0])}, {cm(cube[0, 1])})."], "failed", "cube never moved")
        return
    last = max([s for s in range(1, steps) if np.linalg.norm(cube[s, :2] - cube[s - 1, :2]) > 0.0008] or [contact])
    shift = cube[last, :2] - cube[contact, :2]
    path = tip[last, :2] - tip[contact, :2]
    along = float(np.dot(shift, axis))
    side = float(axis[0] * shift[1] - axis[1] * shift[0])
    angle = math.degrees(math.atan2(abs(axis[0] * path[1] - axis[1] * path[0]), float(np.dot(path, axis)) + 1e-9))
    start_gap = float(np.linalg.norm(cube[contact, :2] - goal[contact, :2]))
    end_gap = float(np.linalg.norm(cube[last, :2] - goal[last, :2]))
    total = float(np.linalg.norm(to_goal))
    lines = [f"From {seconds(contact)} to {seconds(last)} the cube moved {cm(along)} towards the goal and {cm(abs(side))} sideways.",
             f"The tool tip's path was {angle:.0f} degrees off the cube-goal direction.",
             f"The cube's distance to the goal went from {cm(start_gap)} to {cm(end_gap)}."]
    if along > total + 0.03:
        lines.append(f"The cube overshot the goal by {cm(along - total)}.")
    bad = end_gap > 0.05
    finding = ""
    if bad:
        finding = ("tool path angled off the cube-goal line" if angle > YAW_LIMIT else
                   "cube overshot the goal" if along > total + 0.03 else "cube stopped short of the goal")
    t.add(verb, contact, last, lines, "failed" if bad else "ok", finding)


# ---------------------------------------------------------------- grasp and carry
def grasp_carry(t: Timeline) -> None:
    tip, width, steps, objects = t.tip, t.width, t.steps, t.objects
    name = "cubeA" if "cubeA" in objects else ("l_shape_tool" if "l_shape_tool" in objects else next(iter(objects)))
    pose = objects[name]
    long_object = t.task in ("PullCubeTool", "LiftPegUpright")   # gripped away from the centre
    reach_hold = 0.15 if long_object else HOLD_DISTANCE

    def holding(step: int) -> bool:
        if not EMPTY_WIDTH < width[step] < OPEN_WIDTH or t.distance(name, step) > reach_hold:
            return False
        return not long_object or pose[step, 2] > pose[0, 2] - 0.005

    first_close = t.closes[0][0] if t.closes else steps - 1
    offset = pose[first_close, :3] - tip[first_close]
    sideways = float(np.linalg.norm(offset[:2]))
    turn = face_misalignment(t.finger_yaw[first_close], yaw(pose[first_close, 3:7]))
    lines = t.start_lines() + [
        f"At {seconds(first_close)} the arm stopped approaching; the tool tip was {cm(sideways)} sideways and "
        f"{cm(abs(offset[2]))} {'above' if offset[2] < 0 else 'below'} the centre of {name}.",
        f"At {seconds(first_close)} the finger axis was turned {turn:.0f} degrees from the nearest face of {name}."]
    limit = 0.04 if long_object else OFFSET_LIMIT
    finding = "position offset at approach" if sideways > limit else "orientation offset at approach" if turn > YAW_LIMIT else ""
    t.add("reach", 0, first_close - 1, lines, "failed" if finding else "ok", finding)

    for begin_close, end_close in t.closes[:2]:
        gap = t.distance(name, end_close)
        lines = [f"From {seconds(begin_close)} to {seconds(end_close)} the gripper closed from {cm(width[begin_close])} to {cm(width[end_close])}."]
        if width[end_close] < EMPTY_WIDTH:
            lines.append(f"At {seconds(end_close)} the fingers closed fully on nothing; {name} was {cm(gap)} from the tool tip.")
            t.add("grasp", begin_close, end_close, lines, "failed", "gripper closed on nothing")
            continue
        if not holding(end_close):
            lines.append(f"At {seconds(end_close)} the fingers stopped at {cm(width[end_close])} but {name} was {cm(gap)} from the tool tip, not in the hand.")
            t.add("grasp", begin_close, end_close, lines, "failed", "closed without holding the object")
            continue
        lines.append(f"At {seconds(end_close)} the fingers stopped at {cm(width[end_close])} holding {name} ({cm(gap)} from the tool tip).")
        outcome, finding = "ok", ""
        if not long_object:
            lines.append(f"The {name} is {cm(CUBE_SIZE)} wide; the fingers {'did not squeeze it' if width[end_close] > CUBE_SIZE else 'squeezed it'}.")
            if width[end_close] > CUBE_SIZE:
                outcome, finding = "failed", "loose grip: fingers did not squeeze the object"
        else:
            held_turn = face_misalignment(t.finger_yaw[end_close], yaw(pose[end_close, 3:7]))
            lines.append(f"At {seconds(end_close)} the gripper held {name} turned {held_turn:.0f} degrees from square.")
            if held_turn > TOOL_YAW_LIMIT:
                outcome, finding = "failed", "object gripped at an angle"
        t.add("grasp", begin_close, end_close, lines, outcome, finding)

        release = next((o[0] for o in t.opens if o[0] > end_close), steps - 1)
        window = list(range(end_close, release + 1))
        peak = window[int(np.argmax(pose[window, 2]))]
        lost = next((s for s in window if not holding(s)), None)
        if pose[peak, 2] > pose[end_close, 2] + 0.01:
            speeds = np.linalg.norm(np.diff(tip[end_close:peak + 1], axis=0), axis=1) / DT if peak > end_close else np.zeros(1)
            lift = [f"From {seconds(end_close)} to {seconds(peak)} {name} was lifted to {cm(pose[peak, 2])}; "
                    f"the tool tip moved at up to {float(speeds.max()) * 100:.0f} cm/s."]
            fast = float(speeds.max()) > FAST_LIFT
            if fast:
                lift.append(f"That lift speed is well above the usual 20-30 cm/s.")
            if lost is not None and lost <= peak + 5:
                lift.append(f"At {seconds(lost)} {name} separated from the hand ({cm(t.distance(name, lost))} from the tool tip) while the "
                            f"fingers were still {cm(width[lost])} apart; it fell to {cm(pose[min(lost + 10, steps - 1), 2])}.")
                t.add("lift", end_close, lost, lift, "failed", "object slipped out of the grip")
                continue
            t.add("lift", end_close, peak, lift, "failed" if fast else "ok", "object lifted too fast" if fast else "")
        if t.task == "PullCubeTool":
            tool_lower_and_pull(t, peak)
            return
        if release >= steps - 1:
            continue
        carried = float(np.linalg.norm(pose[release, :2] - pose[peak, :2]))
        t.add("move", peak, release, [f"From {seconds(peak)} to {seconds(release)} the hand carried {name} {cm(carried)} sideways."], "ok")
        reference = objects.get("cubeB")
        label = "cubeB"
        if reference is None and t.goals:
            reference, label = next(iter(t.goals.values())), "the goal"
        lines = [f"At {seconds(release)} the gripper opened and released {name} at height {cm(pose[release, 2])}."]
        outcome, finding = "ok", ""
        if reference is not None:
            off = float(np.linalg.norm(pose[release, :2] - reference[release, :2]))
            lines.append(f"At release {name} was {cm(off)} sideways from the centre of {label}.")
            if off > OFFSET_LIMIT:
                outcome, finding = "failed", "released away from the target"
        settle = min(release + 10, steps - 1)
        lines.append(f"At {seconds(settle)} {name} rested at height {cm(pose[settle, 2])}.")
        t.add("place", release, settle, lines, outcome, finding)


def tool_lower_and_pull(t: Timeline, peak: int) -> None:
    tool, cube, steps = t.objects["l_shape_tool"], t.objects["cube"], t.steps
    low = next((s for s in range(peak, steps) if tool[s, 2] < tool[0, 2] + 0.01), None)
    if low is None:
        t.add("place", peak, steps - 1, [f"After {seconds(peak)} the tool was never lowered back to the table."], "failed", "tool never lowered")
        return
    rel = cube[low, :2] - tool[low, :2]
    off = float(np.hypot(rel[0] - TOOL_NOMINAL[0], rel[1] - TOOL_NOMINAL[1]))
    bad = off > TOOL_LOWER_LIMIT
    t.add("place", peak, low, [
        f"From {seconds(peak)} to {seconds(low)} the tool was lowered to {cm(tool[low, 2])}.",
        f"At {seconds(low)} the cube was {cm(float(np.linalg.norm(rel)))} from the tool's centre ({cm(rel[0])} along x, {cm(rel[1])} along y).",
        f"That is {cm(off)} from where the cube sits when the tool is lowered correctly (hook behind the cube)."],
        "failed" if bad else "ok", "tool lowered in the wrong place" if bad else "")
    moved = np.linalg.norm(cube[:, :2] - cube[low, :2], axis=1)
    contact = next((s for s in range(low, steps) if moved[s] > 0.003), None)
    if contact is None:
        t.add("pull", low, steps - 1, ["After the tool was lowered, the cube never moved."], "failed", "tool did not catch the cube")
        return
    pulled = float(np.linalg.norm(cube[steps - 1, :2] - cube[contact, :2]))
    travelled = float(np.linalg.norm(tool[steps - 1, :2] - tool[contact, :2]))
    ratio = pulled / (travelled + 1e-9)
    lines = [f"From {seconds(contact)} the cube moved {cm(pulled)} while the tool moved {cm(travelled)}.",
             f"The cube followed {ratio * 100:.0f} percent of the tool's motion.",
             f"The cube ended {cm(float(np.linalg.norm(cube[steps - 1, :2] - tool[steps - 1, :2])))} from the tool's centre."]
    bad = ratio < 0.6
    t.add("pull", contact, steps - 1, lines, "failed" if bad else "ok", "cube slipped out of the tool's hook" if bad else "")
