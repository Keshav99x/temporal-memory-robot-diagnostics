"""Consolidate past robot experiences (RoboFAC dev runs) into semantic memory.

Two kinds of knowledge are learned, each with the episodes it came from:

  normal_range  for every task and measured signal (approach offset, grip width,
                lift speed, ...): the range seen in clean experience, i.e. every
                phase of successful runs and the phases that came before the
                injected fault in failed runs (later phases show its knock-on
                effects). This is what a 4B model cannot judge on its own:
                whether a recorded number is ordinary.
  caused_by     for every task and rule symptom (the first phase the rules
                flagged, and its finding): which confirmed causes lay behind it
                in past runs, with counts. A symptom can show in a later step
                than its cause, and this records how often.

Only dev runs are used, so the test runs stay unseen. Robot-domain entities
(tasks, subtasks, error categories, objects, gripper parts) are added for
linking observation lines to knowledge.

    python -m robofac.consolidate      # writes knowledge/robofac_knowledge.json
"""

from __future__ import annotations

import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from robofac.events import TASKS
from semantic import Entity, Fact, SemanticMemory

HERE = Path(__file__).resolve().parent.parent
KNOWLEDGE = HERE / "knowledge" / "robofac_knowledge.json"

# (signal, regex over observation lines, unit, description)
SIGNALS = [
    ("approach_offset", r"the tool tip was ([\d.]+) cm sideways", "cm", "sideways offset of the tool tip from the object centre when the gripper starts closing"),
    ("approach_turn", r"finger axis was turned (\d+) degrees", "degrees", "angle between the finger axis and the nearest object face when the gripper starts closing"),
    ("grip_width", r"fingers stopped at ([\d.]+) cm holding", "cm", "finger opening while holding the object"),
    ("held_turn", r"held \S+ turned (\d+) degrees from square", "degrees", "angle at which the tool is held"),
    ("lift_speed", r"moved at up to (\d+) cm/s", "cm/s", "peak tool-tip speed while lifting"),
    ("release_offset", r"At release \S+ was ([\d.]+) cm sideways", "cm", "sideways offset of the released object from the target centre"),
    ("lowering_offset", r"That is ([\d.]+) cm from where the cube sits", "cm", "distance of the cube from its position for a correct tool lowering"),
    ("contact_lateral", r"tool tip was ([\d.]+) cm to the (?:left|right) of the cube-goal line", "cm", "sideways offset of the contact point from the cube-goal line"),
    ("push_path_angle", r"tool tip's path was (\d+) degrees off", "degrees", "angle of the pushing or pulling path to the cube-goal direction"),
    ("follow_ratio", r"cube followed (\d+) percent", "percent", "share of the tool's motion the cube followed while pulling"),
]

ENTITIES = [
    Entity("gripper", "component", "gripper", ["fingers", "hand", "jaws"], "two-finger parallel gripper of the Franka Panda arm"),
    Entity("tool_tip", "component", "tool tip", ["TCP", "fingertips"], "the point between the fingertips, computed by forward kinematics"),
    Entity("cube", "object", "cube", ["block", "box"], "4 cm cube"),
    Entity("cubeA", "object", "cubeA", ["cube A", "red cube"], "the 4 cm cube to be stacked"),
    Entity("cubeB", "object", "cubeB", ["cube B", "green cube"], "the 4 cm cube to stack on"),
    Entity("l_shape_tool", "object", "l_shape_tool", ["L-shaped tool", "tool", "hook"], "L-shaped tool used to pull the cube"),
    Entity("goal_region", "object", "goal_region", ["goal", "target region"], "area the cube must reach"),
    Entity("goal_site", "object", "goal_site", ["goal position"], "point the cube must reach"),
    Entity("peg", "object", "peg", ["long block"], "peg to stand upright"),
]


def measurements(run) -> list[tuple[str, int, float, str]]:
    """(signal, phase index, value, observation source) for every recorded measurement of a run."""
    out = []
    for index, (episode, phase) in enumerate(zip(run.episodes, run.phases)):
        for observation in episode.observations:
            for signal, pattern, _, _ in SIGNALS:
                match = re.search(pattern, observation.text)
                if match:
                    out.append((signal, index, float(match.group(1)), observation.source))
    return out


def symptom(run) -> tuple[int, dict] | None:
    return next(((i, p) for i, p in enumerate(run.phases) if p["outcome"] == "failed"), None)


ORDER = {
    "grasp-carry": ["reach", "grasp", "lift", "move", "place"],
    "push-pull": ["grasp", "reach", "push", "pull"],
    "tool": ["reach", "grasp", "lift", "place", "pull"],
}


def before_fault(run, phase: str) -> bool:
    family = "push-pull" if run.task in ("PushCube", "PullCube") else "tool" if run.task == "PullCubeTool" else "grasp-carry"
    order = ORDER[family]
    return run.success or (phase in order and run.subtask in order and order.index(phase) < order.index(run.subtask))


def consolidate(runs) -> SemanticMemory:
    semantic = SemanticMemory(ENTITIES)
    for task, description in TASKS.items():
        semantic.add_entity(Entity(f"task:{task}", "task", task, [], description))
    descriptions = {"Position deviation": "the gripper, tool or object was in the wrong place or moved along the wrong path",
                    "Orientation deviation": "the gripper or tool was at the wrong angle",
                    "Grasping error": "the grip was too loose or the object slipped",
                    "Timing error": "the gripper closed or opened at the wrong time"}
    for name, text in descriptions.items():
        semantic.add_entity(Entity(f"error:{name}", "error_category", name, [], text, "RoboFAC error categories"))

    dev = [r for r in runs if r.split == "dev" and not r.success]
    clean = [r for r in runs if r.split == "dev"]   # successful runs count as clean experience too
    units = {s: (u, d) for s, _, u, d in SIGNALS}

    values: dict[tuple[str, str], list[tuple[float, str]]] = defaultdict(list)
    for run in clean:
        for signal, index, value, source in measurements(run):
            if before_fault(run, run.phases[index]["phase"]):
                values[(run.task, signal)].append((value, source.rsplit("/", 1)[0]))
    for (task, signal), items in sorted(values.items()):
        if len(items) < 5:
            continue
        numbers = sorted(v for v, _ in items)
        low = numbers[int(0.05 * (len(numbers) - 1))]
        high = numbers[int(round(0.95 * (len(numbers) - 1)))]
        unit, description = units[signal]
        semantic.add_fact(Fact(
            f"K:{task}:{signal}", f"{task}/{signal}", "normal_range", [low, high], unit,
            f"In {len(items)} earlier fault-free {task} phases, the {description} was "
            f"{low:g}-{high:g} {unit} (median {statistics.median(numbers):g}).",
            episodes=sorted({e for _, e in items}), support=len(items)))

    causes: dict[tuple[str, str, str], Counter] = defaultdict(Counter)
    evidence: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for run in dev:
        found = symptom(run)
        if found is None:
            continue
        index, phase = found
        key = (run.task, phase["phase"], phase["finding"])
        causes[key][(run.subtask, run.error_type)] += 1
        evidence[key].append(run.episodes[index].id)
    for number, ((task, phase, finding), counter) in enumerate(sorted(causes.items()), start=1):
        total = sum(counter.values())
        parts = [f"{subtask} / {error} in {count}" for (subtask, error), count in counter.most_common()]
        semantic.add_fact(Fact(
            f"C:{task}:{number}", f"{task}/{phase}/{finding}", "caused_by",
            {"counts": [[subtask, error, count] for (subtask, error), count in counter.most_common()], "total": total},
            "", f"In {total} earlier {task} runs where the first rule-flagged step was '{phase}' ({finding}), the confirmed "
                f"cause (failing subtask / error) was: {'; '.join(parts)}.",
            episodes=sorted(evidence[(task, phase, finding)]), support=total))
    return semantic


def likely_cause(semantic: SemanticMemory, run, min_support: int = 3, min_share: float = 0.6):
    """(subtask, error, fact) from consolidated experience for this run's first rule symptom, or None.

    The thresholds were fixed before looking at test results: at least three past
    cases, and one cause behind at least 60 percent of them.
    """
    found = symptom(run)
    if found is None:
        return None
    _, phase = found
    facts = semantic.query(f"{run.task}/{phase['phase']}/{phase['finding']}", "caused_by")
    if not facts:
        return None
    fact = facts[0]
    subtask, error, count = fact.value["counts"][0]
    if fact.support >= min_support and count / fact.value["total"] >= min_share:
        return subtask, error, fact
    return None


def knowledge_for(semantic: SemanticMemory, run) -> dict[int, list[str]]:
    """Phase index -> citable knowledge lines (normal ranges of what the phase measured, causes behind its symptom)."""
    lines: dict[int, list[str]] = defaultdict(list)
    seen = set()
    for signal, index, _, _ in measurements(run):
        for fact in semantic.query(f"{run.task}/{signal}", "normal_range"):
            if (index, fact.id) not in seen:
                seen.add((index, fact.id))
                lines[index].append(semantic.cite(fact))
    found = symptom(run)
    if found:
        index, phase = found
        for fact in semantic.query(f"{run.task}/{phase['phase']}/{phase['finding']}", "caused_by"):
            lines[index].append(semantic.cite(fact))
    return lines


def main() -> None:
    import os
    from robofac.adapter import load_runs
    data = Path(os.environ.get("ROBOFAC_DATA", HERE / "robofac_data"))
    semantic = consolidate(load_runs(data, failed_only=False))
    KNOWLEDGE.parent.mkdir(exist_ok=True)
    semantic.save(KNOWLEDGE)
    kinds = Counter(f.relation for f in semantic.facts.values())
    print(f"{len(semantic.entities)} entities, {dict(kinds)} -> {KNOWLEDGE}")


if __name__ == "__main__":
    main()
