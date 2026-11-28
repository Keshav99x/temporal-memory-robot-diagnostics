"""Generate a labelled dataset for the evidence verifier, separate from fixtures.json.

24 fault types, each with two log phrasings and three question phrasings. Every
question is paired with its own fault's record (a match) and with records of
other faults (non-matches): two "near" faults chosen to share subsystem or
wording, and one random fault. Robot and action always agree between question
and record, because the memory's filters already guarantee that.

The split is by fault type: dev types are used for prompt design, few-shot
examples and thresholds; test types are scored once at the end. The same
author wrote the templates and the labels, so the set measures the verifier on
constructed cases, not on real robot logs.

    python make_verifier_data.py   # writes verifier_data.json
"""

from __future__ import annotations

import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED = 7
ROBOTS = ["A1", "B2", "C3", "D4", "F6"]

CONTEXT = {
    "grasp": ["The gripper approached the {obj} on the table.", "The arm moved to the pre-grasp pose above the {obj}."],
    "place": ["The arm carried the {obj} towards the shelf.", "The {obj} was held above the target location."],
    "navigate": ["The base left the charging dock towards the packing area.", "The robot drove along the main aisle."],
}
OBJECTS = ["red mug", "cardboard box", "metal bracket", "plastic bottle", "tool case"]
ACTION_WORDS = {"grasp": "grasp", "place": "placement", "navigate": "navigation"}

# id: (action, split, [record fault lines], [question phrasings], [near types])
# Question phrasings use {r} for the robot and {a} for the action word.
TYPES = {
    # ---- grasp
    "encoder_dropout": ("grasp", "test",
        ["A jaw encoder stopped reporting during closure; the controller logged an encoder timeout.",
         "The finger joint encoder signal dropped out mid-closure and the gripper controller faulted."],
        ["Why did {r}'s {a} fail with a gripper encoder timeout?",
         "Why did {r}'s {a} fail when the hand position sensor stopped responding?",
         "{r}'s {a} failed. Did the gripper lose track of how far its fingers had closed?"],
        ["camera_failure", "overgrip"]),
    "slip": ("grasp", "dev",
        ["Tactile sensors reported decreasing contact force; the object slipped from the fingers during lift.",
         "Grip contact was lost while lifting; the object slid out between the fingers."],
        ["Why did {r}'s {a} fail when the object slipped during lift?",
         "{r}'s {a} failed. Did the item slide out of its grip while it was raising it?",
         "Why did {r}'s {a} fail after it lost hold of the part?"],
        ["finger_overcurrent", "missed_grasp"]),
    "overgrip": ("grasp", "test",
        ["Grip force exceeded the 40 N limit and the object deformed.",
         "The gripper closed with 55 N against a 40 N force limit; the object was crushed."],
        ["Why did {r}'s {a} fail when the grip force exceeded its limit?",
         "{r}'s {a} failed. Did it squeeze the object so hard that it got crushed?",
         "Why did {r}'s {a} fail after the gripper pressed too hard on the box?"],
        ["encoder_dropout", "estop"]),
    "missed_grasp": ("grasp", "dev",
        ["The depth estimate was offset by 3 cm; the fingers closed beside the object.",
         "A depth error of 30 mm placed the grasp point next to the object; the gripper closed on empty space."],
        ["Why did {r}'s {a} fail when the fingers closed beside the object?",
         "{r}'s {a} failed. Did it grab thin air next to the item?",
         "Why did {r}'s {a} fail because it misjudged how far away the object was?"],
        ["slip", "finger_overcurrent"]),
    "finger_overcurrent": ("grasp", "dev",
        ["The finger motor current exceeded its threshold; the driver shut down the gripper.",
         "Overcurrent on the gripper motor tripped the driver and disabled the hand."],
        ["Why did {r}'s {a} fail after a gripper motor overcurrent?",
         "{r}'s {a} failed. Did the hand's motor draw too much current and shut down?",
         "Why did {r}'s {a} fail when the gripper drive tripped from overload?"],
        ["battery_low", "slip"]),
    "object_not_found": ("grasp", "test",
        ["The object detector returned no matches for the target on the table.",
         "Perception found zero candidate detections of the requested object."],
        ["Why did {r}'s {a} fail when the detector found no matching object?",
         "{r}'s {a} failed. Did it not see the object it was asked to pick up?",
         "Why did {r}'s {a} fail because it could not find the item?"],
        ["camera_failure", "encoder_dropout"]),
    # ---- place
    "contact_limit": ("place", "dev",
        ["Force-torque readings rose above the contact threshold while lowering the item onto the table; the wrist stopped.",
         "The wrist force-torque sensor exceeded its contact limit during descent and halted the arm."],
        ["Why did {r}'s {a} fail when the wrist force exceeded the contact limit?",
         "{r}'s {a} failed. Did it press down on the surface too hard while setting the item down?",
         "Why did {r}'s {a} fail after pushing the object into the table?"],
        ["arm_collision", "joint_limit"]),
    "marker_lost": ("place", "test",
        ["The pose estimator lost the fiducial marker before the arm descended.",
         "Tracking of the reference tag was lost; the target pose became unavailable."],
        ["Why did {r}'s {a} fail when the pose estimator lost the marker?",
         "{r}'s {a} failed. Did it lose sight of the printed reference tag?",
         "Why did {r}'s {a} fail because it could no longer see the target label?"],
        ["camera_failure", "workspace_limit"]),
    "workspace_limit": ("place", "test",
        ["The safety supervisor halted motion at the workspace boundary.",
         "The requested pose lay outside the allowed workspace; the supervisor stopped the arm."],
        ["Why did {r}'s {a} fail at the workspace boundary?",
         "{r}'s {a} failed. Was the target too far away for the arm to reach?",
         "Why did {r}'s {a} fail when it stopped at the edge of its allowed reach?"],
        ["estop", "marker_lost"]),
    "arm_collision": ("place", "dev",
        ["The collision detector flagged contact between the forearm and the door frame; motion was aborted.",
         "Unexpected forearm contact with the door frame triggered a collision stop."],
        ["Why did {r}'s {a} fail after the forearm collided with the door frame?",
         "{r}'s {a} failed. Did the arm bump into the door while moving?",
         "Why did {r}'s {a} fail when its arm hit something on the way?"],
        ["contact_limit", "joint_limit"]),
    "joint_limit": ("place", "dev",
        ["The elbow joint reached its position limit; the planner could not complete the placement.",
         "Inverse kinematics required an elbow angle beyond the joint limit."],
        ["Why did {r}'s {a} fail at the elbow joint limit?",
         "{r}'s {a} failed. Could the elbow not bend any further?",
         "Why did {r}'s {a} fail because the arm ran out of joint range?"],
        ["arm_collision", "software_crash"]),
    "drop_transport": ("place", "test",
        ["The payload weight reading fell to zero during transport; the object was dropped.",
         "The load cell reported the payload released mid-transfer; the item fell to the floor."],
        ["Why did {r}'s {a} fail when the payload was dropped during transport?",
         "{r}'s {a} failed. Did it let go of the item while carrying it?",
         "Why did {r}'s {a} fail after the object fell on the way to the shelf?"],
        ["workspace_limit", "network_loss"]),
    # ---- navigate
    "lidar_stall": ("navigate", "test",
        ["The lidar scan stalled and the navigation controller stopped the base.",
         "No laser scans arrived for 2 seconds; the base was halted for safety."],
        ["Why did {r}'s {a} fail when the lidar scan stalled?",
         "{r}'s {a} failed. Did its range sensor freeze?",
         "Why did {r}'s {a} fail after the laser scanner stopped updating?"],
        ["camera_failure", "wheel_slip"]),
    "path_blocked": ("navigate", "dev",
        ["The path planner found no collision-free path; a pallet blocked the aisle.",
         "A pallet occupied the corridor and every route to the goal was blocked."],
        ["Why did {r}'s {a} fail when no collision-free path was found?",
         "{r}'s {a} failed. Was the aisle blocked by a pallet so it could not find a route?",
         "Why did {r}'s {a} fail because there was no free way around the obstacle?"],
        ["bumper", "localization_lost"]),
    "localization_lost": ("navigate", "dev",
        ["Localization confidence dropped below 0.3; the robot stopped to relocalize.",
         "The particle filter diverged and the map pose became unreliable."],
        ["Why did {r}'s {a} fail when localization confidence dropped?",
         "{r}'s {a} failed. Did it lose track of where it was on the map?",
         "Why did {r}'s {a} fail because the robot got lost?"],
        ["path_blocked", "software_crash"]),
    "wheel_slip": ("navigate", "test",
        ["Wheel odometry diverged from the IMU; the wheels were slipping on a wet floor.",
         "Commanded wheel speed was not matched by measured motion; traction was lost on the wet floor."],
        ["Why did {r}'s {a} fail when the wheel odometry diverged from the IMU?",
         "{r}'s {a} failed. Did its wheels spin on a slippery floor?",
         "Why did {r}'s {a} fail after the base lost grip on the wet surface?"],
        ["motor_overheat", "lidar_stall"]),
    "motor_overheat": ("navigate", "test",
        ["Drive motor temperature reached 85 °C; the base speed was limited and then stopped.",
         "Thermal protection on the left drive motor shut the base down at 85 °C."],
        ["Why did {r}'s {a} fail when the drive motor temperature hit 85 °C?",
         "{r}'s {a} failed. Did the wheel motor overheat?",
         "Why did {r}'s {a} fail because a motor got too hot?"],
        ["wheel_slip", "estop"]),
    "bumper": ("navigate", "dev",
        ["The front bumper contact switch triggered and the base halted.",
         "A bumper hit was registered on the front of the base; motion stopped."],
        ["Why did {r}'s {a} fail after the front bumper triggered?",
         "{r}'s {a} failed. Did the base physically bump into something?",
         "Why did {r}'s {a} fail when the robot ran into an object with its base?"],
        ["path_blocked", "battery_low"]),
    # ---- any action
    "battery_low": ("any", "dev",
        ["The battery voltage fell to 21.0 V and the power manager stopped all motion.",
         "Low battery: state of charge reached 4 percent and the robot entered safe stop."],
        ["Why did {r}'s {a} fail when the battery voltage dropped?",
         "{r}'s {a} failed. Did the battery run low so it shut down?",
         "Why did {r}'s {a} fail because it ran out of power?"],
        ["finger_overcurrent", "software_crash", "bumper"]),
    "estop": ("any", "test",
        ["The emergency stop button was pressed by the operator; all motion halted.",
         "An operator e-stop event cut motor power immediately."],
        ["Why did {r}'s {a} fail after the emergency stop was pressed?",
         "{r}'s {a} failed. Did someone hit the big red stop button?",
         "Why did {r}'s {a} fail when an operator stopped it manually?"],
        ["workspace_limit", "motor_overheat", "overgrip", "network_loss"]),
    "network_loss": ("any", "test",
        ["The connection to the fleet server timed out and the task was cancelled.",
         "Heartbeat messages from the fleet server stopped; the task was aborted."],
        ["Why did {r}'s {a} fail when the fleet server connection timed out?",
         "{r}'s {a} failed. Did it lose its network connection?",
         "Why did {r}'s {a} fail because the robot went offline?"],
        ["camera_failure", "estop", "lidar_stall"]),
    "software_crash": ("any", "dev",
        ["The motion planner process crashed with a segmentation fault and was restarted.",
         "The task executor exited unexpectedly with a segmentation fault."],
        ["Why did {r}'s {a} fail when the planner crashed with a segmentation fault?",
         "{r}'s {a} failed. Did the planning software crash?",
         "Why did {r}'s {a} fail because a program on the robot stopped unexpectedly?"],
        ["battery_low", "joint_limit", "localization_lost"]),
    "camera_failure": ("any", "test",
        ["The wrist camera stream dropped frames for 4 seconds and perception paused.",
         "No images arrived from the head camera; the vision pipeline timed out."],
        ["Why did {r}'s {a} fail when the camera stream dropped frames?",
         "{r}'s {a} failed. Did its camera feed freeze?",
         "Why did {r}'s {a} fail because the robot stopped getting pictures from its camera?"],
        ["lidar_stall", "encoder_dropout", "marker_lost", "network_loss"]),
    "calibration": ("any", "dev",
        ["A hand-eye calibration error of 2.5 cm was detected and the task was aborted.",
         "The camera-to-arm transform check failed by 25 mm; execution stopped."],
        ["Why did {r}'s {a} fail when the hand-eye calibration error was detected?",
         "{r}'s {a} failed. Were its camera and arm out of alignment?",
         "Why did {r}'s {a} fail because the camera position no longer matched the arm?"],
        ["software_crash", "finger_overcurrent"]),
}


def compatible(fault: str, action: str) -> bool:
    return TYPES[fault][0] in (action, "any")


def record(rng: random.Random, fault: str, robot: str, action: str, number: int) -> dict:
    obj = rng.choice(OBJECTS)
    lines = [rng.choice(CONTEXT[action]).format(obj=obj), rng.choice(TYPES[fault][2])]
    return {"id": f"V{number:04d}", "fault": fault, "robot": robot, "action": action, "outcome": "failed",
            "timestamp": f"2027-02-0{1 + number % 7}T{8 + number % 9:02d}:{(number * 7) % 60:02d}:00Z",
            "observations": lines}


def build() -> dict:
    rng = random.Random(SEED)
    pairs, number = [], 0
    for fault, (action, split, _, questions, near) in TYPES.items():
        for index, template in enumerate(questions):
            act = action if action != "any" else ("grasp", "place", "navigate")[index]
            robot = rng.choice(ROBOTS)
            question = template.format(r=robot, a=ACTION_WORDS[act])
            same_split = [f for f, spec in TYPES.items() if spec[1] == split and f != fault and compatible(f, act)]
            hard = [f for f in near if f in same_split][:2]
            hard += [f for f in rng.sample(same_split, len(same_split)) if f not in hard][: 2 - len(hard)]
            easy = rng.choice([f for f in same_split if f not in hard])
            qid = f"{fault}/q{index + 1}"
            for kind, other in (("match", fault), ("near", hard[0]), ("near", hard[1]), ("random", easy)):
                number += 1
                pairs.append({"question_id": qid, "split": split, "question": question, "kind": kind,
                              "label": kind == "match", "record": record(rng, other, robot, act, number)})
    return {"seed": SEED, "pairs": pairs}


if __name__ == "__main__":
    data = build()
    (HERE / "verifier_data.json").write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    pairs = data["pairs"]
    for split in ("dev", "test"):
        subset = [p for p in pairs if p["split"] == split]
        print(f"{split}: {len(subset)} pairs, {sum(p['label'] for p in subset)} matches, "
              f"{len({p['question_id'] for p in subset})} questions")
