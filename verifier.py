"""Evidence verifiers: does a recorded episode support a question?

All designs take the question and one record (a header plus source-tagged
observation lines) and return a Verdict. The record's robot, action and outcome
already match the question, because the memory's filters run first.

Designs
  baseline   one call; the verdict is the first thing the model writes
  compare    one call; the model first writes the event the question describes
             and the event the record describes, then decides
  claims     one call; the model lists the question's symptoms and links each to
             an observation line or "none"; code decides (rule "any" or "all")
  glossary   compare, plus definitions of technical terms found in the record,
             looked up in a small component glossary (a stand-in for semantic memory)
  fewshot    compare, plus four worked examples written from dev fault types
  vote       compare AND claims(any) must both accept

`compare`, `glossary` and `fewshot` also return a confidence: P(true) at the
verdict token, read from the model's token log-probabilities.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

DESIGNS = ("baseline", "compare", "claims", "glossary", "fewshot")


@dataclass
class Verdict:
    supported: bool
    score: float  # P(supported) when available, else 1.0 / 0.0
    sources: list[str] = field(default_factory=list)
    detail: dict = field(default_factory=dict)


def render(header: str, lines: list[tuple[str, str]]) -> str:
    return "\n".join([header] + [f"[{source}] {text}" for source, text in lines])


# ---------------------------------------------------------------- baseline
BASELINE_SYSTEM = """You check whether recorded robot observations support a question.
A record supports the question only if its observations describe the same event or symptom the question asks about. Similar topics, shared words or the same robot are not enough. If the question asserts a cause or symptom that the observations do not mention, the record does not support it.
Return supported=true with the IDs of the supporting observation lines, or supported=false with an empty list. Return only JSON."""


def baseline(llm, question: str, header: str, lines: list[tuple[str, str]]) -> Verdict:
    sources = [source for source, _ in lines]
    schema = {
        "type": "object",
        "properties": {"supported": {"type": "boolean"},
                       "sources": {"type": "array", "items": {"type": "string", "enum": sources}}},
        "required": ["supported", "sources"], "additionalProperties": False,
    }
    reply = llm.json(BASELINE_SYSTEM, f"Question: {question}\n\nRecord:\n{render(header, lines)}", schema, 150)
    cited = [s for s in reply.get("sources", []) if s in sources]
    ok = bool(reply.get("supported")) and bool(cited)
    return Verdict(ok, float(ok), cited if ok else [], reply)


# ---------------------------------------------------------------- compare (+ glossary, few-shot)
COMPARE_SYSTEM = """You compare a question about a robot's past with one recorded episode.
First write, in a few words, the specific event or symptom the question describes. Then write the specific event the record describes. Then decide whether they are the same physical event, possibly worded differently. A different malfunction, or only sharing words such as robot, gripper, motor or stopped, is not the same event. If they are the same, list the observation lines that state it. Return only JSON."""

GLOSSARY = {
    "encoder": "a sensor that measures the position or angle of a joint, wheel or finger",
    "lidar": "a laser range sensor that measures distances to the surroundings; its readings are called scans",
    "laser scan": "a reading from a lidar (laser range sensor)",
    "force-torque": "a wrist sensor that measures contact forces and torques",
    "tactile": "finger sensors that measure contact pressure",
    "fiducial marker": "a printed reference pattern that a camera uses to estimate pose",
    "reference tag": "a printed reference pattern that a camera uses to estimate pose",
    "pose estimator": "software that computes the position and orientation of an object or target",
    "workspace": "the region the arm is allowed or able to reach",
    "safety supervisor": "software that stops motion when a safety rule is violated",
    "odometry": "an estimate of how far the robot moved, computed from wheel rotation",
    "imu": "an inertial sensor that measures acceleration and rotation",
    "localization": "estimating the robot's own position on its map",
    "particle filter": "an algorithm that estimates the robot's position on its map",
    "path planner": "software that computes a route for the base",
    "motion planner": "software that computes arm or base motions",
    "inverse kinematics": "computing the joint angles needed for a desired hand pose",
    "joint limit": "the largest angle a joint can physically move to",
    "load cell": "a sensor that measures the weight held by the gripper",
    "payload": "the object the robot is carrying",
    "driver": "the electronics that power a motor; it can trip and switch the motor off",
    "overcurrent": "a motor drawing more electric current than allowed",
    "e-stop": "emergency stop: a button that cuts motor power",
    "emergency stop": "a button that cuts motor power",
    "fleet server": "the central computer that assigns tasks; robots keep a network connection to it",
    "heartbeat": "a periodic network message showing that a connection is alive",
    "segmentation fault": "a kind of software crash",
    "hand-eye calibration": "the measured position of the camera relative to the arm",
    "camera-to-arm transform": "the measured position of the camera relative to the arm",
    "depth estimate": "a camera-based measurement of distance to an object",
    "object detector": "software that recognises objects in camera images",
    "bumper": "a contact switch on the robot base that triggers on physical contact",
    "thermal protection": "a safety feature that switches a motor off when it gets too hot",
    "state of charge": "how much energy is left in the battery",
}

FEWSHOT = [
    ("Did the item slide out of the gripper while it was lifting?",
     "Contact force fell during lift and the object slipped between the fingers.",
     "object slid out of the grip during lift", "object slipped from the fingers during lift", True),
    ("Did the battery run out?",
     "The finger motor current exceeded its threshold and the driver shut the gripper down.",
     "battery ran out of energy", "gripper motor drew too much current and was shut down", False),
    ("Did the arm hit the door frame?",
     "Force-torque readings exceeded the contact limit while lowering the item onto the table.",
     "arm collided with the door frame", "pressed too hard on the table while placing", False),
    ("Did it lose track of where it was?",
     "The particle filter diverged and the map pose became unreliable.",
     "robot did not know its own position", "localization (map position estimate) failed", True),
]


def glossary_notes(lines: list[tuple[str, str]]) -> str:
    text = " ".join(t for _, t in lines).lower()
    found = [f"- {term}: {meaning}" for term, meaning in GLOSSARY.items() if term in text]
    return ("Definitions of technical terms in the record:\n" + "\n".join(found) + "\n\n") if found else ""


def fewshot_block() -> str:
    parts = ["Worked examples:"]
    for question, line, q_event, r_event, same in FEWSHOT:
        parts.append(f"Question: {question}\nRecord line: {line}\n-> question_event: {q_event}; record_event: {r_event}; "
                     f"same_event: {str(same).lower()}")
    return "\n\n".join(parts) + "\n\nNow the real case.\n\n"


def verdict_probability(tokens: list[dict], key: str) -> float | None:
    """P(true) at the boolean that follows `"key":` in the generated JSON."""
    text, armed = "", False
    for token in tokens:
        piece = token.get("token", "")
        if armed and piece.strip() in ("true", "false"):
            scores = {"true": None, "false": None}
            for option in token.get("top_logprobs", []):
                word = option.get("token", "").strip()
                if word in scores and scores[word] is None:
                    scores[word] = option.get("logprob")
            chosen = piece.strip()
            if scores[chosen] is None:
                scores[chosen] = token.get("logprob", 0.0)
            yes = math.exp(scores["true"]) if scores["true"] is not None else 0.0
            no = math.exp(scores["false"]) if scores["false"] is not None else 0.0
            return yes / (yes + no) if yes + no else None
        text += piece
        if re.search(rf'"{re.escape(key)}"\s*:\s*$', text):
            armed = True
    return None


def compare(llm, question: str, header: str, lines: list[tuple[str, str]], *, glossary: bool = False,
            examples: bool = False) -> Verdict:
    sources = [source for source, _ in lines]
    schema = {
        "type": "object",
        "properties": {
            "question_event": {"type": "string"},
            "record_event": {"type": "string"},
            "same_event": {"type": "boolean"},
            "sources": {"type": "array", "items": {"type": "string", "enum": sources}},
        },
        "required": ["question_event", "record_event", "same_event", "sources"], "additionalProperties": False,
    }
    prefix = (fewshot_block() if examples else "") + (glossary_notes(lines) if glossary else "")
    user = f"{prefix}Question: {question}\n\nRecord:\n{render(header, lines)}"
    reply = llm.json(COMPARE_SYSTEM, user, schema, 260, logprobs=True)
    ok = bool(reply.get("same_event"))
    probability = verdict_probability(getattr(llm, "last_logprobs", []), "same_event")
    cited = [s for s in reply.get("sources", []) if s in sources] or (sources[-1:] if ok else [])
    return Verdict(ok, probability if probability is not None else float(ok), cited if ok else [], reply)


# ---------------------------------------------------------------- claims
CLAIMS_SYSTEM = """You check a question about a robot's past against one recorded episode, claim by claim.
List each specific event or symptom the question says happened. Do not list the robot, the action, or the bare fact that it failed. For each claim, choose the observation line that states the same physical event, possibly in different words, or "none". A line about a different malfunction does not match. Return only JSON."""


def claims(llm, question: str, header: str, lines: list[tuple[str, str]], rule: str = "any") -> Verdict:
    sources = [source for source, _ in lines]
    schema = {
        "type": "object",
        "properties": {"claims": {"type": "array", "minItems": 1, "maxItems": 4, "items": {
            "type": "object",
            "properties": {"claim": {"type": "string"}, "line": {"type": "string", "enum": sources + ["none"]}},
            "required": ["claim", "line"], "additionalProperties": False}}},
        "required": ["claims"], "additionalProperties": False,
    }
    reply = llm.json(CLAIMS_SYSTEM, f"Question: {question}\n\nRecord:\n{render(header, lines)}", schema, 260)
    return aggregate_claims(reply.get("claims", []), sources, rule, reply)


def aggregate_claims(items: list[dict], sources: list[str], rule: str, reply: dict | None = None) -> Verdict:
    matched = [item["line"] for item in items if item.get("line") in sources]
    if rule == "all":
        ok = bool(items) and len(matched) == len(items)
    else:
        ok = bool(matched)
    return Verdict(ok, float(ok), sorted(set(matched)) if ok else [], reply or {"claims": items})


def run(design: str, llm, question: str, header: str, lines: list[tuple[str, str]]) -> Verdict:
    if design == "baseline":
        return baseline(llm, question, header, lines)
    if design == "compare":
        return compare(llm, question, header, lines)
    if design == "glossary":
        return compare(llm, question, header, lines, glossary=True)
    if design == "fewshot":
        return compare(llm, question, header, lines, examples=True)
    if design == "claims":
        return claims(llm, question, header, lines)
    raise ValueError(f"Unknown verifier design: {design}")
