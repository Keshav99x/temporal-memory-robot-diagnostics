"""Real-robot videos -> tracked object state -> rules -> explanation.

Free-text frame captions lost the detail that decides a failure (see
realworld.py). Asking the 4B vision model fixed multiple-choice questions per
frame did not work either: it answered "not visible" for most frames, even
when the red cube was plainly in view. This module measures the scene instead:
robofac/track.py follows the red cube and the target (box or green cube) by
colour in every third frame, and robofac/track_features.py turns the track into
timestamped episodes with distances in cube widths.

Rules over the tracked state (thresholds set on the dev half, even episode
numbers; the test half was run once):

  moved >= 1.5 cube widths and ended closer to the target -> put-down/stack step, Position deviation
  otherwise, moved >= 0.1 cube widths (picked up, slipped)  -> reach step, Grasping error
  otherwise (the cube was never moved: the gripper missed)  -> reach step, Position deviation

(The dataset labels a slip at the reach step in these two tasks.) The rules
decide and the LLM explains from the memory; an LLM-decides configuration on the
same memory is reported too.

    python -m robofac.realworld_state track       # colour tracking, cached in robofac_tracks.json
    python -m robofac.realworld_state benchmark   # writes ROBOFAC_REALWORLD_STATE.md
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter

from tmem.llm import LocalLLM
from tmem.memory import Memory, Query
from tmem.paths import RESULTS
from robofac.explain_eval import judge
from robofac.realworld import DATA, answer_schema, labelled_runs, question
from robofac.track import track
from robofac.track_features import episodes, features

TRACKS = RESULTS / "robofac_tracks.json"
ANSWERS = RESULTS / "robofac_realworld_state_runs.json"
REPORT = RESULTS / "ROBOFAC_REALWORLD_STATE.md"


def diagnose(run: dict, f: dict) -> dict:
    """Rule symptom over the tracked state -> plan step, error type, finding."""
    steps = run["plan_steps"]
    position = next(o for o in run["error_options"] if o.startswith("Position"))
    grasping = next(o for o in run["error_options"] if o.startswith("Grasping"))
    if f["moved"] >= 1.5 and f["to_target"] < f["start_to_target"]:
        return {"subtask": steps[-1], "error_type": position,
                "finding": f"the cube was carried {f['moved']:.1f} cube widths towards {f['target']} but ended "
                           f"{f['to_target']:.1f} cube widths from it, not on it"}
    picked = f["moved"] >= 0.1 or f.get("lift", 0.0) >= 0.4   # tracker v2 adds the side-camera lift (set on dev)
    if picked:
        return {"subtask": steps[0], "error_type": grasping,
                "finding": f"the cube was handled under the gripper but ended only {f['moved']:.1f} cube widths from its start"}
    return {"subtask": steps[0], "error_type": position, "finding": "the cube was never moved: the gripper did not pick it up"}


EXPLAIN_SYSTEM = """You explain to a person why a robot's task failed, using only its memory: the task plan and the object positions tracked in its camera video.
The failing step and the error category were found by rules over the recorded states. Write two or three sentences: what the robot was doing, what the recorded states show went wrong, and how that made the task fail. Cite the memory lines you used. Return only JSON."""

DECIDE_SYSTEM = """You explain why a robot's task failed, using only its memory: the task plan and the object positions tracked in its camera video (where the red cube was, when it was hidden under the gripper, how far it moved, and where it ended relative to the target).
Choose the error type from the given options and the plan step where the error happened, and explain in two or three sentences, citing the memory lines you used. Return only JSON."""


def memory_text(memory: Memory, run: dict) -> tuple[str, list[str]]:
    found = sorted(memory.retrieve(Query(subject=run["run_id"], latest=True), "graph", limit=50), key=lambda e: e.timestamp)
    lines, sources = [f"Task plan: {run['plan_steps']}", "Tracked scene state:"], []
    for episode in found:
        for observation in episode.observations:
            lines.append(f"[{observation.source}] {observation.text}")
            sources.append(observation.source)
    return "\n".join(lines), sources


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("track", "benchmark", "report"))
    parser.add_argument("--split", choices=("dev", "test", "all"), default="all")
    parser.add_argument("--v2", action="store_true", help="add the side camera (cube lift) and the gripper tip (robofac_tracks2.json)")
    args = parser.parse_args()
    runs = labelled_runs(DATA)
    tracks = json.loads(TRACKS.read_text(encoding="utf-8")) if TRACKS.exists() else {}
    if args.command == "track":
        for number, run in enumerate(runs, start=1):
            if run["run_id"] not in tracks:
                tracks[run["run_id"]] = track(run["video"])
                TRACKS.write_text(json.dumps(tracks), encoding="utf-8")
            if number % 10 == 0:
                print(f"{number}/{len(runs)} tracked", flush=True)
        return
    answers = json.loads(ANSWERS.read_text(encoding="utf-8")) if ANSWERS.exists() else {}
    if args.command == "benchmark":
        llm = LocalLLM(timeout=300)
        ready = [r for r in runs if r["run_id"] in tracks and (args.split == "all" or r["split"] == args.split)]
        found_features = {r["run_id"]: features(r["task"], tracks[r["run_id"]]) for r in ready}
        suffix = ""
        if args.v2:
            from robofac.track2 import features2
            tracks2 = json.loads((RESULTS / "robofac_tracks2.json").read_text(encoding="utf-8"))
            for run_id in found_features:
                found_features[run_id].update(features2(tracks2[run_id]["overhead"], tracks2[run_id]["side"]))
            suffix = "-v2"
        memory = Memory([e for r in ready for e in episodes(r["run_id"], found_features[r["run_id"]])])
        print(f"{len(ready)} runs, {len(memory.episodes)} episodes in memory", flush=True)
        for number, run in enumerate(ready, start=1):
            record = answers.setdefault(run["run_id"], {k: run[k] for k in ("task", "split", "error", "step", "reference")} | {"answers": {}})
            record["features" + suffix] = found_features[run["run_id"]]
            found = diagnose(run, found_features[run["run_id"]])
            record["answers"]["rules" + suffix] = {"subtask": found["subtask"], "error_type": found["error_type"],
                                          "explanation": f"{found['finding']}.", "seconds": 0.0}
            context, sources = memory_text(memory, run)
            for config in ("rules" + suffix + "+llm-explain", "llm-states" + suffix):
                if config in record["answers"]:
                    continue
                began = time.perf_counter()
                try:
                    if config.startswith("rules"):
                        schema = {"type": "object", "properties": {
                            "evidence": {"type": "array", "items": {"type": "string", "enum": sources}, "minItems": 1, "maxItems": 4},
                            "explanation": {"type": "string"}}, "required": ["evidence", "explanation"], "additionalProperties": False}
                        user = (f"{context}\n\nTask: {run['description']}\nRule finding: the error happened in the step "
                                f"'{found['subtask']}'; category: {found['error_type']}; symptom: {found['finding']}.\nExplain why the task failed.")
                        reply = llm.json(EXPLAIN_SYSTEM, user, schema, max_tokens=300) | {"subtask": found["subtask"], "error_type": found["error_type"]}
                    else:
                        reply = llm.json(DECIDE_SYSTEM, f"{context}\n\n{question(run)}", answer_schema(run, sources), max_tokens=400)
                except ValueError as error:
                    reply = {"subtask": None, "error_type": None, "explanation": f"error: {error}"[:300]}
                reply["seconds"] = round(time.perf_counter() - began, 2)
                record["answers"][config] = reply
            for config in ("rules" + suffix, "rules" + suffix + "+llm-explain", "llm-states" + suffix):
                reply = record["answers"][config]
                if record["reference"] and "judged" not in reply:
                    reply["judged"] = judge(llm, record["reference"], reply.get("explanation", ""))
            ANSWERS.write_text(json.dumps(answers, indent=1, ensure_ascii=False), encoding="utf-8")
            if number % 10 == 0:
                print(f"{number}/{len(ready)} answered", flush=True)
    text = report(answers)
    REPORT.write_text("# RoboFAC real-robot failures from tracked object state\n\n" + text, encoding="utf-8")
    print(text)


def report(answers: dict) -> str:
    lines = []
    for split in ("dev", "test"):
        rows = [r for r in answers.values() if r["split"] == split]
        if not rows:
            continue
        tasks = {r["task"] for r in rows}
        base_both = sum(Counter((r["error"], r["step"]) for r in rows if r["task"] == t).most_common(1)[0][1] for t in tasks)
        lines += [f"### {split} ({len(rows)} runs){' — rules designed here' if split == 'dev' else ' — run once'}", "",
                  "| Configuration | Error type right | Failing plan step right | Both right | Explanation: same cause as reference |",
                  "| --- | ---: | ---: | ---: | ---: |",
                  f"| always each task's most common label | | | {base_both}/{len(rows)} | |"]
        for config in ("rules", "rules+llm-explain", "llm-states", "rules-v2", "rules-v2+llm-explain", "llm-states-v2"):
            done = [r for r in rows if config in r["answers"]]
            err = sum(r["answers"][config].get("error_type") == r["error"] for r in done)
            step = sum(r["answers"][config].get("subtask") == r["step"] for r in done)
            both = sum(r["answers"][config].get("error_type") == r["error"] and r["answers"][config].get("subtask") == r["step"] for r in done)
            if not done:
                continue
            judged = [r["answers"][config].get("judged") for r in done if r["answers"][config].get("judged")]
            same = f"{judged.count('same')}/{len(judged)}" if judged else ""
            lines.append(f"| {config} | {err}/{len(done)} | {step}/{len(done)} | {both}/{len(done)} | {same} |")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
