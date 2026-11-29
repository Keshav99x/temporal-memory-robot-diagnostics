"""Real-robot failures (RoboFAC SO-100 split): camera video -> episodic memory -> explanation.

The real-robot recordings are videos only. Frames are sampled and described
by the local vision-language model (Nemotron-3.5-Bolt-E4B with its vision
projector, served by llama.cpp); each description becomes a timestamped episode
in the run's memory, like REFLECT's sensory summary. The robot's task plan
(the dataset's subtask list) is part of its memory too.

Questions: the error type (from the dataset's options), the failing step of the
robot's own plan, and a free-text explanation scored against the dataset's
reference explanation. The dataset's own "failing subtask" options mix in
subtasks of other tasks, so in most runs only one option belongs to the run's
plan; choosing among the plan's own steps is the harder and more informative
question. The labelled failing subtask is mapped to the plan step it matches.

Configurations
  vlm-direct   the model looks at the same frames directly and answers (no memory)
  memory-llm   the model answers from the memory only (text: plan + timestamped frame descriptions),
               citing the frame episodes it used

    python -m robofac.realworld caption        # describe frames, cached in robofac_frames.json
    python -m robofac.realworld benchmark      # writes ROBOFAC_REALWORLD.md
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

from llm import LocalLLM
from memory import Episode, Memory, Observation, Query

HERE = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("ROBOFAC_DATA", HERE / "robofac_data"))
FRAMES = HERE / "robofac_frames.json"
ANSWERS = HERE / "robofac_realworld_runs.json"
JUDGED = HERE / "robofac_realworld_judgements.json"
REPORT = HERE / "ROBOFAC_REALWORLD.md"
TASKS = ("so100_stack_cube_error", "so100_pick_cube_in_box_error")
CAMERA = "observation.images.above"
FRAME_COUNT = 8
START = datetime(2027, 4, 1, 9, 0, tzinfo=timezone.utc)

CAPTION_SYSTEM = """You describe one camera frame from a robot's recording, as factual memory.
In one or two sentences say: where the gripper is relative to the objects, whether it is open or closed, whether it holds an object, and where the objects are (on the table, in the box, on another object). Only state what is visible. Return only JSON."""

ANSWER_SYSTEM = """You explain why a robot's task failed, using only its memory: the task plan and timestamped descriptions of what its camera saw.
Choose the error type from the given options and the plan step where the error happened, and explain in two or three sentences, citing the memory lines you used. Return only JSON."""

DIRECT_SYSTEM = """You explain why a robot's task failed from frames of its camera video, shown in time order.
Choose the error type from the given options and the plan step where the error happened, and explain in two or three sentences. Return only JSON."""


def labelled_runs(root: Path) -> list[dict]:
    """One record per labelled video of the chosen tasks and camera."""
    runs = []
    for path in sorted((root / "test_qa_realworld").glob("*.json")):
        for uid, item in json.loads(path.read_text(encoding="utf-8")).items():
            task, *_, camera, name = item["video"].split("/")
            annos = item["annos"]
            if task not in TASKS or camera != CAMERA or not {"Failure identification", "Failure locating"} <= set(annos):
                continue
            def options(key):
                question = annos[key][0]["value"]
                return re.findall(r"'([^']+)'", question[question.rfind("["):])
            runs.append({
                "run_id": f"{task.replace('_error', '').replace('so100_', 'SO100-')}-{name[8:14]}",
                "task": task, "video": str(root / "realworld_data" / item["video"]), "uid": uid,
                "description": annos.get("Task identification", [{}, {"value": ""}])[1]["value"],
                "plan": annos.get("Task planning", [{}, {"value": ""}])[1]["value"],
                "error_options": options("Failure identification"), "error": annos["Failure identification"][1]["value"],
                "subtask_options": options("Failure locating"), "subtask": annos["Failure locating"][1]["value"],
                "reference": annos.get("Failure explanation", [{}, {"value": ""}])[1]["value"],
                "split": "dev" if int(name[8:14]) % 2 == 0 else "test",
            })
            steps = [re.sub(r"^\d+\.\s*", "", line).strip() for line in runs[-1]["plan"].splitlines() if line.strip()]
            runs[-1]["plan_steps"] = steps
            runs[-1]["step"] = best_step(steps, runs[-1]["subtask"])
    return runs


def best_step(steps: list[str], label: str) -> str | None:
    """The plan step that the labelled failing subtask names (largest word overlap, at least two words)."""
    words = set(re.findall(r"[a-z]+", label.lower())) - {"the", "a", "on", "to", "for", "in"}
    scored = [(len(words & set(re.findall(r"[a-z]+", step.lower()))), step) for step in steps]
    best = max(scored, default=(0, None))
    return best[1] if best[0] >= 2 else None


def sample_frames(video: str, count: int = FRAME_COUNT, width: int = 448) -> list[tuple[float, str]]:
    """(time in seconds, base64 JPEG) for `count` frames spread evenly over the video."""
    import av
    with av.open(video) as container:
        stream = container.streams.video[0]
        frames = [(float(frame.pts * stream.time_base), frame.to_image()) for frame in container.decode(stream)]
    picks = [frames[round(i * (len(frames) - 1) / (count - 1))] for i in range(count)]
    out = []
    for seconds, image in picks:
        image = image.resize((width, round(image.height * width / image.width)))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=85)
        out.append((round(seconds, 2), base64.b64encode(buffer.getvalue()).decode("ascii")))
    return out


def image_part(data: str) -> dict:
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}}


def caption(llm: LocalLLM, run: dict, frames: list[tuple[float, str]]) -> list[dict]:
    schema = {"type": "object", "properties": {"description": {"type": "string"}}, "required": ["description"], "additionalProperties": False}
    out = []
    for number, (seconds, data) in enumerate(frames, start=1):
        content = [{"type": "text", "text": f"Task: {run['description']}\nFrame {number} of {len(frames)}, at {seconds:.1f} s."}, image_part(data)]
        reply = llm.json(CAPTION_SYSTEM, content, schema, max_tokens=150)
        out.append({"t": seconds, "text": reply["description"].strip()})
    return out


def build_memory(runs: list[dict], captions: dict) -> Memory:
    episodes = []
    for run in runs:
        for number, frame in enumerate(captions[run["run_id"]], start=1):
            episode_id = f"{run['run_id']}/f{number}"
            stamp = (START + timedelta(seconds=frame["t"])).isoformat()
            text = f"At {frame['t']:.1f} s the camera saw: {frame['text']}"
            episodes.append(Episode(episode_id, run["run_id"], "observe", "unknown", stamp, (Observation(f"{episode_id}/obs-1", text),)))
    return Memory(episodes)


def answer_schema(run: dict, sources: list[str]) -> dict:
    properties = {}
    required = []
    if sources:
        properties["evidence"] = {"type": "array", "items": {"type": "string", "enum": sources}, "minItems": 1, "maxItems": 4}
        required.append("evidence")
    properties.update({"explanation": {"type": "string"},
                       "subtask": {"type": "string", "enum": run["plan_steps"]},
                       "error_type": {"type": "string", "enum": run["error_options"]}})
    required += ["explanation", "subtask", "error_type"]
    return {"type": "object", "properties": properties, "required": required, "additionalProperties": False}


def question(run: dict) -> str:
    return (f"Task: {run['description']}\nThe task failed.\nError type options: {run['error_options']}\n"
            f"In which step of the plan did the error happen? Steps: {run['plan_steps']}\nWhy did the task fail?")


def ask_memory(llm: LocalLLM, memory: Memory, run: dict) -> dict:
    episodes = sorted(memory.retrieve(Query(subject=run["run_id"], latest=True), "graph", limit=50), key=lambda e: e.timestamp)
    lines = [f"Task plan:\n{run['plan']}", "Camera memory:"]
    sources = []
    for episode in episodes:
        observation = episode.observations[0]
        lines.append(f"[{observation.source}] {observation.text}")
        sources.append(observation.source)
    user = "\n".join(lines) + "\n\n" + question(run)
    return llm.json(ANSWER_SYSTEM, user, answer_schema(run, sources), max_tokens=400)


def ask_direct(llm: LocalLLM, run: dict, frames: list[tuple[float, str]]) -> dict:
    content = [{"type": "text", "text": f"Task plan:\n{run['plan']}\nFrames in time order:"}]
    for seconds, data in frames:
        content += [{"type": "text", "text": f"Frame at {seconds:.1f} s:"}, image_part(data)]
    content.append({"type": "text", "text": question(run)})
    return llm.json(DIRECT_SYSTEM, content, answer_schema(run, []), max_tokens=400)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("caption", "benchmark", "judge", "report"))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    runs = [r for r in labelled_runs(DATA) if Path(r["video"]).exists()][: args.limit]
    llm = LocalLLM(timeout=300)
    captions = json.loads(FRAMES.read_text(encoding="utf-8")) if FRAMES.exists() else {}
    if args.command == "caption":
        for number, run in enumerate(runs, start=1):
            if run["run_id"] not in captions:
                captions[run["run_id"]] = caption(llm, run, sample_frames(run["video"]))
                FRAMES.write_text(json.dumps(captions, indent=1, ensure_ascii=False), encoding="utf-8")
            if number % 10 == 0:
                print(f"{number}/{len(runs)} captioned", flush=True)
        return
    answers = json.loads(ANSWERS.read_text(encoding="utf-8")) if ANSWERS.exists() else {}
    if args.command == "judge":
        from robofac.explain_eval import judge
        judged = json.loads(JUDGED.read_text(encoding="utf-8")) if JUDGED.exists() else {}
        for run_id, record in answers.items():
            for config, reply in record["answers"].items():
                if record["reference"] and config not in judged.setdefault(run_id, {}):
                    judged[run_id][config] = judge(llm, record["reference"], reply.get("explanation", ""))
            JUDGED.write_text(json.dumps(judged, indent=1), encoding="utf-8")
    if args.command == "benchmark":
        ready = [r for r in runs if r["run_id"] in captions]
        memory = build_memory(ready, captions)
        print(f"{len(ready)} runs, {len(memory.episodes)} frame episodes in memory", flush=True)
        for number, run in enumerate(ready, start=1):
            record = answers.setdefault(run["run_id"], {k: run[k] for k in ("task", "split", "error", "subtask", "step", "reference")} | {"answers": {}})
            for config in ("memory-llm", "vlm-direct"):
                if config in record["answers"]:
                    continue
                began = time.perf_counter()
                try:
                    reply = ask_memory(llm, memory, run) if config == "memory-llm" else ask_direct(llm, run, sample_frames(run["video"]))
                except ValueError as error:
                    reply = {"subtask": None, "error_type": None, "explanation": f"error: {error}"[:300]}
                reply["seconds"] = round(time.perf_counter() - began, 2)
                record["answers"][config] = reply
            ANSWERS.write_text(json.dumps(answers, indent=1, ensure_ascii=False), encoding="utf-8")
            if number % 10 == 0:
                print(f"{number}/{len(ready)} answered", flush=True)
    text = report(answers)
    intro = __doc__.split("Configurations")[0].split("\n", 1)[1]
    REPORT.write_text("# RoboFAC real-robot (SO-100) failures\n\n" + intro + "\n" + text, encoding="utf-8")
    print(text)


def report(answers: dict) -> str:
    rows = [r for r in answers.values() if r.get("step")]
    if not rows:
        return "No answered runs."
    configs = ("vlm-direct", "memory-llm")
    tasks = {r["task"] for r in rows}   # baseline: each task's most common label
    majority_error = sum(Counter(r["error"] for r in rows if r["task"] == t).most_common(1)[0][1] for t in tasks)
    majority_step = sum(Counter(r["step"] for r in rows if r["task"] == t).most_common(1)[0][1] for t in tasks)
    majority_both = sum(Counter((r["error"], r["step"]) for r in rows if r["task"] == t).most_common(1)[0][1] for t in tasks)
    lines = [f"| Real SO-100 robot failures ({len(rows)} runs, {len({r['task'] for r in rows})} tasks) | Error type right | Failing plan step right | Both | s / run |",
             "| --- | ---: | ---: | ---: | ---: |",
             f"| always each task's most common label | {majority_error}/{len(rows)} | {majority_step}/{len(rows)} | {majority_both}/{len(rows)} | |"]
    for config in configs:
        done = [r for r in rows if config in r["answers"]]
        err = sum(r["answers"][config].get("error_type") == r["error"] for r in done)
        step = sum(r["answers"][config].get("subtask") == r["step"] for r in done)
        both = sum(r["answers"][config].get("error_type") == r["error"] and r["answers"][config].get("subtask") == r["step"] for r in done)
        sec = sum(r["answers"][config]["seconds"] for r in done) / max(len(done), 1)
        lines.append(f"| {config} | {err}/{len(done)} | {step}/{len(done)} | {both}/{len(done)} | {sec:.1f} |")
    lines += ["", "Answers given (error type):", ""]
    for config in configs:
        lines.append(f"- {config}: {dict(Counter(r['answers'][config].get('error_type') for r in rows if config in r['answers']))}")
    lines.append(f"- labels: {dict(Counter(r['error'] for r in rows))}")
    judged = json.loads(JUDGED.read_text(encoding="utf-8")) if JUDGED.exists() else {}
    if judged:
        lines += ["", "| Explanation vs. the dataset's reference (judged by the same local model) | same cause | partly | different |",
                  "| --- | ---: | ---: | ---: |"]
        for config in configs:
            verdicts = Counter(v[config] for v in judged.values() if config in v)
            n = sum(verdicts.values()) or 1
            lines.append(f"| {config} | {verdicts['same']}/{n} | {verdicts['partly']}/{n} | {verdicts['different']}/{n} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
