"""Explain RoboFAC failures from episodic memory and score against the dataset labels.

For every failed run the system is asked: "Why did run <id> fail?" It must name
the subtask where the failure happened, the error type (the dataset's own four
categories) and give a short explanation citing memory lines.

Configurations
  rules         no LLM: the first phase the rules marked failed, error type mapped from the rule finding
  llm-raw       LLM reads a numeric log of the run (every 5th step, at most about 60 rows: tool tip, finger width,
                object positions); no memory structure, no rules
  llm-memory    LLM reads the run's episodes retrieved from the memory (phases with
                quoted observation lines), without the rule outcomes
  llm-memory+rules   the same episodes plus each phase's rule outcome and finding
  llm-memory+rules-v2  the same input; the prompt says rule-checked "ok" phases were within normal
                tolerances and drops the "earliest subtask" wording (designed on dev)
  rules+llm-explain   the rules choose subtask and error type (the LLM only if no rule fired);
                the LLM writes the cited explanation (designed on dev)
  llm-memory+rules+knowledge  episodes, rule checks and semantic memory (normal ranges and
                past causes, consolidated from dev runs); the LLM decides
  rules+knowledge+llm-explain  the rule symptom is mapped to its most common confirmed cause in
                semantic memory (at least 3 past cases, one cause in 60 percent); the LLM explains

All runs of all tasks are stored in one Memory (about 1,500 episodes); the
question's run is found by the memory's identity filter.

    python -m robofac.benchmark --split dev
    python -m robofac.benchmark --split test
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

from llm import LocalLLM
from memory import Memory, Query
from robofac.adapter import ERROR_TYPES, load_runs
from robofac.consolidate import KNOWLEDGE, knowledge_for, likely_cause
from robofac.events import TASKS
from semantic import SemanticMemory

HERE = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("ROBOFAC_DATA", HERE / "robofac_data"))   # see robofac/download.py
CACHE = HERE / "robofac_runs.json"
CONFIGS = ("rules", "llm-raw", "llm-memory", "llm-memory+rules", "llm-memory+rules-v2", "rules+llm-explain",
           "llm-memory+rules+knowledge", "rules+knowledge+llm-explain")

SUBTASKS = {
    "grasp-carry": {"reach": "move the open gripper to the object", "grasp": "close the gripper on the object",
                    "lift": "raise the held object", "move": "carry the object", "place": "lower and release the object on the target"},
    "push-pull": {"grasp": "close the gripper so the closed fingers can push or pull (should happen before touching the cube)",
                  "reach": "move the closed gripper to the contact point on the cube-goal line",
                  "push": "push the cube to the goal", "pull": "pull the cube to the goal"},
    "tool": {"reach": "move the open gripper to the L-shaped tool", "grasp": "close the gripper on the tool",
             "lift": "raise the tool", "place": "lower the tool behind the cube", "pull": "pull the cube with the tool"},
}
ERRORS = {
    "Position deviation": "the gripper, tool or object ended up in the wrong place or moved along the wrong path",
    "Orientation deviation": "the gripper or tool was at the wrong angle",
    "Grasping error": "the grip was too loose or the object slipped (for example because it was lifted too fast)",
    "Timing error": "the gripper closed or opened at the wrong time",
}
RULE_ERRORS = [("never closed", "Timing error"), ("still open", "Timing error"), ("angle", "Orientation deviation"),
               ("orientation", "Orientation deviation"), ("loose", "Grasping error"), ("slipped out of the grip", "Grasping error"),
               ("too fast", "Grasping error")]

SYSTEM = """You analyse a robot's recorded experience to explain why a task failed.
You get the task, the subtasks it consists of, the error categories, and the robot's memory of the run.
Use only the recorded evidence. Identify the earliest subtask where something went wrong (the cause, not a later consequence), the error category, and explain in two or three sentences, citing the memory lines you used. Return only JSON."""


def family(task: str) -> str:
    return "push-pull" if task in ("PushCube", "PullCube") else "tool" if task == "PullCubeTool" else "grasp-carry"


def rule_answer(run) -> dict:
    first = next((p for p in run.phases if p["outcome"] == "failed"), None)
    if first is None:
        return {"subtask": None, "error_type": None, "explanation": "No rule fired."}
    error = next((e for key, e in RULE_ERRORS if key in first["finding"]), "Position deviation")
    return {"subtask": first["phase"], "error_type": error, "explanation": f"{first['phase']}: {first['finding']}"}


def memory_block(memory: Memory, run, with_rules: bool, knowledge: dict[int, list[str]] | None = None) -> tuple[str, list[str]]:
    """The run's episodes as cited lines; optionally rule checks and semantic-memory facts per phase."""
    episodes = memory.retrieve(Query(subject=run.run_id, latest=True), "graph", limit=50)
    episodes.sort(key=lambda e: (e.timestamp, e.id))
    outcome = {f"{run.run_id}/p{i}": (i - 1, p) for i, p in enumerate(run.phases, start=1)}
    lines, sources = [], []
    for episode in episodes:
        index, phase = outcome[episode.id]
        header = f"Episode {episode.id} — phase: {episode.action}"
        if with_rules and phase["outcome"]:
            header += f" — rule check: {phase['outcome']}" + (f" ({phase['finding']})" if phase["finding"] else "")
        lines.append(header)
        for observation in episode.observations:
            lines.append(f"[{observation.source}] {observation.text}")
            sources.append(observation.source)
        for fact in (knowledge or {}).get(index, []):
            lines.append(f"  knowledge: {fact}")
            sources.append(fact[1:fact.index("]")])
    return "\n".join(lines), sources


SYSTEM_V2 = """You analyse a robot's recorded experience to explain why a task failed.
You get the task, its subtasks, the error categories, and the robot's memory of the run. Each phase carries an automatic rule check: "ok" means its measurements were within normal tolerances, "failed" names the symptom the rules found.
Decide in which subtask the failure happened and its error category. Prefer the subtask whose rule check failed; blame a phase whose rule check was ok only if one of its observations clearly shows a problem. Explain in two or three sentences, citing the memory lines you used. Return only JSON."""

SYSTEM_KNOWLEDGE = """You analyse a robot's recorded experience to explain why a task failed.
You get the task, its subtasks, the error categories, the robot's episodic memory of the run, and knowledge from its semantic memory: normal ranges of the recorded measurements and, for the symptom the rule checks found, the causes confirmed in earlier similar failures.
Use the normal ranges to judge whether a recorded number is unusual. Decide in which subtask the failure happened and its error category, and explain in two or three sentences, citing the memory lines and knowledge you used. Return only JSON."""

EXPLAIN_SYSTEM = """You explain to a person why a robot's task failed, using only its recorded memory.
The failing subtask and error category were determined by rule checks over the recorded data. Write two or three sentences: what the robot was doing, what went wrong (with the recorded numbers), and how that made the task fail. Cite the memory lines you used. Return only JSON."""


def explain(llm, run, context: str, sources: list[str], subtask: str, error: str, finding: str) -> dict:
    schema = {"type": "object", "properties": {
        "evidence": {"type": "array", "items": {"type": "string", "enum": sources}, "minItems": 1, "maxItems": 5},
        "explanation": {"type": "string"}}, "required": ["evidence", "explanation"], "additionalProperties": False}
    user = (f"Task: {TASKS[run.task]}.\nRule finding: the failure happened in the '{subtask}' subtask; category: {error}; "
            f"symptom: {finding}.\n\nRobot memory of the run:\n{context}\n\nExplain why the run failed.")
    reply = llm.json(EXPLAIN_SYSTEM, user, schema, max_tokens=300)
    return {"subtask": subtask, "error_type": error, **reply}


def ask(llm, run, context: str, sources: list[str], system: str = SYSTEM) -> dict:
    subtasks = SUBTASKS[family(run.task)]
    if run.task == "PushCube":
        subtasks = {k: v for k, v in subtasks.items() if k != "pull"}
    if run.task == "PullCube":
        subtasks = {k: v for k, v in subtasks.items() if k != "push"}
    properties = {"explanation": {"type": "string"}}
    required = ["explanation"]
    if sources:
        properties["evidence"] = {"type": "array", "items": {"type": "string", "enum": sources}, "minItems": 1, "maxItems": 5}
        required.insert(0, "evidence")
    properties["subtask"] = {"type": "string", "enum": list(subtasks)}
    properties["error_type"] = {"type": "string", "enum": ERROR_TYPES}
    required += ["subtask", "error_type"]
    schema = {"type": "object", "properties": properties, "required": required, "additionalProperties": False}
    user = (f"Task: {TASKS[run.task]}.\nSubtasks:\n" + "\n".join(f"- {k}: {v}" for k, v in subtasks.items())
            + "\nError categories:\n" + "\n".join(f"- {k}: {v}" for k, v in ERRORS.items())
            + f"\n\nThe run failed. Robot memory of the run:\n{context}\n\nWhy did this run fail?")
    return llm.json(system, user, schema, max_tokens=400)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    runs = load_runs(DATA)
    memory = Memory([episode for run in runs for episode in run.episodes])
    semantic = SemanticMemory.load(KNOWLEDGE) if KNOWLEDGE.exists() else None   # consolidated from dev runs only
    if semantic is None and any("knowledge" in c for c in args.configs):
        raise SystemExit("Run `python -m robofac.consolidate` first.")
    chosen = [run for run in runs if run.split == args.split][: args.limit]
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    llm = LocalLLM()
    print(f"{len(runs)} runs, {len(memory.episodes)} episodes in memory; {len(chosen)} {args.split} runs", flush=True)

    for number, run in enumerate(chosen, start=1):
        record = cache.setdefault(run.run_id, {"task": run.task, "folder": run.folder, "split": run.split,
                                               "subtask": run.subtask, "error_type": run.error_type, "answers": {}})
        for config in args.configs:
            if config in record["answers"]:
                continue
            began = time.perf_counter()
            try:
                if config == "rules":
                    answer = rule_answer(run)
                elif config == "llm-raw":
                    answer = ask(llm, run, "\n".join(run.raw_table), [])
                elif config == "rules+llm-explain":
                    context, sources = memory_block(memory, run, True)
                    decided = rule_answer(run)
                    if decided["subtask"] is None:
                        answer = ask(llm, run, context, sources, SYSTEM_V2)
                    else:
                        finding = next(p["finding"] for p in run.phases if p["outcome"] == "failed")
                        answer = explain(llm, run, context, sources, decided["subtask"], decided["error_type"], finding)
                elif config == "llm-memory+rules+knowledge":
                    context, sources = memory_block(memory, run, True, knowledge_for(semantic, run))
                    answer = ask(llm, run, context, sources, SYSTEM_KNOWLEDGE)
                elif config == "rules+knowledge+llm-explain":
                    context, sources = memory_block(memory, run, True, knowledge_for(semantic, run))
                    learned = likely_cause(semantic, run)
                    decided = rule_answer(run)
                    if learned is not None:
                        decided = {"subtask": learned[0], "error_type": learned[1]}
                    if decided["subtask"] is None:
                        answer = ask(llm, run, context, sources, SYSTEM_KNOWLEDGE)
                    else:
                        finding = next(p["finding"] for p in run.phases if p["outcome"] == "failed")
                        answer = explain(llm, run, context, sources, decided["subtask"], decided["error_type"], finding)
                    answer["used_knowledge"] = learned is not None
                elif config == "llm-memory+rules-v2":
                    context, sources = memory_block(memory, run, True)
                    answer = ask(llm, run, context, sources, SYSTEM_V2)
                elif config in ("llm-memory", "llm-memory+rules"):
                    context, sources = memory_block(memory, run, config.endswith("+rules"))
                    answer = ask(llm, run, context, sources)
                else:
                    raise SystemExit(f"Unknown configuration: {config}")
            except ValueError as error:   # counted as a wrong answer, not silently skipped
                answer = {"subtask": None, "error_type": None, "explanation": f"error: {error}"[:300]}
            answer["seconds"] = round(time.perf_counter() - began, 2)
            record["answers"][config] = answer
        if number % 10 == 0:
            CACHE.write_text(json.dumps(cache, indent=1), encoding="utf-8")
            print(f"{number}/{len(chosen)}", flush=True)
    CACHE.write_text(json.dumps(cache, indent=1), encoding="utf-8")
    print(report(cache, args.split, args.configs))


def report(cache: dict, split: str, configs: list[str]) -> str:
    rows = [r for r in cache.values() if r["split"] == split and all(c in r["answers"] for c in configs)]
    lines = [f"### {split} split ({len(rows)} failed runs)", "",
             "| Configuration | Failing subtask correct | Error type correct | Both correct | s / run |", "| --- | ---: | ---: | ---: | ---: |"]
    for config in configs:
        sub = sum(r["answers"][config].get("subtask") == r["subtask"] for r in rows)
        err = sum(r["answers"][config].get("error_type") == r["error_type"] for r in rows)
        both = sum(r["answers"][config].get("subtask") == r["subtask"] and r["answers"][config].get("error_type") == r["error_type"] for r in rows)
        sec = sum(r["answers"][config]["seconds"] for r in rows) / max(len(rows), 1)
        lines.append(f"| {config} | {sub}/{len(rows)} | {err}/{len(rows)} | {both}/{len(rows)} | {sec:.1f} |")
    by_folder = defaultdict(Counter)
    for r in rows:
        for config in configs:
            by_folder[r["folder"]][config] += r["answers"][config].get("subtask") == r["subtask"] and r["answers"][config].get("error_type") == r["error_type"]
        by_folder[r["folder"]]["n"] += 1
    lines += ["", "Both correct, by injected fault:", "", "| Fault (task / subtask_view_error) | " + " | ".join(configs) + " |",
              "| --- |" + " ---: |" * len(configs)]
    for folder in sorted(by_folder):
        counts = by_folder[folder]
        lines.append(f"| {folder} | " + " | ".join(f"{counts[c]}/{counts['n']}" for c in configs) + " |")
    return "\n".join(lines) + "\n"


def write_report() -> None:
    """ROBOFAC_BENCHMARK.md from the cached answers and explanation judgements."""
    from robofac.explain_eval import JUDGE_CACHE, references
    from robofac.explain_eval import report as judge_report

    cache = json.loads(CACHE.read_text(encoding="utf-8"))
    judged = json.loads(JUDGE_CACHE.read_text(encoding="utf-8")) if JUDGE_CACHE.exists() else {}
    refs = references(DATA)
    runs = load_runs(DATA)
    text = ["# RoboFAC failure-explanation benchmark", "",
            "Recorded ManiSkill runs of a Franka Panda arm from the RoboFAC dataset (MIT licence), turned into episodic memory "
            "by `robofac/adapter.py` and `robofac/events.py`. Every failed run with a labelled injected fault is asked "
            "\"why did this run fail?\"; answers are scored against the dataset's labels (failing subtask, error type) and, "
            "where the dataset has one, its reference explanation. Runs are split by episode number: even = dev "
            "(rule thresholds and prompts were designed on it), odd = test (run once). Configurations are described in "
            "`robofac/benchmark.py`; the chosen design is `rules+llm-explain`.", ""]
    for split in ("dev", "test"):
        names = [c for c in CONFIGS if all(c in r["answers"] for r in cache.values() if r["split"] == split)]
        text.append(report(cache, split, names))
        chosen = [r for r in runs if r.split == split and r.unique_id in refs and r.run_id in judged]
        if chosen:
            text += [f"Explanations vs. the dataset's reference explanations ({split}; judged by the same local 4B model):", "",
                     judge_report(judged, chosen)]
    (HERE / "ROBOFAC_BENCHMARK.md").write_text("\n".join(text), encoding="utf-8")


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["--report"]:
        write_report()
    else:
        main()
