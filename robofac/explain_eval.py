"""Score failure explanations against RoboFAC's reference explanations.

For runs whose recording has a reference "why did it fail" answer in the
dataset's QA files, a judge compares each candidate explanation with the
reference: does it name the same cause (same subtask and same kind of error)?
Verdicts: same, partly, different.

The judge is the same local 4B model that wrote the LLM explanations, so it may
favour its own phrasing; the rules' template sentence is judged by the same
model as a control.

    python -m robofac.explain_eval --split dev
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from tmem.llm import LocalLLM
from tmem.paths import RESULTS
from robofac.adapter import load_runs
from robofac.benchmark import CACHE, DATA

CANDIDATES = ("rules", "llm-raw", "llm-memory+rules-v2", "rules+llm-explain", "rules+knowledge+llm-explain")
JUDGE_SYSTEM = """You compare two explanations of why a robot task failed.
The reference comes from the dataset's annotations. Decide whether the candidate names the same cause: the same stage of the task and the same kind of problem (for example: wrong position, wrong angle, loose grip or slipping, gripper closed at the wrong time).
Answer "same" if both agree on stage and kind of problem, "partly" if they agree on only one of them, "different" otherwise. Wording and detail do not matter. Return only JSON."""
JUDGE_CACHE = RESULTS / "robofac_judgements.json"


def references(root: Path) -> dict[str, str]:
    refs: dict[str, str] = {}
    for path in sorted((root / "test_qa_sim").glob("*.json")):
        for item in json.loads(path.read_text(encoding="utf-8")).values():
            if "Failure explanation" in item["annos"]:
                refs.setdefault(Path(item["video"]).stem, item["annos"]["Failure explanation"][1]["value"])
    for item in json.loads((root / "training_qa.json").read_text(encoding="utf-8")):
        question = item["conversations"][0]["value"].lower()
        if "reason" in question or "explain" in question or "why" in question:
            refs.setdefault(Path(item["video"]).stem, item["conversations"][1]["value"])
    return refs


def judge(llm, reference: str, candidate: str) -> str:
    schema = {"type": "object", "properties": {"reference_cause": {"type": "string"}, "candidate_cause": {"type": "string"},
              "verdict": {"type": "string", "enum": ["same", "partly", "different"]}},
              "required": ["reference_cause", "candidate_cause", "verdict"], "additionalProperties": False}
    reply = llm.json(JUDGE_SYSTEM, f"Reference: {reference}\n\nCandidate: {candidate}", schema, max_tokens=200)
    return reply["verdict"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    args = parser.parse_args()
    refs = references(DATA)
    answers = json.loads(CACHE.read_text(encoding="utf-8"))
    judged = json.loads(JUDGE_CACHE.read_text(encoding="utf-8")) if JUDGE_CACHE.exists() else {}
    llm = LocalLLM()
    runs = [r for r in load_runs(DATA) if r.split == args.split and r.unique_id in refs and r.run_id in answers]
    for run in runs:
        record = judged.setdefault(run.run_id, {})
        for name in CANDIDATES:
            answer = answers[run.run_id]["answers"].get(name)
            if answer is None or name in record:
                continue
            record[name] = judge(llm, refs[run.unique_id], answer.get("explanation", ""))
        JUDGE_CACHE.write_text(json.dumps(judged, indent=1), encoding="utf-8")
    print(report(judged, runs))


def report(judged: dict, runs) -> str:
    tally = defaultdict(Counter)
    for run in runs:
        for name, verdict in judged.get(run.run_id, {}).items():
            tally[name][verdict] += 1
    lines = [f"| Explanation source ({len(runs)} runs with a reference) | same cause | partly | different |", "| --- | ---: | ---: | ---: |"]
    for name in CANDIDATES:
        n = sum(tally[name].values()) or 1
        lines.append(f"| {name} | {tally[name]['same']}/{n} | {tally[name]['partly']}/{n} | {tally[name]['different']}/{n} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
