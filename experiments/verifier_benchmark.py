"""Measure evidence-verifier designs on data/verifier_data.json.

    python -m experiments.verifier_benchmark --split dev    # design work: compare everything, choose
    python -m experiments.verifier_benchmark --split test   # run once, after the choice is fixed

Verdicts are cached in verifier_runs.json, so a rerun only queries missing pairs.

Two views:
  pairs      each (question, record) judged alone: how often the true record is
             accepted, how often a wrong record is accepted
  selection  how the verifier is used in ask.py: for every question, one set of
             three candidates that contains the true record (with two near
             faults) and one set that does not (two near faults and a random
             one). "first" takes the first accepted candidate in retrieval
             order; "best" takes the highest-confidence candidate if its
             P(supported) clears a threshold tuned on dev.

Choice rule, fixed before the test run: the design and policy with the highest
dev selection accuracy; ties go to the lower dev wrong-accept rate.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict

from tmem import verifier
from tmem.llm import LocalLLM
from tmem.paths import DATA, RESULTS

RUNS = RESULTS / "verifier_runs.json"
CHOICE = RESULTS / "verifier_choice.json"
DERIVED = ("claims_all", "vote")
THRESHOLDS = [round(0.05 * step, 2) for step in range(1, 20)]


def load_pairs(split: str) -> list[dict]:
    pairs = json.loads((DATA / "verifier_data.json").read_text(encoding="utf-8"))["pairs"]
    return [pair for pair in pairs if pair["split"] == split]


def record_view(record: dict) -> tuple[str, list[tuple[str, str]]]:
    header = f"Episode {record['id']}: robot {record['robot']}, {record['action']}, {record['outcome']}, at {record['timestamp']}"
    lines = [(f"{record['id']}/obs-{number}", text) for number, text in enumerate(record["observations"], start=1)]
    return header, lines


def collect(split: str, designs: list[str], llm) -> dict:
    runs = json.loads(RUNS.read_text(encoding="utf-8")) if RUNS.exists() else {}
    pairs = load_pairs(split)
    for design in designs:
        store = runs.setdefault(design, {})
        missing = [pair for pair in pairs if pair["record"]["id"] not in store]
        started = time.perf_counter()
        for number, pair in enumerate(missing, start=1):
            header, lines = record_view(pair["record"])
            began = time.perf_counter()
            verdict = verifier.run(design, llm, pair["question"], header, lines)
            store[pair["record"]["id"]] = {**asdict(verdict), "seconds": round(time.perf_counter() - began, 3)}
            if number % 24 == 0:
                RUNS.write_text(json.dumps(runs, indent=1), encoding="utf-8")
                print(f"{design}: {number}/{len(missing)}", flush=True)
        RUNS.write_text(json.dumps(runs, indent=1), encoding="utf-8")
        if missing:
            print(f"{design}: done in {time.perf_counter() - started:.0f} s", flush=True)
    return runs


def verdicts(runs: dict, design: str, pairs: list[dict]) -> dict[str, dict]:
    if design == "claims_all":
        out = {}
        for pair in pairs:
            raw = runs["claims"][pair["record"]["id"]]
            sources = [source for source, _ in record_view(pair["record"])[1]]
            out[pair["record"]["id"]] = asdict(verifier.aggregate_claims(raw["detail"].get("claims", []), sources, "all"))
        return out
    if design == "vote":
        out = {}
        for pair in pairs:
            key = pair["record"]["id"]
            first, second = runs["compare"][key], runs["claims"][key]
            ok = first["supported"] and second["supported"]
            out[key] = {"supported": ok, "score": first["score"] if ok else min(first["score"], 0.0), "sources": first["sources"]}
        return out
    return {pair["record"]["id"]: runs[design][pair["record"]["id"]] for pair in pairs}


def pair_metrics(results: dict, pairs: list[dict]) -> dict:
    def rate(kind_filter, want):
        chosen = [p for p in pairs if kind_filter(p)]
        return sum(results[p["record"]["id"]]["supported"] == want for p in chosen), len(chosen)

    true_accept = rate(lambda p: p["label"], True)
    wrong_accept = rate(lambda p: not p["label"], True)
    near = rate(lambda p: p["kind"] == "near", True)
    rand = rate(lambda p: p["kind"] == "random", True)
    balanced = (true_accept[0] / true_accept[1] + 1 - wrong_accept[0] / wrong_accept[1]) / 2
    return {"true_accept": true_accept, "wrong_accept": wrong_accept, "near_accept": near, "random_accept": rand,
            "balanced_accuracy": round(balanced, 3)}


def selection_sets(pairs: list[dict]) -> list[tuple[str, list[dict], str | None]]:
    by_question: dict[str, list[dict]] = {}
    for pair in pairs:
        by_question.setdefault(pair["question_id"], []).append(pair)
    sets = []
    for question_id, group in by_question.items():
        match = next(p for p in group if p["kind"] == "match")
        near = [p for p in group if p["kind"] == "near"]
        rand = next(p for p in group if p["kind"] == "random")
        rng = random.Random(question_id)
        present, absent = [match] + near, near + [rand]
        rng.shuffle(present)
        rng.shuffle(absent)
        sets.append((question_id, present, match["record"]["id"]))
        sets.append((question_id, absent, None))
    return sets


def select(results: dict, candidates: list[dict], policy: str, threshold: float) -> str | None:
    if policy == "first":
        return next((c["record"]["id"] for c in candidates if results[c["record"]["id"]]["supported"]), None)
    best = max(candidates, key=lambda c: results[c["record"]["id"]]["score"])
    return best["record"]["id"] if results[best["record"]["id"]]["score"] >= threshold else None


def selection_metrics(results: dict, pairs: list[dict], policy: str, threshold: float) -> dict:
    present = absent = present_ok = absent_ok = 0
    for _, candidates, target in selection_sets(pairs):
        chosen = select(results, candidates, policy, threshold)
        if target:
            present += 1
            present_ok += chosen == target
        else:
            absent += 1
            absent_ok += chosen is None
    return {"present": [present_ok, present], "absent": [absent_ok, absent],
            "accuracy": round((present_ok + absent_ok) / (present + absent), 3)}


def has_scores(results: dict) -> bool:
    return any(0.0 < v["score"] < 1.0 for v in results.values())


def evaluate(runs: dict, pairs: list[dict], designs: list[str], thresholds: dict | None = None) -> dict:
    table = {}
    for design in designs:
        results = verdicts(runs, design, pairs)
        row = {"pairs": pair_metrics(results, pairs), "first": selection_metrics(results, pairs, "first", 0.5)}
        if has_scores(results):
            if thresholds is None:
                best = max(THRESHOLDS, key=lambda t: (selection_metrics(results, pairs, "best", t)["accuracy"], -abs(t - 0.5)))
            else:
                best = thresholds.get(design, 0.5)
            row["threshold"] = best
            row["best"] = selection_metrics(results, pairs, "best", best)
        row["mean_seconds"] = round(sum(v.get("seconds", 0.0) for v in results.values()) / len(results), 2) \
            if design not in DERIVED else None
        table[design] = row
    return table


def fmt(pair: list[int]) -> str:
    return f"{pair[0]}/{pair[1]}"


def markdown(split: str, table: dict, choice: dict | None) -> str:
    lines = [f"### {split} split", "",
             "| Design | True record accepted | Wrong record accepted | …of which near faults | Balanced acc. | "
             "Selection: first accepted | Selection: best score (threshold) | s / call |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for design, row in table.items():
        best = f"{row['best']['accuracy']:.3f} ({row['threshold']:.2f})" if "best" in row else "—"
        name = f"**{design}**" if choice and design == choice["design"] else design
        seconds = f"{row['mean_seconds']:.2f}" if row["mean_seconds"] is not None else "—"
        lines.append(f"| {name} | {fmt(row['pairs']['true_accept'])} | {fmt(row['pairs']['wrong_accept'])} | "
                     f"{fmt(row['pairs']['near_accept'])} | {row['pairs']['balanced_accuracy']:.3f} | "
                     f"{row['first']['accuracy']:.3f} | {best} | {seconds} |")
    return "\n".join(lines) + "\n"


def write_report() -> None:
    """Write VERIFIER_BENCHMARK.md from the saved dev and test tables."""
    choice = json.loads(CHOICE.read_text(encoding="utf-8"))
    dev = json.loads((RESULTS / "verifier_dev_table.json").read_text(encoding="utf-8"))
    test = json.loads((RESULTS / "verifier_test_table.json").read_text(encoding="utf-8"))
    text = [
        "# Evidence-verifier benchmark", "",
        "Does a recorded episode support a question? Measured with the local 4B model "
        "(NVIDIA-Nemotron-3.5-Bolt-E4B-4GB, Q4_K_M, llama.cpp) on `verifier_data.json`: 24 fault types, "
        "split by type into 12 dev and 12 test types (144 question-record pairs each: 36 true records, "
        "72 near faults chosen to share wording or subsystem, 36 random faults). The dataset is separate from "
        "`fixtures.json`. Designs are described in `verifier.py`.", "",
        "- **True record accepted**: recall on the 36 matching pairs.",
        "- **Wrong record accepted**: false accepts on the 108 non-matching pairs; for a robot, the error that "
        "produces a confident wrong answer.",
        "- **Selection**: how `ask.py` uses the verifier. For each question, one 3-candidate set with the true "
        "record and two near faults, and one set without it (two near faults and a random fault); correct = pick "
        "the true record, or abstain when it is absent. *first accepted* takes the first candidate the verifier "
        "accepts; *best score* takes the most confident candidate if P(supported) clears a threshold tuned on dev.", "",
        f"Choice rule, fixed before the test run: highest dev selection accuracy, ties to fewer wrong accepts. "
        f"Chosen: **{choice['design']}** with the **{choice['policy']}** policy.", "",
        markdown("dev", dev, choice), markdown("test", test, choice).rstrip(), "",
        "Caveats: one author wrote the templates, labels, few-shot examples and glossary, so the set measures the "
        "verifier on constructed cases, not on real robot logs. The few-shot examples and glossary were written "
        "with the dev fault types in view; the test types were not used for any design decision. A few labels "
        "are arguable (for example, \"arm hit something on the way\" against a record of excess contact force "
        "while lowering onto a table is labelled a non-match).",
    ]
    (RESULTS / "VERIFIER_BENCHMARK.md").write_text("\n".join(text) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("dev", "test"))
    parser.add_argument("--report", action="store_true", help="Only write VERIFIER_BENCHMARK.md from saved tables.")
    parser.add_argument("--designs", nargs="+", default=list(verifier.DESIGNS))
    parser.add_argument("--url", default=None)
    args = parser.parse_args()
    if args.report:
        write_report()
        return
    if not args.split:
        parser.error("--split is required unless --report is given")

    llm = LocalLLM(args.url) if args.url else LocalLLM()
    runs = collect(args.split, args.designs, llm)
    pairs = load_pairs(args.split)
    names = list(args.designs) + [d for d in DERIVED if {"claims", "compare"} <= set(args.designs)]

    if args.split == "dev":
        table = evaluate(runs, pairs, names)
        def key(item):
            name, row = item
            accuracy = max(row["first"]["accuracy"], row.get("best", {}).get("accuracy", 0.0))
            wrong = row["pairs"]["wrong_accept"][0]
            return (accuracy, -wrong)
        design, row = max(table.items(), key=key)
        policy = "best" if row.get("best", {}).get("accuracy", -1) > row["first"]["accuracy"] else "first"
        choice = {"design": design, "policy": policy, "thresholds": {n: r.get("threshold", 0.5) for n, r in table.items()}}
        CHOICE.write_text(json.dumps(choice, indent=1), encoding="utf-8")
        print(markdown("dev", table, choice))
        print(f"Chosen on dev: {design} with the '{policy}' policy.")
    else:
        choice = json.loads(CHOICE.read_text(encoding="utf-8"))
        table = evaluate(runs, pairs, names, choice["thresholds"])
        print(markdown("test", table, choice))
    (RESULTS / f"verifier_{args.split}_table.json").write_text(json.dumps(table, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
