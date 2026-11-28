"""Run the robot benchmark or query the original BMS CSV format locally."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from dense import load_default
from memory import DENSE_THRESHOLD, Episode, Memory, Observation, Query


STRATEGIES = {
    "bm25": "Text BM25",
    "flat": "Filtered rows + BM25",
    "graph": "Temporal graph + BM25",
    "hybrid": "Temporal graph + BM25 + dense",
}
SWEEP = (0.50, 0.55, 0.58, 0.60, 0.62, 0.65, 0.70)
HERE = Path(__file__).resolve().parent


def strategies_for(memory: Memory) -> list[str]:
    return [name for name in STRATEGIES if name != "hybrid" or memory.embedder is not None]


def robot_fixture(embedder=None) -> tuple[Memory, list[dict]]:
    fixture = json.loads((HERE / "fixtures.json").read_text(encoding="utf-8"))
    episodes = []
    for record in fixture["episodes"]:
        fields = dict(record)
        fields["observations"] = tuple(
            Observation(f"{record['id']}/obs-{number}", text)
            for number, text in enumerate(record["observations"], start=1)
        )
        episodes.append(Episode(**fields))
    cases = fixture["cases"]
    memory = Memory(episodes, embedder)
    if len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Case IDs must be unique.")
    if any(not set(case["expected"]).issubset(memory.episodes) for case in cases):
        raise ValueError("An expected episode is missing from the corpus.")
    return memory, cases


UNIT_SUFFIXES = {"_v": "V", "_a": "A", "_c": "°C", "_pct": "%", "_ms": "ms", "_kw": "kW"}


def unit_for(column: str) -> str:
    return next((unit for suffix, unit in UNIT_SUFFIXES.items() if column.endswith(suffix)), "")


def import_bms(path: Path) -> Memory:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"timestamp", "module_id"}.issubset(reader.fieldnames or []):
            raise ValueError("The BMS CSV must have timestamp and module_id columns.")
        # Every other column is kept as evidence, in file order, so no recorded
        # value is dropped because its name was not anticipated.
        measures = {column: unit_for(column) for column in reader.fieldnames if column not in ("timestamp", "module_id")}
        if not measures:
            raise ValueError("The BMS CSV must include at least one measurement or status column.")
        episodes = []
        for number, row in enumerate(reader, start=1):
            subject = (row["module_id"] or "").strip()
            if not subject:
                raise ValueError(f"Missing module_id in data row {number}.")
            timestamp = datetime.fromisoformat(row["timestamp"])
            # The original sample has naive timestamps; interpret them as UTC for replay.
            if timestamp.utcoffset() is None:
                timestamp = timestamp.replace(tzinfo=timezone.utc)
            supplied_values = {field: (row.get(field) or "").strip() for field in measures}
            properties = [
                f"{field} = {value}{' ' + unit if unit else ''}"
                for field, unit in measures.items() if (value := supplied_values[field])
            ]
            if not properties:
                raise ValueError(f"No observations in data row {number}.")
            flag = supplied_values.get("diagnostic_flag", "").lower()
            outcome = {"true": "flagged", "1": "flagged", "false": "unflagged", "0": "unflagged"}.get(flag, "unknown")
            row_id = f"row-{number:04d}"
            episodes.append(Episode(
                row_id, subject, "telemetry", outcome, timestamp.isoformat(),
                (Observation(f"{path.name}/data-{row_id}", "; ".join(properties)),),
            ))
    return Memory(episodes)


def correct(case: dict, ranked: list[str]) -> bool:
    return bool(set(ranked[:1]).intersection(case["expected"])) if case["expected"] else not ranked


def threshold_sweep(memory: Memory, cases: list[dict]) -> list[dict]:
    """Score the hybrid method per case group at several dense thresholds."""
    rows = []
    for threshold in SWEEP:
        groups: dict[str, list[int]] = {}
        for case in cases:
            ranked = [item.id for item in memory.retrieve(Query(**case["query"]), "hybrid", dense_threshold=threshold)]
            tally = groups.setdefault(case["group"], [0, 0])
            tally[0] += correct(case, ranked)
            tally[1] += 1
        rows.append({"threshold": threshold, "groups": groups})
    return rows


def group_scores(runs: list[dict], strategies: list[str]) -> dict:
    groups: dict[str, dict[str, list[int]]] = {}
    for case in runs:
        for strategy in strategies:
            tally = groups.setdefault(case["group"], {}).setdefault(strategy, [0, 0])
            tally[0] += correct(case, case["runs"][strategy]["ranked"])
            tally[1] += 1
    return groups


def evaluate(memory: Memory, cases: list[dict]) -> tuple[list[dict], dict]:
    runs = []
    for case in cases:
        query = Query(**case["query"])
        retrievals = {}
        for strategy in strategies_for(memory):
            episodes = memory.retrieve(query, strategy)
            retrievals[strategy] = {
                "ranked": [item.id for item in episodes],
                "answer": memory.explain(episodes[0] if episodes else None, query, strategy),
            }
        runs.append({**case, "runs": retrievals})

    overview = {}
    answerable = [case for case in runs if case["expected"]]
    missing = [case for case in runs if not case["expected"]]
    for strategy in strategies_for(memory):
        top1 = top3 = abstained = resolved = total_references = 0
        for case in answerable:
            ranked = case["runs"][strategy]["ranked"]
            top1 += bool(set(ranked[:1]).intersection(case["expected"]))
            top3 += bool(set(ranked).intersection(case["expected"]))
        for case in missing:
            abstained += not case["runs"][strategy]["ranked"]
        for case in runs:
            answer = case["runs"][strategy]["answer"]
            for observation in answer.get("evidence", []):
                source = observation["source"]
                total_references += 1
                resolved += source in memory.evidence[answer["episode"]] and memory.observations[source].text == observation["text"]
        overview[strategy] = {
            "top1": [top1, len(answerable)], "top3": [top3, len(answerable)],
            "abstention": [abstained, len(missing)], "resolved_references": [resolved, total_references],
        }
    return runs, overview


def markdown_report(runs: list[dict], overview: dict, sweep: list[dict] | None = None, embedder_name: str = "") -> str:
    def count(pair):
        return f"{pair[0]}/{pair[1]}" if pair[1] else "—"

    strategies = list(overview)
    table = ["# Temporal Memory for Robot Diagnostics", "", "## Offline benchmark", "",
             "| Retrieval method | Top 1 | Top 3 | No-match abstention | Evidence quoted verbatim |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for strategy, metrics in overview.items():
        row = [count(metrics[key]) for key in ("top1", "top3", "abstention", "resolved_references")]
        table.append(f"| {STRATEGIES[strategy]} | {' | '.join(row)} |")
    table.extend([
        "", "Top 1 and Top 3 measure episode retrieval on answerable cases. Abstention is scored on the no-match cases.",
        "The verbatim column is an integrity check on the renderer: quoted text and IDs come straight from the store, so it holds "
        "by construction. It does not measure whether the evidence answers the query.",
        "All methods use the same documents and BM25 implementation. The constrained methods apply the same identity and time rules.",
        "The flat control shows whether the graph itself changes ranking. The fixtures are synthetic and designed for this demonstration.",
    ])
    if "hybrid" in strategies:
        table.append(
            f"The hybrid method also accepts an episode whose closest observation has cosine similarity ≥ {DENSE_THRESHOLD:.2f} "
            f"to the query ({embedder_name}), and fuses the BM25 and dense rankings with reciprocal-rank fusion."
        )

    groups = group_scores(runs, strategies)
    table.extend(["", "## Correct at rank one, by case group", "",
                  "A case counts as correct when the top episode is expected, or when the method abstains on a no-match case.", "",
                  f"| Group | {' | '.join(STRATEGIES[name] for name in strategies)} |",
                  f"| --- |{' ---: |' * len(strategies)}"])
    for group, scores in groups.items():
        table.append(f"| {group} | {' | '.join(count(scores[name]) for name in strategies)} |")

    if sweep:
        names = list(sweep[0]["groups"])
        table.extend(["", "## Dense threshold sweep (hybrid method)", "",
                      "The threshold trades paraphrase recall against abstention on symptoms that were never recorded. "
                      "It was chosen on this fixture, which has no held-out split, so read the trend rather than one value.", "",
                      f"| Threshold | {' | '.join(names)} |", f"| ---: |{' ---: |' * len(names)}"])
        for row in sweep:
            marker = " (default)" if abs(row["threshold"] - DENSE_THRESHOLD) < 1e-9 else ""
            table.append(f"| {row['threshold']:.2f}{marker} | {' | '.join(count(row['groups'][name]) for name in names)} |")

    for strategy in [name for name in ("graph", "hybrid") if name in strategies]:
        table.extend(["", f"## {STRATEGIES[strategy]}: errors at rank one", ""])
        errors = [case for case in runs if not correct(case, case["runs"][strategy]["ranked"])]
        for case in errors:
            ranked = case["runs"][strategy]["ranked"]
            guess = ranked[0] if ranked else "abstained"
            table.append(f"- **{case['id']}** — {case['label']}. Expected {', '.join(case['expected']) or 'abstention'}, retrieved {guess}.")
        if not errors:
            table.append("- None.")

    table.extend(["", "## Per-case results", "",
                  f"| Case | Expected | {' | '.join(STRATEGIES[name] for name in strategies)} |",
                  f"| --- | --- |{' --- |' * len(strategies)}"])
    for case in runs:
        cells = [", ".join(case["runs"][mode]["ranked"]) or "Abstained" for mode in strategies]
        table.append(f"| {case['id']} · {case['label']} | {', '.join(case['expected']) or 'Abstain'} | {' | '.join(cells)} |")
    return "\n".join(table) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    benchmark = commands.add_parser("benchmark", help="Score all built-in synthetic queries.")
    benchmark.add_argument("--json", action="store_true", help="Emit machine-readable results with evidence.")
    example = commands.add_parser("example", help="Show one robot case with explicit evidence.")
    example.add_argument("case", type=str.upper)
    for command in (benchmark, example):
        command.add_argument("--no-dense", action="store_true", help="Skip the hybrid method and its embedding model.")
    bms = commands.add_parser("bms", help="Query a local original-format BMS CSV.")
    bms.add_argument("csv", type=Path)
    bms.add_argument("--module", required=True)
    bms.add_argument("--before", help="Exclusive cutoff, ISO 8601 with a UTC offset.")
    bms.add_argument("--outcome", choices=("flagged", "unflagged", "unknown"))
    bms.add_argument("--top", type=int, default=3)
    args = parser.parse_args()

    try:
        if args.command == "bms":
            memory = import_bms(args.csv)
            query = Query(subject=args.module, action="telemetry", outcome=args.outcome, before=args.before, latest=True)
            episodes = memory.retrieve(query, limit=args.top)
            result = [memory.explain(episode) for episode in episodes] or [memory.explain(None)]
        else:
            embedder = None if args.no_dense else load_default()
            memory, cases = robot_fixture(embedder)
            if args.command == "example":
                cases = [case for case in cases if case["id"] == args.case]
                if not cases:
                    parser.error(f"Unknown case {args.case}. Run benchmark for the available cases.")
            runs, overview = evaluate(memory, cases)
            if args.command == "benchmark" and not args.json:
                sweep = threshold_sweep(memory, cases) if embedder else None
                print(markdown_report(runs, overview, sweep, getattr(embedder, "name", "")), end="")
                return
            result = {"results": runs, "summary": overview} if args.command == "benchmark" else runs[0]
        print(json.dumps(result, indent=2, ensure_ascii=True))
    except (ValueError, TypeError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
