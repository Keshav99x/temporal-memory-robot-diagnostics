"""Build a self-contained browser demo and Markdown benchmark from the measured run."""

import argparse
import json
from pathlib import Path

from tmem.dense import load_default
from tmem.paths import DOCS, RESULTS
from experiments.fixture_benchmark import STRATEGIES, evaluate, group_scores, markdown_report, robot_fixture, threshold_sweep


def build(destination: Path, use_dense: bool = True) -> None:
    embedder = load_default() if use_dense else None
    memory, cases = robot_fixture(embedder)
    runs, overview = evaluate(memory, cases)
    sweep = threshold_sweep(memory, cases) if embedder else None
    payload = json.dumps({
        "runs": runs,
        "metrics": overview,
        "groups": group_scores(runs, list(overview)),
        "strategies": {name: STRATEGIES[name] for name in overview},
    }).replace("<", "\\u003c")
    template = (DOCS / "demo_template.html").read_text(encoding="utf-8")
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "Temporal_Memory_Demo.html").write_text(template.replace("__EVALUATION_DATA__", payload), encoding="utf-8")
    report = markdown_report(runs, overview, sweep, getattr(embedder, "name", ""))
    (RESULTS / "BENCHMARK.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", nargs="?", type=Path, default=DOCS)
    parser.add_argument("--no-dense", action="store_true", help="Build without the hybrid method.")
    arguments = parser.parse_args()
    build(arguments.destination, not arguments.no_dense)
