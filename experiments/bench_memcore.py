"""Speed of the C++ memory engine as the memory grows.

Synthetic lifelong memory: 100 robots, episodes spread over a year, three
observation lines each from a 2,000-word vocabulary (Zipf-like word use).
Three query kinds, 200 queries each:

  latest   "R17's latest failed grasp before <time>"        graph strategy, filters + time order
  symptom  "R17 failed grasp, <three symptom words>"         graph strategy, evidence gate + BM25
  search   "<three symptom words>" across all robots         bm25 strategy, full scan

    python -m experiments.bench_memcore --sizes 10000 100000 1000000

The pure-Python engine this replaced was 15-40x slower on the same queries
(measured at commit efca559, before it was removed).
"""

from __future__ import annotations

import argparse
import random
import statistics
import time
from datetime import datetime, timedelta, timezone

from tmem.memory import Episode, Memory, Observation, Query

ROBOTS = [f"R{n}" for n in range(100)]
ACTIONS = ["grasp", "place", "navigate", "inspect"]
VOCABULARY = [f"w{n}" for n in range(2000)]
WEIGHTS = [1 / (rank + 1) for rank in range(len(VOCABULARY))]
START = datetime(2027, 1, 1, tzinfo=timezone.utc)


def make_episodes(size: int, rng: random.Random) -> list[Episode]:
    episodes = []
    for number in range(size):
        lines = tuple(Observation(f"E{number}/obs-{i}", " ".join(rng.choices(VOCABULARY, WEIGHTS, k=8))) for i in range(3))
        moment = START + timedelta(seconds=rng.randrange(0, 365 * 24 * 3600))
        episodes.append(Episode(f"E{number}", rng.choice(ROBOTS), rng.choice(ACTIONS), rng.choice(["failed", "success"]),
                                moment.isoformat(), lines))
    return episodes


def queries(kind: str, rng: random.Random, count: int = 200) -> list[tuple[Query, str]]:
    out = []
    for _ in range(count):
        words = " ".join(rng.choices(VOCABULARY[:300], k=3))
        before = (START + timedelta(days=rng.randrange(30, 365))).isoformat()
        if kind == "latest":
            out.append((Query(subject=rng.choice(ROBOTS), action="grasp", outcome="failed", before=before, latest=True), "graph"))
        elif kind == "symptom":
            out.append((Query(text=words, subject=rng.choice(ROBOTS), action="grasp", outcome="failed"), "graph"))
        else:
            out.append((Query(text=words), "bm25"))
    return out


def measure(memory: Memory, kind: str) -> float:
    rng = random.Random(7)
    times = []
    for query, strategy in queries(kind, rng):
        began = time.perf_counter()
        memory.retrieve(query, strategy, limit=5)
        times.append(time.perf_counter() - began)
    return statistics.median(times) * 1000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sizes", type=int, nargs="+", default=[10000, 100000, 1000000])
    args = parser.parse_args()
    rows = ["| Episodes | Build (s) | latest (ms) | symptom (ms) | search (ms) |", "| ---: | ---: | ---: | ---: | ---: |"]
    for size in args.sizes:
        episodes = make_episodes(size, random.Random(size))
        began = time.perf_counter()
        memory = Memory(episodes)
        build = time.perf_counter() - began
        cells = [f"{measure(memory, kind):.2f}" for kind in ("latest", "symptom", "search")]
        rows.append(f"| {size:,} | {build:.1f} | " + " | ".join(cells) + " |")
        print(rows[-1], flush=True)
        del memory
    print("\n".join(rows))


if __name__ == "__main__":
    main()
