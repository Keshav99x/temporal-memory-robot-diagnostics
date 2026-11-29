"""The C++ retrieval engine.

golden_retrieval.json holds the rankings of the original pure-Python engine
(the reference implementation before the C++ engine replaced it) for random
memories and random queries. The C++ engine must reproduce every one of them,
including ties, timezone offsets and exclusive cutoffs.
"""

import json
import random
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from experiments.fixture_benchmark import robot_fixture
from tmem import _memcore
from tmem.memory import Episode, Memory, Observation, Query, evidence_terms, tokens

GOLDEN = Path(__file__).with_name("golden_retrieval.json")
WORDS = ["gripper", "Encoder", "timeout", "the", "lidar", "stalled", "cube", "slipped", "force", "limit", "of",
         "tray", "blue", "Shelf", "contact", "and", "wrist", "camera", "reflective", "path", "blocked", "cart"]


def random_memory(rng: random.Random, size: int) -> list[Episode]:
    start = datetime(2027, 1, 1, tzinfo=timezone.utc)
    episodes = []
    for number in range(size):
        moment = start + timedelta(minutes=rng.randrange(0, 600))   # repeated times exercise the tie-breaks
        offset = timezone(timedelta(hours=rng.choice([0, 1, -5])))
        lines = tuple(Observation(f"E{number}/obs-{i}", " ".join(rng.choices(WORDS, k=rng.randint(2, 7))) + rng.choice([".", ";", "!"]))
                      for i in range(rng.randint(1, 3)))
        episodes.append(Episode(f"E{number:03d}", rng.choice(["R1", "R2", "R3"]), rng.choice(["grasp", "place", "navigate"]),
                                rng.choice(["failed", "success"]), moment.astimezone(offset).isoformat(), lines))
    return episodes


def random_query(rng: random.Random) -> Query:
    before = None
    if rng.random() < 0.4:
        before = (datetime(2027, 1, 1, tzinfo=timezone.utc) + timedelta(minutes=rng.randrange(0, 600))).isoformat()
    return Query(text=" ".join(rng.choices(WORDS, k=rng.randint(0, 4))),
                 subject=rng.choice([None, "R1", "R2", "R3", "R9"]), action=rng.choice([None, "grasp", "place", "drill"]),
                 outcome=rng.choice([None, "failed", "success"]), before=before, latest=rng.random() < 0.4)


def golden_cases():
    """(memory number, query number, strategy, limit, episodes, query) in the order the golden file stores them."""
    rng = random.Random(42)
    for m in range(10):
        episodes = random_memory(rng, rng.randint(5, 60))
        queries = [random_query(rng) for _ in range(30)]
        for q, query in enumerate(queries):
            for strategy in ("bm25", "flat", "graph"):
                for limit in (1, 3, 10):
                    yield m, q, strategy, limit, episodes, query


class EngineTests(unittest.TestCase):
    def test_matches_the_original_python_engine(self):
        expected = json.loads(GOLDEN.read_text(encoding="utf-8"))
        memories: dict[int, Memory] = {}
        checked = 0
        for m, q, strategy, limit, episodes, query in golden_cases():
            memory = memories.setdefault(m, Memory(episodes))
            found = [e.id for e in memory.retrieve(query, strategy, limit)]
            self.assertEqual(found, expected[f"{m}/{q}/{strategy}/{limit}"], f"{m}/{q}/{strategy}/{limit} {query}")
            checked += 1
        self.assertEqual(checked, len(expected))

    def test_graph_and_flat_rank_identically(self):
        memory, cases = robot_fixture()
        for case in cases:
            query = Query(**case["query"])
            self.assertEqual(memory.retrieve(query, "graph", 10), memory.retrieve(query, "flat", 10))

    def test_engine_pieces_used_by_the_hybrid_strategy(self):
        memory, _ = robot_fixture()
        found = memory.core.candidates("R7", "grasp", "failed", None)
        self.assertEqual(sorted(found), ["E01", "E03", "E04"])
        scores = memory.core.scores("encoder timeout", found)
        self.assertGreater(scores[found.index("E01")], scores[found.index("E04")])
        self.assertEqual(memory.core.lexical("encoder timeout", found), [key == "E01" for key in found])
        self.assertEqual(len(memory.core), len(memory.episodes))

    def test_tokenizer(self):
        self.assertEqual(tokens("Gripper ENCODER-timeout, 4.2cm!"), ["gripper", "encoder", "timeout", "4", "2cm"])
        self.assertEqual(evidence_terms("the gripper and the cube"), {"gripper", "cube"})

    def test_errors(self):
        memory, _ = robot_fixture()
        with self.assertRaisesRegex(ValueError, "Limit"):
            memory.retrieve(Query(subject="R7"), limit=0)
        with self.assertRaisesRegex(ValueError, "Unknown strategy"):
            memory.retrieve(Query(subject="R7"), "nope")
        with self.assertRaisesRegex(ValueError, "embedder"):
            memory.retrieve(Query(text="x"), "hybrid")
        core = _memcore.Core()
        with self.assertRaisesRegex(ValueError, "at least one episode"):
            core.finalize()
        core.add("E1", "R1", "grasp", "failed", 0, "R1 grasp failed", "a b")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            core.add("E1", "R1", "grasp", "failed", 0, "R1 grasp failed", "a b")


if __name__ == "__main__":
    unittest.main()
