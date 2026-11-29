"""The C++ core must return exactly what the Python memory returns."""

import random
import unittest
from datetime import datetime, timedelta, timezone

from demo import robot_fixture
from memory import Episode, Memory, Observation, Query

try:
    import _memcore  # noqa: F401
    BUILT = True
except ImportError:
    BUILT = False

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


@unittest.skipUnless(BUILT, "C++ core not built (python setup.py build_ext --inplace)")
class CppCoreMatchesPython(unittest.TestCase):
    def compare(self, episodes, queries):
        python, cpp = Memory(episodes), Memory(episodes, backend="cpp")
        self.assertEqual(cpp.backend, "cpp")
        for query in queries:
            for strategy in ("bm25", "flat", "graph"):
                for limit in (1, 3, 10):
                    expected = [e.id for e in python.retrieve(query, strategy, limit)]
                    found = [e.id for e in cpp.retrieve(query, strategy, limit)]
                    self.assertEqual(found, expected, f"{strategy} limit={limit} {query}")

    def test_fixture_queries(self):
        memory, cases = robot_fixture()
        self.compare(list(memory.episodes.values()), [Query(**case["query"]) for case in cases])

    def test_random_memories_and_queries(self):
        rng = random.Random(42)
        for _ in range(20):
            self.compare(random_memory(rng, rng.randint(5, 60)), [random_query(rng) for _ in range(40)])

    def test_errors_and_hybrid_fallback(self):
        memory, _ = robot_fixture()
        cpp = Memory(list(memory.episodes.values()), backend="cpp")
        with self.assertRaisesRegex(ValueError, "Limit"):
            cpp.retrieve(Query(subject="R7"), limit=0)
        with self.assertRaisesRegex(ValueError, "Unknown strategy"):
            cpp.retrieve(Query(subject="R7"), "nope")
        with self.assertRaisesRegex(ValueError, "embedder"):
            cpp.retrieve(Query(text="x"), "hybrid")   # hybrid stays in Python and still checks its inputs
        self.assertEqual(Memory(list(memory.episodes.values()), backend="auto").backend, "cpp")


class BackendChoice(unittest.TestCase):
    def test_python_backend_needs_no_compiled_module(self):
        memory, _ = robot_fixture()
        self.assertEqual(Memory(list(memory.episodes.values())).backend, "python")
        with self.assertRaisesRegex(ValueError, "backend"):
            Memory(list(memory.episodes.values()), backend="rust")


if __name__ == "__main__":
    unittest.main()
