import tempfile
import unittest
from pathlib import Path

from experiments.fixture_benchmark import evaluate, robot_fixture
from tmem.bms import import_bms
from tmem.memory import Episode, Memory, Observation, Query


class ConceptEmbedder:
    """Deterministic stand-in for a sentence model: synonyms share one axis."""

    concepts = (("stalled", "froze"), ("slipped", "squeezed"), ("encoder", "sensor"))

    def vector(self, text):
        words = text.lower().split()
        raw = [float(any(word.startswith(stem) for word in words for stem in group)) for group in self.concepts]
        norm = sum(value * value for value in raw) ** 0.5 or 1.0
        return [value / norm for value in raw]

    def documents(self, texts):
        return [self.vector(text) for text in texts]

    def query(self, text):
        return self.vector(text)


class TemporalMemoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.memory, cls.cases = robot_fixture()

    def case(self, case_id):
        return next(case for case in self.cases if case["id"] == case_id)

    def test_similar_symptoms_stay_with_correct_robot(self):
        query = Query(**self.case("Q01")["query"])
        self.assertEqual(self.memory.retrieve(query, "bm25")[0].id, "E05")
        self.assertEqual(self.memory.retrieve(query)[0].id, "E01")
        self.assertTrue(all(item.subject == "R7" for item in self.memory.retrieve(query)))

    def test_timezone_offsets_and_exclusive_cutoff(self):
        query = Query(**self.case("Q14")["query"])
        self.assertEqual(self.memory.retrieve(query)[0].id, "E11")
        with self.assertRaises(ValueError):
            self.memory.retrieve(Query(subject="R9", before="2027-01-10T11:00:00"))

    def test_absence_and_unsupported_wording_abstain(self):
        for case_id in ("Q17", "Q19", "Q20", "Q22"):
            with self.subTest(case=case_id):
                query = Query(**self.case(case_id)["query"])
                self.assertEqual(self.memory.retrieve(query), [])
                self.assertEqual(self.memory.explain(None)["status"], "insufficient_evidence")

    def test_evidence_resolves_to_the_ranked_episode(self):
        returned = self.memory.explain(self.memory.episodes["E01"])
        self.assertEqual([item["source"] for item in returned["evidence"]], ["E01/obs-1", "E01/obs-2", "E01/obs-3"])
        self.assertIn("encoder timeout", returned["evidence"][1]["text"])

    def test_graph_and_flat_controls_rank_identically(self):
        runs, _ = evaluate(self.memory, self.cases)
        for case in runs:
            with self.subTest(case=case["id"]):
                self.assertEqual(case["runs"]["graph"], case["runs"]["flat"])

    def test_hybrid_recovers_a_paraphrase_the_lexical_gate_rejects(self):
        memory, _ = robot_fixture(ConceptEmbedder())
        query = Query(text="range sensor froze", subject="R7", action="navigate", outcome="failed")
        self.assertEqual(memory.retrieve(query, "graph"), [])
        self.assertEqual([item.id for item in memory.retrieve(query, "hybrid")], ["E07"])
        self.assertEqual(memory.retrieve(query, "hybrid", dense_threshold=1.01), [])

    def test_hybrid_keeps_identity_time_and_missing_evidence_rules(self):
        memory, cases = robot_fixture(ConceptEmbedder())
        for case in cases:
            if case["group"] in ("Identity", "Time and outcome", "Missing evidence"):
                with self.subTest(case=case["id"]):
                    query = Query(**case["query"])
                    expected = [item.id for item in memory.retrieve(query, "graph")][:1]
                    self.assertEqual([item.id for item in memory.retrieve(query, "hybrid")][:1], expected)

    def test_explanation_names_the_matching_evidence_line(self):
        query = Query(**self.case("Q06")["query"])
        answer = self.memory.explain(self.memory.retrieve(query)[0], query)
        self.assertEqual(answer["closest_evidence"], "E07/obs-2")
        self.assertIn("stalled", answer["evidence"][1]["matched_terms"])

        memory, _ = robot_fixture(ConceptEmbedder())
        query = Query(text="range sensor froze", subject="R7", action="navigate", outcome="failed")
        answer = memory.explain(memory.retrieve(query, "hybrid")[0], query, "hybrid")
        self.assertEqual(answer["closest_evidence"], "E07/obs-2")
        self.assertEqual([item["matched_terms"] for item in answer["evidence"]], [[], []])
        self.assertGreater(answer["evidence"][1]["similarity"], answer["evidence"][0]["similarity"])

    def test_hybrid_requires_an_embedder(self):
        with self.assertRaisesRegex(ValueError, "embedder"):
            self.memory.retrieve(Query(text="encoder timeout", subject="R7"), "hybrid")

    def test_duplicate_source_ids_are_refused(self):
        event = Observation("source-1", "Recorded event")
        timestamp = "2027-01-01T10:00:00Z"
        left = Episode("E01", "R1", "grasp", "failed", timestamp, (event,))
        right = Episode("E02", "R2", "grasp", "failed", timestamp, (event,))
        with self.assertRaisesRegex(ValueError, "Duplicate observation"):
            Memory([left, right])

    def test_bms_import_preserves_csv_row_and_clock_order(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.csv"
            path.write_text(
                "timestamp,module_id,cell_temperature_c,diagnostic_flag\n"
                "2026-01-01T10:20:00,Module_B,32.5,true\n"
                "2026-01-01T10:15:00,Module_A,45.5,true\n"
                "2026-01-01T10:00:00,Module_A,33.0,false\n",
                encoding="utf-8",
            )
            memory = import_bms(path)
            query = Query(subject="Module_A", action="telemetry", outcome="flagged", latest=True)
            episode = memory.retrieve(query)[0]
            self.assertEqual(episode.id, "row-0002")
            self.assertEqual(episode.timestamp, "2026-01-01T10:15:00+00:00")
            self.assertEqual(memory.explain(episode)["evidence"][0]["source"], "sample.csv/data-row-0002")

    def test_bms_import_keeps_every_recorded_column(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "distributed.csv"
            path.write_text(
                "timestamp,module_id,cell_voltage_v,module_power_kw,converter_command_pct,diagnostic_flag\n"
                "2025-05-16 08:00:00,Module_A,3.694,1.159,11.08,False\n",
                encoding="utf-8",
            )
            text = import_bms(path).observations["distributed.csv/data-row-0001"].text
            self.assertEqual(
                text,
                "cell_voltage_v = 3.694 V; module_power_kw = 1.159 kW; converter_command_pct = 11.08 %; diagnostic_flag = False",
            )
