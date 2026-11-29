import tempfile
# Limit values here are made up; no datasheet values are used in this public test.
import unittest
from pathlib import Path

from bms_knowledge import check, consolidate_readings
from demo import import_bms
from semantic import Entity, Fact, SemanticMemory


class SemanticMemoryTests(unittest.TestCase):
    def setUp(self):
        self.semantic = SemanticMemory([
            Entity("gripper", "component", "gripper", ["fingers", "hand"], "two-finger gripper"),
            Entity("cubeA", "object", "cubeA", ["cube A"], "cube to stack"),
        ])

    def test_every_fact_needs_provenance(self):
        with self.assertRaisesRegex(ValueError, "provenance"):
            self.semantic.add_fact(Fact("F1", "gripper", "defined_as", "x"))
        self.semantic.add_fact(Fact("F2", "gripper", "limit_max", 8, "cm", "Opens to 8 cm.", document="manual.pdf", page=3))
        self.semantic.add_fact(Fact("F3", "StackCube/lift_speed", "normal_range", [18, 22], "cm/s", "Usually 18-22 cm/s.",
                                    episodes=["run-1/p3", "run-2/p3"], support=2))
        self.assertIn("manual.pdf, p. 3", self.semantic.cite(self.semantic.facts["F2"]))
        self.assertIn("consolidated from 2 past episodes", self.semantic.cite(self.semantic.facts["F3"]))

    def test_aliases_resolve_and_mentions_match_whole_words(self):
        self.assertEqual(self.semantic.resolve("Cube A").id, "cubeA")
        found = [e.id for e in self.semantic.mentions("The fingers closed on cube A.")]
        self.assertEqual(sorted(found), ["cubeA", "gripper"])
        self.assertEqual(self.semantic.mentions("handle"), [])   # no partial-word match on "hand"

    def test_save_and_load_round_trip(self):
        self.semantic.add_fact(Fact("F2", "gripper", "limit_max", 8, "cm", "Opens to 8 cm.", document="manual.pdf", page=3))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "k.json"
            self.semantic.save(path)
            loaded = SemanticMemory.load(path)
        self.assertEqual(loaded.facts["F2"].page, 3)
        self.assertEqual(loaded.entities["gripper"].aliases, ["fingers", "hand"])

    def test_datasheet_limits_and_experience_ranges(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "log.csv"
            rows = [f"2026-01-01T10:{m:02d}:00,Module_A,{3.8 - m * 0.001:.3f},{-15 - m * 0.1:.1f},{28 + m * 0.05:.2f},false"
                    for m in range(0, 50)]
            rows.append("2026-01-01T10:59:00,Module_A,3.40,-34.0,39.0,true")
            path.write_text("timestamp,module_id,cell_voltage_v,module_current_a,cell_temperature_c,diagnostic_flag\n"
                            + "\n".join(rows) + "\n", encoding="utf-8")
            memory = import_bms(path)
        semantic = SemanticMemory()
        semantic.add_fact(Fact("D:over_temperature", "cell_temperature_c", "limit_max", 60.0, "°C", "Trips at 60 °C.",
                               document="datasheet.pdf", page=8))
        semantic.add_fact(Fact("D:short_circuit", "module_current_a", "limit_abs", 200.0, "A", "Trips at 200 A.",
                               document="datasheet.pdf", page=8))
        consolidate_readings(semantic, memory)
        verdicts = check(semantic, {"cell_temperature_c": 39.0, "module_current_a": -34.0})
        self.assertEqual(len(verdicts), 2)                 # experience ranges are not treated as datasheet limits
        self.assertFalse(any(bad for _, _, bad in verdicts))
        self.assertTrue(check(semantic, {"cell_temperature_c": 61.0})[0][2])
        low, high = semantic.facts["E:cell_temperature_c"].value
        self.assertLess(high, 39.0)                        # the flagged reading lies outside the learned range
        self.assertEqual(semantic.facts["E:cell_temperature_c"].support, 50)


if __name__ == "__main__":
    unittest.main()
