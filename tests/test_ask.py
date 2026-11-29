import re
import unittest

from tmem.ask import ANSWER_SYSTEM, PARSE_SYSTEM, VERIFY_SYSTEM, ask, to_query
from experiments.fixture_benchmark import robot_fixture
from tests.test_memory import ConceptEmbedder
from tmem.verifier import COMPARE_SYSTEM


class ScriptedLLM:
    """Plays back fixed replies; records which steps were called."""

    def __init__(self, parsed=None, supported=(), answer=("Recorded.", None)):
        self.parsed = parsed
        self.supported = set(supported)
        self.answer = answer
        self.steps = []

    last_logprobs = []

    def json(self, system, user, schema, max_tokens=512, logprobs=False):
        if system == PARSE_SYSTEM:
            self.steps.append("parse")
            return self.parsed
        episode = re.search(r"Episode (\S+):", user).group(1)
        sources = schema["properties"][("citations" if system == ANSWER_SYSTEM else "sources")]["items"]["enum"]
        if system == VERIFY_SYSTEM:
            self.steps.append(f"verify {episode}")
            ok = episode in self.supported
            return {"supported": ok, "sources": sources[-1:] if ok else []}
        if system == COMPARE_SYSTEM:  # the compare / few-shot verifiers
            self.steps.append(f"verify {episode}")
            ok = episode in self.supported
            return {"question_event": "q", "record_event": "r", "same_event": ok, "sources": sources[-1:] if ok else []}
        assert system == ANSWER_SYSTEM
        self.steps.append(f"answer {episode}")
        text, citations = self.answer
        return {"answer": text, "citations": sources[:1] if citations is None else citations}


NOW = "2027-01-10T12:00:00Z"


def fields(**values):
    base = {"subject": None, "action": None, "outcome": None, "before": None, "text": ""}
    return {**base, **values}


class AskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.memory, _ = robot_fixture()

    def test_unknown_robot_abstains_without_retrieval(self):
        llm = ScriptedLLM(fields(subject="UNKNOWN", action="grasp", outcome="failed", text="encoder timeout"))
        result = ask(llm, self.memory, "Why did R2 fail?", NOW)
        self.assertEqual(result.status, "unknown_entity")
        self.assertEqual(llm.steps, ["parse"])

    def test_verifier_skips_a_distractor_and_takes_the_next_candidate(self):
        # "fingers" makes E04 a lexical match; the dense gate admits E03 ("squeezed" ~ "slipped").
        # The verifier rejects E04 and accepts E03.
        llm = ScriptedLLM(fields(subject="R7", action="grasp", outcome="failed", text="squeezed out of the fingers"),
                          supported={"E03"})
        memory, _ = robot_fixture(ConceptEmbedder())
        query = to_query(llm.parsed)
        self.assertEqual(memory.retrieve(query, "graph")[0].id, "E04")  # lexical-only picks the distractor
        self.assertEqual({e.id for e in memory.retrieve(query, "hybrid")}, {"E03", "E04"})
        result = ask(llm, memory, "q", NOW)
        self.assertEqual((result.status, result.episode), ("answered", "E03"))
        self.assertEqual(llm.steps[-1], "answer E03")

        llm = ScriptedLLM(llm.parsed, supported={"E03"})
        result = ask(llm, memory, "q", NOW, strategy="graph")  # E03 never becomes a candidate
        self.assertEqual((result.status, result.rejected), ("abstained", ["E04"]))

    def test_verifier_rejecting_every_candidate_abstains(self):
        llm = ScriptedLLM(fields(subject="R7", action="grasp", outcome="failed", text="robot battery shut down"))
        result = ask(llm, self.memory, "q", NOW, strategy="graph")
        self.assertEqual(result.status, "abstained")
        self.assertEqual(result.candidates, ["E03"])
        self.assertNotIn("answer E03", llm.steps)

    def test_answer_without_valid_citations_becomes_an_abstention(self):
        llm = ScriptedLLM(fields(subject="R7", action="navigate", outcome="failed", text="lidar stalled"),
                          supported={"E07"}, answer=("Made up.", []))
        result = ask(llm, self.memory, "q", NOW, strategy="graph")
        self.assertEqual((result.status, result.episode), ("abstained", None))

    def test_structured_questions_skip_the_verifier(self):
        llm = ScriptedLLM(fields(subject="R7", action="grasp", outcome="failed", before="2027-01-10T09:35:00Z"))
        result = ask(llm, self.memory, "q", NOW, strategy="graph")
        self.assertEqual(result.episode, "E03")
        self.assertEqual(llm.steps, ["parse", "answer E03"])

    def test_best_policy_takes_the_most_confident_candidate_above_threshold(self):
        from tmem import ask as ask_module
        from tmem.verifier import Verdict

        scores = {"E04": 0.62, "E03": 0.91, "E01": 0.10}
        original = ask_module.verify
        ask_module.verify = lambda llm, memory, question, key, design="baseline": Verdict(
            scores[key] >= 0.5, scores.get(key, 0.0), [memory.evidence[key][-1]])
        try:
            parsed = fields(subject="R7", action="grasp", outcome="failed", text="squeezed out of the fingers")
            memory, _ = robot_fixture(ConceptEmbedder())
            llm = ScriptedLLM(parsed)
            result = ask(llm, memory, "q", NOW, policy="best", threshold=0.5, write_answer=False, dense_threshold=0.0)
            self.assertEqual(result.episode, "E03")
            result = ask(llm, memory, "q", NOW, policy="best", threshold=0.95, write_answer=False, dense_threshold=0.0)
            self.assertEqual(result.status, "abstained")
        finally:
            ask_module.verify = original

    def test_parsed_fields_become_a_query(self):
        self.assertTrue(to_query(fields(subject="R7")).latest)
        self.assertFalse(to_query(fields(subject="R7", text="slipped")).latest)
        self.assertTrue(to_query(fields(subject="R7", text="most recent")).latest)
        llm = ScriptedLLM(fields(subject="R7", before="2027-01-10T09:35:00"))  # no UTC offset
        self.assertEqual(ask(llm, self.memory, "q", NOW).status, "parse_error")


if __name__ == "__main__":
    unittest.main()
