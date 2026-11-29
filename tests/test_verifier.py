import unittest

from tmem import verifier
from experiments.verifier_benchmark import load_pairs, select, selection_sets


class FakeLLM:
    def __init__(self, reply, logprobs=()):
        self.reply = reply
        self.last_logprobs = list(logprobs)

    def json(self, system, user, schema, max_tokens=512, logprobs=False):
        return self.reply


def token(text, top=()):
    return {"token": text, "logprob": 0.0, "top_logprobs": [{"token": t, "logprob": lp} for t, lp in top]}


LINES = [("V1/obs-1", "The arm moved."), ("V1/obs-2", "A jaw encoder stopped reporting.")]


class VerifierTests(unittest.TestCase):
    def test_probability_is_read_at_the_verdict_token(self):
        tokens = [token('{"question_event": "the word true here", "record_event": "x", "same_event":'),
                  token(" false", [(" false", -0.2231), (" true", -1.6094)]), token("}")]
        probability = verifier.verdict_probability(tokens, "same_event")
        self.assertAlmostEqual(probability, 0.2 / (0.2 + 0.8), places=3)

    def test_compare_uses_probability_and_cites_lines(self):
        llm = FakeLLM({"question_event": "a", "record_event": "b", "same_event": True, "sources": ["V1/obs-2"]},
                      [token('{"same_event":'), token(" true", [(" true", -0.105), (" false", -2.303)])])
        verdict = verifier.compare(llm, "q", "Episode V1", LINES)
        self.assertTrue(verdict.supported)
        self.assertEqual(verdict.sources, ["V1/obs-2"])
        self.assertAlmostEqual(verdict.score, 0.9, places=2)

    def test_claims_rules(self):
        items = [{"claim": "encoder timeout", "line": "V1/obs-2"}, {"claim": "battery low", "line": "none"}]
        self.assertTrue(verifier.aggregate_claims(items, [s for s, _ in LINES], "any").supported)
        self.assertFalse(verifier.aggregate_claims(items, [s for s, _ in LINES], "all").supported)
        self.assertFalse(verifier.aggregate_claims([{"claim": "x", "line": "none"}], ["V1/obs-1"], "any").supported)

    def test_glossary_only_defines_terms_in_the_record(self):
        notes = verifier.glossary_notes(LINES)
        self.assertIn("encoder", notes)
        self.assertNotIn("lidar", notes)

    def test_selection_sets_and_policies(self):
        pairs = load_pairs("dev")
        sets = selection_sets(pairs)
        self.assertEqual(len(sets), 72)
        self.assertTrue(all(len(candidates) == 3 for _, candidates, _ in sets))
        _, candidates, target = sets[0]
        results = {c["record"]["id"]: {"supported": False, "score": 0.1} for c in candidates}
        results[target] = {"supported": True, "score": 0.8}
        self.assertEqual(select(results, candidates, "best", 0.5), target)
        self.assertIsNone(select(results, candidates, "best", 0.9))
        self.assertEqual(select(results, candidates, "first", 0.5), target)


if __name__ == "__main__":
    unittest.main()
