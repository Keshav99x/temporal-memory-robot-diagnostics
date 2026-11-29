"""Side test: can a cross-encoder decide whether a robot's log supports a query?

For each sparse-wording, paraphrase and unrecorded-symptom case, the script
scores the query against every observation of every episode that passes the
identity, action and outcome filters, using BAAI/bge-reranker-base. It prints
the best score against the true target (answerable cases) or against the
best-scoring episode (unrecorded symptoms). If the two ranges overlap, no
single score threshold can separate "supported" from "not recorded".

Requires sentence-transformers and the reranker weights (downloaded on first run).
"""

from __future__ import annotations

from sentence_transformers import CrossEncoder

from experiments.fixture_benchmark import robot_fixture

GROUPS = ("Sparse wording", "Paraphrase", "Unrecorded symptom")


def main() -> None:
    memory, cases = robot_fixture()
    model = CrossEncoder("BAAI/bge-reranker-base", device="cpu")
    supported, unsupported = [], []
    print("| Case | Group | Episode | Best observation score |")
    print("| --- | --- | --- | ---: |")
    for case in cases:
        if case["group"] not in GROUPS:
            continue
        query = case["query"]
        keys = [
            key for key, episode in memory.episodes.items()
            if episode.subject == query["subject"] and episode.action == query["action"] and episode.outcome == query["outcome"]
        ]
        scores = {
            key: max(float(score) for score in model.predict(
                [(query["text"], memory.observations[source].text) for source in memory.evidence[key]]
            ))
            for key in keys
        }
        if case["expected"]:
            key = case["expected"][0]
            supported.append(scores[key])
        else:
            key = max(scores, key=scores.get)
            unsupported.append(scores[key])
        print(f"| {case['id']} | {case['group']} | {key} | {scores[key]:.3f} |")
    print()
    print(f"Supported (true target): {min(supported):.3f} to {max(supported):.3f}")
    print(f"Not recorded (best episode): {min(unsupported):.3f} to {max(unsupported):.3f}")


if __name__ == "__main__":
    main()
