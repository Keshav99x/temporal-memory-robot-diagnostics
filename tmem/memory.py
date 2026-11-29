"""Episodic memory: timestamped episodes, constrained retrieval and cited evidence.

Retrieval runs in the compiled C++ engine (cpp/memcore.cpp, built into
tmem/_memcore by `python setup.py build_ext --inplace`): per-robot time chains,
identity and time filters, the evidence gate and BM25 ranking. The hybrid
strategy adds sentence-embedding similarity in Python on top of the engine's
candidates, scores and word-overlap checks.

Strategies
  graph   follow the robot's time chain, apply filters and the evidence gate, rank by BM25 (or by time for "latest")
  flat    the same filters as a row scan (a control: it must rank exactly like graph)
  bm25    plain text search over everything (a baseline)
  hybrid  graph, plus episodes whose observations are semantically close to the query; BM25 and dense ranks fused
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable, Protocol

try:
    from tmem import _memcore
except ImportError as error:  # pragma: no cover - only when the extension is not built
    raise ImportError("The C++ memory engine is not built. From the project root run:\n"
                      "    pip install pybind11\n    python setup.py build_ext --inplace") from error

# Minimum cosine similarity between the query and one observation for the hybrid
# method to accept an episode that shares no content word with the query. Chosen
# on the synthetic fixture; results/BENCHMARK.md reports a sweep instead of one tuned value.
DENSE_THRESHOLD = 0.60
RRF_K = 60
STRATEGIES = ("graph", "flat", "bm25", "hybrid")
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


class Embedder(Protocol):
    def documents(self, texts: list[str]) -> list[list[float]]: ...
    def query(self, text: str) -> list[float]: ...


def utc(value: str) -> datetime:
    timestamp = datetime.fromisoformat(value)
    if timestamp.utcoffset() is None:
        raise ValueError(f"Expected a timezone-aware timestamp: {value}")
    return timestamp.astimezone(timezone.utc)


def microseconds(moment: datetime) -> int:
    """Exact integer microseconds since the Unix epoch, as the engine stores time."""
    delta = moment - EPOCH
    return (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds


def tokens(text: str) -> list[str]:
    """Lowercase ASCII word tokens (the engine's tokenizer)."""
    return _memcore.tokens(text)


def evidence_terms(text: str) -> set[str]:
    """Content words of a text: tokens without stopwords."""
    return set(_memcore.evidence_terms(text))


@dataclass(frozen=True)
class Observation:
    source: str
    text: str


@dataclass(frozen=True)
class Episode:
    id: str
    subject: str
    action: str
    outcome: str
    timestamp: str
    observations: tuple[Observation, ...]

    @property
    def text(self) -> str:
        return " ".join(item.text for item in self.observations)


@dataclass(frozen=True)
class Query:
    text: str = ""
    subject: str | None = None
    action: str | None = None
    outcome: str | None = None
    before: str | None = None
    latest: bool = False

    @property
    def search_text(self) -> str:
        # The text baseline sees the same query values, but as words in the query.
        return " ".join(filter(None, (self.text, self.subject, self.action, self.outcome, self.before)))


class Memory:
    def __init__(self, episodes: Iterable[Episode], embedder: Embedder | None = None):
        self.episodes: dict[str, Episode] = {}
        self.times: dict[str, datetime] = {}
        self.observations: dict[str, Observation] = {}
        self.evidence: dict[str, tuple[str, ...]] = {}
        records = []
        for episode in episodes:
            if episode.id in self.episodes or not episode.observations:
                raise ValueError(f"Duplicate or empty episode: {episode.id}")
            self.episodes[episode.id] = episode
            moment = self.times[episode.id] = utc(episode.timestamp)
            for observation in episode.observations:
                if observation.source in self.observations:
                    raise ValueError(f"Duplicate observation source: {observation.source}")
                self.observations[observation.source] = observation
            self.evidence[episode.id] = tuple(item.source for item in episode.observations)
            records.append((episode.id, episode.subject, episode.action, episode.outcome, microseconds(moment),
                            f"{episode.subject} {episode.action} {episode.outcome} {episode.timestamp}", episode.text))
        if not self.episodes:
            raise ValueError("The memory requires at least one episode.")
        self.core = _memcore.Core()
        self.core.add_many(records)
        self.core.finalize()
        self.subjects: list[str] = sorted({episode.subject for episode in self.episodes.values()})

        # Dense vectors are stored per observation, so a semantic match points at
        # the specific evidence line rather than at a whole episode.
        self.embedder = embedder
        self.vectors: dict[str, list[float]] = {}
        if embedder is not None:
            sources = list(self.observations)
            self.vectors = dict(zip(sources, embedder.documents([self.observations[s].text for s in sources])))

    def observation_similarity(self, query_text: str, sources: Iterable[str]) -> dict[str, float]:
        """Cosine similarity between the query and each observation."""
        if self.embedder is None:
            raise ValueError("The hybrid strategy needs a Memory built with an embedder.")
        target = self.embedder.query(query_text)
        return {source: sum(a * b for a, b in zip(target, self.vectors[source])) for source in sources}

    def similarity(self, query_text: str, keys: Iterable[str]) -> dict[str, float]:
        """Highest cosine similarity between the query and any observation of each episode."""
        keys = list(keys)
        per_source = self.observation_similarity(query_text, (source for key in keys for source in self.evidence[key]))
        return {key: max(per_source[source] for source in self.evidence[key]) for key in keys}

    def retrieve(self, query: Query, strategy: str = "graph", limit: int = 3,
                 dense_threshold: float = DENSE_THRESHOLD) -> list[Episode]:
        if limit < 1:
            raise ValueError("Limit must be positive.")
        if strategy not in STRATEGIES:
            raise ValueError(f"Unknown strategy: {strategy}")
        if strategy == "hybrid" and self.embedder is None:
            raise ValueError("The hybrid strategy needs a Memory built with an embedder.")
        before = microseconds(utc(query.before)) if query.before else None
        if strategy != "hybrid":
            found = self.core.retrieve(strategy, query.text, query.search_text, query.subject, query.action,
                                       query.outcome, before, query.latest, limit)
            return [self.episodes[key] for key in found]

        candidates = self.core.candidates(query.subject, query.action, query.outcome, before)
        scores = dict(zip(candidates, self.core.scores(query.search_text, candidates)))
        dense: dict[str, float] = {}
        if evidence_terms(query.text):
            # Evidence gate: a shared content word with an observation, or a semantically close observation.
            lexical = dict(zip(candidates, self.core.lexical(query.text, candidates)))
            dense = self.similarity(query.text, candidates)
            candidates = [key for key in candidates if lexical[key] or dense[key] >= dense_threshold]
        if query.latest:
            candidates.sort(key=lambda key: (self.times[key], scores[key], key), reverse=True)
        elif dense:
            # Reciprocal-rank fusion of the lexical and the dense ranking.
            fused: dict[str, float] = defaultdict(float)
            for signal in (scores, dense):
                order = sorted(candidates, key=lambda key: (signal[key], self.times[key], key), reverse=True)
                for position, key in enumerate(order, start=1):
                    fused[key] += 1 / (RRF_K + position)
            candidates.sort(key=lambda key: (fused[key], dense[key], key), reverse=True)
        else:
            candidates = sorted((key for key in candidates if scores[key] > 0),
                                key=lambda key: (scores[key], self.times[key], key), reverse=True)
        return [self.episodes[key] for key in candidates[:limit]]

    def explain(self, episode: Episode | None, query: Query | None = None, strategy: str = "graph") -> dict:
        """Render the episode's verbatim observations.

        With a text query, each observation also lists the query words it
        contains and, for the hybrid strategy, its cosine similarity to the query.
        `closest_evidence` names the observation that matched the query best.
        """
        if episode is None:
            return {"status": "insufficient_evidence", "text": "No episode meets the retrieval criteria and supplies matching evidence."}
        sources = self.evidence[episode.id]
        evidence = [{"source": source, "text": self.observations[source].text} for source in sources]
        result = {"status": "record_found", "episode": episode.id, "subject": episode.subject,
                  "timestamp": episode.timestamp, "action": episode.action, "outcome": episode.outcome, "evidence": evidence}
        terms = evidence_terms(query.text) if query else set()
        if terms:
            dense = self.observation_similarity(query.text, sources) if strategy == "hybrid" else {}
            for item in evidence:
                item["matched_terms"] = sorted(terms.intersection(evidence_terms(item["text"])))
                if dense:
                    item["similarity"] = round(dense[item["source"]], 3)
            best = max(evidence, key=lambda item: (item.get("similarity", 0.0), len(item["matched_terms"])))
            if best.get("similarity") or best["matched_terms"]:
                result["closest_evidence"] = best["source"]
        result["interpretation"] = "These are recorded observations. A causal conclusion would require additional evidence."
        return result
