"""Offline retrieval and evidence rendering for timestamped episodes."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Iterable, Protocol

# Minimum cosine similarity between the query and one observation for the hybrid
# method to accept an episode that shares no content word with the query. Chosen
# on the synthetic fixture; BENCHMARK.md reports a sweep instead of one tuned value.
DENSE_THRESHOLD = 0.60
RRF_K = 60


class Embedder(Protocol):
    def documents(self, texts: list[str]) -> list[list[float]]: ...
    def query(self, text: str) -> list[float]: ...


def utc(value: str) -> datetime:
    timestamp = datetime.fromisoformat(value)
    if timestamp.utcoffset() is None:
        raise ValueError(f"Expected a timezone-aware timestamp: {value}")
    return timestamp.astimezone(timezone.utc)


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


def tokens(value: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", value.lower())


def evidence_terms(value: str) -> set[str]:
    return set(tokens(value)) - {
        "a", "an", "and", "at", "by", "did", "for", "from", "in", "is", "it", "of", "on",
        "or", "the", "to", "was", "were", "what", "when", "which", "with", "why",
    }


class BM25:
    def __init__(self, documents: dict[str, str]):
        self.counts = {key: Counter(tokens(value)) for key, value in documents.items()}
        self.lengths = {key: sum(counts.values()) for key, counts in self.counts.items()}
        self.average_length = sum(self.lengths.values()) / len(documents)
        document_frequency = Counter(word for counts in self.counts.values() for word in counts)
        self.idf = {
            word: math.log1p((len(documents) - count + 0.5) / (count + 0.5))
            for word, count in document_frequency.items()
        }

    def scores(self, query: str, keys: Iterable[str]) -> dict[str, float]:
        terms = set(tokens(query))
        scores = {}
        k1, b = 1.2, 0.75
        for key in keys:
            normalizer = k1 * (1 - b + b * self.lengths[key] / self.average_length)
            score = 0.0
            for word in sorted(terms.intersection(self.counts[key])):
                count = self.counts[key][word]
                score += self.idf[word] * count * (k1 + 1) / (count + normalizer)
            scores[key] = score
        return scores


EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def microseconds(moment: datetime) -> int:
    """Exact integer microseconds since the Unix epoch (what the C++ core stores)."""
    return (moment - EPOCH) // timedelta(microseconds=1)


class Memory:
    """Episodic memory.

    backend "python" (default) uses only the standard library. backend "cpp"
    uses the compiled C++ core (`_memcore`, see cpp/memcore.cpp and setup.py)
    for the graph, flat and bm25 strategies, with identical results; the hybrid
    strategy always runs in Python. backend "auto" uses the C++ core when it is
    built and Python otherwise.
    """

    def __init__(self, episodes: Iterable[Episode], embedder: Embedder | None = None, backend: str = "python"):
        self.episodes: dict[str, Episode] = {}
        self.times: dict[str, datetime] = {}
        self.by_subject: dict[str, list[str]] = defaultdict(list)
        self.observations: dict[str, Observation] = {}
        for episode in episodes:
            if episode.id in self.episodes or not episode.observations:
                raise ValueError(f"Duplicate or empty episode: {episode.id}")
            self.episodes[episode.id] = episode
            self.times[episode.id] = utc(episode.timestamp)
            self.by_subject[episode.subject].append(episode.id)
            for observation in episode.observations:
                if observation.source in self.observations:
                    raise ValueError(f"Duplicate observation source: {observation.source}")
                self.observations[observation.source] = observation
        if not self.episodes:
            raise ValueError("The memory requires at least one episode.")

        # Adjacencies: subject → most recent episode → previous episode, and
        # episode → observations. The chain stays within the same subject.
        self.head: dict[str, str] = {}
        self.previous: dict[str, str] = {}
        self.evidence = {}
        for subject, ids in self.by_subject.items():
            ids.sort(key=lambda key: (self.times[key], key), reverse=True)
            self.head[subject] = ids[0]
            self.previous.update(zip(ids, ids[1:]))
        for key, episode in self.episodes.items():
            self.evidence[key] = tuple(item.source for item in episode.observations)

        self._index: BM25 | None = None
        self.core = None
        if backend not in ("python", "cpp", "auto"):
            raise ValueError(f"Unknown backend: {backend}")
        if backend in ("cpp", "auto"):
            try:
                import _memcore
            except ImportError:
                if backend == "cpp":
                    raise ImportError("The C++ core is not built: run `python setup.py build_ext --inplace`.") from None
            else:
                self.core = _memcore.Core()
                for key, episode in self.episodes.items():
                    self.core.add(key, episode.subject, episode.action, episode.outcome,
                                  microseconds(self.times[key]), self._index_text(episode), episode.text)
                self.core.finalize()
        self.backend = "cpp" if self.core is not None else "python"

        # Dense vectors are stored per observation, so a semantic match points at
        # the specific evidence line rather than at a whole episode.
        self.embedder = embedder
        self.vectors: dict[str, list[float]] = {}
        if embedder is not None:
            sources = list(self.observations)
            vectors = embedder.documents([self.observations[source].text for source in sources])
            self.vectors = dict(zip(sources, vectors))

    @staticmethod
    def _index_text(episode: Episode) -> str:
        return f"{episode.subject} {episode.action} {episode.outcome} {episode.timestamp} {episode.text}"

    @property
    def index(self) -> BM25:
        """The Python BM25 index, built on first use (the C++ backend has its own)."""
        if self._index is None:
            self._index = BM25({key: self._index_text(episode) for key, episode in self.episodes.items()})
        return self._index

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

    def history(self, subject: str | None) -> Iterable[str]:
        subjects = (subject,) if subject is not None else sorted(self.head)
        for name in subjects:
            key = self.head.get(name)
            while key is not None:
                yield key
                key = self.previous.get(key)

    def retrieve(
        self, query: Query, strategy: str = "graph", limit: int = 3, dense_threshold: float = DENSE_THRESHOLD,
    ) -> list[Episode]:
        if limit < 1:
            raise ValueError("Limit must be positive.")
        cutoff = utc(query.before) if query.before else None
        if strategy not in ("bm25", "flat", "graph", "hybrid"):
            raise ValueError(f"Unknown strategy: {strategy}")
        if strategy == "hybrid" and self.embedder is None:
            raise ValueError("The hybrid strategy needs a Memory built with an embedder.")
        if self.core is not None and strategy != "hybrid":
            found = self.core.retrieve(strategy, query.text, query.search_text, query.subject, query.action, query.outcome,
                                       microseconds(cutoff) if cutoff else None, query.latest, limit)
            return [self.episodes[key] for key in found]
        if strategy == "bm25":
            candidates = list(self.episodes)
        else:
            # The flat control enforces the same constraints with a row scan.
            keys = self.episodes if strategy == "flat" else self.history(query.subject)
            candidates = [
                key for key in keys
                if (query.subject is None or query.subject == self.episodes[key].subject)
                and (query.action is None or query.action == self.episodes[key].action)
                and (query.outcome is None or query.outcome == self.episodes[key].outcome)
                and (cutoff is None or self.times[key] < cutoff)
            ]

        scores = self.index.scores(query.search_text, candidates)
        dense: dict[str, float] = {}
        terms = evidence_terms(query.text)
        if strategy != "bm25" and terms:
            # Evidence gate: an episode is eligible only if one of its observations
            # shares a content word with the query, or (hybrid only) is
            # semantically close enough to it.
            lexical = {key for key in candidates if terms.intersection(evidence_terms(self.episodes[key].text))}
            if strategy == "hybrid":
                dense = self.similarity(query.text, candidates)
                candidates = [key for key in candidates if key in lexical or dense[key] >= dense_threshold]
            else:
                candidates = [key for key in candidates if key in lexical]

        ranked = list(candidates)
        if query.latest and strategy != "bm25":
            ranked.sort(key=lambda key: (self.times[key], scores[key], key), reverse=True)
        elif dense:
            # Reciprocal-rank fusion of the lexical and the dense ranking.
            fused = defaultdict(float)
            for signal in (scores, dense):
                order = sorted(ranked, key=lambda key: (signal[key], self.times[key], key), reverse=True)
                for position, key in enumerate(order, start=1):
                    fused[key] += 1 / (RRF_K + position)
            ranked.sort(key=lambda key: (fused[key], dense[key], key), reverse=True)
        else:
            ranked = [key for key in ranked if scores[key] > 0]
            ranked.sort(key=lambda key: (scores[key], self.times[key], key), reverse=True)
        return [self.episodes[key] for key in ranked[:limit]]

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
        result = {
            "status": "record_found",
            "episode": episode.id,
            "subject": episode.subject,
            "timestamp": episode.timestamp,
            "action": episode.action,
            "outcome": episode.outcome,
            "evidence": evidence,
        }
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
