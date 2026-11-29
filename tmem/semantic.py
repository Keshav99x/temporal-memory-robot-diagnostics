"""Semantic long-term memory: general knowledge with provenance, linked to episodes.

Episodic memory (memory.py) stores what happened in one run. Semantic memory
stores what holds in general: what an entity is, its aliases, its normal
operating range, its limits, and which causes usually lie behind a symptom.

Every fact carries provenance, one of:
  - a document and page (knowledge read from a datasheet or manual), or
  - the episodes it was consolidated from, with a support count
    (knowledge learned from experience).

Observation lines in episodic memory are linked to entities by alias matching,
so an answer can cite an episode line and the general fact about the entity it
mentions. Standard library only.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable


@dataclass
class Entity:
    id: str
    type: str
    name: str
    aliases: list[str] = field(default_factory=list)
    definition: str = ""
    source: str = ""


@dataclass
class Fact:
    id: str
    subject: str            # entity id, or a composite key such as "StackCube/lift_speed_cm_s"
    relation: str           # e.g. normal_range, limit_max, caused_by, defined_as
    value: object           # number, [low, high], or a structured dict
    unit: str = ""
    text: str = ""          # the fact as one sentence, ready to cite
    document: str = ""      # provenance for document knowledge
    page: int | None = None
    episodes: list[str] = field(default_factory=list)   # provenance for consolidated knowledge
    support: int = 0


class SemanticMemory:
    def __init__(self, entities: Iterable[Entity] = (), facts: Iterable[Fact] = ()):
        self.entities: dict[str, Entity] = {}
        self.facts: dict[str, Fact] = {}
        for entity in entities:
            self.add_entity(entity)
        for fact in facts:
            self.add_fact(fact)

    # ---------------------------------------------------------------- building
    def add_entity(self, entity: Entity) -> Entity:
        if entity.id in self.entities:
            existing = self.entities[entity.id]
            existing.aliases = sorted(set(existing.aliases) | set(entity.aliases))
            existing.definition = existing.definition or entity.definition
            return existing
        self.entities[entity.id] = entity
        return entity

    def add_fact(self, fact: Fact) -> Fact:
        if fact.id in self.facts:
            raise ValueError(f"Duplicate fact id: {fact.id}")
        if not (fact.document or fact.episodes):
            raise ValueError(f"Fact {fact.id} has no provenance (document or episodes).")
        self.facts[fact.id] = fact
        return fact

    # ---------------------------------------------------------------- lookup
    def query(self, subject: str | None = None, relation: str | None = None) -> list[Fact]:
        return [f for f in self.facts.values()
                if (subject is None or f.subject == subject) and (relation is None or f.relation == relation)]

    def resolve(self, term: str) -> Entity | None:
        """The entity whose name or alias equals the term (case and spacing ignored)."""
        key = _normal(term)
        for entity in self.entities.values():
            if key in {_normal(entity.name), *(_normal(a) for a in entity.aliases)}:
                return entity
        return None

    def mentions(self, text: str) -> list[Entity]:
        """Entities named in a piece of text, matched on whole words; longest alias first."""
        found, lowered = [], " " + _normal(text) + " "
        for entity in self.entities.values():
            for alias in sorted({entity.name, *entity.aliases}, key=len, reverse=True):
                if alias and f" {_normal(alias)} " in lowered:
                    found.append(entity)
                    break
        return found

    def link(self, memory) -> dict[str, list[str]]:
        """Observation source id -> ids of the entities it mentions, for every observation in an episodic Memory."""
        return {source: [e.id for e in self.mentions(observation.text)]
                for source, observation in memory.observations.items()}

    def cite(self, fact: Fact) -> str:
        where = f"{fact.document}, p. {fact.page}" if fact.document else f"consolidated from {fact.support} past episodes"
        return f"[{fact.id}] {fact.text} ({where})"

    # ---------------------------------------------------------------- persistence
    def save(self, path: Path) -> None:
        payload = {"entities": [asdict(e) for e in self.entities.values()], "facts": [asdict(f) for f in self.facts.values()]}
        path.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "SemanticMemory":
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls((Entity(**e) for e in payload["entities"]), (Fact(**f) for f in payload["facts"]))


def _normal(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower().replace("_", " ")))
