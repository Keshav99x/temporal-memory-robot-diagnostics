"""Answer natural-language questions about robot episodes with a local LLM.

Pipeline (the LLM never sees the whole memory):

1. parse   — the LLM turns the question into structured fields. Enums are
             built from the memory, so it can only name robots, actions and
             outcomes that exist, or say UNKNOWN.
2. retrieve — the memory applies identity and time constraints and the
             evidence gate (graph or hybrid strategy), returning candidates.
3. verify  — the LLM checks each candidate's quoted observations against the
             question and must cite the lines that support it, or reject it.
4. answer  — the LLM writes a short answer from the verified lines only.
             Citations are checked in code; an answer without valid citations
             becomes an abstention.

Usage:
    python ask.py "Why did R7 drop the foam block?" --now 2027-01-10T12:00:00Z
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field

from llm import LLM, LocalLLM
from memory import Memory, Query, evidence_terms, utc

UNKNOWN = "UNKNOWN"
RECENCY_WORDS = {"latest", "last", "most", "recent", "recently", "newest", "previous", "attempt", "episode"}

PARSE_SYSTEM = """You convert a question about a robot fleet's recorded episodes into search fields.
Rules:
- subject: the robot ID the question is about, exactly as listed; null if the question is about any robot; UNKNOWN if it names a robot that is not listed.
- action: the activity (grasp = picking up or holding an object; place = putting an object down; navigate = driving or moving the base); null if not stated; UNKNOWN if it is an activity that is not listed.
- outcome: "failed" if the question is about a failure, "success" if about a success, null if either.
- before: an ISO 8601 timestamp with a UTC offset if the question asks about episodes before a time, otherwise null. Write the clock time and the offset exactly as the question states them; do not convert between time zones. Use the date of the current time unless the question gives another date.
- text: the observed symptoms or details the question describes, as a short phrase of the question's own words (no robot ID, action, outcome or time). Do not include words that only ask for recency, such as latest, last or most recent; recency is handled separately. Empty string if the question describes no symptoms.
Return only JSON."""

VERIFY_SYSTEM = """You check whether recorded robot observations support a question.
A record supports the question only if its observations describe the same event or symptom the question asks about. Similar topics, shared words or the same robot are not enough. If the question asserts a cause or symptom that the observations do not mention, the record does not support it.
Return supported=true with the IDs of the supporting observation lines, or supported=false with an empty list. Return only JSON."""

ANSWER_SYSTEM = """You answer a question about a robot's past using only the recorded observations given.
Write two or three short sentences. State what was recorded, with the time. Do not speculate about causes that the observations do not state; if the cause is not recorded, say so. Cite the observation IDs you used. Return only JSON."""


@dataclass
class Result:
    question: str
    parsed: dict
    status: str  # answered | abstained | unknown_entity | parse_error
    episode: str | None = None
    answer: str = ""
    citations: list[str] = field(default_factory=list)
    candidates: list[str] = field(default_factory=list)
    rejected: list[str] = field(default_factory=list)


def nullable_enum(values: list[str]) -> dict:
    return {"anyOf": [{"type": "string", "enum": values}, {"type": "null"}]}


def parse_question(llm: LLM, memory: Memory, question: str, now: str) -> dict:
    subjects = sorted(memory.head)
    actions = sorted({episode.action for episode in memory.episodes.values()})
    outcomes = sorted({episode.outcome for episode in memory.episodes.values()})
    schema = {
        "type": "object",
        "properties": {
            "subject": nullable_enum(subjects + [UNKNOWN]),
            "action": nullable_enum(actions + [UNKNOWN]),
            "outcome": nullable_enum(outcomes),
            "before": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            "text": {"type": "string"},
        },
        "required": ["subject", "action", "outcome", "before", "text"],
        "additionalProperties": False,
    }
    user = (
        f"Current time: {now}\nKnown robots: {', '.join(subjects)}\nKnown actions: {', '.join(actions)}\n"
        f"Known outcomes: {', '.join(outcomes)}\n\nQuestion: {question}"
    )
    return llm.json(PARSE_SYSTEM, user, schema, max_tokens=200)


def to_query(parsed: dict) -> Query:
    before = parsed.get("before") or None
    if before:
        utc(before)  # raises ValueError on a malformed or naive timestamp
    text = (parsed.get("text") or "").strip()
    if evidence_terms(text) <= RECENCY_WORDS:
        text = ""  # "latest" or "most recent" is not a symptom
    # A question without symptom words asks for the most recent matching episode.
    return Query(text=text, subject=parsed.get("subject"), action=parsed.get("action"),
                 outcome=parsed.get("outcome"), before=before, latest=not text)


def evidence_block(memory: Memory, episode_id: str) -> str:
    episode = memory.episodes[episode_id]
    lines = [f"Episode {episode.id}: robot {episode.subject}, {episode.action}, {episode.outcome}, at {episode.timestamp}"]
    lines += [f"[{source}] {memory.observations[source].text}" for source in memory.evidence[episode_id]]
    return "\n".join(lines)


def verify(llm: LLM, memory: Memory, question: str, episode_id: str) -> list[str]:
    sources = list(memory.evidence[episode_id])
    schema = {
        "type": "object",
        "properties": {
            "supported": {"type": "boolean"},
            "sources": {"type": "array", "items": {"type": "string", "enum": sources}},
        },
        "required": ["supported", "sources"],
        "additionalProperties": False,
    }
    user = f"Question: {question}\n\nRecord:\n{evidence_block(memory, episode_id)}"
    verdict = llm.json(VERIFY_SYSTEM, user, schema, max_tokens=150)
    cited = [source for source in verdict.get("sources", []) if source in sources]
    return cited if verdict.get("supported") and cited else []


def compose(llm: LLM, memory: Memory, question: str, episode_id: str) -> tuple[str, list[str]]:
    sources = list(memory.evidence[episode_id])
    schema = {
        "type": "object",
        "properties": {
            "answer": {"type": "string"},
            "citations": {"type": "array", "items": {"type": "string", "enum": sources}, "minItems": 1},
        },
        "required": ["answer", "citations"],
        "additionalProperties": False,
    }
    user = f"Question: {question}\n\nRecorded observations:\n{evidence_block(memory, episode_id)}"
    reply = llm.json(ANSWER_SYSTEM, user, schema, max_tokens=250)
    return reply.get("answer", "").strip(), [source for source in reply.get("citations", []) if source in sources]


def ask(
    llm: LLM, memory: Memory, question: str, now: str, *,
    strategy: str = "hybrid", verify_evidence: bool = True, write_answer: bool = True,
    candidates: int = 3, dense_threshold: float = 0.50, parsed: dict | None = None,
) -> Result:
    """Answer one question. Pass `parsed` to skip the LLM parsing step (oracle fields)."""
    if strategy == "hybrid" and memory.embedder is None:
        strategy = "graph"
    if parsed is None:
        parsed = parse_question(llm, memory, question, now)
    result = Result(question, parsed, "abstained")
    if UNKNOWN in (parsed.get("subject"), parsed.get("action")):
        result.status = "unknown_entity"
        result.answer = "The memory has no record of that robot or activity."
        return result
    try:
        query = to_query(parsed)
    except (ValueError, TypeError):
        result.status = "parse_error"
        return result

    found = memory.retrieve(query, strategy, limit=candidates, dense_threshold=dense_threshold)
    result.candidates = [episode.id for episode in found]
    chosen, cited = None, []
    for episode in found:
        # Structured questions (no symptom text) are fully decided by the filters.
        if not query.text or not verify_evidence:
            chosen, cited = episode.id, list(memory.evidence[episode.id])
            break
        cited = verify(llm, memory, question, episode.id)
        if cited:
            chosen = episode.id
            break
        result.rejected.append(episode.id)
    if chosen is None:
        result.answer = "No recorded episode supports this question."
        return result

    result.status, result.episode, result.citations = "answered", chosen, cited
    if write_answer:
        answer, citations = compose(llm, memory, question, chosen)
        if citations:
            result.answer, result.citations = answer, citations
        else:
            result.status, result.episode = "abstained", None
            result.answer = "The model could not ground an answer in the recorded observations."
    return result


def main() -> None:
    from dense import load_default
    from demo import robot_fixture

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question")
    parser.add_argument("--now", default="2027-01-10T12:00:00Z", help="Current time for relative phrases (fixture default).")
    parser.add_argument("--no-dense", action="store_true", help="Use the graph strategy without the embedding model.")
    parser.add_argument("--no-verify", action="store_true", help="Skip the evidence check.")
    parser.add_argument("--url", default=None, help="llama-server base URL, e.g. http://127.0.0.1:8080/v1")
    args = parser.parse_args()

    memory, _ = robot_fixture(None if args.no_dense else load_default())
    llm = LocalLLM(args.url) if args.url else LocalLLM()
    result = ask(llm, memory, args.question, args.now, verify_evidence=not args.no_verify)
    output = asdict(result)
    if result.episode:
        output["evidence"] = [
            {"source": source, "text": memory.observations[source].text} for source in result.citations
        ]
    output["llm"] = {"calls": llm.calls, "seconds": round(llm.seconds, 2)}
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
