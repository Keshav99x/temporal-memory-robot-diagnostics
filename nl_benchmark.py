"""Benchmark the natural-language layer against the 33 fixture questions.

Configurations (all use the hybrid strategy when the embedding model loads):

  oracle         gold structured fields, no LLM at all (upper bound for parsing)
  oracle+verify  gold fields, LLM evidence check
  llm            LLM-parsed fields, no evidence check
  llm+verify     LLM-parsed fields, LLM evidence check, LLM-written cited answer (the full system)

Writes NL_BENCHMARK.md and nl_results.json. Needs a running llama-server.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict

from ask import UNKNOWN, ask, parse_question
from demo import HERE, robot_fixture
from dense import load_default
from llm import LocalLLM
from memory import utc

CONFIGS = ("oracle", "oracle+verify", "llm", "llm+verify")


def gold_fields(memory, query: dict) -> dict:
    subject = query.get("subject")
    action = query.get("action")
    actions = {episode.action for episode in memory.episodes.values()}
    return {
        "subject": UNKNOWN if subject and subject not in memory.head else subject,
        "action": UNKNOWN if action and action not in actions else action,
        "outcome": query.get("outcome"),
        "before": query.get("before"),
        "text": query.get("text", ""),
    }


def field_matches(parsed: dict, gold: dict) -> dict[str, bool]:
    def same_time(a, b):
        if not a or not b:
            return not a and not b
        try:
            return utc(a) == utc(b)
        except ValueError:
            return False

    return {
        "subject": parsed.get("subject") == gold["subject"],
        "action": parsed.get("action") == gold["action"],
        "outcome": parsed.get("outcome") == gold["outcome"],
        "before": same_time(parsed.get("before"), gold["before"]),
        "has_text": bool((parsed.get("text") or "").strip()) == bool(gold["text"]),
    }


def is_correct(case: dict, result) -> bool:
    if case["expected"]:
        return result.status == "answered" and result.episode in case["expected"]
    return result.status in ("abstained", "unknown_entity")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default=None)
    parser.add_argument("--model-label", default="local model", help="Name to print in the report.")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    embedder = load_default()
    memory, cases = robot_fixture(embedder)
    now = json.loads((HERE / "fixtures.json").read_text(encoding="utf-8"))["now"]
    cases = cases[: args.limit] if args.limit else cases
    llm = LocalLLM(args.url) if args.url else LocalLLM()

    records = []
    for case in cases:
        gold = gold_fields(memory, case["query"])
        started, calls = time.perf_counter(), llm.calls
        parsed = parse_question(llm, memory, case["question"], now)
        parse_seconds = time.perf_counter() - started
        runs = {}
        for config in CONFIGS:
            fields = gold if config.startswith("oracle") else parsed
            began, before_calls = time.perf_counter(), llm.calls
            result = ask(llm, memory, case["question"], now, parsed=fields,
                         verify_evidence=config.endswith("verify"), write_answer=config == "llm+verify")
            runs[config] = {**asdict(result), "correct": is_correct(case, result),
                            "seconds": round(time.perf_counter() - began, 2), "llm_calls": llm.calls - before_calls}
        records.append({
            "id": case["id"], "group": case["group"], "question": case["question"], "expected": case["expected"],
            "gold": gold, "parsed": parsed, "fields": field_matches(parsed, gold),
            "parse_seconds": round(parse_seconds, 2), "runs": runs, "total_calls": llm.calls - calls,
        })
        print(f"{case['id']}: " + "  ".join(f"{name}={'ok' if runs[name]['correct'] else 'X'}" for name in CONFIGS), flush=True)

    (HERE / "nl_results.json").write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    (HERE / "NL_BENCHMARK.md").write_text(report(records, args.model_label, embedder is not None), encoding="utf-8")
    print("Wrote NL_BENCHMARK.md and nl_results.json")


def report(records: list[dict], model_label: str, dense: bool) -> str:
    def frac(values):
        values = list(values)
        return f"{sum(values)}/{len(values)}"

    lines = ["# Natural-language layer benchmark", "",
             f"Local LLM: {model_label} via llama.cpp `llama-server`, temperature 0, JSON-schema constrained output. "
             f"Retrieval: {'hybrid (graph + BM25 + dense)' if dense else 'graph + BM25'}, up to 3 candidates. "
             "33 synthetic questions, one per fixture case.", "",
             "## End-to-end correctness", "",
             "Correct = the answer cites an expected episode, or the system abstains on a no-match case.", "",
             f"| Group | {' | '.join(CONFIGS)} |", f"| --- |{' ---: |' * len(CONFIGS)}"]
    groups = list(dict.fromkeys(record["group"] for record in records))
    for group in groups + ["All"]:
        subset = [r for r in records if group == "All" or r["group"] == group]
        cells = [frac(r["runs"][c]["correct"] for r in subset) for c in CONFIGS]
        label = f"**{group}**" if group == "All" else group
        lines.append(f"| {label} | {' | '.join(cells)} |")

    lines += ["", "## Question parsing (LLM vs. gold fields)", "",
              "| Field | Correct |", "| --- | ---: |"]
    for name in ("subject", "action", "outcome", "before", "has_text"):
        lines.append(f"| {name} | {frac(r['fields'][name] for r in records)} |")
    lines.append(f"| all fields | {frac(all(r['fields'].values()) for r in records)} |")

    full = [r["runs"]["llm+verify"] for r in records]
    seconds = sorted(run["seconds"] + r["parse_seconds"] for run, r in zip(full, records))
    lines += ["", "## Cost of the full system (llm+verify)", "",
              f"- LLM calls per question: mean {sum(r['total_calls'] for r in records) / len(records):.1f} across all configurations; "
              f"full system alone: mean {sum(run['llm_calls'] for run in full) / len(full) + 1:.1f} (including parsing).",
              f"- Wall time per question (parse + retrieve + verify + answer): median {seconds[len(seconds) // 2]:.1f} s, max {seconds[-1]:.1f} s."]

    lines += ["", "## Errors of the full system", ""]
    errors = [r for r in records if not r["runs"]["llm+verify"]["correct"]]
    for r in errors:
        run = r["runs"]["llm+verify"]
        wrong = [name for name, ok in r["fields"].items() if not ok]
        got = run["episode"] or run["status"]
        lines.append(f"- **{r['id']}** ({r['group']}): expected {', '.join(r['expected']) or 'abstention'}, got {got}."
                     + (f" Parsing missed: {', '.join(wrong)}." if wrong else "")
                     + (f" Rejected by verifier: {', '.join(run['rejected'])}." if run["rejected"] else ""))
    if not errors:
        lines.append("- None.")

    lines += ["", "## Example answers (full system)", ""]
    for r in records:
        run = r["runs"]["llm+verify"]
        if run["status"] == "answered" and r["id"] in ("Q01", "Q14", "Q26", "Q28"):
            lines.append(f"- **{r['id']}** — *{r['question']}*  \n  {run['answer']} `{', '.join(run['citations'])}`")
    lines += ["", "The questions and gold fields were written for this benchmark; there is no held-out set. "
              "Treat the numbers as a smoke test of the pipeline, not as an estimate of accuracy on real robot logs."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
