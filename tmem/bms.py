"""Semantic memory for the battery domain, linked to the CognifyEV knowledge graph.

Builds battery-domain knowledge from two local sources and uses it to explain
diagnostic flags in BMS logs (the episodic memory built by `import_bms`):

1. The CognifyEV knowledge-graph schema (`unified_ontology.json` from the
   automated GraphRAG pipeline): its classes become entity types and its
   synonym map becomes aliases.
2. Protection limits and ratings read from a BMS datasheet PDF, each with its
   page number: over/under temperature, overcharge/over-discharge per cell,
   short circuit, continuous and peak current.

Both sources may be confidential, so the result is written to a local file
(`data/bms_knowledge.local.json`, git-ignored) and nothing from them is committed.

    python -m tmem.bms build --ontology path/to/unified_ontology.json --datasheet path/to/BMS_Datasheet.pdf
    python -m tmem.bms explain path/to/bms_log.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from tmem.memory import Episode, Memory, Observation, Query
from tmem.paths import DATA
from tmem.semantic import Entity, Fact, SemanticMemory

LOCAL = DATA / "bms_knowledge.local.json"

# (fact id, signal, relation, regex over the page text, unit, sentence template)
LIMITS = [
    ("over_temperature", "cell_temperature_c", "limit_max", r"Over\s+Temperature[\s\S]{0,120}?Threshold:\s*(-?\d+(?:\.\d+)?)\s*Degrees", "°C",
     "Over-temperature protection trips at {v} °C."),
    ("under_temperature", "cell_temperature_c", "limit_min", r"Under\s+temperature[\s\S]{0,120}?Threshold:\s*(-?\d+(?:\.\d+)?)\s*Degrees", "°C",
     "Under-temperature protection trips at {v} °C."),
    ("overcharge", "cell_voltage_v", "limit_max", r"Overcharge\s+protection[\s\S]{0,120}?(\d+\.\d+)\s*volts", "V",
     "Overcharge protection trips at {v} V on any cell."),
    ("over_discharge", "cell_voltage_v", "limit_min", r"Over-Discharge\s+protection[\s\S]{0,120}?(\d+\.\d+)\s*volts", "V",
     "Over-discharge protection trips at {v} V on any cell."),
    ("short_circuit", "module_current_a", "limit_abs", r"Short\s+Circuit\s+protection[\s\S]{0,80}?Threshold:\s*(\d+(?:\.\d+)?)\s*Amps", "A",
     "Short-circuit protection trips at {v} A."),
    ("continuous_discharge", "module_current_a", "rating_abs", r"Discharge\s+Current\s+\(Continuous\)[\s\S]{0,40}?(\d+(?:\.\d+)?)\s+A\b", "A",
     "The rated continuous discharge current is {v} A."),
    ("peak_discharge", "module_current_a", "peak_abs", r"Discharge\s+Current\s+\(Peak\)\s*For\s+10\s+seconds\s*(\d+(?:\.\d+)?)", "A",
     "The rated peak discharge current is {v} A for 10 seconds."),
]
UNIT_SUFFIXES = {"_v": "V", "_a": "A", "_c": "°C", "_pct": "%", "_ms": "ms", "_kw": "kW"}


def unit_for(column: str) -> str:
    return next((unit for suffix, unit in UNIT_SUFFIXES.items() if column.endswith(suffix)), "")


def import_bms(path: Path) -> Memory:
    """A BMS log CSV as episodic memory: one episode per row, every column kept as evidence."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"timestamp", "module_id"}.issubset(reader.fieldnames or []):
            raise ValueError("The BMS CSV must have timestamp and module_id columns.")
        # Every other column is kept as evidence, in file order, so no recorded
        # value is dropped because its name was not anticipated.
        measures = {column: unit_for(column) for column in reader.fieldnames if column not in ("timestamp", "module_id")}
        if not measures:
            raise ValueError("The BMS CSV must include at least one measurement or status column.")
        episodes = []
        for number, row in enumerate(reader, start=1):
            subject = (row["module_id"] or "").strip()
            if not subject:
                raise ValueError(f"Missing module_id in data row {number}.")
            timestamp = datetime.fromisoformat(row["timestamp"])
            # The original sample has naive timestamps; interpret them as UTC for replay.
            if timestamp.utcoffset() is None:
                timestamp = timestamp.replace(tzinfo=timezone.utc)
            supplied_values = {field: (row.get(field) or "").strip() for field in measures}
            properties = [
                f"{field} = {value}{' ' + unit if unit else ''}"
                for field, unit in measures.items() if (value := supplied_values[field])
            ]
            if not properties:
                raise ValueError(f"No observations in data row {number}.")
            flag = supplied_values.get("diagnostic_flag", "").lower()
            outcome = {"true": "flagged", "1": "flagged", "false": "unflagged", "0": "unflagged"}.get(flag, "unknown")
            row_id = f"row-{number:04d}"
            episodes.append(Episode(
                row_id, subject, "telemetry", outcome, timestamp.isoformat(),
                (Observation(f"{path.name}/data-{row_id}", "; ".join(properties)),),
            ))
    return Memory(episodes)



FIELD = re.compile(r"(\w+) = (-?\d+(?:\.\d+)?)")


def build(ontology: Path | None, datasheet: Path | None) -> SemanticMemory:
    semantic = SemanticMemory()
    if ontology:
        schema = json.loads(ontology.read_text(encoding="utf-8"))
        synonyms: dict[str, list[str]] = {}
        for alias, canonical in schema.get("synonym_map", {}).items():
            if alias != canonical:
                synonyms.setdefault(canonical, []).append(alias)
        for cls in schema.get("classes", []):
            name = cls["name"]
            semantic.add_entity(Entity(f"class:{name}", "ontology_class", name, synonyms.get(name, []),
                                       cls.get("description", ""), f"CognifyEV unified ontology ({ontology.name})"))
    for signal, words in {"cell_temperature_c": ["cell temperature", "temperature"],
                          "cell_voltage_v": ["cell voltage", "voltage"], "module_current_a": ["module current", "current"]}.items():
        semantic.add_entity(Entity(f"signal:{signal}", "Specification", signal, words, f"BMS log column {signal}"))
    if datasheet:
        import fitz  # PyMuPDF, only needed to read the datasheet
        digest = hashlib.sha256(datasheet.read_bytes()).hexdigest()[:12]
        document = fitz.open(datasheet)
        for fact_id, signal, relation, pattern, unit, template in LIMITS:
            for number, page in enumerate(document, start=1):
                match = re.search(pattern, page.get_text())
                if match:
                    value = float(match.group(1))
                    semantic.add_entity(Entity(f"limit:{fact_id}", "Threshold" if "limit" in relation else "Rating",
                                               fact_id.replace("_", " "), [], template.format(v=f"{value:g}")))
                    semantic.add_fact(Fact(f"D:{fact_id}", signal, relation, value, unit, template.format(v=f"{value:g}"),
                                           document=f"{datasheet.name} (sha256 {digest})", page=number))
                    break
    return semantic


def check(semantic: SemanticMemory, values: dict[str, float]) -> list[tuple[str, Fact, bool]]:
    """Every datasheet limit against the recorded values: (verdict sentence, fact, exceeded?)."""
    verdicts = []
    for fact in semantic.facts.values():
        if fact.subject not in values or not fact.document:   # datasheet facts only
            continue
        value = values[fact.subject]
        if fact.relation == "limit_max":
            bad = value >= fact.value
        elif fact.relation == "limit_min":
            bad = value <= fact.value
        else:   # *_abs: compare the magnitude (negative current = discharge)
            bad = abs(value) >= fact.value
        relation = "at or beyond" if bad else "within"
        verdicts.append((f"{fact.subject} = {value:g} {fact.unit} is {relation} this limit.", fact, bad))
    return verdicts


def consolidate_readings(semantic: SemanticMemory, memory) -> None:
    """Normal ranges of every logged value, learned from the unflagged readings (experience -> knowledge)."""
    values: dict[str, list[tuple[float, str]]] = {}
    for episode in memory.episodes.values():
        if episode.outcome != "unflagged":
            continue
        for name, number in FIELD.findall(episode.observations[0].text):
            values.setdefault(name, []).append((float(number), episode.id))
    for name, items in values.items():
        numbers = sorted(v for v, _ in items)
        if len(numbers) < 10 or numbers[0] == numbers[-1]:
            continue
        low, high = numbers[int(0.05 * (len(numbers) - 1))], numbers[int(round(0.95 * (len(numbers) - 1)))]
        semantic.add_fact(Fact(f"E:{name}", name, "normal_range", [low, high], "",
                               f"In {len(numbers)} unflagged readings, {name} was {low:g} to {high:g}.",
                               episodes=sorted({e for _, e in items}), support=len(numbers)))


def explain(semantic: SemanticMemory, csv_path: Path) -> list[dict]:
    memory = import_bms(csv_path)
    consolidate_readings(semantic, memory)
    flagged = sorted((e for e in memory.episodes.values() if e.outcome == "flagged"), key=lambda e: e.timestamp)
    reports = []
    for episode in flagged:
        line = episode.observations[0]
        values = {name: float(number) for name, number in FIELD.findall(line.text)}
        verdicts = check(semantic, values)
        exceeded = [semantic.cite(f) for _, f, bad in verdicts if bad]
        before = memory.retrieve(Query(subject=episode.subject, action="telemetry", before=episode.timestamp, latest=True), limit=3)
        previous = {name: float(n) for name, n in FIELD.findall(before[0].observations[0].text)} if before else {}
        unusual = []
        for fact in semantic.query(relation="normal_range"):
            if fact.subject in values and not fact.value[0] <= values[fact.subject] <= fact.value[1]:
                change = f", {previous[fact.subject]:g} one reading earlier" if fact.subject in previous else ""
                side = "above" if values[fact.subject] > fact.value[1] else "below"
                if fact.subject == "module_current_a" and side == "below" and values[fact.subject] < 0:
                    side = "a stronger discharge than"   # negative current = discharge
                unusual.append(f"{fact.subject} = {values[fact.subject]:g} is {side} the usual range{change}. {semantic.cite(fact)}")
        if exceeded:
            conclusion = "A datasheet protection limit was reached: " + "; ".join(exceeded)
        elif unusual:
            conclusion = ("No datasheet protection limit was reached, so this is not a protection trip. Compared with the "
                          "module's experience, these values were unusual at the time of the flag: "
                          + "; ".join(u.split(". [")[0] for u in unusual) + ". The log records no cause.")
        else:
            conclusion = "No datasheet limit was reached and every value was in its usual range; the log records no cause."
        reports.append({
            "episode": episode.id, "module": episode.subject, "time": episode.timestamp, "evidence": f"[{line.source}] {line.text}",
            "datasheet_limits": [f"{sentence} {semantic.cite(fact)}" for sentence, fact, _ in verdicts],
            "unusual_compared_with_experience": unusual,
            "conclusion": conclusion,
            "previous_readings": [f"[{e.observations[0].source}] {e.timestamp}: {e.observations[0].text}" for e in before],
        })
    return reports


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("build")
    make.add_argument("--ontology", type=Path)
    make.add_argument("--datasheet", type=Path)
    make.add_argument("--out", type=Path, default=LOCAL)
    use = commands.add_parser("explain")
    use.add_argument("csv", type=Path)
    use.add_argument("--knowledge", type=Path, default=LOCAL)
    args = parser.parse_args()
    if args.command == "build":
        semantic = build(args.ontology, args.datasheet)
        args.out.parent.mkdir(exist_ok=True)
        semantic.save(args.out)
        print(f"{len(semantic.entities)} entities, {len(semantic.facts)} datasheet facts -> {args.out}")
        for fact in semantic.facts.values():
            print("  " + semantic.cite(fact))
    else:
        print(json.dumps(explain(SemanticMemory.load(args.knowledge), args.csv), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
