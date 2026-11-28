# Temporal Memory for Robot Diagnostics

An offline extension of a CognifyEV internship prototype that used a temporal knowledge graph to retrieve battery-management-system (BMS) readings for diagnostic questions. This extension replays the earlier CSV format and uses newly authored synthetic robot logs to test the same retrieve-and-explain pattern for episodic memory: *which past experience explains what a robot just asked about, and what exactly was recorded?*

![Paraphrase case: the lexical gate abstains, the dense match recovers the lidar stall](docs/demo_paraphrase_case.jpg)

## Quick start

Open `Temporal_Memory_Demo.html` in a browser to compare the measured results. It runs from the downloaded file and shows stored results; it does not run new queries. The memory core uses Python 3.11+ and the standard library only. The optional hybrid method also needs `sentence-transformers` (`pip install -r requirements.txt`) and downloads `bge-small-en-v1.5` on first use. If the package or the model is unavailable, the commands below skip that method.

```sh
python demo.py example Q26
python demo.py benchmark            # add --no-dense to skip the embedding model
python demo.py benchmark --json
python -m unittest -v               # offline; uses a deterministic stand-in embedder
```

| Case | What to look for |
| --- | --- |
| `Q01` | Two robots report a gripper encoder timeout. Text search ranks the wrong robot first. Filtering by identity returns R7's observations. |
| `Q09` | The cutoff is exclusive. The latest eligible failed grasp occurred before 09:35 UTC. |
| `Q26` | A paraphrase ("range sensor froze") shares no content word with the lidar-stall record. The lexical gate abstains; the dense match retrieves the right episode. |
| `Q19` | A missing robot ID returns an abstention, even with familiar symptoms. |
| `Q29` | R7's log never records a battery shutdown, yet every constrained method returns an episode: a shared common word or a moderate embedding similarity is not evidence. |

## How the memory works

1. Represent each episode with a subject, action, outcome, timestamp and source-tagged observations.
2. Follow a subject's episode history backwards and apply exact constraints, including an exclusive, timezone-aware cutoff.
3. Apply an evidence gate for text queries. The graph method requires content-word overlap with at least one observation. The hybrid method also accepts an episode when one observation has cosine similarity ≥ 0.60 to the query (`BAAI/bge-small-en-v1.5`, computed per observation).
4. Rank eligible episodes with BM25, or with reciprocal-rank fusion of BM25 and dense similarity in the hybrid method. Queries that explicitly request the latest match sort eligible episodes by time.
5. Present the selected episode and its verbatim observations with their source identifiers. For text queries, each observation lists the query words it contains and, in the hybrid method, its similarity to the query, and `closest_evidence` names the line that matched best.

The evidence renderer is deterministic. It uses neither an LLM nor a manually written explanation per query, and it does not explain causes: every answer carries the same fixed note that recorded observations are not a causal conclusion. The "temporal graph" is a per-robot chain of episodes ordered by time. Queries are structured fields plus optional keywords; natural-language questions are not parsed.

## Experiment and scope

The fixture contains **16 synthetic episodes and 33 labelled queries** in six groups: identity, time and outcome, sparse wording, missing evidence, paraphrase (no content word shared with the target), and unrecorded symptom (the robot, action and outcome exist, but the described symptom was never logged).

| Retrieval method | Top 1 (22 answerable) | Abstention (11 no-match) |
| --- | ---: | ---: |
| Text BM25 | 11/22 | 0/11 |
| Filtered rows + BM25 | 16/22 | 8/11 |
| Temporal graph + BM25 | 16/22 | 8/11 |
| Temporal graph + BM25 + dense | **19/22** | 8/11 |

What the benchmark shows:

- **Constraints do the heavy lifting.** Identity and time filters take top-1 from 11/22 to 16/22. The filtered-row control enforces the same constraints and produces identical rankings, so in this setup the gain comes from the constraints, not from the graph structure.
- **Dense matching recovers paraphrases.** Three cases the lexical gate rejected are retrieved correctly (19/22). Two paraphrases still miss: one falls below the threshold, and in one a distractor that shares the word "fingers" outranks the target.
- **Neither gate can decide when evidence is absent.** On unrecorded symptoms, the lexical gate abstains in only 2/5 cases, because it passes any episode sharing a common word such as "robot" or "gripper". The best-matching episode for an unrecorded symptom scores 0.52–0.67 cosine similarity, which overlaps the 0.54–0.69 that paraphrase and sparse-wording queries score against their true target. The threshold sweep in `BENCHMARK.md` shows no value that wins on both. A cross-encoder reranker (`bge-reranker-base`, `python side_test_reranker.py`) does worse: true targets score 0.000–0.032, while the best episode for an unrecorded symptom scores up to 0.365. Deciding that a record does not support a query needs a verifier step (an NLI model or an LLM checking the cited evidence), which is the next step on the roadmap.

`BENCHMARK.md` has the per-group scores, the threshold sweep and a per-query record. The threshold was chosen on this fixture, which has no held-out split. The benchmark measures retrieval and reference traceability on constructed examples. Its sample size and design do not support generalisation claims about robot logs, semantic retrieval, or the correctness of causal explanations.

The robot fixtures are synthetic. The package includes no CognifyEV source files, raw CSVs, or credentials. The BMS importer was exercised locally against both of the earlier prototype's CSV files. It keeps every column other than `timestamp` and `module_id` as evidence, in file order, with units inferred from column suffixes (`_v`, `_a`, `_c`, `_pct`, `_ms`, `_kw`), and uses the original diagnostic flag as the outcome when available. The `bms` command answers structured queries only: module, optional outcome and cutoff, most recent first. For that legacy format, timestamps without offsets are interpreted as UTC. The importer uses the source filename and one-based data row number, excluding the header, as the reference.

```sh
python demo.py bms path/to/sample_bms_dataset.csv --module Module_A --before 2026-01-01T11:30:00Z --top 2
```

## Roadmap: towards episodic and semantic long-term memory

The goal is a memory that a robot can query to find the right past experience, for example to understand why an action failed, and explain it in natural language with verifiable evidence.

1. **Evidence verifier and abstention.** Check each retrieved observation against the query with an NLI model or a constrained LLM before answering. Measure the unrecorded-symptom group explicitly.
2. **Realistic robot data.** Generate simulated manipulation and navigation logs with injected faults (slip, encoder dropout, collision, workspace limit) so the true cause is known. Add an adapter for the public REFLECT/RoboFail failure dataset.
3. **Memory schema modelled on robot memory systems.** Organise snapshots as memory → segment → entity → timestamped snapshot, with a time-indexed store and a C++ core with Python bindings.
4. **Semantic memory and consolidation.** Link episodes to a knowledge graph of objects, skills and components (built with the ontology pipeline from the CognifyEV GraphRAG project). Consolidate repeated episodes into semantic facts and forget low-value detail under a memory budget.
5. **Hierarchical summaries and natural-language answers.** Summarise events → episodes → sessions, let an LLM agent search that hierarchy with tools, and verbalise answers that cite every observation they use.
6. **Evaluation at scale.** Measure accuracy, faithfulness, abstention, tokens and latency as the recorded history grows from an hour to a week, against flat RAG and full-context baselines.

## Files

| File | Purpose |
| --- | --- |
| `memory.py` | Memory schema, temporal traversal, evidence gates, BM25, rank fusion and evidence rendering (standard library) |
| `dense.py` | Optional sentence-embedding adapter for the hybrid method |
| `demo.py` | BMS replay, robot examples, evaluation, per-group scores and threshold sweep |
| `fixtures.json` | Synthetic episodes and expected retrieval outcomes |
| `test_memory.py` | Regression checks for identity, time, abstention, source tracking, matched-line reporting, the BMS importer and the hybrid gate |
| `side_test_reranker.py` | Reproduces the cross-encoder answerability check quoted above |
| `build_demo.py` and `demo_template.html` | Regenerate the browser demo and benchmark with `python build_demo.py` |

## License

MIT. See `LICENSE`.
