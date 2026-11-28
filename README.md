# Temporal Memory for Robot Diagnostics

An offline extension of a CognifyEV internship prototype that used a temporal knowledge graph to retrieve battery-management-system (BMS) readings for diagnostic questions. This extension replays the earlier CSV format and uses newly authored synthetic robot logs to test the same retrieve-and-explain pattern for episodic memory: *which past experience explains what a robot just asked about, and what exactly was recorded?*

![Paraphrase case: the lexical gate abstains, the dense match recovers the lidar stall](docs/demo_paraphrase_case.jpg)

## Quick start

Open `Temporal_Memory_Demo.html` in a browser to compare the measured results. It runs from the downloaded file and shows stored results; it does not run new queries. The memory core uses Python 3.11+ and the standard library only. The optional hybrid method also needs `sentence-transformers` (`pip install -r requirements.txt`) and downloads `bge-small-en-v1.5` on first use. If the package or the model is unavailable, the commands below skip that method.

```sh
python demo.py example Q26
python ask.py "Why did R7's navigation fail?"   # needs a local llama-server, see below
python demo.py benchmark            # add --no-dense to skip the embedding model
python demo.py benchmark --json
python -m unittest -v               # offline; stand-in embedder and scripted LLM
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

The memory core and its evidence renderer are deterministic and use no LLM. It does not explain causes: every answer carries the same fixed note that recorded observations are not a causal conclusion. The "temporal graph" is a per-robot chain of episodes ordered by time. The core takes structured fields plus optional keywords; plain-English questions go through the optional local-LLM layer described below.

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

## Natural-language questions with a local LLM

`ask.py` lets you ask in plain English. A small local LLM handles language; the memory still handles identity, time and evidence, and the LLM never sees the whole memory.

```
question ─► LLM parse ─► fields (robot, action, outcome, cutoff, symptom words)
                          │  enums come from the memory; unknown robots or actions → "no record"
                          ▼
            memory.retrieve (hybrid gate, up to 3 candidates)
                          ▼
            LLM verify: does this record support the question? must cite line IDs
                          ▼
            LLM answer: 2–3 sentences from the verified lines; citations checked in code
```

Every LLM call uses JSON-schema constrained decoding, so the model can only return robot, action and observation IDs that exist. An answer without a valid citation becomes an abstention.

**Setup.** Tested with [NVIDIA-Nemotron-3.5-Bolt-E4B-4GB](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB) (Q4_K_M GGUF, 6.2 GB) on llama.cpp build b12839 (Windows, CUDA 12.4) and an 8 GB RTX 4060 Laptop GPU; about 4 GB of VRAM is used at an 8K context. Any model served by `llama-server` works.

```sh
llama-server -m Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf --alias local -c 8192 -ngl 999 --jinja --reasoning-budget 0 --port 8080
python ask.py "Why did R7's grasp fail with a gripper encoder timeout near the blue tray?"
python nl_benchmark.py --model-label "Nemotron-3.5-Bolt-E4B Q4_K_M"   # writes NL_BENCHMARK.md
python verifier_benchmark.py --split dev    # compare verifier designs, fix the choice
python verifier_benchmark.py --split test   # run once on held-out fault types
python verifier_benchmark.py --report       # writes VERIFIER_BENCHMARK.md
```

`--reasoning-budget 0` matters: without it the model sometimes spends its token budget on hidden reasoning and returns no JSON. The client also retries once with a larger budget.

### Making a 4B model a reliable evidence checker

The first evidence check asked the model one question ("does this record support the question?") and it answered `supported: true/false` in its first output token. It matched on vague similarity: "battery voltage dropped and the robot shut down" was accepted for "a jaw encoder stopped reporting". To improve it without a bigger model, five designs were compared on a **separate labelled dataset** (`verifier_data.json`, built by `make_verifier_data.py`): 24 fault types split by type into dev and test halves, 144 question–record pairs each, where every question is paired with its true record, two deliberately similar "near" faults and one random fault.

| Design (see `verifier.py`) | Dev: wrong record accepted | **Test: true record accepted** | **Test: wrong record accepted** | Test: selection accuracy |
| --- | ---: | ---: | ---: | ---: |
| baseline: decide immediately | 25/108 | 25/36 | 30/108 | 0.58 |
| compare: describe both events, then decide | 35/108 | 27/36 | 38/108 | 0.54 |
| claims: link each symptom to a line or "none" | 34/108 | 34/36 | 40/108 | 0.60 |
| glossary: compare + definitions of terms in the record | 19/108 | 28/36 | 13/108 | 0.72 |
| **fewshot: compare + four worked examples** | **2/108** | **32/36** | **0/108** | **0.94** |

Selection accuracy is how `ask.py` uses the checker: for each question, pick the true record from three candidates, or abstain when it is not among them. The design was chosen on dev by a rule fixed beforehand (best dev selection accuracy) and then run once on the 12 held-out fault types. Full tables, including confidence-threshold policies and two combined designs, are in `VERIFIER_BENCHMARK.md`.

What it shows:

- **Worked examples matter far more than prompt structure for a 4B model.** Four short examples, two of them "shares the words *shut down* / *contact*, but is a different fault", cut wrong acceptances from 30/108 to 0/108 on fault types the examples never mention, while accepting more true records (32 vs 25 of 36).
- **Structure alone did not help.** Asking the model to describe both events before deciding looked best on a 16-pair probe built from the fixture, but was worse than the baseline on the larger set. Without the separate dataset, the wrong design would have been chosen.
- **Domain definitions help partly.** Looking up technical terms in a small component glossary (a stand-in for semantic memory) halved wrong acceptances, but recall stayed low.
- Token log-probabilities give a confidence for each verdict. Taking the most confident candidate above a tuned threshold did not beat "first accepted" for the few-shot design, so the simpler policy is used.

**End to end on the 33 fixture questions** (full report in `NL_BENCHMARK.md`):

| Group | Gold fields, no check | LLM-parsed, original check | **LLM-parsed, few-shot check (current)** |
| --- | ---: | ---: | ---: |
| Identity | 8/8 | 8/8 | 8/8 |
| Time and outcome | 8/8 | 8/8 | 8/8 |
| Sparse wording | 2/2 | 1/2 | 2/2 |
| Missing evidence | 6/6 | 6/6 | 6/6 |
| Paraphrase | 3/4 | 2/4 | 4/4 |
| Unrecorded symptom | 0/5 | 4/5 | 5/5 |
| **All** | 27/33 | 29/33 | **33/33** |

Median 3.7 s per question (parse + retrieve + verify + answer), about 2.4 LLM calls.

Read the 33/33 with care. The parsing prompt was fixed on these same questions (the first run parsed 30/33: "latest" was put into the symptom text twice, and a time zone was converted but kept the old offset). Two of the four worked examples (an item slipping out of the gripper; "did the battery run out?") resemble fixture questions Q25 and Q29. The held-out verifier split above is the cleaner measurement. All data is synthetic and written by the same author as the labels.

## Roadmap: towards episodic and semantic long-term memory

The goal is a memory that a robot can query to find the right past experience, for example to understand why an action failed, and explain it in natural language with verifiable evidence.

1. **Evidence verification on real data.** The few-shot check works on constructed cases (0/108 wrong acceptances on held-out fault types). Next: independently written questions and labels, real robot logs, a comparison with other local models, and a semantic-memory glossary built from the component knowledge graph rather than by hand.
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
| `llm.py` | Standard-library client for a local `llama-server` (OpenAI-compatible API, JSON-schema output) |
| `ask.py` | Natural-language pipeline: parse, retrieve, verify, answer with checked citations |
| `nl_benchmark.py` | Benchmarks the pipeline on the 33 fixture questions; writes `NL_BENCHMARK.md` and `nl_results.json` |
| `test_ask.py` | Offline tests of the pipeline with a scripted LLM |
| `verifier.py` | Evidence-verifier designs (baseline, compare, claims, glossary, few-shot) and confidence from token log-probabilities |
| `make_verifier_data.py`, `verifier_data.json` | Separate labelled verifier dataset: 24 fault types split into dev and test |
| `verifier_benchmark.py` | Runs the designs (`--split dev`, then `--split test`), caches verdicts in `verifier_runs.json`, writes `VERIFIER_BENCHMARK.md` (`--report`) |
| `test_verifier.py` | Offline tests of confidence extraction, claim rules, glossary lookup and selection policies |
| `build_demo.py` and `demo_template.html` | Regenerate the browser demo and benchmark with `python build_demo.py` |

## License

MIT. See `LICENSE`.
