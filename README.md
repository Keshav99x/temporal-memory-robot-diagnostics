# Temporal Memory for Robot Diagnostics

An offline extension of a CognifyEV internship prototype that used a temporal knowledge graph to retrieve battery-management-system (BMS) readings for diagnostic questions. This extension replays the earlier CSV format and uses newly authored synthetic robot logs to test the same retrieve-and-explain pattern for episodic memory: *which past experience explains what a robot just asked about, and what exactly was recorded?* It is then tested on **299 recorded robot failures from the RoboFAC dataset**, where a local 4B LLM explains why each run failed from the robot's episodic memory (see [Recorded robot failures](#recorded-robot-failures-robofac)), and given a **semantic memory** consolidated from past experience (see [Semantic memory](#semantic-memory-from-experiences-to-knowledge)).

![Paraphrase case: the lexical gate abstains, the dense match recovers the lidar stall](docs/demo_paraphrase_case.jpg)

## Results at a glance

All numbers are on held-out data, which was run once after the design was fixed on a separate dev split. The LLM is a local 4B model (Nemotron-3.5-Bolt-E4B, Q4_K_M, llama.cpp).

| What was measured | Result | Comparison |
| --- | ---: | ---: |
| "Why did this run fail?" on 147 recorded simulated failures (RoboFAC), subtask and error type both right | **113/147** (rules decide, LLM explains) | 20/147: the LLM reading the raw numeric log |
| Same question, LLM deciding with semantic memory consolidated from past runs | **101/147** | 70/147 without it |
| Explanations naming the same cause as the dataset's reference (89 runs) | **74/89** | 12/89 from the raw log |
| Real SO-100 robot videos (60 failures), from colour-tracked object state | **42/60** | 20/60 for the most common label; 0/60 from frame captions |
| Evidence checker: wrong records accepted, on held-out fault types | **0/108** (few-shot design) | 30/108 for the first design |
| C++ engine, one million episodes: latest failure of a robot before a time | **about 1 ms** | 15–40× faster than the removed Python engine |

Details, caveats and what did not work are in each section below: [RoboFAC](#recorded-robot-failures-robofac), [real-robot videos](#real-robot-recordings-from-captions-to-tracked-state), [semantic memory](#semantic-memory-from-experiences-to-knowledge), [evidence checker](#making-a-4b-model-a-reliable-evidence-checker), [C++ engine](#c-memory-engine).

## Quick start

Open `docs/Temporal_Memory_Demo.html` in a browser to compare the measured results. It runs from the downloaded file and shows stored results; it does not run new queries.

The retrieval engine is written in C++17 (`cpp/memcore.cpp`) and must be built once. It needs Python 3.11+, `pybind11` and a C++ compiler (MSVC on Windows, g++ or clang++ elsewhere). The optional hybrid method also needs `sentence-transformers` and downloads `bge-small-en-v1.5` on first use. If the package or the model is unavailable, the commands below skip that method. All commands run from the repository root.

```sh
pip install -r requirements.txt
python setup.py build_ext --inplace                        # builds tmem/_memcore
python -m experiments.fixture_benchmark example Q26
python -m tmem.ask "Why did R7's navigation fail?"         # needs a local llama-server, see below
python -m experiments.fixture_benchmark benchmark          # add --no-dense to skip the embedding model
python -m experiments.fixture_benchmark benchmark --json
python -m unittest discover -s tests -t . -v               # offline; stand-in embedder and scripted LLM
```

## Repository layout

| Folder | Contents |
| --- | --- |
| `tmem/` | The memory library: episodic memory (`memory.py`, on the C++ engine), semantic memory (`semantic.py`), dense embeddings, local-LLM client, evidence verifier, the question pipeline (`ask.py`) and battery knowledge (`bms.py`) |
| `cpp/` | The C++17 retrieval engine and its pybind11 bindings |
| `robofac/` | Adapter and benchmarks for the RoboFAC recorded robot failures (simulation and real-robot video) |
| `experiments/` | Benchmarks and dataset builders for the synthetic fixture, the verifier and the engine speed |
| `data/` | Inputs: the synthetic fixture, the verifier dataset and consolidated robot knowledge |
| `results/` | Benchmark reports (`*.md`) and the cached model answers behind them (`*.json`) |
| `docs/` | The browser demo and its template |
| `tests/` | Offline unit tests |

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
- **Neither gate can decide when evidence is absent.** On unrecorded symptoms, the lexical gate abstains in only 2/5 cases, because it passes any episode sharing a common word such as "robot" or "gripper". The best-matching episode for an unrecorded symptom scores 0.52–0.67 cosine similarity, which overlaps the 0.54–0.69 that paraphrase and sparse-wording queries score against their true target. The threshold sweep in `results/BENCHMARK.md` shows no value that wins on both. A cross-encoder reranker (`bge-reranker-base`, `python -m experiments.side_test_reranker`) does worse: true targets score 0.000–0.032, while the best episode for an unrecorded symptom scores up to 0.365. Deciding that a record does not support a query needs a verifier step (an NLI model or an LLM checking the cited evidence), which is the next step on the roadmap.

`results/BENCHMARK.md` has the per-group scores, the threshold sweep and a per-query record. The threshold was chosen on this fixture, which has no held-out split. The benchmark measures retrieval and reference traceability on constructed examples. Its sample size and design do not support generalisation claims about robot logs, semantic retrieval, or the correctness of causal explanations.

The robot fixtures are synthetic. The package includes no CognifyEV source files, raw CSVs, or credentials. The BMS importer was exercised locally against both of the earlier prototype's CSV files. It keeps every column other than `timestamp` and `module_id` as evidence, in file order, with units inferred from column suffixes (`_v`, `_a`, `_c`, `_pct`, `_ms`, `_kw`), and uses the original diagnostic flag as the outcome when available. The `bms` command answers structured queries only: module, optional outcome and cutoff, most recent first. For that legacy format, timestamps without offsets are interpreted as UTC. The importer uses the source filename and one-based data row number, excluding the header, as the reference.

```sh
python -m experiments.fixture_benchmark bms path/to/sample_bms_dataset.csv --module Module_A --before 2026-01-01T11:30:00Z --top 2
```

## Natural-language questions with a local LLM

`tmem/ask.py` lets you ask in plain English. A small local LLM handles language; the memory still handles identity, time and evidence, and the LLM never sees the whole memory.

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
python -m tmem.ask "Why did R7's grasp fail with a gripper encoder timeout near the blue tray?"
python -m experiments.nl_benchmark --model-label "Nemotron-3.5-Bolt-E4B Q4_K_M"   # writes results/NL_BENCHMARK.md
python -m experiments.verifier_benchmark --split dev    # compare verifier designs, fix the choice
python -m experiments.verifier_benchmark --split test   # run once on held-out fault types
python -m experiments.verifier_benchmark --report       # writes results/VERIFIER_BENCHMARK.md
```

`--reasoning-budget 0` matters: without it the model sometimes spends its token budget on hidden reasoning and returns no JSON. The client also retries once with a larger budget.

### Making a 4B model a reliable evidence checker

The first evidence check asked the model one question ("does this record support the question?") and it answered `supported: true/false` in its first output token. It matched on vague similarity: "battery voltage dropped and the robot shut down" was accepted for "a jaw encoder stopped reporting". To improve it without a bigger model, five designs were compared on a **separate labelled dataset** (`data/verifier_data.json`, built by `experiments/make_verifier_data.py`): 24 fault types split by type into dev and test halves, 144 question–record pairs each, where every question is paired with its true record, two deliberately similar "near" faults and one random fault.

| Design (see `tmem/verifier.py`) | Dev: wrong record accepted | **Test: true record accepted** | **Test: wrong record accepted** | Test: selection accuracy |
| --- | ---: | ---: | ---: | ---: |
| baseline: decide immediately | 25/108 | 25/36 | 30/108 | 0.58 |
| compare: describe both events, then decide | 35/108 | 27/36 | 38/108 | 0.54 |
| claims: link each symptom to a line or "none" | 34/108 | 34/36 | 40/108 | 0.60 |
| glossary: compare + definitions of terms in the record | 19/108 | 28/36 | 13/108 | 0.72 |
| **fewshot: compare + four worked examples** | **2/108** | **32/36** | **0/108** | **0.94** |

Selection accuracy is how `tmem/ask.py` uses the checker: for each question, pick the true record from three candidates, or abstain when it is not among them. The design was chosen on dev by a rule fixed beforehand (best dev selection accuracy) and then run once on the 12 held-out fault types. Full tables, including confidence-threshold policies and two combined designs, are in `results/VERIFIER_BENCHMARK.md`.

What it shows:

- **Worked examples matter far more than prompt structure for a 4B model.** Four short examples, two of them "shares the words *shut down* / *contact*, but is a different fault", cut wrong acceptances from 30/108 to 0/108 on fault types the examples never mention, while accepting more true records (32 vs 25 of 36).
- **Structure alone did not help.** Asking the model to describe both events before deciding looked best on a 16-pair probe built from the fixture, but was worse than the baseline on the larger set. Without the separate dataset, the wrong design would have been chosen.
- **Domain definitions help partly.** Looking up technical terms in a small component glossary (a stand-in for semantic memory) halved wrong acceptances, but recall stayed low.
- Token log-probabilities give a confidence for each verdict. Taking the most confident candidate above a tuned threshold did not beat "first accepted" for the few-shot design, so the simpler policy is used.

**End to end on the 33 fixture questions** (full report in `results/NL_BENCHMARK.md`):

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

## Recorded robot failures: RoboFAC

Everything above uses episodes written by hand. This section tests the memory on **recorded robot data that I did not write**: [RoboFAC](https://huggingface.co/datasets/MINT-SJTU/RoboFAC-dataset) (Ye et al., 2025, MIT licence). It contains ManiSkill runs of a Franka Panda arm in which a fault was injected into one subtask. The REFLECT dataset was the first choice, but its released files contain the failure labels without the recorded observations.

**Data used.** Six tasks (stack a cube, push and pull a cube, use an L-shaped tool to pull a cube, and two without injected-fault labels): 488 recorded runs. 299 of them failed and carry a labelled fault: the subtask where it was injected and the dataset's error category (*Position deviation*, *Orientation deviation*, *Grasping error*, *Timing error*). For 185 of those, the dataset also has a reference explanation. Every control step (20 Hz) records the arm's nine joint positions and velocities and the 3D pose of every object. `python -m robofac.download --to robofac_data` fetches the 85 MB of trajectories and labels (no video).

**From states to episodic memory** (`robofac/`):
1. **Kinematics.** Forward kinematics of the Panda (`kinematics.py`, published Denavit–Hartenberg parameters) gives the tool-tip position. Checked against the data: while a cube is held, the computed tip is 3.8 mm (median) from the cube's centre.
2. **Events and phases** (`events.py`). Rules turn the state stream into events (fingers closed, closed on nothing, cube lifted, cube slipped, cube released off target, cube pushed off line, tool lowered in the wrong place) and group them into subtask phases (reach, grasp, lift, move, place, push, pull). Each phase becomes one memory episode. Its observation lines quote the recorded numbers, for example *"At 2.75 s cubeA separated from the hand (3.1 cm from the tool tip) while the fingers were still 4.1 cm apart; it fell to 2.0 cm."* Each phase also gets a rule check ("ok" or "failed", with the symptom).
3. **One memory for all runs.** All 299 failed runs live in a single `Memory`: 1,390 episodes. A question about one run finds it through the memory's identity filter, as with the robots R7–R9 above.

**Question:** "Why did this run fail?" The answer must name the failing subtask and error category, with an explanation citing memory lines. Runs are split by episode number. Rule thresholds and prompts were designed on the dev half (152 runs). The test half (147 runs) was run once.

| Held-out test runs (147) | Subtask right | Error category right | **Both right** |
| --- | ---: | ---: | ---: |
| LLM reading a numeric log of the run (no memory) | 52 | 57 | 20 (14%) |
| LLM reading the run's memory episodes | 59 | 102 | 34 (23%) |
| LLM reading memory episodes + rule checks | 88 | 123 | 70 (48%) |
| Rules alone | 119 | 135 | 112 (76%) |
| **Rules decide, LLM explains (chosen on dev)** | **120** | **136** | **113 (77%)** |

| Explanations vs. the dataset's reference (89 test runs) | Same cause | Partly | Different |
| --- | ---: | ---: | ---: |
| LLM reading the numeric log | 12 | 29 | 48 |
| Rules alone (template sentence) | 61 | 22 | 6 |
| **Rules decide, LLM explains** | **71** | **13** | **5** |

An example explanation (fault: loose grip in StackCube): *"The robot attempted to grasp cube A … the fingers did not squeeze the object as required [obs-3]. Although the gripper closed to 4.1 cm [obs-2], this insufficient grip caused the task to fail."* The dataset's reference says that the gripper "did not apply sufficient force to tightly grasp the red cube". Full tables, including per-fault results and the dev split, are in `results/ROBOFAC_BENCHMARK.md`.

What it shows:

- **Structured memory is what makes the LLM useful.** On the same runs, the 4B model goes from 20/147 (numeric log) to 34 (memory episodes) to 70 (episodes plus rule checks).
- **For deciding, rules beat the 4B model; for explaining, the LLM adds value.** Given the rule checks, the LLM still overrules correct findings. It has a strong bias to blame the first phase ("reach") because of ordinary numbers it cannot judge. A prompt that told it to trust the rule checks did not fix this on dev (60 vs 69), so the chosen design lets the rules decide and the LLM explain. That design names the same cause as the reference in 71/89 test runs, against 61 for the rules' template sentence. This is the split described for the target lab: structured memory representations, rule-based methods, and an LLM for language.
- **The remaining errors are mostly cause-vs-symptom.** When a fault injected in one subtask only becomes visible in a later one, the rules locate the symptom. Examples: an offset during the approach that shows when the gripper closes, or a sideways grasp offset on a cube that only shows as a bad stack. Faults with no clear signal in the state data also stay unsolved: a rotated approach to the tool (0/2).

Caveats: the runs are simulated, not from a physical robot. The rule thresholds were set by me on the dev half. The reference explanations come from the dataset's annotation pipeline. The explanation judge is the same 4B model that wrote the LLM explanations, and the rules' template is judged by it as a control. The dataset also has a real-robot (SO-100) split, but its recordings are video only; it is the next step (captioning frames with a vision model).

```sh
python -m robofac.download --to robofac_data       # 85 MB, trajectories and labels only (real-robot videos: see below)
python -m robofac.benchmark --split dev            # needs llama-server; caches answers in results/robofac_runs.json
python -m robofac.benchmark --split test
python -m robofac.explain_eval --split test        # judges explanations against the references
python -m robofac.benchmark --report               # writes results/ROBOFAC_BENCHMARK.md
```

Set `ROBOFAC_DATA` if the data is not in `./robofac_data`.

### Real-robot recordings: from captions to tracked state

RoboFAC's real-robot split is a low-cost SO-100 arm filmed by two cameras. Its recordings are **video only**: no joint or object states. `robofac/realworld.py` builds episodic memory from the overhead camera, as REFLECT does. Eight frames per run are described by the same local model with its vision projector (Nemotron-3.5-Bolt-E4B plus its mmproj file, served by llama.cpp), and each description becomes a timestamped episode, for example *"At 1.3 s the camera saw: the gripper is above the objects and is open; it is not holding an object. The red cube is on the table."* The robot's task plan is part of its memory.

Tested on 120 labelled failures from two tasks (stack a cube, put a cube in a box). The model chooses the error type from the dataset's options and the failing step from the robot's own plan. The dataset's own subtask options mix in subtasks of other tasks, so in most runs only one option belongs to the plan, which makes that question trivial.

| 120 real-robot failures | Error type right | Failing plan step right | Both right |
| --- | ---: | ---: | ---: |
| Always each task's most common label | 80 | 80 | 40 |
| Model looking at the 8 frames directly | 63 | 24 | 10 |
| Model answering from its caption memory | 42 | 1 | 0 |

Explanations naming the same cause as the dataset's reference: 21/120 looking at frames directly, 13/120 from caption memory.

**Both are below guessing the most common label.** The reason is visible in the memory. A frame-by-frame description at this model size records the scene coarsely ("the gripper is above the objects and is open") and drops the detail that decides the label: the gripper sitting a few centimetres off the cube. The answer is then internally consistent but wrong. For example: *"the gripper never successfully grasped the red cube; all camera observations from f1 to f8 show the gripper open"*, while the reference says the gripper was misaligned to the right during the reach. Looking at the frames directly notices the misalignment more often, but still places it in the wrong step.

**Structured state instead of captions.** Two attempts:

1. **Fixed questions to the vision model** (where is the cube, is the gripper open, where is the gripper relative to the cube; JSON-constrained choices). This failed in a test on two runs: the 4B model answered "not visible" for nearly every frame, even when the red cube was plainly in view.
2. **Measuring the scene** (`robofac/track.py`, `robofac/track_features.py`). The overhead view is high-contrast: a red cube, a brown box or green cube, a white arm, a grey mat. Colour segmentation follows the red cube and the target in every third frame (about 100 per run). An erosion step removes the arm's thin red cable. The track becomes three timestamped episodes with distances in cube widths, for example *"At 9.7 s the red cube rested 4.9 cube widths from where it started. It ended 2.5 cube widths from the box, not on the inside of the box."* No model and no labels are involved; the thresholds are colour ranges.

Three rules over the tracked state, set on the dev half (even episode numbers):
- The cube was carried towards the target but not onto it → the put-down/stack step failed, Position deviation.
- It moved only a little (picked up and slipped) → the reach step, Grasping error.
- It never moved (the gripper missed) → the reach step, Position deviation.

The test half (60 runs) was run once:

| 60 held-out real-robot failures | Both right | Explanation: same cause as the reference |
| --- | ---: | ---: |
| Always each task's most common label | 20 | |
| *(earlier)* model looking at the frames directly | 5 of 60 (10 of 120) | 11 of 60 (21 of 120) |
| *(earlier)* LLM on caption memory | 0 | 7 of 60 (13 of 120) |
| LLM deciding from the tracked-state memory | 9 | 21 |
| Rules on the tracked state | 39 | 13 |
| **Rules decide, LLM explains** | **39** | **25** |

The earlier rows are halves of the 120-run results above, for comparison. On the dev half the rules got 45/60.

An example (cube in box, labelled a put-down position deviation): *"The robot was attempting to put the cube in the box, but the recorded states show the cube ended 2.0 cube widths from the box, not inside it."* The reference says that the gripper "did not successfully align the cube directly above the box", so the cube fell outside it.

What it shows:

- **The same lesson as in simulation: episodic memory is only as good as what it stores.** With coarse captions, nothing beats guessing. With measured object positions, rules get 39/60 against 20/60 for guessing.
- **The same division of labour works on real video too.** The 4B LLM still decides badly from the tracked memory (9/60; it rarely picks the right plan step). But explaining the rules' decision, it names the reference cause in 25/60 runs, against 13 for the rules' template sentence.
- **Limits:** colour tracking depends on this simple, high-contrast scene. With one overhead camera, "picked up and slipped" and "missed" are told apart only by how far the cube moved; that is where most errors remain.

**Second camera and gripper tracking** (`robofac/track2.py`, run with `--v2`). The right-front camera adds height: how far the red cube rose above where it rested. The overhead camera adds the gripper tip, the point of the white arm farthest from where the arm enters the image, and how close it came to the cube before the cube was disturbed. Both go into the episodes, for example *"The side camera saw the red cube rise at most 3.4 cube widths above where it rested."* The rule for "picked up and slipped" now also fires when the cube rose at least 0.4 cube widths. Rule variants were compared on dev, where all were within one run of each other (45–46/60).

| 60 held-out real-robot failures | Both right | Explanation: same cause as the reference |
| --- | ---: | ---: |
| Overhead tracking, rules decide, LLM explains | 39 | 25 |
| **+ side-camera lift and gripper tip** | **42** | **32** |
| LLM deciding from the v2 memory | 5 | 20 |

- **The extra evidence helps the explanations more than the decisions.** With the cube's height in memory, explanations name the reference cause in 32/60 runs instead of 25. Decisions improve by 3 runs.
- **What did not work:** the overhead gripper-tip estimate does not separate "missed" from "slipped": its closest approach is 0.2–1.0 cube widths in both. A side-view fingertip probe picked static white parts of the robot instead of the fingertips. Measuring how the gripper is aligned with the cube needs a proper arm or keypoint detector; colour masks are not enough for it. Several "grasping error" runs look physically like misses (the cube neither rises nor moves), so they may not be separable from the video at all.

```sh
python -m robofac.realworld caption        # caption memory; needs llama-server started with --mmproj
python -m robofac.realworld benchmark      # writes results/ROBOFAC_REALWORLD.md
python -m robofac.realworld judge
python -m robofac.realworld_state track      # colour tracking, cached in results/robofac_tracks.json
python -m robofac.realworld_state benchmark  # writes results/ROBOFAC_REALWORLD_STATE.md
python -m robofac.realworld_state benchmark --v2   # adds the side camera and the gripper tip (results/robofac_tracks2.json)
```

## Semantic memory: from experiences to knowledge

Episodic memory records what happened in one run. Semantic memory (`tmem/semantic.py`) holds what is generally true: entities, their aliases and definitions, normal operating ranges, limits, and which causes usually lie behind a symptom. **Every fact carries provenance**: either a document and page, or the episodes it was consolidated from, with a support count. Observation lines are linked to entities by alias matching, so an answer can cite an episode line together with the general fact about the thing it mentions.

**Robot knowledge, consolidated from experience** (`robofac/consolidate.py`, from the 152 dev runs only, `data/robofac_knowledge.json`):

- **Normal ranges** (15 facts). For each task and measured signal: the range seen in fault-free experience, meaning every phase of successful runs plus the phases before the injected fault in failed runs. Later phases are excluded because they show the fault's knock-on effects. Example: *"In 25 earlier fault-free StackCube phases, the finger opening while holding the object was 3.7–3.9 cm."*
- **Causes behind symptoms** (22 facts). For each task and rule symptom: the confirmed causes in past runs, with counts. Example: *"In 13 earlier StackCube runs where the first rule-flagged step was 'reach' (position offset at approach), the confirmed cause was grasp / Position deviation in 10; reach / Position deviation in 3."*

| Held-out test runs (147) | Both right |
| --- | ---: |
| LLM decides from episodes + rule checks | 70 |
| **LLM decides from episodes + rule checks + semantic knowledge** | **101** |
| Rules decide, LLM explains | 113 |
| Rules + consolidated causes decide, LLM explains | 114 |

| Explanations vs. the dataset's reference (89 test runs) | Same cause | Partly | Different |
| --- | ---: | ---: | ---: |
| Rules decide, LLM explains | 71 | 13 | 5 |
| **Rules + consolidated causes decide, LLM explains** | **74** | **12** | **3** |

What it shows:

- **Knowledge fixes the weakness the 4B model had.** It could not tell an ordinary number from an unusual one, so it kept blaming the approach phase. With normal ranges and past causes in its context, it gets 101 runs right instead of 70, and cites a knowledge fact in 146/147 answers. That is a 31-run gain from knowledge alone, with the same model and the same episodes.
- **Consolidated causes are a trade-off, not a free gain.** Mapping a symptom to its most common past cause (at least 3 cases, one cause behind at least 60 percent, both fixed in advance) fixes all 9 StackCube grasp-offset runs, up from 3. But it now misses the 6 reach-offset runs that share the same symptom, down from 5 right to 0: net +1. The knowledge keeps the 10:3 split, so an answer can say which alternative is possible. Telling those two apart needs evidence that is not in the recorded states.
- When the rules decide, the explainer cites knowledge in only 1/147 answers, because its prompt does not ask for it. The best explanation scores still come from that configuration (74/89 same cause).

**Battery knowledge, linked to the CognifyEV knowledge graph** (`tmem/bms.py`, local only). Semantic memory is built from the CognifyEV GraphRAG pipeline's unified ontology (46 classes and their synonyms as entity types and aliases). Seven protection limits and ratings are read from the BMS datasheet PDF, each with its page: over- and under-temperature, overcharge and over-discharge per cell, short circuit, and continuous and peak current. Flagged readings in a BMS log are explained against both the datasheet limits and normal ranges learned from the unflagged readings. On the prototype's sample log, both flags fall within every datasheet limit (so they are not protection trips). But compared with experience, the first coincides with a cell temperature of 38.2 °C, above the 25.5–31.4 °C seen in 78 unflagged readings and up from 28.3 °C five minutes earlier, and with an anomaly score of 99 percent. The datasheet and the ontology belong to the CognifyEV project, and the datasheet is marked confidential, so the generated knowledge stays in `data/bms_knowledge.local.json`, which is git-ignored (`*.local.json`). Only the code is in this repository.

```sh
python -m robofac.consolidate                       # dev runs -> data/robofac_knowledge.json
python -m robofac.benchmark --split test --configs llm-memory+rules+knowledge rules+knowledge+llm-explain
python -m tmem.bms build --ontology path/to/unified_ontology.json --datasheet path/to/BMS_Datasheet.pdf
python -m tmem.bms explain path/to/bms_log.csv
```

## C++ memory engine

The retrieval engine (identity and time filters, per-robot time chains, the evidence gate, BM25 ranking, and tokenization of every episode at ingestion) is written in C++17 (`cpp/memcore.cpp`) and bound to Python with pybind11 as `tmem._memcore`. `tmem/memory.py` keeps the Python API (`Episode`, `Query`, `Memory`, evidence rendering) and hands storage and ranking to the engine. The hybrid strategy takes its candidates and BM25 scores from the engine and adds dense similarity and rank fusion in Python.

**Same answers as the original Python engine.** The project started with a pure-Python engine. Before it was removed, its rankings were recorded for 10 random memories × 30 random queries × 3 strategies × 3 result limits (`tests/golden_retrieval.json`, 2,700 rankings). `tests/test_memcore.py` checks that the C++ engine reproduces every one, including ties, timezone offsets and exclusive cutoffs. All benchmark reports in `results/` were regenerated with the C++ engine and are unchanged.

**Speed** (`python -m experiments.bench_memcore`): a synthetic lifelong memory of 100 robots over a year, with three observation lines per episode from a 2,000-word vocabulary. Median of 200 queries, on a laptop CPU (MSVC 2026, `/O2`):

| Episodes | Engine | Build (s) | Latest failure before *t* (ms) | Symptom search, one robot (ms) | Full-text search, all robots (ms) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 10,000 | Python (removed) | 0.3 | 0.08 | 0.23 | 19.0 |
| 10,000 | **C++** | **0.1** | **0.01** | **0.01** | **0.8** |
| 100,000 | Python (removed) | 3.2 | 1.28 | 3.72 | 284 |
| 100,000 | **C++** | **1.7** | **0.08** | **0.09** | **12.4** |
| 1,000,000 | **C++** | **19.5** | **1.05** | **1.08** | **148** |

The Python rows were measured with the last pure-Python version (commit `efca559`). Queries are 15–40 times faster, and building the memory is about twice as fast, because each episode is tokenized once, in C++. With a million episodes, a robot-and-time question answers in about 1 ms. The latest-before-*t* query still walks a robot's chain linearly; a time-sorted index with binary search would make it logarithmic.

```sh
python setup.py build_ext --inplace
python -m unittest tests.test_memcore -v
python -m experiments.bench_memcore --sizes 10000 100000 1000000
```

## Roadmap: towards episodic and semantic long-term memory

The goal is a memory that a robot can query to find the right past experience, for example to understand why an action failed, and explain it in natural language with verifiable evidence.

1. **Evidence verification on real data.** The few-shot check works on constructed cases (0/108 wrong acceptances on held-out fault types). Next: run it on the RoboFAC episodes and on independently written questions, compare other local models, and replace the hand-written glossary with semantic memory.
2. **Real-robot recordings and causes.** On the real SO-100 videos, tracked object state works where captions failed (39/60 vs 0/60, see above). The second camera (cube height) raised it to 42/60 and the explanations to 32/60. Next: a keypoint detector for gripper alignment, which colour masks could not measure; cover the other four real-robot tasks; and separate *cause* from *symptom* by looking back through earlier episodes for a deviation that explains a later failure.
3. **Memory schema modelled on robot memory systems.** Organise snapshots as memory → segment → entity → timestamped snapshot. The C++ engine with Python bindings exists (see above); next is a time-sorted index.
4. **Semantic memory: next steps.** Consolidation from experience and the datasheet link work (see above). Next: separate the ambiguous symptoms with more evidence, have the explainer cite knowledge, extract robot-component knowledge from manuals with the CognifyEV ontology pipeline, and forget low-value episodic detail under a memory budget once it has been consolidated.
5. **Hierarchical summaries and natural-language answers.** Summarise events → episodes → sessions, let an LLM agent search that hierarchy with tools, and verbalise answers that cite every observation they use.
6. **Evaluation at scale.** Measure accuracy, faithfulness, abstention, tokens and latency as the recorded history grows from an hour to a week, against flat RAG and full-context baselines.

## Files

| File | Purpose |
| --- | --- |
| `tmem/memory.py` | Episodic memory API: episodes, queries, retrieval strategies, rank fusion and evidence rendering, on the C++ engine |
| `cpp/memcore.cpp`, `setup.py` | C++17 retrieval engine with pybind11 bindings, and its build script |
| `tmem/dense.py` | Optional sentence-embedding adapter for the hybrid method |
| `tmem/llm.py` | Standard-library client for a local `llama-server` (OpenAI-compatible API, JSON-schema output) |
| `tmem/ask.py` | Natural-language pipeline: parse, retrieve, verify, answer with checked citations |
| `tmem/verifier.py` | Evidence-verifier designs (baseline, compare, claims, glossary, few-shot) and confidence from token log-probabilities |
| `tmem/semantic.py` | Semantic memory: entities with aliases, facts with provenance (document page or source episodes), linking to episodes |
| `tmem/bms.py` | BMS CSV importer, and battery semantic memory from the CognifyEV ontology and a datasheet PDF (local output only) |
| `tmem/paths.py` | Repository paths; `ROBOFAC_DATA` sets where the RoboFAC files are |
| `experiments/fixture_benchmark.py` | Synthetic robot fixture: examples, evaluation, per-group scores, threshold sweep; BMS CSV queries |
| `experiments/build_demo.py` | Regenerates `docs/Temporal_Memory_Demo.html` and `results/BENCHMARK.md` from `docs/demo_template.html` |
| `experiments/nl_benchmark.py` | Benchmarks the question pipeline on the 33 fixture questions |
| `experiments/make_verifier_data.py`, `experiments/verifier_benchmark.py` | Builds the separate verifier dataset and runs the verifier designs on it |
| `experiments/side_test_reranker.py` | Reproduces the cross-encoder answerability check quoted above |
| `experiments/bench_memcore.py` | Engine speed benchmark |
| `robofac/kinematics.py` | Franka Panda forward kinematics (tool-tip pose, finger width) |
| `robofac/events.py` | Rules: recorded state stream → events → subtask phases with quoted numbers and a rule check |
| `robofac/adapter.py` | RoboFAC runs → memory episodes, with ground-truth fault labels and a dev/test split |
| `robofac/benchmark.py`, `robofac/explain_eval.py` | "Why did this run fail?" benchmark, and judging explanations against the dataset's references |
| `robofac/consolidate.py` | Dev runs consolidated into normal ranges and causes behind symptoms |
| `robofac/realworld.py` | Real-robot (SO-100) videos: frame descriptions by the local vision model as episodic memory |
| `robofac/track.py`, `robofac/track2.py`, `robofac/track_features.py`, `robofac/realworld_state.py` | Colour tracking of the cube, target, gripper tip and cube height; tracked-state episodes, rules and benchmark |
| `robofac/download.py` | Fetches the trajectories and labels from Hugging Face |
| `data/fixtures.json`, `data/verifier_data.json`, `data/robofac_knowledge.json` | Synthetic episodes and queries, the verifier dataset, consolidated robot knowledge |
| `results/*.md`, `results/*.json` | Benchmark reports and the cached answers, judgements, captions and tracks behind them |
| `tests/` | Offline tests: memory, C++ engine (golden rankings), question pipeline, verifier, semantic memory, RoboFAC helpers |

## License

MIT. See `LICENSE`.
