# Evidence-verifier benchmark

Does a recorded episode support a question? Measured with the local 4B model (NVIDIA-Nemotron-3.5-Bolt-E4B-4GB, Q4_K_M, llama.cpp) on `verifier_data.json`: 24 fault types, split by type into 12 dev and 12 test types (144 question-record pairs each: 36 true records, 72 near faults chosen to share wording or subsystem, 36 random faults). The dataset is separate from `fixtures.json`. Designs are described in `verifier.py`.

- **True record accepted**: recall on the 36 matching pairs.
- **Wrong record accepted**: false accepts on the 108 non-matching pairs; for a robot, the error that produces a confident wrong answer.
- **Selection**: how `ask.py` uses the verifier. For each question, one 3-candidate set with the true record and two near faults, and one set without it (two near faults and a random fault); correct = pick the true record, or abstain when it is absent. *first accepted* takes the first candidate the verifier accepts; *best score* takes the most confident candidate if P(supported) clears a threshold tuned on dev.

Choice rule, fixed before the test run: highest dev selection accuracy, ties to fewer wrong accepts. Chosen: **fewshot** with the **first** policy.

### dev split

| Design | True record accepted | Wrong record accepted | …of which near faults | Balanced acc. | Selection: first accepted | Selection: best score (threshold) | s / call |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 27/36 | 25/108 | 14/72 | 0.759 | 0.583 | — | 0.68 |
| compare | 32/36 | 35/108 | 20/72 | 0.782 | 0.583 | 0.667 (0.70) | 1.40 |
| claims | 35/36 | 34/108 | 22/72 | 0.829 | 0.597 | — | 1.40 |
| glossary | 27/36 | 19/108 | 11/72 | 0.787 | 0.639 | 0.667 (0.55) | 1.40 |
| **fewshot** | 33/36 | 2/108 | 1/72 | 0.949 | 0.931 | 0.931 (0.50) | 1.52 |
| claims_all | 11/36 | 7/108 | 4/72 | 0.620 | 0.569 | — | — |
| vote | 31/36 | 13/108 | 9/72 | 0.870 | 0.778 | 0.778 (0.50) | — |

### test split

| Design | True record accepted | Wrong record accepted | …of which near faults | Balanced acc. | Selection: first accepted | Selection: best score (threshold) | s / call |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 25/36 | 30/108 | 17/72 | 0.708 | 0.583 | — | 0.76 |
| compare | 27/36 | 38/108 | 26/72 | 0.699 | 0.542 | 0.542 (0.70) | 1.47 |
| claims | 34/36 | 40/108 | 25/72 | 0.787 | 0.597 | — | 1.51 |
| glossary | 28/36 | 13/108 | 9/72 | 0.829 | 0.722 | 0.694 (0.55) | 1.40 |
| **fewshot** | 32/36 | 0/108 | 0/72 | 0.944 | 0.944 | 0.944 (0.50) | 1.65 |
| claims_all | 11/36 | 4/108 | 4/72 | 0.634 | 0.597 | — | — |
| vote | 27/36 | 18/108 | 11/72 | 0.792 | 0.694 | 0.708 (0.50) | — |

Caveats: one author wrote the templates, labels, few-shot examples and glossary, so the set measures the verifier on constructed cases, not on real robot logs. The few-shot examples and glossary were written with the dev fault types in view; the test types were not used for any design decision. A few labels are arguable (for example, "arm hit something on the way" against a record of excess contact force while lowering onto a table is labelled a non-match).
