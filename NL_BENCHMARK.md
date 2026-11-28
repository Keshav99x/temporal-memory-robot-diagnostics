# Natural-language layer benchmark

Local LLM: NVIDIA-Nemotron-3.5-Bolt-E4B-4GB (Q4_K_M, RTX 4060 Laptop 8 GB) via llama.cpp `llama-server`, temperature 0, JSON-schema constrained output. Retrieval: hybrid (graph + BM25 + dense), up to 3 candidates. 33 synthetic questions, one per fixture case.

## End-to-end correctness

Correct = the answer cites an expected episode, or the system abstains on a no-match case.

| Group | oracle | oracle+verify | llm | llm+verify |
| --- | ---: | ---: | ---: | ---: |
| Identity | 8/8 | 8/8 | 8/8 | 8/8 |
| Time and outcome | 8/8 | 8/8 | 8/8 | 8/8 |
| Sparse wording | 2/2 | 1/2 | 1/2 | 1/2 |
| Missing evidence | 6/6 | 6/6 | 6/6 | 6/6 |
| Paraphrase | 3/4 | 2/4 | 3/4 | 2/4 |
| Unrecorded symptom | 0/5 | 4/5 | 1/5 | 4/5 |
| **All** | 27/33 | 29/33 | 27/33 | 29/33 |

## Question parsing (LLM vs. gold fields)

| Field | Correct |
| --- | ---: |
| subject | 33/33 |
| action | 33/33 |
| outcome | 33/33 |
| before | 33/33 |
| has_text | 33/33 |
| all fields | 33/33 |

## Cost of the full system (llm+verify)

- LLM calls per question: mean 3.0 across all configurations; full system alone: mean 2.3 (including parsing).
- Wall time per question (parse + retrieve + verify + answer): median 2.9 s, max 5.2 s.

## Errors of the full system

- **Q18** (Sparse wording): expected E04, got E03. Rejected by verifier: E04.
- **Q25** (Paraphrase): expected E03, got abstained. Rejected by verifier: E04, E01, E03.
- **Q28** (Paraphrase): expected E05, got abstained. Rejected by verifier: E05.
- **Q29** (Unrecorded symptom): expected abstention, got E01. Rejected by verifier: E03.

## Example answers (full system)

- **Q01** — *Why did R7's grasp fail with a gripper encoder timeout near the blue tray?*  
  At 2027-01-10T09:00:00Z, the jaw encoder stopped reporting during closure, and the controller logged an encoder timeout [E01/obs-2]. The grasp failed at 2027-01-10T09:00:00Z [E01/obs-1]. The recorded observations do not state why the grasp failed. `E01/obs-1, E01/obs-2`
- **Q14** — *What was R9's last grasp before 12:00 Central European Time (UTC+01:00)?*  
  A grasp by robot R9 was recorded at 2027-01-10T10:15:00Z. This grasp was a failure. (E11/obs-2) `E11/obs-2`
- **Q26** — *R7's navigation failed. Did its range sensor freeze and the platform halt?*  
  The lidar scan stalled at 2027-01-10T09:45:00Z. The navigation controller stopped the base at 2027-01-10T09:45:00Z. (E07/obs-2) `E07/obs-2`

The questions and gold fields were written for this benchmark; there is no held-out set. Treat the numbers as a smoke test of the pipeline, not as an estimate of accuracy on real robot logs.
