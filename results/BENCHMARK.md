# Temporal Memory for Robot Diagnostics

## Offline benchmark

| Retrieval method | Top 1 | Top 3 | No-match abstention | Evidence quoted verbatim |
| --- | ---: | ---: | ---: | ---: |
| Text BM25 | 11/22 | 18/22 | 0/11 | 68/68 |
| Filtered rows + BM25 | 16/22 | 16/22 | 8/11 | 43/43 |
| Temporal graph + BM25 | 16/22 | 16/22 | 8/11 | 43/43 |
| Temporal graph + BM25 + dense | 19/22 | 19/22 | 8/11 | 49/49 |

Top 1 and Top 3 measure episode retrieval on answerable cases. Abstention is scored on the no-match cases.
The verbatim column is an integrity check on the renderer: quoted text and IDs come straight from the store, so it holds by construction. It does not measure whether the evidence answers the query.
All methods use the same documents and BM25 implementation. The constrained methods apply the same identity and time rules.
The flat control shows whether the graph itself changes ranking. The fixtures are synthetic and designed for this demonstration.
The hybrid method also accepts an episode whose closest observation has cosine similarity ≥ 0.60 to the query (BAAI/bge-small-en-v1.5), and fuses the BM25 and dense rankings with reciprocal-rank fusion.

## Correct at rank one, by case group

A case counts as correct when the top episode is expected, or when the method abstains on a no-match case.

| Group | Text BM25 | Filtered rows + BM25 | Temporal graph + BM25 | Temporal graph + BM25 + dense |
| --- | ---: | ---: | ---: | ---: |
| Identity | 7/8 | 8/8 | 8/8 | 8/8 |
| Time and outcome | 2/8 | 8/8 | 8/8 | 8/8 |
| Sparse wording | 1/2 | 0/2 | 0/2 | 1/2 |
| Missing evidence | 0/6 | 6/6 | 6/6 | 6/6 |
| Paraphrase | 1/4 | 0/4 | 0/4 | 2/4 |
| Unrecorded symptom | 0/5 | 2/5 | 2/5 | 2/5 |

## Dense threshold sweep (hybrid method)

The threshold trades paraphrase recall against abstention on symptoms that were never recorded. It was chosen on this fixture, which has no held-out split, so read the trend rather than one value.

| Threshold | Identity | Time and outcome | Sparse wording | Missing evidence | Paraphrase | Unrecorded symptom |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.50 | 8/8 | 8/8 | 2/2 | 6/6 | 3/4 | 0/5 |
| 0.55 | 8/8 | 8/8 | 1/2 | 6/6 | 2/4 | 1/5 |
| 0.58 | 8/8 | 8/8 | 1/2 | 6/6 | 2/4 | 1/5 |
| 0.60 (default) | 8/8 | 8/8 | 1/2 | 6/6 | 2/4 | 2/5 |
| 0.62 | 8/8 | 8/8 | 0/2 | 6/6 | 2/4 | 2/5 |
| 0.65 | 8/8 | 8/8 | 0/2 | 6/6 | 1/4 | 2/5 |
| 0.70 | 8/8 | 8/8 | 0/2 | 6/6 | 0/4 | 2/5 |

## Temporal graph + BM25: errors at rank one

- **Q17** — R7 lost hold of a soft object. Expected E03, retrieved abstained.
- **Q18** — R7 stopped at the edge of its allowed reach. Expected E04, retrieved abstained.
- **Q25** — R7's item squeezed out of the fingers. Expected E03, retrieved E04.
- **Q26** — R7's range sensor froze. Expected E07, retrieved abstained.
- **Q27** — R9 was fooled by a shiny material. Expected E11, retrieved abstained.
- **Q28** — R8's hand position sensor stopped responding. Expected E05, retrieved abstained.
- **Q29** — R7 never logged a battery shutdown. Expected abstention, retrieved E03.
- **Q30** — R9 never logged a broken finger. Expected abstention, retrieved E11.
- **Q32** — R7 never logged a lost operator connection. Expected abstention, retrieved E01.

## Temporal graph + BM25 + dense: errors at rank one

- **Q18** — R7 stopped at the edge of its allowed reach. Expected E04, retrieved abstained.
- **Q25** — R7's item squeezed out of the fingers. Expected E03, retrieved E04.
- **Q27** — R9 was fooled by a shiny material. Expected E11, retrieved abstained.
- **Q29** — R7 never logged a battery shutdown. Expected abstention, retrieved E03.
- **Q30** — R9 never logged a broken finger. Expected abstention, retrieved E11.
- **Q32** — R7 never logged a lost operator connection. Expected abstention, retrieved E01.

## Per-case results

| Case | Expected | Text BM25 | Filtered rows + BM25 | Temporal graph + BM25 | Temporal graph + BM25 + dense |
| --- | --- | --- | --- | --- | --- |
| Q01 · R7's gripper encoder timeout | E01 | E05, E01, E02 | E01, E04, E03 | E01, E04, E03 | E01, E04, E03 |
| Q02 · R8's gripper encoder timeout | E05 | E05, E01, E02 | E05 | E05 | E05 |
| Q03 · R7's shelf contact limit | E09 | E09, E10, E04 | E09 | E09 | E09 |
| Q04 · R9 lost the shelf reference marker | E14 | E14, E09, E11 | E14 | E14 | E14 |
| Q05 · R9's reflective cup grasp | E11 | E11, E15, E14 | E11 | E11 | E11 |
| Q06 · R7's navigation stopped on a lidar stall | E07 | E07, E08, E16 | E07 | E07 | E07 |
| Q07 · R8 navigated around a cart | E08 | E08, E16, E13 | E08 | E08 | E08 |
| Q08 · R8 could not plan around a cart | E13 | E13, E08, E07 | E13 | E13 | E13 |
| Q09 · Latest R7 grasp failure before 09:35 UTC | E03 | E04, E03, E13 | E03, E01 | E03, E01 | E03, E01 |
| Q10 · Latest R7 grasp failure before 09:20 UTC | E01 | E03, E04, E01 | E01 | E01 | E01 |
| Q11 · Latest R7 grasp failure overall | E04 | E04, E01, E03 | E04, E03, E01 | E04, E03, E01 | E04, E03, E01 |
| Q12 · Latest R7 grasp of any outcome | E12 | E12, E02, E01 | E12, E04, E03 | E12, E04, E03 | E12, E04, E03 |
| Q13 · Latest R8 navigation before 10:30 UTC | E08 | E12, E08, E13 | E08 | E08 | E08 |
| Q14 · Latest R9 grasp before 12:00 UTC+01:00 | E11 | E15, E01, E11 | E11 | E11 | E11 |
| Q15 · R7 successfully grasped before 10:00 UTC | E02 | E08, E15, E12 | E02 | E02 | E02 |
| Q16 · Latest navigation failure across all robots | E13 | E07, E13, E08 | E13, E07 | E13, E07 | E13, E07 |
| Q17 · R7 lost hold of a soft object | E03 | E14, E04, E01 | Abstained | Abstained | E03 |
| Q18 · R7 stopped at the edge of its allowed reach | E04 | E04, E01, E03 | Abstained | Abstained | Abstained |
| Q19 · Unknown robot with familiar symptoms | Abstain | E05, E01, E02 | Abstained | Abstained | Abstained |
| Q20 · R9 has no recorded navigation | Abstain | E08, E16, E07 | Abstained | Abstained | Abstained |
| Q21 · R7 had no successful placement | Abstain | E10, E09, E12 | Abstained | Abstained | Abstained |
| Q22 · R7 had no recorded failure before the first episode | Abstain | E01, E04, E03 | Abstained | Abstained | Abstained |
| Q23 · No episodes record a drill operation | Abstain | E09, E04, E03 | Abstained | Abstained | Abstained |
| Q24 · R8 had no failed navigation before 10:30 UTC | Abstain | E13, E12, E08 | Abstained | Abstained | Abstained |
| Q25 · R7's item squeezed out of the fingers | E03 | E04, E06, E10 | E04 | E04 | E04 |
| Q26 · R7's range sensor froze | E07 | E04, E07, E16 | Abstained | Abstained | E07 |
| Q27 · R9 was fooled by a shiny material | E11 | E11, E15, E14 | Abstained | Abstained | Abstained |
| Q28 · R8's hand position sensor stopped responding | E05 | E02, E01, E07 | Abstained | Abstained | E05 |
| Q29 · R7 never logged a battery shutdown | Abstain | E07, E03, E12 | E03 | E03 | E03, E01 |
| Q30 · R9 never logged a broken finger | Abstain | E11, E15, E14 | E11 | E11 | E11 |
| Q31 · R8 never logged an overheated wheel motor | Abstain | E13, E08, E07 | Abstained | Abstained | Abstained |
| Q32 · R7 never logged a lost operator connection | Abstain | E01, E14, E09 | E01 | E01 | E01 |
| Q33 · R8 never logged a vacuum seal leak | Abstain | E06, E13, E05 | Abstained | Abstained | Abstained |
