# RoboFAC real-robot (SO-100) failures


The real-robot recordings are videos only. Frames are sampled and described
by the local vision-language model (Nemotron-3.5-Bolt-E4B with its vision
projector, served by llama.cpp); each description becomes a timestamped episode
in the run's memory, like REFLECT's sensory summary. The robot's task plan
(the dataset's subtask list) is part of its memory too.

Questions: the error type (from the dataset's options), the failing step of the
robot's own plan, and a free-text explanation scored against the dataset's
reference explanation. The dataset's own "failing subtask" options mix in
subtasks of other tasks, so in most runs only one option belongs to the run's
plan; choosing among the plan's own steps is the harder and more informative
question. The labelled failing subtask is mapped to the plan step it matches.


| Real SO-100 robot failures (120 runs, 2 tasks) | Error type right | Failing plan step right | Both | s / run |
| --- | ---: | ---: | ---: | ---: |
| always each task's most common label | 80/120 | 80/120 | 40/120 | |
| vlm-direct | 63/120 | 24/120 | 10/120 | 5.1 |
| memory-llm | 42/120 | 1/120 | 0/120 | 6.9 |

Answers given (error type):

- vlm-direct: {'Position deviation.': 77, 'Grasping error.': 42, 'Orientation deviation.': 1}
- memory-llm: {'Grasping error.': 102, 'Position deviation.': 18}
- labels: {'Position deviation.': 80, 'Grasping error.': 40}

| Explanation vs. the dataset's reference (judged by the same local model) | same cause | partly | different |
| --- | ---: | ---: | ---: |
| vlm-direct | 21/120 | 24/120 | 75/120 |
| memory-llm | 13/120 | 47/120 | 60/120 |
