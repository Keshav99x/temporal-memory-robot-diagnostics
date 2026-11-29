# RoboFAC failure-explanation benchmark

Recorded ManiSkill runs of a Franka Panda arm from the RoboFAC dataset (MIT licence), turned into episodic memory by `robofac/adapter.py` and `robofac/events.py`. Every failed run with a labelled injected fault is asked "why did this run fail?"; answers are scored against the dataset's labels (failing subtask, error type) and, where the dataset has one, its reference explanation. Runs are split by episode number: even = dev (rule thresholds and prompts were designed on it), odd = test (run once). Configurations are described in `robofac/benchmark.py`; the chosen design is `rules+llm-explain`.

### dev split (152 failed runs)

| Configuration | Failing subtask correct | Error type correct | Both correct | s / run |
| --- | ---: | ---: | ---: | ---: |
| rules | 117/152 | 147/152 | 116/152 | 0.0 |
| llm-raw | 57/152 | 63/152 | 27/152 | 2.7 |
| llm-memory | 56/152 | 99/152 | 31/152 | 3.7 |
| llm-memory+rules | 84/152 | 128/152 | 69/152 | 4.1 |
| llm-memory+rules-v2 | 92/152 | 93/152 | 60/152 | 3.8 |
| rules+llm-explain | 117/152 | 147/152 | 116/152 | 3.6 |

Both correct, by injected fault:

| Fault (task / subtask_view_error) | rules | llm-raw | llm-memory | llm-memory+rules | llm-memory+rules-v2 | rules+llm-explain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PullCube-v1/close_gripper_view0_close_late | 9/10 | 0/10 | 0/10 | 9/10 | 2/10 | 9/10 |
| PullCube-v1/pull_view0_position_offset | 2/8 | 0/8 | 0/8 | 2/8 | 6/8 | 2/8 |
| PullCube-v1/reach_view0_position_offset | 8/10 | 0/10 | 10/10 | 8/10 | 1/10 | 8/10 |
| PullCubeTool-v1/grasp_view0_position_offset | 3/8 | 0/8 | 0/8 | 0/8 | 0/8 | 3/8 |
| PullCubeTool-v1/grasp_view0_rotation_offset | 5/8 | 0/8 | 0/8 | 1/8 | 4/8 | 5/8 |
| PullCubeTool-v1/lift_tool_view0_speed_offset | 8/8 | 0/8 | 0/8 | 0/8 | 0/8 | 8/8 |
| PullCubeTool-v1/lower_tool_view0_position_offset | 13/13 | 0/13 | 0/13 | 2/13 | 5/13 | 13/13 |
| PullCubeTool-v1/pull_view0_position_offset | 8/9 | 0/9 | 0/9 | 0/9 | 0/9 | 8/9 |
| PullCubeTool-v1/reach_view0_position_offset | 7/11 | 10/11 | 9/11 | 10/11 | 7/11 | 7/11 |
| PullCubeTool-v1/reach_view0_rotation_offset | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 |
| PushCube-v1/close_gripper_view0_close_late | 10/10 | 5/10 | 0/10 | 9/10 | 1/10 | 10/10 |
| PushCube-v1/push_view0_position_offset | 5/6 | 0/6 | 0/6 | 1/6 | 5/6 | 5/6 |
| PushCube-v1/reach_view0_position_offset | 8/8 | 0/8 | 8/8 | 8/8 | 0/8 | 8/8 |
| StackCube-v1/grasp_view0_gripper_error | 13/13 | 10/13 | 1/13 | 11/13 | 13/13 | 13/13 |
| StackCube-v1/grasp_view0_position_offset | 1/11 | 1/11 | 0/11 | 0/11 | 0/11 | 1/11 |
| StackCube-v1/reach_view0_position_offset | 3/3 | 1/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| StackCube-v1/stack_view0_position_offset | 13/13 | 0/13 | 0/13 | 5/13 | 13/13 | 13/13 |

Explanations vs. the dataset's reference explanations (dev; judged by the same local 4B model):

| Explanation source (96 runs with a reference) | same cause | partly | different |
| --- | ---: | ---: | ---: |
| rules | 72/96 | 17/96 | 7/96 |
| llm-raw | 19/96 | 37/96 | 40/96 |
| llm-memory+rules-v2 | 52/96 | 32/96 | 12/96 |
| rules+llm-explain | 72/96 | 19/96 | 5/96 |
| rules+knowledge+llm-explain | 0/1 | 0/1 | 0/1 |

### test split (147 failed runs)

| Configuration | Failing subtask correct | Error type correct | Both correct | s / run |
| --- | ---: | ---: | ---: | ---: |
| rules | 119/147 | 135/147 | 112/147 | 0.0 |
| llm-raw | 52/147 | 57/147 | 20/147 | 2.8 |
| llm-memory | 59/147 | 102/147 | 34/147 | 3.9 |
| llm-memory+rules | 88/147 | 123/147 | 70/147 | 4.2 |
| llm-memory+rules-v2 | 94/147 | 85/147 | 59/147 | 4.0 |
| rules+llm-explain | 120/147 | 136/147 | 113/147 | 3.7 |
| llm-memory+rules+knowledge | 105/147 | 127/147 | 101/147 | 4.6 |
| rules+knowledge+llm-explain | 121/147 | 136/147 | 114/147 | 4.2 |

Both correct, by injected fault:

| Fault (task / subtask_view_error) | rules | llm-raw | llm-memory | llm-memory+rules | llm-memory+rules-v2 | rules+llm-explain | llm-memory+rules+knowledge | rules+knowledge+llm-explain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PullCube-v1/close_gripper_view0_close_late | 9/10 | 1/10 | 0/10 | 9/10 | 2/10 | 9/10 | 9/10 | 9/10 |
| PullCube-v1/pull_view0_position_offset | 2/7 | 0/7 | 0/7 | 5/7 | 4/7 | 2/7 | 6/7 | 2/7 |
| PullCube-v1/reach_view0_position_offset | 7/10 | 0/10 | 10/10 | 9/10 | 0/10 | 7/10 | 7/10 | 7/10 |
| PullCubeTool-v1/grasp_view0_position_offset | 3/6 | 0/6 | 0/6 | 0/6 | 0/6 | 3/6 | 2/6 | 3/6 |
| PullCubeTool-v1/grasp_view0_rotation_offset | 6/6 | 0/6 | 0/6 | 2/6 | 5/6 | 6/6 | 5/6 | 6/6 |
| PullCubeTool-v1/lift_tool_view0_speed_offset | 4/4 | 0/4 | 0/4 | 0/4 | 1/4 | 4/4 | 1/4 | 4/4 |
| PullCubeTool-v1/lower_tool_view0_position_offset | 11/12 | 0/12 | 0/12 | 2/12 | 4/12 | 12/12 | 8/12 | 12/12 |
| PullCubeTool-v1/pull_view0_position_offset | 11/12 | 0/12 | 0/12 | 0/12 | 0/12 | 11/12 | 11/12 | 11/12 |
| PullCubeTool-v1/reach_view0_position_offset | 5/12 | 11/12 | 9/12 | 8/12 | 4/12 | 5/12 | 5/12 | 5/12 |
| PullCubeTool-v1/reach_view0_rotation_offset | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 |
| PushCube-v1/close_gripper_view0_close_late | 9/10 | 3/10 | 0/10 | 9/10 | 2/10 | 9/10 | 9/10 | 9/10 |
| PushCube-v1/push_view0_position_offset | 6/9 | 0/9 | 0/9 | 0/9 | 9/9 | 6/9 | 6/9 | 6/9 |
| PushCube-v1/reach_view0_position_offset | 7/8 | 0/8 | 8/8 | 8/8 | 0/8 | 7/8 | 7/8 | 7/8 |
| StackCube-v1/grasp_view0_gripper_error | 12/12 | 4/12 | 1/12 | 8/12 | 12/12 | 12/12 | 4/12 | 12/12 |
| StackCube-v1/grasp_view0_position_offset | 3/9 | 0/9 | 0/9 | 0/9 | 0/9 | 3/9 | 3/9 | 9/9 |
| StackCube-v1/reach_view0_position_offset | 5/6 | 1/6 | 6/6 | 5/6 | 4/6 | 5/6 | 6/6 | 0/6 |
| StackCube-v1/stack_view0_position_offset | 12/12 | 0/12 | 0/12 | 5/12 | 12/12 | 12/12 | 12/12 | 12/12 |

Explanations vs. the dataset's reference explanations (test; judged by the same local 4B model):

| Explanation source (89 runs with a reference) | same cause | partly | different |
| --- | ---: | ---: | ---: |
| rules | 61/89 | 22/89 | 6/89 |
| llm-raw | 12/89 | 29/89 | 48/89 |
| llm-memory+rules-v2 | 41/89 | 33/89 | 15/89 |
| rules+llm-explain | 71/89 | 13/89 | 5/89 |
| rules+knowledge+llm-explain | 74/89 | 12/89 | 3/89 |
