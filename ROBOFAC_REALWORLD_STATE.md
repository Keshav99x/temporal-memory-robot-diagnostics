# RoboFAC real-robot failures from tracked object state

### dev (60 runs) — rules designed here

| Configuration | Error type right | Failing plan step right | Both right | Explanation: same cause as reference |
| --- | ---: | ---: | ---: | ---: |
| always each task's most common label | | | 20/60 | |
| rules | 46/60 | 56/60 | 45/60 | 24/60 |
| rules+llm-explain | 46/60 | 56/60 | 45/60 | 32/60 |
| llm-states | 40/60 | 6/60 | 6/60 | 19/60 |

### test (60 runs) — run once

| Configuration | Error type right | Failing plan step right | Both right | Explanation: same cause as reference |
| --- | ---: | ---: | ---: | ---: |
| always each task's most common label | | | 20/60 | |
| rules | 43/60 | 48/60 | 39/60 | 13/60 |
| rules+llm-explain | 43/60 | 48/60 | 39/60 | 25/60 |
| llm-states | 40/60 | 9/60 | 9/60 | 21/60 |
