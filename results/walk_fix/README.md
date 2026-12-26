# Fixing GR00T's walk to the table

Work in progress. The plan and its rules are in [D-079](../../docs/DECISIONS.md), the first result and
the pilot in D-080. The pilot said stop; D-081 has its result and the rule of a second one,
which passed (D-082).

| File | What it holds | Made by |
|---|---|---|
| [stalls.json.gz](stalls.json.gz) | Every episode of D-068's eight passes and the expert's 512: where and when the robot first stopped in the wrong place, and what it did next. The gate's verdict | [stall_check.py](../../scripts/stall_check.py), on the cluster, commit 986fb5d |
| [wrong_stops.json](wrong_stops.json) | The 173 stops through our controller that were never corrected and had a raised arm, as places relative to the target | [wrong_stops.py](../../scripts/wrong_stops.py) |
