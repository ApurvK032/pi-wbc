"""The second pilot's verdict: what does a wrong stop cost the expert? (D-081)

Compares two runs of `expert_rollout.py` on the same layouts: the expert as usual, and the expert
first sent to one of GR00T's wrong stops (`--wrong-stops`). Only layouts count on which the robot
really stood at a wrong stop when the correction began (the first pilot's rule, D-080, which looks
at nothing after that moment). GO needs both, over all that count:

- realigned: the 95% interval of the share that reached the expert's hand's spot (within 6 cm to
  the side when the arm rose) lies above 90%;
- cost: the 95% interval of (solved as usual) - (realigned and solved after the wrong stop), paired
  by layout, lies below 10 points. Both runs are judged by the shared judge within 60 s.

Fewer than 240 that count: no verdict.

    python scripts/wrong_stop_pair.py --usual logs/walk_fix/pilot2-usual.json \\
        --wrong logs/walk_fix/pilot2-wrong.json --out logs/walk_fix/pilot2-verdict.json
"""

import argparse
import collections
import json
from pathlib import Path

import numpy as np
from stall_check import FORWARD, HEADING, OFF_SIDE, SECOND, offsets, spots_of
from wrong_stop_pilot import outcome, track_of

from pi_wbc import provenance
from pi_wbc.stats import paired_difference, wilson_interval

LAYOUTS = range(13_096, 13_480)
ENOUGH, REALIGNED, COST = 240, 0.90, 0.10
SAME = ("controller_run", "checkpoint", "low_level", "history", "condition", "judge")
SAME += ("expert_params",)


def check(usual: dict, wrong: dict, layouts=LAYOUTS) -> None:
    """Stop unless the two runs differ in the wrong stop and in nothing else."""
    for name, run in (("usual", usual), ("wrong", wrong)):
        if [r["seed"] for r in run["results"]] != list(layouts):
            raise SystemExit(f"the {name} run is not on layouts {layouts[0]}-{layouts[-1]}")
        if (run["wrong_stops"] is None) != (name == "usual"):
            raise SystemExit(f"the {name} run's wrong_stops is {run['wrong_stops']}")
    different = [k for k in SAME if usual[k] != wrong[k]]
    for key, part in (("source", "sha256"), ("git", "commit")):
        if usual["provenance"][key][part] != wrong["provenance"][key][part]:
            different.append(f"the code ({key})")
    if different:
        raise SystemExit(f"the runs differ in {', '.join(different)}")


def left_out(w: dict, spots: dict[str, float]) -> str:
    """Why an episode does not count, by the first part of the rule it breaks."""
    if w["window"] is None or len(w["window"]) != SECOND + 1:
        return "never reached the stop"
    if (np.abs(np.asarray(w["window"])[:, 2]) >= HEADING).any():
        return "turned away"
    ahead, side = offsets(track_of(w["window"], w["target"]), spots)
    if ((ahead < FORWARD[0]) | (ahead > FORWARD[1])).any():
        return "too near or far from the table"
    if (np.abs(side) <= OFF_SIDE).any():
        return "within 6 cm of a hand's spot"
    return "still moving"


def pair(usual: list[dict], wrong: list[dict], spots: dict[str, float]) -> list[dict]:
    before = {r["seed"]: r["judge"]["label"] for r in usual}
    rows = []
    for r in wrong:
        o = outcome(r, spots)
        o["usual"] = before[r["seed"]]
        o["left_out"] = None if o["counts"] else left_out(r["wrong_stop"], spots)
        rows.append(o)
    return rows


def compare(rows: list[dict]) -> dict:
    """The two tests' numbers over the rows given."""
    table = collections.Counter((r["usual"] == "success", r["recovered"]) for r in rows)
    cells = [table[k] for k in ((True, True), (True, False), (False, True), (False, False))]
    n, realigned = len(rows), sum(r["realigned"] for r in rows)
    if not n:
        return {"episodes": 0}
    cost, lo, hi = paired_difference(*cells)
    return {
        "episodes": n,
        "realigned": realigned, "realigned_ci95": list(wilson_interval(realigned, n)),
        "usual": cells[0] + cells[1], "recovered": cells[0] + cells[2],
        "both": cells[0], "only_usual": cells[1], "only_recovered": cells[2], "neither": cells[3],
        "cost": cost, "cost_ci95": [lo, hi],
    }  # fmt: skip


def verdict(rows: list[dict]) -> dict:
    v = compare([r for r in rows if r["counts"]])
    if v["episodes"] < ENOUGH:
        return {**v, "go": None}
    v["realigned_ok"] = v["realigned_ci95"][0] > REALIGNED
    v["cost_ok"] = v["cost_ci95"][1] < COST
    return {**v, "go": v["realigned_ok"] and v["cost_ok"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--usual", type=Path, required=True)
    parser.add_argument("--wrong", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    usual, wrong = (json.loads(p.read_text()) for p in (args.usual, args.wrong))
    check(usual, wrong)
    rows = pair(usual["results"], wrong["results"], spots_of("ours"))
    used = [r for r in rows if r["counts"]]
    why = collections.Counter(r["left_out"] for r in rows if not r["counts"])
    print(f"{len(rows)} layouts; {len(used)} stood at a wrong stop when the correction began")
    print(f"  left out: {dict(why)}")
    groups = {
        "all that count": used,
        "torso upright": [r for r in used if not r["lean"]],
        "torso leaning": [r for r in used if r["lean"]],
        "up to 15 cm from the expert's spot": [r for r in used if r["off_cm"] <= 15],
        "further": [r for r in used if r["off_cm"] > 15],
    }
    print(f"  {'':36s} layouts  as usual  realigned  realigned and solved")
    table = {}
    for name, g in groups.items():
        c = table[name] = compare(g)
        if c["episodes"]:
            print(f"  {name:36s} {c['episodes']:7d}  {c['usual']:8d}  {c['realigned']:9d}  "
                  f"{c['recovered']:20d}")  # fmt: skip
    print("  judged, as usual:            "
          f"{dict(collections.Counter(r['usual'] for r in used).most_common())}")  # fmt: skip
    print("  judged, after a wrong stop:  "
          f"{dict(collections.Counter(r['label'] for r in used).most_common())}")  # fmt: skip
    v = verdict(rows)
    if v["go"] is None:
        print(f"PILOT 2: only {len(used)} of the {ENOUGH} needed count: no verdict")
    else:
        lo, hi = v["realigned_ci95"]
        print(f"  realigned {v['realigned'] / v['episodes']:.1%} ({lo:.1%} to {hi:.1%}), must be "
              f"above {REALIGNED:.0%}: {'pass' if v['realigned_ok'] else 'FAIL'}")  # fmt: skip
        lo, hi = (100 * x for x in v["cost_ci95"])
        print(f"  cost {100 * v['cost']:.1f} points ({lo:.1f} to {hi:.1f}), must be below "
              f"{100 * COST:.0f}: {'pass' if v['cost_ok'] else 'FAIL'}")  # fmt: skip
        print(f"PILOT 2: {'GO to training' if v['go'] else 'STOP, no training'}")
    provenance.save_json(args.out, {"verdict": v, "groups": table, "episodes": rows})


if __name__ == "__main__":
    main()
