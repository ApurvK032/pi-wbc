"""The failure table: where each failed episode went wrong first, and in which layer (part C).

Reads the measures of `failure_measure.py`. The limits come only from the scripted expert's
solved episodes through the same controller; the rule was written before any GR00T failure was
looked at (docs/STAGE5_DESIGN.md, section 5).

Limits, for each controller: the 99th percentile over the expert's solved episodes of

- the stance's distance from the expert's mean stance for that hand, sideways and forwards;
- the largest value in each phase of the four low-level measures (drift while told to stand,
  distance from where a firm velocity command leads, torso pitch and pelvis height against the
  command). A phase the expert has under 50 values for takes that measure's largest limit.

So about 1 in 100 normal episodes is over any one limit. For each failed episode:

- **where**: `walk` if no arm came up or the stance is over its limit when one did; otherwise
  the phase the episode ended in (`reach`, `carry`, `retract`);
- **layer**: `controller` if the robot fell, or if a low-level measure went over its limit in
  the phases from that one to the end (only in `walk` if that is where it went wrong);
  otherwise `VLA`: the controller did what it does under the expert, and the commands were wrong.

The same low-level test is applied to solved episodes. If it fires as often there, the
controller's share of the failures is no more than that base rate.

`checks` in the output were added after the first table was read (D-070): how the split moves
with other limits, how often each stance is solved, whether the low level left its range
before or after a dropped target left the hand, and which hand's layouts fail where.

    python scripts/failure_table.py --measures results/stage5/failures \\
        --out results/stage5/failures/table.json
"""

import argparse
import collections
import json
from pathlib import Path

import numpy as np

from pi_wbc import provenance
from pi_wbc.stats import wilson_interval

PHASES = ("walk", "reach", "carry", "retract")
MEASURES = ("drift", "track", "lean", "height")
PERCENTILE = 99
ENOUGH = 50  # expert episodes with a value in a phase, for that phase to get its own limit
JUDGED = {"ours": Path("results/stage4/judge/val-v1.json"),
          "nvidia": Path("results/stage5/expert/val-nvidia.json")}  # fmt: skip
MODELS = {"ours": ("run2-ours", "run6-ours"), "nvidia": ("run5-nvidia", "run7-nvidia")}

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--measures", type=Path, required=True, help="failure_measure.py's files")
parser.add_argument("--kinds", nargs="+", default=["alone", "handover"])
parser.add_argument("--passes", nargs="+", type=int, default=[1, 2])
parser.add_argument("--out", type=Path, required=True)


def expert_solved(low: str) -> set[int]:
    """The layouts the expert solves through this controller, by the shared judge."""
    rows = json.loads(JUDGED[low].read_text())["results"]
    label = (lambda r: r["judge"]) if low == "ours" else (lambda r: r["judge"]["label"])
    return {r["seed"] for r in rows if label(r) == "success"}


def limits_of(expert: dict, percentile: float = PERCENTILE) -> dict:
    solved = expert_solved(expert["low_level"])
    rows = [r for r in expert["episodes"] if r["seed"] in solved]
    out = {"episodes": len(rows), "stance": {}, "low_level": {}}
    for hand in "LR":
        mine = [r["stance"] for r in rows if "stance" in r and r["stance"]["hand"] == hand]
        out["stance"][hand] = {"episodes": len(mine)}
        for axis in ("side", "forward"):
            v = np.array([s[axis] for s in mine])
            out["stance"][hand][axis] = {
                "spot": float(v.mean()),
                "limit": float(np.percentile(np.abs(v - v.mean()), percentile)),
            }
    for m in MEASURES:
        own = {}
        for p in PHASES:
            v = [r["low_level"][m][p]["max"] for r in rows if p in r["low_level"][m]]
            if len(v) >= ENOUGH:
                own[p] = float(np.percentile(v, percentile))
        out["low_level"][m] = {p: own.get(p, max(own.values())) for p in PHASES}
        out["low_level"][m]["own_limit"] = list(own)
    return out


def over(row: dict, limits: dict, phases) -> list[dict]:
    """The low-level measures over their limit in the given phases."""
    out = []
    for m in MEASURES:
        for p in phases:
            v = row["low_level"][m].get(p)
            if v is not None and v["max"] > limits["low_level"][m][p]:
                out.append({"measure": m, "phase": p, "value": v["max"], "at_s": v["at_s"],
                            "limit": limits["low_level"][m][p]})  # fmt: skip
    return out


def stance_off(row: dict, limits: dict) -> dict | None:
    """How far the stance is over its limit, or None if it is within it."""
    s = row["stance"]
    ref = limits["stance"][s["hand"]]
    off = {a: s[a] - ref[a]["spot"] for a in ("side", "forward")}
    return off if any(abs(off[a]) > ref[a]["limit"] for a in off) else None


def judge_episode(row: dict, limits: dict) -> dict:
    off = None if row["arm_up_s"] is None else stance_off(row, limits)
    walk_wrong = row["arm_up_s"] is None or off is not None
    out = {"seed": row["seed"], "label": row["label"], "stance_off": off}
    if row["label"] == "success":  # the base rate: the phases a failure after a good walk uses
        flags = over(row, limits, PHASES[1:])
        return out | {"over": flags, "over_in_walk": over(row, limits, PHASES[:1])}
    where = "walk" if walk_wrong else row["last_phase"]
    phases = PHASES[:1] if walk_wrong else PHASES[1:]
    phases = [p for p in phases if PHASES.index(p) <= PHASES.index(row["last_phase"])]
    flags = over(row, limits, phases)
    layer = "controller" if row["label"] == "fell" or flags else "VLA"
    what = row["label"]
    if where == "walk":
        what = "no arm raised" if row["arm_up_s"] is None else "wrong stance"
    return out | {"where": where, "what": what, "layer": layer, "over": flags}


def share(k: int, n: int) -> dict:
    return {"count": k, "of": n, "ci95": wilson_interval(k, n) if n else None}


def summary(episodes: list[dict]) -> dict:
    failed = [e for e in episodes if e["label"] != "success"]
    solved = [e for e in episodes if e["label"] == "success"]
    late = [e for e in failed if e["where"] != "walk"]
    walk = [e for e in failed if e["where"] == "walk"]
    table = collections.Counter((e["where"], e["what"], e["layer"]) for e in failed)
    return {
        "episodes": len(episodes),
        "failed": len(failed),
        "by_place": {p: sum(e["where"] == p for e in failed) for p in PHASES},
        "table": [{"where": w, "what": k, "layer": y, "count": n}
                  for (w, k, y), n in sorted(table.items(),
                                             key=lambda x: (PHASES.index(x[0][0]), -x[1]))],
        "controller": {
            "after_a_good_walk": share(sum(e["layer"] == "controller" for e in late), len(late)),
            "in_the_walk": share(sum(e["layer"] == "controller" for e in walk), len(walk)),
        },
        "base_rate_in_solved": {
            "after_the_walk": share(sum(bool(e["over"]) for e in solved), len(solved)),
            "in_the_walk": share(sum(bool(e["over_in_walk"]) for e in solved), len(solved)),
        },
        "solved_from_a_stance_over_the_limit": sum(e["stance_off"] is not None for e in solved),
        "measures_over": dict(collections.Counter(
            f["measure"] for e in failed for f in {x["measure"]: x for x in e["over"]}.values())),
    }  # fmt: skip


def checks(rows: list[dict], expert: dict) -> dict:
    """Follow-up checks on one controller's episodes (all models and passes together)."""
    limits = limits_of(expert)
    wide = json.loads(json.dumps(limits))  # one stance limit for both controllers
    for hand in wide["stance"].values():
        hand["side"]["limit"] = hand["forward"]["limit"] = 0.06
    others = {"95th percentile": limits_of(expert, 95), "largest": limits_of(expert, 100),
              "stance within 6 cm": wide}  # fmt: skip
    keep = ("by_place", "controller", "base_rate_in_solved")
    out = {"other_limits": {}, "stance": {}, "dropped_in_carry": {}, "failed_by_hand": {}}
    for name, lim in others.items():
        s = summary([judge_episode(r, lim) for r in rows])
        out["other_limits"][name] = {k: s[k] for k in keep}

    raised = [r for r in rows if r["arm_up_s"] is not None]
    for name, mine in (
        ("within", [r for r in raised if stance_off(r, limits) is None]),
        ("over", [r for r in raised if stance_off(r, limits) is not None]),
    ):
        out["stance"][name] = share(sum(r["label"] == "success" for r in mine), len(mine))

    drops: collections.Counter = collections.Counter()
    by_hand: collections.Counter = collections.Counter()
    hands = {r["seed"]: r["stance"]["hand"] for r in expert["episodes"] if "stance" in r}
    for r in rows:
        if r["label"] == "success":
            continue
        e = judge_episode(r, limits)
        by_hand[hands[r["seed"]], e["where"]] += 1
        if r["label"] == "dropped" and e["where"] == "carry":
            let_go = r["let_go"]["at_s"]
            if not e["over"]:
                drops["never over a limit"] += 1
            elif any(f["at_s"] <= let_go for f in e["over"]):
                drops["a peak before it left the hand"] += 1
            else:
                drops["every peak after it left the hand"] += 1
    out["dropped_in_carry"] = dict(drops)
    out["failed_by_hand"] = {h: {p: by_hand[h, p] for p in PHASES} for h in "LR"}
    late = [r for r in rows if r["label"] == "knocked_other" and r["last_phase"] == "retract"]
    if late:
        out["knocked_while_withdrawing"] = {
            "episodes": len(late),
            "by_hand": dict(collections.Counter(r["stance"]["hand"] for r in late)),
            "median_palm_to_object_m": float(np.median([r["knocked"]["palm_to_it_m"]
                                                        for r in late])),
            "median_s_after_placing": float(np.median([r["time_s"] - r["placed_s"]
                                                       for r in late])),
        }  # fmt: skip
    return out


def percent(s: dict) -> str:
    if not s["of"]:
        return "none"
    lo, hi = s["ci95"]
    return f"{s['count']}/{s['of']} ({s['count'] / s['of']:.0%}, {lo:.0%}-{hi:.0%})"


def main() -> None:
    args = parser.parse_args()
    limits, runs, experts = {}, {}, {}
    for low in MODELS:
        experts[low] = json.loads((args.measures / f"expert-{low}.json").read_text())
        limits[low] = limits_of(experts[low])
        print(f"[table] limits through {low}: {json.dumps(limits[low])}")
    for low, models in MODELS.items():
        for kind in args.kinds:
            pooled, measured = [], []
            for m in models:
                for k in args.passes:
                    path = args.measures / f"{kind}-{m}-p{k}.json"
                    if not path.exists():
                        print(f"[table] no {path}: skipped")
                        continue
                    d = json.loads(path.read_text())
                    if d["low_level"] != low or bool(d["approach_recordings"]) != (
                        kind == "handover"
                    ):
                        raise ValueError(f"{path}: not the run its name says")
                    rows = [judge_episode(r, limits[low]) for r in d["episodes"]]
                    runs[f"{kind}-{m}-p{k}"] = {"summary": summary(rows), "episodes": rows}
                    pooled += rows
                    measured += d["episodes"]
            if not pooled:
                continue
            s = summary(pooled)
            more = checks(measured, experts[low])
            runs[f"{kind}-{low}-pooled"] = {"summary": s, "checks": more}
            print(f"\n[table] {kind}, through {low}: {s['failed']} of {s['episodes']} failed; "
                  f"went wrong first in {s['by_place']}")  # fmt: skip
            for t in s["table"]:
                print(f"[table]   {t['where']:8s} {t['what']:14s} {t['layer']:10s} {t['count']}")
            print(f"[table]   controller over a limit, failed after a good walk: "
                  f"{percent(s['controller']['after_a_good_walk'])}; solved: "
                  f"{percent(s['base_rate_in_solved']['after_the_walk'])}")  # fmt: skip
            print(f"[table]   controller over a limit in the walk, failed there: "
                  f"{percent(s['controller']['in_the_walk'])}; solved: "
                  f"{percent(s['base_rate_in_solved']['in_the_walk'])}")  # fmt: skip
            print(f"[table]   measures over in failures: {s['measures_over']}")
            for name, x in more["other_limits"].items():
                print(f"[table]   with {name}: {x['by_place']}")
            for name, x in more["stance"].items():
                print(f"[table]   stance {name} its limit: solved {percent(x)}")
            for name in ("dropped_in_carry", "failed_by_hand", "knocked_while_withdrawing"):
                print(f"[table]   {name}: {more.get(name)}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    provenance.save_json(args.out, {"percentile": PERCENTILE, "limits": limits, "runs": runs})


if __name__ == "__main__":
    main()
