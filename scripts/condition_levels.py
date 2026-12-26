"""Choose how hard part D's conditions are, from the development layouts (D-071, D-072).

    python scripts/condition_levels.py --results <folder> --out <levels.json>

The folder holds scripts/expert_rollout.py's results `<controller>-<condition>.json` for two
controllers (`ours-s1`, `nvidia`), in the normal condition and at every candidate level. The rule,
fixed before any of them was run:

- the level kept is the one whose success (shared judge), averaged over the two controllers, is
  closest to 70%; of two equally close, the milder;
- if even the hardest level leaves more than 85%, the condition is marked "too mild": harder
  levels are tried on these layouts before anything runs on the validation layouts. The second
  round (D-072: kicks of 0.2-0.4, floor 0.15, delay 50, mass 6 and 8) is the last: a condition
  still too mild then keeps its hardest level;
- a condition tests the grip, not the controller, if at the kept level more than half of the
  failures added to the normal condition's are missed grasps and drops, through both controllers.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pi_wbc import provenance

CONTROLLERS = ("ours-s1", "nvidia")
LEVELS = {  # mild to hard
    "kick": ("kick-0.2", "kick-0.3", "kick-0.4", "kick-0.5", "kick-1.0", "kick-1.5"),
    "floor": ("floor-0.4", "floor-0.2", "floor-0.15", "floor-0.1"),
    "delay": ("delay-20", "delay-40", "delay-50", "delay-60"),
    "mass": ("mass-2", "mass-3", "mass-4", "mass-6", "mass-8"),
}
TARGET, TOO_MILD = 0.70, 0.85
GRIP = ("missed_grasp", "dropped")


def load(folder: Path) -> dict[tuple[str, str], dict]:
    runs = {}
    for controller in CONTROLLERS:
        for name in ("normal", *(x for levels in LEVELS.values() for x in levels)):
            j = json.loads((folder / f"{controller}-{name}.json").read_text())
            if j["condition"]["name"] != name:
                raise ValueError(f"{controller}-{name}.json ran {j['condition']['name']}")
            runs[controller, name] = {
                "n": j["episodes"], "success": j["judge_success"], "labels": j["judge_labels"],
                "seeds": sorted(r["seed"] for r in j["results"]),
            }  # fmt: skip
    if len({tuple(r["seeds"]) for r in runs.values()}) != 1:
        raise ValueError("the runs are not on the same layouts")
    return runs


def rate(runs, name: str) -> float:
    return sum(runs[c, name]["success"] / runs[c, name]["n"] for c in CONTROLLERS) / 2


def grip_share(runs, controller: str, name: str) -> float | None:
    """Missed grasps and drops among the failures a level adds; None if it adds none."""
    hard, normal = runs[controller, name], runs[controller, "normal"]
    added = (hard["n"] - hard["success"]) - (normal["n"] - normal["success"])
    if added <= 0:
        return None
    grip = sum(hard["labels"].get(x, 0) - normal["labels"].get(x, 0) for x in GRIP)
    return grip / added


def choose(runs) -> dict:
    out = {}
    for kind, levels in LEVELS.items():
        rates = {name: rate(runs, name) for name in levels}
        too_mild = rates[levels[-1]] > TOO_MILD
        kept = min(levels, key=lambda name: round(abs(rates[name] - TARGET), 9))
        kept = levels[-1] if too_mild else kept
        shares = {c: grip_share(runs, c, kept) for c in CONTROLLERS}
        out[kind] = {
            "level": kept, "mean_success": rates,
            "too_mild": too_mild,
            "grip_share_of_added_failures": shares,
            "tests_the_grip": all(s is not None and s > 0.5 for s in shares.values()),
        }  # fmt: skip
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    runs = load(args.results)
    n = runs[CONTROLLERS[0], "normal"]["n"]
    print(f"| Condition | {' | '.join(CONTROLLERS)} | mean | falls | failures |")
    print("|---|" + "---:|" * (len(CONTROLLERS) + 2) + "---|")
    for name in ("normal", *(x for levels in LEVELS.values() for x in levels)):
        cells = [f"{runs[c, name]['success']}/{runs[c, name]['n']}" for c in CONTROLLERS]
        falls = " / ".join(str(runs[c, name]["labels"].get("fell", 0)) for c in CONTROLLERS)
        why = "; ".join(
            ", ".join(f"{k} {v}" for k, v in sorted(runs[c, name]["labels"].items())
                      if k not in ("success", "fell")) or "-" for c in CONTROLLERS)  # fmt: skip
        print(f"| {name} | {' | '.join(cells)} | {rate(runs, name):.0%} | {falls} | {why} |")
    chosen = choose(runs)
    for kind, c in chosen.items():
        notes = ["too mild even at its hardest level"] if c["too_mild"] else []
        notes += ["tests the grip: stops here"] if c["tests_the_grip"] else []
        print(f"{kind}: {c['level']} ({c['mean_success'][c['level']]:.0%})"
              + (f"  [{'; '.join(notes)}]" if notes else ""))  # fmt: skip
    provenance.save_json(args.out, {"episodes_per_run": n, "target": TARGET, "chosen": chosen})


if __name__ == "__main__":
    main()
