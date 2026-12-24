"""Does a larger smallest turn command free the controller that stops short of the table? (D-075)

    python scripts/small_turn.py --results logs/conditions/turn --before logs/conditions/dev \
        --out logs/conditions/turn.json

Reads the scripted expert's runs on development layouts 50000-50095 at 0.15 and 0.3 rad/s
(`expert_rollout.py --min-turn`), prints both side by side and applies the rule fixed in D-075
before any run. Every file is checked for the controller, condition, layouts and turn command it
claims. Success is the shared judge's (D-052).
"""

import argparse
import json
from pathlib import Path

from pi_wbc.stats import wilson_interval

OLD, NEW = 0.15, 0.3  # rad/s
STUCK = "ours-s3"  # the controller the change is for
RUNS = {  # controller: (low level, run folder)
    "ours-s1": ("ours", "slurm-5628865-full-range-long-r"),
    "ours-s2": ("ours", "slurm-5571880-full-range-long"),
    "ours-s3": ("ours", "slurm-5538135-full-range-long"),
    "nvidia": ("nvidia", "slurm-5628865-full-range-long-r"),
}
CONDITIONS = ("normal", "delay-50")
SEEDS = list(range(50_000, 50_096))
# the rule: the stuck controller solves at least MIN_SOLVED in normal conditions, and nobody
# else loses more than MAX_LOSS layouts (nor the stuck one in the delay, where it isn't stuck)
MIN_SOLVED = 72  # 75%
MAX_LOSS = {"normal": 5, "delay-50": 10}


def load(path: Path, controller: str, condition: str, min_turn: float) -> dict:
    """One run's result file, after checking that it is the run its name says."""
    d = json.loads(path.read_text())
    low_level, folder = RUNS[controller]
    found = {
        "low level": (d["low_level"], low_level),
        "controller": (Path(d["controller_run"]).name, folder),
        "condition": (d["condition"]["name"], condition),
        "layouts": ([r["seed"] for r in d["results"]], SEEDS),
        "turn at the object": (d["expert_params"]["nav"]["min_turn"], min_turn),
        "turn at the bin": (d["expert_params"]["nav_bin"]["min_turn"], min_turn),
    }
    for what, (have, want) in found.items():
        if have != want:
            raise ValueError(f"{path}: {what} is {have}, not {want}")
    return d


def find(results: Path, before: Path, controller: str, condition: str, min_turn: float) -> Path:
    path = results / f"{controller}-{condition}-{min_turn}.json"
    if min_turn == OLD and not path.exists():  # from part D's step 1
        path = before / f"{controller}-{condition}.json"
    return path


def count(d: dict) -> dict:
    solved = {r["seed"] for r in d["results"] if r["judge"]["label"] == "success"}
    # timed out on the last small steps to the object or the bin
    stuck = sum(
        r["judge"]["label"] == "timed_out" and str(r["failed_in"]).startswith("align")
        for r in d["results"]
    )
    fell = sum(r["judge"]["label"] == "fell" for r in d["results"])
    return {"solved": solved, "stuck": stuck, "fell": fell}


def judge(solved: dict[tuple[str, str], tuple[int, int]]) -> list[str]:
    """Why the change fails the rule (empty: it passes). `solved` holds, for each controller and
    condition, the layouts solved before and after."""
    problems = []
    for (controller, condition), (old, new) in solved.items():
        if (controller, condition) == (STUCK, "normal"):
            if new < MIN_SOLVED:
                problems.append(f"{controller} solves {new} in {condition}, under {MIN_SOLVED}")
        elif old - new > MAX_LOSS[condition]:
            problems.append(
                f"{controller} loses {old - new} in {condition}, over {MAX_LOSS[condition]}"
            )
    return problems


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--before", type=Path, required=True, help="step 1's runs at 0.15 rad/s")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    n = len(SEEDS)
    solved, rows = {}, []
    print(f"solved of {n}, smallest turn {OLD} -> {NEW} rad/s (95% interval at {NEW})")
    for condition in CONDITIONS:
        for controller in RUNS:
            old, new = (
                count(load(find(args.results, args.before, controller, condition, turn),
                           controller, condition, turn))
                for turn in (OLD, NEW)
            )  # fmt: skip
            a, b = len(old["solved"]), len(new["solved"])
            solved[controller, condition] = (a, b)
            lo, hi = wilson_interval(b, n)
            row = {
                "controller": controller, "condition": condition, "before": a, "after": b,
                "after_ci95": [lo, hi], "only_before": len(old["solved"] - new["solved"]),
                "only_after": len(new["solved"] - old["solved"]),
                "stuck": [old["stuck"], new["stuck"]], "fell": [old["fell"], new["fell"]],
            }  # fmt: skip
            rows.append(row)
            print(
                f"{condition:9s} {controller:8s} {a:3d} -> {b:3d} ({lo:.0%}-{hi:.0%});"
                f" only before {row['only_before']}, only after {row['only_after']};"
                f" stuck {old['stuck']} -> {new['stuck']}; fell {old['fell']} -> {new['fell']}"
            )
    problems = judge(solved)
    print("RULE: " + ("PASSED" if not problems else "FAILED: " + "; ".join(problems)))
    args.out.write_text(
        json.dumps({"layouts": n, "old": OLD, "new": NEW, "min_solved": MIN_SOLVED,
                    "max_loss": MAX_LOSS, "rows": rows, "passed": not problems,
                    "problems": problems}, indent=2) + "\n"
    )  # fmt: skip


if __name__ == "__main__":
    main()
