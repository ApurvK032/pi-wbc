"""Part D's main test: does randomization help the whole task in harder conditions? (D-071, D-074)

    python scripts/main_test.py --results logs/conditions/val-turn-0.3 \
        --before logs/conditions/val --out results/stage5/conditions/main_test.json \
        --labels results/stage5/conditions/labels.json \
        --dev logs/conditions/dev --dev-labels results/stage5/conditions/labels-dev.json

Reads the scripted expert's runs on validation layouts 40000-40255 for seven controllers in five
conditions, checks that each file is the run its name says, and compares them layout by layout:
our final controller with the same recipe trained without randomization, seed by seed, under
D-074's rules, and with NVIDIA's. With --before, the earlier runs at 0.15 rad/s are set beside
those at 0.3. Success is the shared judge's (D-052). --labels writes every layout's label, with the
commit, versions and GPU of its run, to a file small enough for the repository. --dev does the same
for the two development runs behind the README's "kicks of 0.5 m/s" (D-072); they are no part of the
comparison.
"""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from pi_wbc.stats import wilson_interval

TURN, TURN_BEFORE = 0.3, 0.15  # rad/s, the smallest turn command (D-077)
RUNS = {  # controller: (low level, run folder)
    "ours-s1": ("ours", "slurm-5628865-full-range-long-r"),
    "ours-s2": ("ours", "slurm-5571880-full-range-long"),
    "ours-s3": ("ours", "slurm-5538135-full-range-long"),
    "plain-s1": ("ours", "final-plain-s1-student"),
    "plain-s2": ("ours", "final-plain-s2-student"),
    "plain-s3": ("ours", "final-plain-s3-student"),
    "nvidia": ("nvidia", "slurm-5628865-full-range-long-r"),
}
CONDITIONS = ("normal", "kick-0.2", "floor-0.2", "delay-50", "mass-6")
SEEDS = list(range(40_000, 40_256))
DEV_RUNS = (("ours-s1", "normal"), ("ours-s1", "kick-0.5"))
DEV_SEEDS = list(range(50_000, 50_096))
LAST = "model_2999.pt"


def load(
    path: Path, controller: str, condition: str, min_turn: float, seeds: list[int] = SEEDS
) -> dict:
    """One run's result file, after checking that it is the run its name says."""
    d = json.loads(path.read_text())
    low_level, folder = RUNS[controller]
    found = {
        "low level": (d["low_level"], low_level),
        "controller": (Path(d["controller_run"]).name, folder),
        "checkpoint": (d["checkpoint"], LAST),
        "condition": (d["condition"]["name"], condition),
        "layouts": ([r["seed"] for r in d["results"]], seeds),
        "turn at the object": (d["expert_params"]["nav"]["min_turn"], min_turn),
        "turn at the bin": (d["expert_params"]["nav_bin"]["min_turn"], min_turn),
        "uncommitted changes": (d["provenance"]["git"]["dirty"], False),
    }
    for what, (have, want) in found.items():
        if have != want:
            raise ValueError(f"{path}: {what} is {have}, not {want}")
    return d


def solved(d: dict) -> set[int]:
    return {r["seed"] for r in d["results"] if r["judge"]["label"] == "success"}


def paired(a: set[int], b: set[int]) -> dict:
    """Layouts only one of the two solves, and the exact two-sided paired test."""
    x, y = len(a - b), len(b - a)
    n = x + y
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(x, y) + 1)) / 2**n) if n else 1.0
    return {"only_first": x, "only_second": y, "difference": len(a) - len(b), "p": p}


def slim(split: str, controller: str, condition: str, min_turn: float, d: dict) -> dict:
    """What the repository keeps of a run: each layout's label and where the run came from."""
    provenance = {k: v for k, v in d["provenance"].items() if k != "host"}
    return {
        "split": split,
        "controller": controller,
        "condition": condition,
        "min_turn": min_turn,
        "layouts": [r["seed"] for r in d["results"]],
        "labels": [r["judge"]["label"] for r in d["results"]],
        "provenance": provenance,
    }


def write_lines(path: Path, runs: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ",\n".join(json.dumps(run) for run in runs)  # a line per run
    path.write_text(f"[\n{lines}\n]\n")


def verdicts(counts: dict[tuple[str, str], int]) -> dict[str, dict]:
    """D-074's rules. `counts` holds the layouts solved by each controller in each condition.

    A claim needs all three randomized seeds ahead of their partners. If they are also all ahead
    in normal conditions, a lead in a harder one isn't robustness by itself, so each seed's loss
    from its own normal result is given beside it.
    """
    pairs = [(f"ours-s{s}", f"plain-s{s}") for s in (1, 2, 3)]
    ahead = {c: all(counts[a, c] > counts[b, c] for a, b in pairs) for c in CONDITIONS}
    out = {}
    for c in CONDITIONS:
        losses = [[counts[k, "normal"] - counts[k, c] for k in pair] for pair in pairs]
        out[c] = {
            "leads": [counts[a, c] - counts[b, c] for a, b in pairs],
            "all_three_ahead": ahead[c],
            "losses_from_normal": losses,  # per seed: randomized, plain
            "ahead_in_normal_too": ahead["normal"],
        }
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--before", type=Path, help="the runs at 0.15 rad/s")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--labels", type=Path, help="write every layout's label here")
    parser.add_argument("--dev", type=Path, help="the development runs at 0.15 rad/s")
    parser.add_argument("--dev-labels", type=Path, help="write the labels of DEV_RUNS here")
    args = parser.parse_args(argv)

    n = len(SEEDS)
    data, missing = {}, []
    for controller in RUNS:
        for condition in CONDITIONS:
            path = args.results / f"{controller}-{condition}.json"
            if path.exists():
                data[controller, condition] = load(path, controller, condition, TURN)
            else:
                missing.append(path.name)
    commits = sorted({d["provenance"]["git"]["commit"] for d in data.values()})
    gpus = Counter(d["provenance"]["gpus"][0]["name"] for d in data.values())
    print(
        f"{len(data)} of {len(RUNS) * len(CONDITIONS)} runs, commit "
        f"{', '.join(c[:7] for c in commits)}, {dict(gpus)}"
    )
    if missing:
        print("MISSING: " + ", ".join(missing))
    if len(commits) > 1:
        raise ValueError("the runs come from different commits")

    ok = {key: solved(d) for key, d in data.items()}
    rows = []
    print(f"\nsolved of {n} (95% interval)")
    for (controller, condition), d in data.items():
        count = len(ok[controller, condition])
        lo, hi = wilson_interval(count, n)
        labels = Counter(r["judge"]["label"] for r in d["results"])
        rows.append(
            {
                "controller": controller,
                "condition": condition,
                "solved": count,
                "ci95": [lo, hi],
                "labels": dict(labels),
            }
        )
        failures = ", ".join(f"{k} {v}" for k, v in labels.most_common() if k != "success")
        print(f"{controller:8s} {condition:9s} {count:3d} ({lo:.0%}-{hi:.0%})  {failures}")

    comparisons = []

    def compare(first: str, second: str, title: str) -> None:
        for condition in CONDITIONS:
            if (first, condition) in ok and (second, condition) in ok:
                r = paired(ok[first, condition], ok[second, condition])
                comparisons.append({"first": first, "second": second, "condition": condition, **r})
                print(
                    f"{title} {condition:9s} {r['difference']:+4d}"
                    f" ({r['only_first']} against {r['only_second']}), p = {r['p']:.2g}"
                )

    print("\nlayouts only one solves, exact paired test, not corrected for the number of tests")
    for s in (1, 2, 3):
        compare(f"ours-s{s}", f"plain-s{s}", f"seed {s}, randomized - plain:")
    for s in (1, 2, 3):
        compare(f"ours-s{s}", "nvidia", f"seed {s} - NVIDIA's:")

    rule = None
    if not missing:
        rule = verdicts({key: len(v) for key, v in ok.items()})
        print("\nD-074's rule: all three randomized seeds ahead of their partners")
        for condition, v in rule.items():
            print(
                f"{condition:9s} {'YES' if v['all_three_ahead'] else 'no '} leads {v['leads']};"
                f" loss from normal (randomized, plain) {v['losses_from_normal']}"
            )
        if rule["normal"]["all_three_ahead"]:
            print(
                "ahead in normal conditions too: a harder condition's lead isn't robustness alone"
            )

    turn = []
    kept = [slim("validation", *key, TURN, d) for key, d in data.items()]
    if args.before:
        print(f"\nsmallest turn {TURN_BEFORE} -> {TURN} rad/s")
        for (controller, condition), after in ok.items():
            path = args.before / f"{controller}-{condition}.json"
            if not path.exists():
                continue
            run = load(path, controller, condition, TURN_BEFORE)
            kept.append(slim("validation", controller, condition, TURN_BEFORE, run))
            old = solved(run)
            r = paired(after, old)
            turn.append(
                {
                    "controller": controller,
                    "condition": condition,
                    "before": len(old),
                    "after": len(after),
                    "only_after": r["only_first"],
                    "only_before": r["only_second"],
                    "p": r["p"],
                }
            )
            print(
                f"{controller:8s} {condition:9s} {len(old):3d} -> {len(after):3d};"
                f" only after {r['only_first']}, only before {r['only_second']}, p = {r['p']:.2g}"
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "layouts": n,
                "min_turn": TURN,
                "commits": commits,
                "missing": missing,
                "rows": rows,
                "comparisons": comparisons,
                "rule": rule,
                "turn": turn,
            },
            indent=2,
        )
        + "\n"
    )
    if args.labels:
        write_lines(args.labels, kept)
    if args.dev and args.dev_labels:
        runs = []
        for controller, condition in DEV_RUNS:
            path = args.dev / f"{controller}-{condition}.json"
            run = load(path, controller, condition, TURN_BEFORE, DEV_SEEDS)
            runs.append(slim("development", controller, condition, TURN_BEFORE, run))
        write_lines(args.dev_labels, runs)


if __name__ == "__main__":
    main()
