"""Where models stopped on their walk to the table, by the rule of D-079 (scripts/stall_check.py).

Reads closed-loop passes through our controller with their per-step dumps, where those are (on the
cluster), and writes one row per episode for scripts/walk_fix_compare.py. No simulation, no GPU, and
no verdict. `<dir>/<name>.json` is a pass's result and `<dumps>/<name>-dump` its dump.

    python scripts/walk_fix_stalls.py --results logs/vla/walk-fix/val --dumps <folder> \\
        --runs run8-ours-p1 run8-ours-p2 run9-ours-p1 run9-ours-p2 --out stalls.json
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from stall_check import check_seeds, count, policy_batch, print_table, spots_of

from pi_wbc import provenance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--dumps", type=Path, required=True)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    spots, episodes = spots_of("ours"), {}
    print("stalled episodes, then solved / failed by what they did next")
    with ProcessPoolExecutor(args.workers) as pool:
        for name in args.runs:
            run = json.loads((args.results / f"{name}.json").read_text())
            if run["low_level"] != "ours" or run["fps"] != 50:
                raise ValueError(f"{name}: not a 50 fps run through our controller")
            results = {r["seed"]: r for r in run["results"]}
            files = sorted((args.dumps / f"{name}-dump").glob("batch-*.npz"))
            jobs = [(f, results, "ours", spots) for f in files]
            rows = [r for batch in pool.map(policy_batch, jobs) for r in batch]
            check_seeds(name, rows, sorted(results))
            episodes[name] = rows
            print_table(name, rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    provenance.save_json(args.out, {
        "counts": {n: count(rows, "speed") for n, rows in episodes.items()}, "episodes": episodes,
    })  # fmt: skip


if __name__ == "__main__":
    main()
