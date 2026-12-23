"""What the expert's walk-up changes: each model alone against the same model after a hand-over.

Stage 5, part C. Reads closed-loop runs of the same layouts made with and without
`vla_eval.py --approach-recordings` and compares them, pass by pass and layout by layout:

- per model and pass: layouts solved alone and after the hand-over, with 95% Wilson intervals,
  the layouts only one of the two solves, and an exact two-sided sign test on those;
- between models, the same comparison alone and after the hand-over: how much of the gap between
  the two pairs is left once every model starts from a stance the expert reached;
- the labels of the episodes that still fail.

The two passes of a layout are not independent, so no interval or test pools them. Files are
`<model>-p<pass>.json` in both folders.

    python scripts/vla_handover.py --alone results/stage5/pairs \\
        --handover results/stage5/handover --out results/stage5/handover/comparison.json
"""

import argparse
import collections
import json
import math
from pathlib import Path

from pi_wbc import provenance
from pi_wbc.stats import wilson_interval

OURS, NVIDIA = ("run2-ours", "run6-ours"), ("run5-nvidia", "run7-nvidia")
SAME = ("low_level", "policy_seed", "num_envs", "fps", "execute_frames", "max_s", "judge",
        "render_seed", "arm_hold", "vel_scale", "state_shift", "snap_velocity")  # fmt: skip

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--alone", type=Path, required=True, help="folder of the runs without")
parser.add_argument("--handover", type=Path, required=True, help="folder of the runs with")
parser.add_argument("--models", nargs="+", default=[*OURS, *NVIDIA])
parser.add_argument("--passes", nargs="+", type=int, default=[1, 2])
parser.add_argument("--out", type=Path, required=True)


def sign_test(a: int, b: int) -> float:
    """Exact two-sided sign test on `a` layouts one way and `b` the other."""
    n = a + b
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(a, b) + 1)) / 2**n)


def solved(run: dict) -> dict[int, bool]:
    return {r["seed"]: r["label"] == "success" for r in run["results"]}


def rate(run: dict) -> dict:
    ok = solved(run)
    n = sum(ok.values())
    return {"solved": n, "episodes": len(ok), "ci95": wilson_interval(n, len(ok))}


def compare(a: dict, b: dict) -> dict:
    """Two runs of the same layouts: those only `b` solves, only `a` solves, and the test."""
    x, y = solved(a), solved(b)
    if x.keys() != y.keys():
        raise ValueError("the two runs are not of the same layouts")
    gained = sum(y[s] and not x[s] for s in x)
    lost = sum(x[s] and not y[s] for s in x)
    return {"only_first": lost, "only_second": gained, "points": 100 * (gained - lost) / len(x),
            "p": sign_test(gained, lost)}  # fmt: skip


def load(folder: Path, model: str, k: int, handover: bool) -> dict:
    run = json.loads((folder / f"{model}-p{k}.json").read_text())
    if bool(run.get("approach_recordings")) != handover:
        raise ValueError(f"{folder}/{model}-p{k}.json: not the kind of run expected here")
    if len(solved(run)) != run["episodes"]:
        raise ValueError(f"{folder}/{model}-p{k}.json: a layout is missing or there twice")
    return run


def text(r: dict) -> str:
    lo, hi = r["ci95"]
    n = r["episodes"]
    return f"{r['solved']:3d}/{n} ({r['solved'] / n:.1%}, {lo:.1%}-{hi:.1%})"


def main() -> None:
    args = parser.parse_args()
    models, between = {}, []
    runs = {}
    for m in args.models:
        rows = []
        for k in args.passes:
            a, h = load(args.alone, m, k, False), load(args.handover, m, k, True)
            differ = [key for key in SAME if a.get(key) != h.get(key)]
            if differ:
                raise ValueError(f"{m} pass {k}: the two runs differ in {differ}")
            runs[m, k] = a, h
            failed = collections.Counter(
                r["label"] for r in h["results"] if r["label"] != "success"
            )
            row = {"pass": k, "alone": rate(a), "handover": rate(h), "change": compare(a, h),
                   "still_failing": dict(failed.most_common())}  # fmt: skip
            rows.append(row)
            c = row["change"]
            print(f"[handover] {m} pass {k}: alone {text(row['alone'])}, after the hand-over "
                  f"{text(row['handover'])}; +{c['only_second']} -{c['only_first']}, "
                  f"p = {c['p']:.2g}; still failing: {row['still_failing']}")  # fmt: skip
        models[m] = rows
    for o in (m for m in args.models if m in OURS):
        for v in (m for m in args.models if m in NVIDIA):
            for k in args.passes:
                (oa, oh), (va, vh) = runs[o, k], runs[v, k]
                row = {"ours": o, "nvidia": v, "pass": k, "alone": compare(va, oa),
                       "handover": compare(vh, oh)}  # fmt: skip
                between.append(row)
                print(f"[handover] {o} over {v}, pass {k}: alone {row['alone']['points']:+.1f} "
                      f"points (p = {row['alone']['p']:.2g}), after the hand-over "
                      f"{row['handover']['points']:+.1f} "
                      f"(p = {row['handover']['p']:.2g})")  # fmt: skip
    args.out.parent.mkdir(parents=True, exist_ok=True)
    provenance.save_json(args.out, {
        "alone": str(args.alone), "handover": str(args.handover),
        "run_commits": sorted({r["provenance"]["git"]["commit"] for ab in runs.values()
                               for r in ab}),
        "models": models, "between": between,
    })  # fmt: skip


if __name__ == "__main__":
    main()
