"""Did the corrections help? The new models against the old ones, layout by layout (D-079, D-087).

Written before runs 8 and 9 had finished training. Two stages, each with its own layouts and rule:

- `validation` (40000-40255) only decides whether the test is run: both seeds' gains above zero, a
  mean gain of at least 5 points and a 95% interval above zero. The wrong stops the corrections
  start from come from these layouts, so nothing is claimed from it (D-083).
- `test` (60768-60999, never used before) is where the claim comes from: the corrections helped if
  the 95% interval of the mean gain is above zero and both seeds' gains are. Both gains and the
  interval are reported whatever they are.

A gain is the new model's success rate minus the old one's of the same training seed (run 8 against
run 2, run 9 against run 6), over the same layouts and the same two sampling seeds. The interval
resamples whole layouts, all eight episodes of a layout together, so it holds for these four models
on other layouts; two training seeds can't say how much another training would differ.

With `--stalls` (scripts/walk_fix_stalls.py) it also prints how often each model stopped in the
wrong place and whether its failures came before or after an arm rose. That explains, and decides
nothing.

    python scripts/walk_fix_compare.py --stage validation --old results/stage5/pairs \\
        --new logs/vla/walk-fix/val --stalls results/walk_fix/stalls.json.gz \\
        logs/vla/walk-fix/val-stalls.json --out results/walk_fix/validation.json
"""

import argparse
import collections
import gzip
import json
from pathlib import Path

import numpy as np

from pi_wbc import provenance
from pi_wbc.stats import wilson_interval

PAIRS = (("run2-ours", "run8-ours", 42), ("run6-ours", "run9-ours", 43))  # old, new, training seed
PASSES = (1, 2)
STAGES = {"validation": (40000, 40255), "test": (60768, 60999)}
NEEDED = 5.0  # points, validation only
RESAMPLES = 100_000
PLAIN = {"policy": "groot", "low_level": "ours", "fps": 50, "execute_frames": 15, "num_envs": 32,
         "max_s": 60.0, "render_seed": 0, "arm_hold": 0.0, "vel_scale": [1.0, 1.0, 1.0],
         "state_shift": None, "snap_velocity": False, "approach_recordings": None}  # fmt: skip
SAME = ("judge", "controller_run")


def load(folder: Path, model: str, k: int, stage: str) -> dict:
    name = f"{model}-p{k}.json"
    run = json.loads((folder / name).read_text())
    want = {**PLAIN, "policy_seed": k}
    wrong = {key: run.get(key) for key in want if run.get(key) != want[key]}
    if run.get("condition", {"name": "normal"})["name"] != "normal":
        wrong["condition"] = run["condition"]["name"]
    if wrong:
        raise ValueError(f"{name}: not the plain evaluation, {wrong}")
    first, last = STAGES[stage]
    if sorted(r["seed"] for r in run["results"]) != list(range(first, last + 1)):
        raise ValueError(f"{name}: not exactly one episode for each layout {first}-{last}")
    return run


def solved(run: dict) -> np.ndarray:
    """1 or 0 for each layout, in the layouts' order."""
    rows = sorted(run["results"], key=lambda r: r["seed"])
    return np.array([r["label"] == "success" for r in rows], dtype=float)


def interval(by_layout: np.ndarray, resamples: int = RESAMPLES) -> tuple[float, float]:
    """95% percentile bootstrap interval of the mean over layouts."""
    rng = np.random.default_rng(0)
    n = len(by_layout)
    means = [
        by_layout[rng.integers(0, n, (1000, n))].mean(axis=1) for _ in range(resamples // 1000)
    ]
    lo, hi = np.percentile(np.concatenate(means), [2.5, 97.5])
    return float(lo), float(hi)


def gains(old: np.ndarray, new: np.ndarray) -> dict:
    """`old`, `new`: (training seeds, passes, layouts), 1 where solved. In points."""
    by_seed = 100 * (new - old).mean(axis=1)  # (training seeds, layouts)
    joint = by_seed.mean(axis=0)
    return {"by_seed": by_seed.mean(axis=1).tolist(), "mean": float(joint.mean()),
            "ci95": interval(joint)}  # fmt: skip


def verdict(g: dict, stage: str) -> bool:
    ok = min(g["by_seed"]) > 0 and g["ci95"][0] > 0
    return bool(ok and (stage == "test" or g["mean"] >= NEEDED))


SAID = {("validation", True): "GO to the test", ("validation", False): "STOP, no test",
        ("test", True): "the corrections helped", ("test", False): "no gain shown"}  # fmt: skip


def walks(rows: list[dict]) -> dict:
    """How a model's episodes went before the arm rose, from its passes' stall tables."""
    failed = [r for r in rows if r["label"] != "success"]
    stalled = [r for r in rows if r["speed"] is not None]
    after = collections.Counter(r["speed"]["after"] for r in stalled)
    return {
        "episodes": len(rows), "stalled": len(stalled),
        **{a: after[a] for a in ("realigned", "still_off", "no_arm")},
        "failed_before_raise": sum(r["arm_up_s"] is None for r in failed),
        "failed_after_raise": sum(r["arm_up_s"] is not None for r in failed),
    }  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--old", type=Path, required=True, help="folder of runs 2 and 6")
    parser.add_argument("--new", type=Path, required=True, help="folder of runs 8 and 9")
    parser.add_argument("--stalls", type=Path, nargs="*", default=[], help="walk_fix_stalls.py's")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    runs = {}
    for old, new, _ in PAIRS:
        for folder, model in ((args.old, old), (args.new, new)):
            runs[model] = [load(folder, model, k, args.stage) for k in PASSES]
    every = [r for passes in runs.values() for r in passes]
    for key in SAME:
        if any(r[key] != every[0][key] for r in every):
            raise ValueError(f"the runs differ in {key}")

    models = {}
    for old, new, seed in PAIRS:
        for model in (old, new):
            rows = [solved(r) for r in runs[model]]
            failed = collections.Counter(
                e["label"] for r in runs[model] for e in r["results"] if e["label"] != "success"
            )
            passes = [{"solved": int(x.sum()), "episodes": len(x),
                       "ci95": wilson_interval(int(x.sum()), len(x))} for x in rows]  # fmt: skip
            models[model] = {"training_seed": seed, "passes": passes,
                             "failed": dict(failed.most_common())}  # fmt: skip
            text = ", ".join(
                "{solved}/{episodes} ({ci95[0]:.0%}-{ci95[1]:.0%})".format(**p) for p in passes
            )
            print(f"[walk-fix] {model} (seed {seed}): {text}; failed: {models[model]['failed']}")
    old, new = (np.stack([[solved(r) for r in runs[p[i]]] for p in PAIRS]) for i in (0, 1))
    g = gains(old, new)
    ok = verdict(g, args.stage)
    for (_, model, seed), points in zip(PAIRS, g["by_seed"], strict=True):
        print(f"[walk-fix] {model}, seed {seed}: {points:+.1f} points")
    print(f"[walk-fix] mean {g['mean']:+.1f} points, 95% interval {g['ci95'][0]:+.1f} to "
          f"{g['ci95'][1]:+.1f}")  # fmt: skip

    walked = {}
    for path in args.stalls:
        with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as f:
            episodes = json.load(f)["episodes"]
        for model in models:
            names = [f"{model}-p{k}" for k in PASSES]
            if all(n in episodes for n in names):
                walked[model] = walks([r for n in names for r in episodes[n]])
    for model, w in walked.items():
        print(f"[walk-fix] {model}: stopped in the wrong place in {w['stalled']} of "
              f"{w['episodes']} (then realigned {w['realigned']}, raised an arm there "
              f"{w['still_off']}, never raised one {w['no_arm']}); failed before an arm rose "
              f"{w['failed_before_raise']}, after {w['failed_after_raise']}")  # fmt: skip
    print(f"[walk-fix] {args.stage.upper()}: {SAID[args.stage, ok]}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    provenance.save_json(args.out, {
        "stage": args.stage, "layouts": STAGES[args.stage], "needed": NEEDED,
        "resamples": RESAMPLES, "gains": g, "passed": ok, "verdict": SAID[args.stage, ok],
        "models": models, "walks": walked,
        "run_commits": sorted({r["provenance"]["git"]["commit"] for r in every}),
    })  # fmt: skip


if __name__ == "__main__":
    main()
