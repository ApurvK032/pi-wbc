"""Is more solved when the hand is read from the picture and named? (D-096)

Runs 10 and 11 were trained on the same frames in the same order as runs 8 and 9; only the words
differ. Here they get the hand that the reader sees in the picture, and runs 8 and 9 the plain
instruction. Written before runs 10 and 11 existed. Two stages:

- `validation` (40000-40255) only decides whether the test is run: both training seeds' gains above
  zero and a mean gain of at least 3 points. The finding that led here was made on these
  layouts (D-093), so nothing is claimed from it.
- `test` (61000-61499, never used before) is where the claim comes from: naming the hand helped if
  the 95% interval of the mean gain is above zero and both seeds' gains are. Both gains and the
  interval are reported whatever they are.

Gains, intervals and the demand for equal settings are those of scripts/walk_fix_compare.py (D-087).

    python scripts/hand_cue_compare.py --stage validation --old results/walk_fix/validation \\
        --new logs/hand_cue/val --out logs/hand_cue/validation.json
"""

import argparse
import collections
import json
from pathlib import Path

import numpy as np
import walk_fix_compare as W

from pi_wbc import provenance
from pi_wbc.stage3 import hand_cue as HC
from pi_wbc.stats import wilson_interval

PAIRS = (("run8-ours", "run10-read", 42), ("run9-ours", "run11-read", 43))  # old, new, seed
PASSES = (1, 2)
STAGES = {"validation": (40000, 40255), "test": (61000, 61499)}
NEEDED = 3.0  # points, validation only
SAID = {("validation", True): "GO to the test", ("validation", False): "STOP, no test",
        ("test", True): "naming the hand helped", ("test", False): "no gain shown"}  # fmt: skip


def load(folder: Path, model: str, k: int, stage: str) -> dict:
    """One run, if it was made in the plain way but for the hand."""
    name = f"{model}-p{k}.json"
    run = json.loads((folder / name).read_text())
    read = model.endswith("-read")
    want = {**W.PLAIN, "policy_seed": k, "hand_cue": "read" if read else None,
            "cue_distance": HC.TRIGGER if read else None}  # fmt: skip
    wrong = {key: run.get(key) for key in want if run.get(key) != want[key]}
    if run.get("condition", {"name": "normal"})["name"] != "normal":
        wrong["condition"] = run["condition"]["name"]
    if wrong:
        raise ValueError(f"{name}: not the evaluation of D-096, {wrong}")
    first, last = STAGES[stage]
    if sorted(r["seed"] for r in run["results"]) != list(range(first, last + 1)):
        raise ValueError(f"{name}: not exactly one episode for each layout {first}-{last}")
    return run


def verdict(g: dict, stage: str) -> bool:
    both = min(g["by_seed"]) > 0
    return bool(both and (g["ci95"][0] > 0 if stage == "test" else g["mean"] >= NEEDED))


def told(runs: list[dict]) -> dict:
    """How often the hand was named, and how often it was the expert's."""
    cues = [r["cue"] for run in runs for r in run["results"]]
    given = [c for c in cues if c is not None]
    same = np.mean([c["hand"] == c["expert"] for c in given]) if given else 0.0
    return {"episodes": len(cues), "named": len(given), "as_the_expert": float(same)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--old", type=Path, required=True, help="folder of runs 8 and 9")
    parser.add_argument("--new", type=Path, required=True, help="folder of runs 10 and 11")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    runs = {}
    for old, new, _ in PAIRS:
        for folder, model in ((args.old, old), (args.new, new)):
            runs[model] = [load(folder, model, k, args.stage) for k in PASSES]
    every = [r for passes in runs.values() for r in passes]
    for key in W.SAME:
        if any(r[key] != every[0][key] for r in every):
            raise ValueError(f"the runs differ in {key}")
    models = {}
    for old, new, seed in PAIRS:
        for model in (old, new):
            rows = [W.solved(r) for r in runs[model]]
            failed = collections.Counter(
                e["label"] for r in runs[model] for e in r["results"] if e["label"] != "success"
            )
            models[model] = {
                "training_seed": seed, "failed": dict(failed.most_common()),
                "passes": [{"solved": int(x.sum()), "episodes": len(x),
                            "ci95": wilson_interval(int(x.sum()), len(x))} for x in rows],
                "told": told(runs[model]) if model == new else None,
            }  # fmt: skip
            text = ", ".join(f"{p['solved']}/{p['episodes']}" for p in models[model]["passes"])
            print(f"[hand] {model} (seed {seed}): {text}; failed: {models[model]['failed']}")
            if (t := models[model]["told"]) is not None:
                print(f"[hand] {model}: a hand named in {t['named']} of {t['episodes']} episodes, "
                      f"the expert's in {t['as_the_expert']:.1%} of them")  # fmt: skip
    old, new = (np.stack([[W.solved(r) for r in runs[p[i]]] for p in PAIRS]) for i in (0, 1))
    g = W.gains(old, new)
    ok = verdict(g, args.stage)
    for (_, model, seed), points in zip(PAIRS, g["by_seed"], strict=True):
        print(f"[hand] {model}, seed {seed}: {points:+.1f} points")
    print(f"[hand] mean {g['mean']:+.1f} points, 95% interval {g['ci95'][0]:+.1f} to "
          f"{g['ci95'][1]:+.1f}")  # fmt: skip
    print(f"NAMED HAND, {args.stage.upper()}: {SAID[args.stage, ok]}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    provenance.save_json(args.out, {
        "stage": args.stage, "layouts": STAGES[args.stage], "needed": NEEDED, "gains": g,
        "passed": ok, "verdict": SAID[args.stage, ok], "models": models,
        "gpus": {m: [[g["name"] for g in r["provenance"]["gpus"]] for r in rs]
                 for m, rs in runs.items()},
        "run_commits": sorted({r["provenance"]["git"]["commit"] for r in every}),
    })  # fmt: skip


if __name__ == "__main__":
    main()
