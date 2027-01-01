"""Does GR00T use the hand its instruction names? Every layout asked with both hands (D-096).

Each model runs every layout twice with the same sampling seed, and both runs are the same until
the reader says the target is near. Then one run is told "with your left hand" and the other "with
your right hand". Per layout that gives one of: followed both, used the hand not asked for both
times, the same hand twice, no arm raised at least once, or never told.

STEERS, the rule agreed in D-093's plan: the share of layouts that followed both minus the share
that did the reverse has a 95% interval above zero over both models (whole layouts resampled), and
is above zero in each. A model that ignores the words gets zero on average, whatever its habits.
The same is shown for the layouts with 12 cm or more of room on both sides, where either hand fits.

The hand is the palm that came closest to the target's place in an episode that raised an arm
(scripts/vla_stance.py), as in D-093. The same runs also say, without any more, what other ways to
name a hand would have solved: for each layout, take the run that was told the hand in question.

    python scripts/hand_steer.py --folder logs/hand_cue/steer --dumps <folder> \\
        --models run10 run11 --out logs/hand_cue/steer.json
"""

import argparse
import collections
import json
from pathlib import Path

import hand_gate as G
import numpy as np
import vla_stance as V

from pi_wbc import provenance
from pi_wbc.stage3 import hand_cue as HC
from pi_wbc.stage3 import hand_scenes as H
from pi_wbc.stage3 import layout as L

ROOMY = 0.12  # m beside the target on both sides
RESAMPLES = 20_000
SAME = ("fps", "execute_frames", "num_envs", "max_s", "policy_seed", "cue_distance", "low_level",
        "render_seed", "judge", "controller_run")  # fmt: skip


def hands_used(result: dict, dump: Path) -> dict[int, str | None]:
    """The hand of every episode, from the run's per-step record."""
    ends = {r["seed"]: r["time_s"] for r in result["results"]}
    out = {}
    for f in sorted(dump.glob("batch-*.npz")):
        with np.load(f) as d:
            names = [str(x) for x in d["objects"]]
            joints, palms, things = d["step_joints"], d["step_palms"], d["step_objects"]
            for i, seed in enumerate(int(s) for s in d["seeds"][: joints.shape[1]]):
                n = min(len(joints), round(ends[seed] / V.DT))
                target = things[0, i, names.index(L.sample(seed).target_object)]
                raised = V.arm_up(joints[:n, i][:, V.SHOULDERS]) is not None
                reach = np.linalg.norm(palms[:n, i] - target, axis=2).min(axis=0)
                out[seed] = HC.HANDS[int(np.argmin(reach))] if raised else None
    if set(out) != set(ends):
        raise ValueError(f"{dump}: not the episodes of the result file")
    return out


def load(folder: Path, dumps: Path, model: str, told: str, k: int) -> tuple[dict, dict[int, dict]]:
    """One run, and its episodes by layout: what was named, what was used, how it ended."""
    name = f"{model}-{told}-p{k}"
    result = json.loads((folder / f"{name}.json").read_text())
    if result.get("hand_cue") != told:
        raise ValueError(f"{name}: run with --hand-cue {result.get('hand_cue')}")
    used = hands_used(result, dumps / f"{name}-dump")
    return result, {
        r["seed"]: {"solved": r["label"] == "success", "label": r["label"], "cue": r["cue"],
                    "used": used[r["seed"]]} for r in result["results"]
    }  # fmt: skip


def kind(left: dict, right: dict) -> str:
    """What one layout's two runs show."""
    if left["cue"] is None or right["cue"] is None:
        return "never told"
    used = (left["used"], right["used"])
    return {("left", "right"): "followed both", ("right", "left"): "reversed both",
            ("left", "left"): "left twice", ("right", "right"): "right twice"}.get(
                used, "no arm raised")  # fmt: skip


def steering(score: np.ndarray) -> dict:
    """`score`: (models, layouts), 1 for both followed, -1 for both reversed, otherwise 0."""
    lo, hi = G.interval(score.mean(axis=0), RESAMPLES)
    each = score.mean(axis=1).tolist()
    return {"layouts": score.shape[1], "by_model": each, "mean": float(score.mean()),
            "ci95": [lo, hi], "steers": bool(lo > 0 and min(each) > 0)}  # fmt: skip


def choices(pairs: list[tuple[dict, dict]], hands: list[str]) -> dict[str, float]:
    """The share solved if the hand had been named in another way. Needs no further run: each
    layout was run with either."""

    def rate(pick) -> float:
        solved = [p[HC.HANDS.index(h)]["solved"] for p, h in zip(pairs, pick, strict=True)]
        return float(np.mean(solved))

    read = []
    for (left, right), h in zip(pairs, hands, strict=True):
        cue = left["cue"] or right["cue"]
        read.append(cue["read"] if cue else h)  # never told: both runs had the plain words
    return {
        "read from the picture": rate(read),
        "the expert's": rate(hands),
        "always right": rate(["right"] * len(hands)),
        "always left": rate(["left"] * len(hands)),
        "read as the expert": float(np.mean([a == b for a, b in zip(read, hands, strict=True)])),
    }


def apart(left: dict, right: dict) -> float | None:
    """How far apart (m) the two runs' robots were when they were told."""
    if left["cue"] is None or right["cue"] is None:
        return None
    a, b = (np.array(x["cue"]["pelvis"][:2]) for x in (left, right))
    return float(np.linalg.norm(a - b))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--dumps", type=Path, required=True, help="folder of the runs' --dump")
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--passes", type=int, nargs="+", default=[1], help="the sampling seeds")
    parser.add_argument("--prompt", type=Path, nargs="*", default=[],
                        help="scripts/hand_prompt.py's files, shown beside")  # fmt: skip
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    runs, settings = {}, []
    for model in args.models:
        for k in args.passes:
            for told in HC.HANDS:
                result, rows = load(args.folder, args.dumps, model, told, k)
                runs[model, k, told] = rows
                settings.append({key: result.get(key) for key in SAME} | {"policy_seed": None})
    if any(s != settings[0] for s in settings):
        raise SystemExit("the runs were not made in the same way")
    layouts = sorted(next(iter(runs.values())))
    if any(sorted(r) != layouts for r in runs.values()):
        raise SystemExit("the runs did not use the same layouts")
    if any(L.split_of(s) != "dev" for s in layouts):
        raise SystemExit("steering is tested on development layouts only")
    lays = [L.sample(s) for s in layouts]
    hands = [H.hand_of(x) for x in lays]
    roomy = np.array([min(H.room(x).values()) >= ROOMY for x in lays])

    score, models, rows = [], {}, []
    value = {"followed both": 1.0, "reversed both": -1.0}
    for model in args.models:
        mine = []
        for k in args.passes:
            pairs = [(runs[model, k, "left"][s], runs[model, k, "right"][s]) for s in layouts]
            kinds = [kind(*p) for p in pairs]
            mine.append([value.get(x, 0.0) for x in kinds])
            gaps = [g for p in pairs if (g := apart(*p)) is not None]
            models[f"{model}-p{k}"] = {
                "kinds": dict(collections.Counter(kinds).most_common()),
                "roomy": dict(collections.Counter(
                    x for x, r in zip(kinds, roomy, strict=True) if r).most_common()),
                "solved": choices(pairs, hands),
                "apart_when_told_m": np.percentile(gaps, [50, 95]).tolist() if gaps else None,
            }  # fmt: skip
            rows += [{"model": model, "pass": k, "seed": s, "kind": x, "expert": h,
                      "left": p[0], "right": p[1]}
                     for s, x, h, p in zip(layouts, kinds, hands, pairs, strict=True)]  # fmt: skip
        score.append(np.mean(mine, axis=0))
    score = np.array(score)
    every, room = steering(score), steering(score[:, roomy]) if roomy.any() else None
    for name, m in models.items():
        print(f"[steer] {name}: {m['kinds']}; with room on both sides {m['roomy']}")
        print(f"[steer] {name}: solved if the hand named is "
              + ", ".join(f"{k} {v:.1%}" for k, v in m["solved"].items()))  # fmt: skip
        if m["apart_when_told_m"]:
            a = m["apart_when_told_m"]
            print(f"[steer] {name}: the two runs were {100 * a[0]:.1f} cm apart when told (median; "
                  f"95th percentile {100 * a[1]:.1f})")  # fmt: skip
    for name, x in (("all layouts", every), ("room on both sides", room)):
        if x is not None:
            print(f"[steer] {name} ({x['layouts']}): followed both minus reversed both "
                  f"{100 * x['mean']:+.1f} points ({100 * x['ci95'][0]:+.1f} to "
                  f"{100 * x['ci95'][1]:+.1f}); by model "
                  + ", ".join(f"{100 * v:+.1f}" for v in x["by_model"]))  # fmt: skip
    still = {}
    for path in args.prompt:
        data = provenance.load_json(path)
        still[data["name"]] = s = G.steering(data)
        print(f"[steer] {data['name']} on still pictures: 'right' against 'left' turns it "
              f"{s['turn']:+.3f} rad/s, {s['share']:.0%} of the expert's")  # fmt: skip
    print(f"THE NAMED HAND STEERS: {'yes' if every['steers'] else 'no'}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    provenance.save_json(args.out, {
        "steers": every["steers"], "all": every, "roomy": room, "models": models,
        "still_pictures": still, "layouts": [layouts[0], layouts[-1]], "rows": rows,
    })  # fmt: skip


if __name__ == "__main__":
    main()
