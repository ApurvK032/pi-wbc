"""The camera test (D-094): its scenes, and its verdict. No simulator, no GPU.

`scenes` writes the three sets of still scenes (pi_wbc.stage3.hand_scenes) that
render_hand_scenes.py draws: `train` and `pairs` in pairs that differ only in the place of one
other object, and `natural`, ordinary layouts. Each set has its own layouts.

`verdict` reads the classifier's answers (hand_probe.py) and applies the rule of D-094, and adds the
prompt test (hand_prompt.py). The rule, fixed before any picture was made:

- the control: on the pairs from 0.6 m with every object in the picture, accuracy is at least 0.80.
  If not, the test is INCONCLUSIVE, since the classifier may be too weak to read any picture;
- PASS: on all pairs from 1.25 m, accuracy is at least 0.80, and its gain over the classifier that
  knows only the target's position has a 95% interval above zero (whole pairs resampled);
- otherwise FAIL.

A pair has one scene for each hand, so accuracy on pairs is balanced by itself.

    python scripts/hand_gate.py scenes --out logs/hand_gate/scenes
    python scripts/hand_gate.py verdict --scenes logs/hand_gate/scenes \\
        --probe logs/hand_gate/probe.json.gz --prompt logs/hand_gate/prompt-run8.json.gz \\
        logs/hand_gate/prompt-run9.json.gz --out logs/hand_gate/verdict.json
"""

import argparse
from pathlib import Path

import numpy as np

from pi_wbc import provenance
from pi_wbc.stage3 import hand_scenes as H

PASS = 0.80
CONTROL, GATE = 0.6, 1.25  # m
BORDER = 0.02  # m: closer than this to where the rule changes its mind
STEERS = 0.25  # of the turn the expert would make between the two hands
DRAWS = 20_000
KINDS = ("picture", "backbone", "position")


def interval(values: np.ndarray, draws: int = DRAWS) -> list[float]:
    """95% interval of the mean, resampling the rows."""
    rng = np.random.default_rng(0)
    means = [rng.choice(values, (500, len(values))).mean(axis=1) for _ in range(draws // 500)]
    return np.percentile(np.concatenate(means), [2.5, 97.5]).tolist()


def pairs_of(scenes: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for s in scenes:
        out.setdefault(s["name"][:-1], []).append(s)
    for name, two in out.items():
        if len(two) != 2 or {s["hand"] for s in two} != {"left", "right"}:
            raise ValueError(f"{name} is not a pair with one scene for each hand")
    return out


def right(scene: dict, answers: dict[str, float]) -> float:
    return float((answers[scene["name"]] > 0) == (scene["hand"] == "left"))


def score_pairs(scenes: list[dict], answers: dict) -> dict:
    """Accuracy on a set of pairs, for each kind of classifier, and the gain over position alone."""
    pairs = list(pairs_of(scenes).values())
    each = {k: np.array([np.mean([right(s, answers[k]) for s in p]) for p in pairs]) for k in KINDS}
    out = {"pairs": len(pairs)}
    for k in KINDS:
        out[k] = {"accuracy": float(each[k].mean()), "ci95": interval(each[k]),
                  "both_right": float((each[k] == 1).mean())}  # fmt: skip
        if k != "position":
            gain = each[k] - each["position"]
            out[k] |= {"gain": float(gain.mean()), "gain_ci95": interval(gain)}
    return out


def balanced(scenes: list[dict], answers: dict[str, float]) -> float | None:
    rates = [np.mean([right(s, answers) for s in scenes if s["hand"] == h])
             for h in ("left", "right") if any(s["hand"] == h for s in scenes)]  # fmt: skip
    return float(np.mean(rates)) if len(rates) == 2 else None


def judge(pairs: list[dict], natural: list[dict], answers: dict) -> dict:
    """The verdict of D-094 and everything reported beside it."""
    at = {d: [s for s in pairs if s["distance"] == d] for d in H.DISTANCES}
    whole = {s["name"][:-1] for s in pairs} - {s["name"][:-1] for s in pairs if not all(s["seen"])}
    control = score_pairs([s for s in at[CONTROL] if s["name"][:-1] in whole], answers["pairs"])
    by_distance = {str(d): score_pairs(at[d], answers["pairs"]) for d in H.DISTANCES}
    gate = by_distance[str(GATE)]["picture"]
    if control["picture"]["accuracy"] < PASS:
        verdict = "INCONCLUSIVE"
    elif gate["accuracy"] >= PASS and gate["gain_ci95"][0] > 0:
        verdict = "PASS"
    else:
        verdict = "FAIL"
    clear = {s["name"][:-1] for s in pairs} - {
        s["name"][:-1] for s in pairs if s["margin"] < BORDER
    }
    ordinary = {}
    for d in H.DISTANCES:
        here = [s for s in natural if s["distance"] == d]
        sets = {"all": here, "clear": [s for s in here if s["margin"] >= BORDER],
                "borderline": [s for s in here if s["margin"] < BORDER]}  # fmt: skip
        ordinary[str(d)] = {
            name: {"scenes": len(x)} | {k: balanced(x, answers["natural"][k]) for k in KINDS}
            for name, x in sets.items()
        }
    return {
        "verdict": verdict, "control": control, "pairs": by_distance,
        "clear_pairs": {str(d): score_pairs([s for s in at[d] if s["name"][:-1] in clear],
                                            answers["pairs"]) for d in H.DISTANCES},
        "all_objects_seen": {str(d): float(np.mean([all(s["seen"]) for s in at[d]]))
                             for d in H.DISTANCES},
        "natural": ordinary,
    }  # fmt: skip


def steering(data: dict) -> dict:
    """Does one model turn toward the stance of the hand it is told to use? One row per picture:
    the turn for "right" minus the turn for "left", and the same for the expert."""
    rows = data["rows"]
    turn = np.array([r["right"] - r["left"] for r in rows])
    expert = np.array([r["expert_right"] - r["expert_left"] for r in rows])
    target = np.array([(r["other_target"] - r["plain"]) * np.sign(r["other_side"]) for r in rows])
    ci = interval(turn)
    return {
        "pictures": len(rows), "turn": float(turn.mean()), "ci95": ci,
        "expert": float(expert.mean()), "share": float(turn.mean() / expert.mean()),
        "other_target_turn": float(target.mean()), "other_target_ci95": interval(target),
        "steers": bool(ci[0] > 0 and turn.mean() >= STEERS * expert.mean()),
    }  # fmt: skip


def write_scenes(args) -> None:
    postures = H.load_postures()
    for group, (a, b) in H.SETS.items():
        scenes, tally = H.make(group, range(a, b), postures)
        provenance.save_json(args.out / f"{group}.json.gz", {"tally": tally, "scenes": scenes})
        left = np.mean([s["hand"] == "left" for s in scenes])
        seen = np.mean([all(s["seen"]) for s in scenes])
        print(f"[scenes] {group}: {len(scenes)} from {tally['layouts']} layouts "
              f"({tally['no_partner']} had no partner); left {left:.1%}; every object in the "
              f"picture {seen:.1%}; target in it from {tally['kept'] / tally['drawn']:.1%} "
              f"of the poses drawn")  # fmt: skip


def write_verdict(args) -> None:
    sets = {n: provenance.load_json(args.scenes / f"{n}.json.gz")["scenes"]
            for n in ("pairs", "natural")}  # fmt: skip
    probe = provenance.load_json(args.probe)
    out = judge(sets["pairs"], sets["natural"], probe["answers"])
    print("pairs        pictures: accuracy (95%)   both right | after the instruction | position")
    for d, r in out["pairs"].items():
        p = r["picture"]
        print(f"   {d:>4} m    {p['accuracy']:.1%} ({p['ci95'][0]:.1%} to {p['ci95'][1]:.1%})   "
              f"{p['both_right']:.1%} | {r['backbone']['accuracy']:.1%} | "
              f"{r['position']['accuracy']:.1%}")  # fmt: skip
    c = out["control"]
    print(f"control, 0.6 m with every object in the picture: {c['picture']['accuracy']:.1%} "
          f"of {c['pairs']} pairs")  # fmt: skip
    clear = out["clear_pairs"][str(GATE)]
    print(f"pairs from {GATE} m, both members 2 cm or more from where the rule changes: "
          f"{clear['picture']['accuracy']:.1%} of {clear['pairs']} pairs")  # fmt: skip
    for d, r in out["natural"].items():
        show = ", ".join(f"{n} {v['picture']:.1%} (position {v['position']:.1%})"
                         for n, v in r.items() if v["picture"] is not None)  # fmt: skip
        print(f"ordinary layouts, {d} m, balanced: {show}")
    print(f"CAMERA TEST: {out['verdict']}")
    out["steering"] = {}
    for path in args.prompt:
        data = provenance.load_json(path)
        out["steering"][data["name"]] = s = steering(data)
        print(f"[prompt] {data['name']}: 'right hand' against 'left hand' turns it {s['turn']:+.3f}"
              f" rad/s ({s['ci95'][0]:+.3f} to {s['ci95'][1]:+.3f}), the expert {s['expert']:+.3f}"
              f"; another target turns it {s['other_target_turn']:+.3f} toward it")  # fmt: skip
    steers = bool(out["steering"]) and all(s["steers"] for s in out["steering"].values())
    out["instruction_steers"] = steers
    out |= {k: probe[k] for k in ("model", "finder_steps", "reader_steps", "patches", "training")}
    print(f"THE INSTRUCTION ALREADY STEERS THE HAND: {'yes' if steers else 'no'}")
    provenance.save_json(args.out, out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="what", required=True)
    s = sub.add_parser("scenes")
    s.add_argument("--out", type=Path, required=True, help="folder")
    v = sub.add_parser("verdict")
    v.add_argument("--scenes", type=Path, required=True)
    v.add_argument("--probe", type=Path, required=True)
    v.add_argument("--prompt", type=Path, nargs="*", default=[])
    v.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    write_scenes(args) if args.what == "scenes" else write_verdict(args)


if __name__ == "__main__":
    main()
