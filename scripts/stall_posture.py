"""How GR00T stands at its wrong stops, and whether a correction ends like a demonstration (D-083).

Two comparisons, from states that are already saved. No simulation, no GPU.

- **At the stop.** GR00T's posture at each of the wrong stops that the corrections are made from
  (results/walk_fix/wrong_stops.json; the step comes from stalls.json.gz, the joints from the
  closed-loop dumps), beside the expert's when a correction begins. Every stop's measured lean is
  saved: scripts/wrong_stops.py --posture writes it into the stops, in place of a coin toss.
- **At the raise.** The robot when the arm begins to rise, after a correction and in the ordinary
  demonstrations: where the target is, heading, pelvis height, waist and arms.

    python scripts/stall_posture.py --dumps <folder> --run logs/walk_fix/pilot2-wrong.json \\
        --corrections logs/walk_fix/pilot2-recordings --demos logs/dataset/train-v1 \\
        --out logs/walk_fix/posture.json
"""

import argparse
import collections
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from correction_manifest import DEMOS, qualifies
from stall_check import CALL, DT, ROOT, offsets, spots_of
from vla_stance import yaw_of

from pi_wbc import provenance
from pi_wbc.stage3 import export as E
from pi_wbc.stage3 import layout as L
from pi_wbc.stage3.expert import ExpertParams

LEAN = ExpertParams().lean / 2  # rad of waist pitch: more counts as leaning (the expert's is 0.28)
BETWEEN = (LEAN / 2, 3 * LEAN / 2)  # neither upright nor leaning like the expert
WAIST = [E.STATE_NAMES.index(n) for n in E.WAIST]  # yaw, roll, pitch
ARMS = [E.STATE_NAMES.index(n) for side in E.SIDES for n in E.STATE_GROUPS[f"{side}_arm"]]
PITCH_GOAL = E.ACTION_NAMES.index("waist_pitch_joint_goal")
NEAR = 0.15  # m from the expert's hand's spot
POSE = ("ahead_cm", "side_cm", "yaw_deg", "pelvis_cm", "waist_yaw_deg", "waist_roll_deg",
        "waist_pitch_deg")  # fmt: skip


def stops_in(job: tuple[Path, dict[int, dict]]) -> list[dict]:
    """GR00T's posture at the stops that one dump file holds; `stops` by layout seed."""
    path, stops = job
    d = np.load(path)
    seeds = [int(s) for s in d["seeds"]]
    if not (found := [s for s in seeds if s in stops]):
        return []
    if int(d["execute"]) != CALL:
        raise ValueError(f"{path.name}: policy calls are not {CALL} steps apart")
    joints, chunk = d["step_joints"], d["chunk"]
    out = []
    for seed in found:
        i, stop = seeds.index(seed), stops[seed]
        k = round(stop["at_s"] / DT) - 1  # the last step of the still second
        q = joints[k, i]
        out.append({**stop, "waist": q[WAIST].tolist(), "arms": q[ARMS].tolist(),
                    "pitch_goal": float(chunk[k // CALL, i, k % CALL, PITCH_GOAL])})  # fmt: skip
    return out


def pose(d, meta: dict, k: int, hand: str, spots: dict[str, float]) -> dict:
    """The robot at step k of a recording, the target seen from the hand that works."""
    target = d["object_pose"][0, L.OBJECT_NAMES.index(meta["layout"]["target_object"]), :3]
    spot = spots["L"] if hand == "L" else -spots["R"]
    root = d["root_pose"][k : k + 1]
    track = {"pelvis": root[:, :3], "quat": root[:, 3:7], "target": target}
    ahead, side = offsets(track, {"L": spot, "R": -spot})  # one hand's spot, twice
    waist = np.degrees(d["joint_pos"][k, WAIST])
    numbers = (100 * ahead[0], 100 * side[0], np.degrees(yaw_of(root[:, 3:7])[0]),
               100 * root[0, 2], *waist)  # fmt: skip
    return {**dict(zip(POSE, map(float, numbers), strict=True)),
            "arms": d["joint_pos"][k, ARMS].tolist(), "hand": hand}  # fmt: skip


def at_the_raise(job: tuple[Path, str, dict, int]) -> dict:
    """One recording when its arm begins to rise, at or after step `start`, and at `start`."""
    path, hand, spots, start = job
    with np.load(path) as f:
        d = {k: f[k] for k in ("phase", "object_pose", "root_pose", "joint_pos")}
        meta = json.loads(str(f["meta"]))
    if list(meta["joint_names"]) != E.STATE_NAMES or meta["object_names"] != L.OBJECT_NAMES:
        raise ValueError(f"{path.name}: unexpected joint or object order")
    k = start + int(np.flatnonzero(d["phase"][start:] == meta["phases"].index("raise"))[0])
    return {"seed": int(path.stem), "raise": pose(d, meta, k, hand, spots),
            "start": pose(d, meta, start, hand, spots)}  # fmt: skip


def inside(x: np.ndarray, reference: np.ndarray) -> float:
    """The share of x within the middle 98% of the reference, for each column's own range."""
    lo, hi = np.percentile(reference, [1, 99], axis=0)
    return float(((x >= lo) & (x <= hi)).mean())


def worst_joint(x: np.ndarray, reference: np.ndarray) -> tuple[str, float]:
    """The arm joint with the smallest share inside, each joint judged by itself."""
    shares = [inside(x[:, [j]], reference[:, [j]]) for j in range(x.shape[1])]
    j = int(np.argmin(shares))
    return E.STATE_NAMES[ARMS[j]], shares[j]


def spread(x) -> list[float]:
    return np.percentile(np.asarray(x), [5, 50, 95]).round(2).tolist()


def lean_table(stops: list[dict]) -> dict:
    out = {}
    for name, group in (("up to 15 cm", [s for s in stops if s["off"] <= NEAR]),
                        ("further", [s for s in stops if s["off"] > NEAR])):  # fmt: skip
        pitch = np.array([s["waist"][2] for s in group])
        out[name] = {
            "stops": len(group), "leaning": int((pitch > LEAN).sum()),
            "between": int(((pitch > BETWEEN[0]) & (pitch < BETWEEN[1])).sum()),
            "pitch_rad": spread(pitch), "pitch_goal_rad": spread([s["pitch_goal"] for s in group]),
        }  # fmt: skip
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dumps", type=Path, required=True, help="folder of the dump folders")
    parser.add_argument("--run", type=Path, required=True, help="expert_rollout.py --wrong-stops")
    parser.add_argument("--corrections", type=Path, required=True, help="its recordings")
    parser.add_argument("--demos", type=Path, required=True, help="training set v1's recordings")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    spots = spots_of("ours")
    fix = ROOT / "results/walk_fix"
    stops = json.loads((fix / "wrong_stops.json").read_text())["stops"]
    stalls = provenance.load_json(fix / "stalls.json.gz")["episodes"]
    runs = collections.defaultdict(dict)
    for s in stops:
        stall = next(r for r in stalls[s["run"]] if r["seed"] == s["seed"])
        spot = spots["L"] if s["expert_hand"] == "L" else -spots["R"]
        runs[s["run"]][s["seed"]] = {"run": s["run"], "seed": s["seed"],
                                     "off": abs(s["left"] - spot),
                                     "at_s": stall["speed"]["at_s"]}  # fmt: skip
    demos = json.loads(DEMOS.read_text())
    hands = {e["seed"]: e["hand"][0].upper() for e in demos["episodes"]}
    good = [r for r in json.loads(args.run.read_text())["results"] if qualifies(r, spots)]

    with ProcessPoolExecutor(args.workers) as pool:
        jobs = []
        for run, wanted in runs.items():
            model, low, p = run.split("-")
            folder = args.dumps / f"s5-{model}-ck20000-val-{low}-{p}-dump"
            jobs += [(f, wanted) for f in sorted(folder.glob("batch-*.npz"))]
        groot = [r for rows in pool.map(stops_in, jobs) for r in rows]
        if len(groot) != len(stops):
            raise SystemExit(f"the dumps hold {len(groot)} of the {len(stops)} stops")
        jobs = [(args.corrections / f"{r['seed']}.npz", r["wrong_stop"]["hand"], spots,
                 r["wrong_stop"]["from_step"]) for r in good]  # fmt: skip
        corrected = list(pool.map(at_the_raise, jobs, chunksize=8))
        jobs = [(args.demos / f"{s}.npz", hands[s], spots, 0) for s in demos["chosen_seeds"]]
        ordinary = list(pool.map(at_the_raise, jobs, chunksize=8))

    lean = lean_table(groot)
    print(f"GR00T at its {len(groot)} wrong stops (leaning: waist pitch above {LEAN:.2f} rad)")
    for name, g in lean.items():
        print(f"  {name:12s} {g['leaning']:3d} of {g['stops']:3d} lean, {g['between']} in between; "
              f"pitch 5/50/95% {g['pitch_rad']}, its goal {g['pitch_goal_rad']}")  # fmt: skip
    start = np.array([r["start"]["arms"] for r in corrected])
    arms = {"groot": np.array([r["arms"] for r in groot]) - np.median(start, axis=0),
            "corrections": start - np.median(start, axis=0)}  # fmt: skip
    for name, x in arms.items():
        print(f"  arms, {name}: largest joint difference from the corrections' median start, "
              f"5/50/95% {spread(np.abs(x).max(axis=1))} rad")  # fmt: skip

    print(f"when the arm begins to rise, 5/50/95%: {len(corrected)} corrections, "
          f"{len(ordinary)} demonstrations")  # fmt: skip
    raised = {}
    for key in POSE:
        c, o = (np.array([r["raise"][key] for r in x]) for x in (corrected, ordinary))
        raised[key] = {"corrections": spread(c), "demonstrations": spread(o),
                       "inside": inside(c, o)}  # fmt: skip
        print(f"  {key:16s} {spread(c)!s:26s} {spread(o)!s:26s} "
              f"{raised[key]['inside']:.0%} within the demonstrations' middle 98%")  # fmt: skip
    for hand in "LR":  # each hand's own demonstrations: the idle arm is the other one
        c, o = (np.array([r["raise"]["arms"] for r in x if r["raise"]["hand"] == hand])
                for x in (corrected, ordinary))  # fmt: skip
        joint, share = worst_joint(c, o)
        raised[f"arms_{hand}"] = {"inside_pooled": inside(c, o), "worst_joint": joint,
                                  "inside": share}  # fmt: skip
        print(f"  arm joints, {hand} hand: {share:.0%} within at the worst joint, {joint}")
    provenance.save_json(args.out, {
        "lean_rad": LEAN, "between_rad": BETWEEN, "near_m": NEAR, "at_the_stop": lean,
        "arms_off_rad": {k: spread(np.abs(v).max(axis=1)) for k, v in arms.items()},
        "at_the_raise": raised, "stops": groot,
    })  # fmt: skip


if __name__ == "__main__":
    main()
