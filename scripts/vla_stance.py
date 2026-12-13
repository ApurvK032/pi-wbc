"""Where a policy stands when its arm comes up, against the expert's recordings (D-062).

Reads a closed-loop run made with `vla_eval.py --dump` (every control step's joint, pelvis, palm
and object positions) and the expert's recordings of the same layouts. For each episode it gives
the hand that worked, when the arm came up, and where the target object was at that moment in
the robot's body frame: forward of the pelvis, and sideways toward the working hand. The mean of
the same two numbers over the expert's recordings is "the spot" a stance is measured from.

The arm "comes up" at the first control step with a shoulder pitch joint 0.3 rad from where it
started: the same test for the policy and the expert. The policy's hand is the palm that comes
closest to the target's starting place; the expert's is the arm whose shoulder moves more.

    uv run python scripts/vla_stance.py --result logs/vla/run.json --dump logs/vla/run-dump \\
        --recordings logs/dataset/val-v1 --out logs/vla/run-stance.json
"""

import argparse
import collections
import itertools
import json
from pathlib import Path

import numpy as np

from pi_wbc import provenance
from pi_wbc.stage3 import export as E
from pi_wbc.stage3 import layout as L

DT = 0.02  # s per control step
ARM_UP = 0.3  # rad a shoulder pitch joint has moved from its start
BINS_CM = (0, 3, 6, 10, 20)  # sideways distance from the spot; the last bin is open
SHOULDERS = [E.STATE_NAMES.index(f"{s}_shoulder_pitch_joint") for s in ("left", "right")]

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--result", type=Path, required=True, help="vla_eval's result file")
parser.add_argument("--dump", type=Path, required=True, help="the same run's --dump folder")
parser.add_argument("--recordings", type=Path, required=True, help="the expert's episodes")
parser.add_argument("--out", type=Path, required=True)


def yaw_of(quat: np.ndarray) -> np.ndarray:
    """Heading from an (x, y, z, w) quaternion."""
    x, y, z, w = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def arm_up(shoulders: np.ndarray) -> int | None:
    """The first step with a shoulder pitch `ARM_UP` from its start, from (T, 2) angles."""
    moved = np.abs(shoulders - shoulders[0]).max(axis=1) > ARM_UP
    return int(np.argmax(moved)) if moved.any() else None


def target_in_body(target, pelvis, yaw, hand: str) -> tuple[float, float]:
    """The target forward of the pelvis and sideways toward the working hand (m)."""
    d = target[:2] - pelvis[:2]
    c, s = np.cos(-yaw), np.sin(-yaw)
    left = s * d[0] + c * d[1]
    return float(c * d[0] - s * d[1]), float(left if hand == "L" else -left)


def expert_stance(folder: Path, seed: int) -> dict | None:
    """The expert's hand, arm-up time and the target in its body frame, from its recording."""
    d = np.load(folder / f"{seed}.npz")
    meta = json.loads(str(d["meta"]))
    names = list(meta["joint_names"])
    cols = [names.index(f"{s}_shoulder_pitch_joint") for s in ("left", "right")]
    sh = d["joint_pos"][:, cols]
    k = arm_up(sh)
    if k is None:
        return None
    hand = "L" if np.ptp(sh[:, 0]) > np.ptp(sh[:, 1]) else "R"
    target = d["object_pose"][0, list(meta["object_names"]).index(L.sample(seed).target_object)]
    pose = d["root_pose"][k]
    forward, side = target_in_body(target, pose, yaw_of(pose[3:7]), hand)
    return {"hand": hand, "arm_up_s": k * DT, "forward": forward, "side": side}


def main() -> None:
    args = parser.parse_args()
    result = json.loads(args.result.read_text())
    labels = {r["seed"]: r for r in result["results"]}
    expert = {s: expert_stance(args.recordings, s) for s in labels}
    ref = [e for e in expert.values() if e is not None]
    spot = {
        "forward": float(np.mean([e["forward"] for e in ref])),
        "side": float(np.mean([e["side"] for e in ref])),
        "forward_sd": float(np.std([e["forward"] for e in ref])),
        "side_sd": float(np.std([e["side"] for e in ref])),
        "recordings": len(ref),
        "left_hand": sum(e["hand"] == "L" for e in ref),
    }
    episodes = []
    for f in sorted(args.dump.glob("batch-*.npz")):
        d = np.load(f)
        names = [str(x) for x in d["objects"]]
        for i, seed in enumerate(int(s) for s in d["seeds"][: d["step_pelvis"].shape[1]]):
            n = min(len(d["step_pelvis"]), round(labels[seed]["time_s"] / DT))  # its own end
            target = d["step_objects"][0, i, names.index(L.sample(seed).target_object)]
            reach = np.linalg.norm(d["step_palms"][:n, i] - target[None, None], axis=2)
            hand = "LR"[int(np.argmin(reach.min(axis=0)))]
            ex = expert[seed]
            row = {
                "seed": seed,
                "label": labels[seed]["label"],
                "hand": hand,
                "expert_hand": None if ex is None else ex["hand"],
                "expert_arm_up_s": None if ex is None else ex["arm_up_s"],
            }
            k = arm_up(d["step_joints"][:n, i][:, SHOULDERS])
            if k is not None:
                yaw = yaw_of(d["step_pelvis_quat"][k, i])
                forward, side = target_in_body(target, d["step_pelvis"][k, i], yaw, hand)
                row |= {
                    "arm_up_s": k * DT,
                    "forward": forward,
                    "side": side,
                    "off_forward": forward - spot["forward"],
                    "off_side": side - spot["side"],
                }
            episodes.append(row)
    episodes.sort(key=lambda r: r["seed"])

    raised = [r for r in episodes if "side" in r]
    off = np.array([abs(r["off_side"]) for r in raised])
    solved = np.array([r["label"] == "success" for r in raised])
    edges = [*(b / 100 for b in BINS_CM), np.inf]
    bins = []
    for lo, hi in itertools.pairwise(edges):
        m = (off >= lo) & (off < hi)
        counts = collections.Counter(r["label"] for r, keep in zip(raised, m, strict=True) if keep)
        bins.append({"from_cm": round(lo * 100), "to_cm": None if np.isinf(hi) else round(hi * 100),
                     "episodes": int(m.sum()), "solved": int(solved[m].sum()),
                     "labels": dict(counts)})  # fmt: skip
    near = off <= 0.06
    summary = {
        "episodes": len(episodes),
        "arm_raised": len(raised),
        "solved": sum(r["label"] == "success" for r in episodes),
        "same_hand_as_expert": sum(r["hand"] == r["expert_hand"] for r in episodes),
        "median_abs_off_side": float(np.median(off)),
        "median_abs_off_forward": float(np.median([abs(r["off_forward"]) for r in raised])),
        "within_6cm": {"episodes": int(near.sum()), "solved": int(solved[near].sum())},
        "beyond_6cm": {"episodes": int((~near).sum()), "solved": int(solved[~near].sum())},
        "bins": bins,
    }
    print(f"[stance] {args.result}: low level {result['low_level']}, "
          f"{summary['solved']}/{len(episodes)} solved; the expert's spot: target "
          f"{spot['forward']:.3f} m ahead (sd {spot['forward_sd']:.3f}), {spot['side']:.3f} m to "
          f"the working side (sd {spot['side_sd']:.3f}), {len(ref)} recordings")  # fmt: skip
    print(f"[stance] sideways from the spot: median {100 * summary['median_abs_off_side']:.1f} cm;"
          f" forward: median {100 * summary['median_abs_off_forward']:.1f} cm; "
          f"same hand as the expert in {summary['same_hand_as_expert']}")  # fmt: skip
    for b in bins:
        to = "more" if b["to_cm"] is None else f"{b['to_cm']:4d}"
        print(f"[stance] {b['from_cm']:3d} to {to} cm: {b['solved']:2d} of {b['episodes']:2d} "
              f"solved {b['labels']}")  # fmt: skip
    for key in ("within_6cm", "beyond_6cm"):
        print(f"[stance] {key}: {summary[key]['solved']} of {summary[key]['episodes']} solved")
    provenance.save_json(args.out, {
        "result": str(args.result), "dump": str(args.dump), "recordings": str(args.recordings),
        "low_level": result["low_level"],
        "approach_recordings": result.get("approach_recordings"),
        "run_commit": result["provenance"]["git"]["commit"],
        "arm_up_rad": ARM_UP, "spot": spot, "summary": summary, "episodes": episodes,
    })  # fmt: skip


if __name__ == "__main__":
    main()
