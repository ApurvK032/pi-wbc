"""The pilot's verdict: can the expert recover from GR00T's wrong stops? (D-080)

Reads a run of `expert_rollout.py --wrong-stops`. An episode counts if the robot really stood
at a wrong stop when the correction began, by the stall rule of scripts/stall_check.py over the
second before it (at the table, more than 6 cm to the side of both hands' spots, slower than
0.05 m/s at every step). Of the first 32 that count, in the order of their layout seeds, at least
29 must have moved to within 6 cm of the expert's hand's spot before the arm rose and been judged
a success by the shared judge, wrong walk included in the 60 s.

    python scripts/wrong_stop_pilot.py --run logs/walk_fix/pilot.json \\
        --out logs/walk_fix/verdict.json
"""

import argparse
import collections
import json
from pathlib import Path

import numpy as np
from stall_check import FORWARD, HEADING, OFF_SIDE, SECOND, offsets, spots_of, stopped

from pi_wbc import provenance
from pi_wbc.stats import wilson_interval

EPISODES, NEEDED = 32, 29


def track_of(poses, target) -> dict:
    """Poses (x, y, yaw) as the track stall_check works on."""
    p = np.asarray(poses, dtype=float).reshape(-1, 3)
    quat = np.stack([0 * p[:, 2], 0 * p[:, 2], np.sin(p[:, 2] / 2), np.cos(p[:, 2] / 2)], axis=1)
    return {"pelvis": p[:, :2], "quat": quat, "target": np.asarray(target, dtype=float)}


def counts(w: dict, spots: dict[str, float]) -> bool:
    """Whether the robot stood at a wrong stop when the correction began."""
    if w["window"] is None or len(w["window"]) != SECOND + 1:
        return False
    track = track_of(w["window"], w["target"])
    ahead, side = offsets(track, spots)
    near = (ahead >= FORWARD[0]) & (ahead <= FORWARD[1])
    near &= np.abs(np.asarray(w["window"])[:, 2]) < HEADING
    off = near & (np.abs(side) > OFF_SIDE)
    return bool(off.all()) and stopped(track, SECOND + 1, "speed", None)


def from_spot(pose, w: dict, spots: dict[str, float]) -> float:
    """How far (m) to the side of the expert's hand's spot a pose is."""
    left = spots["L"] if w["hand"] == "L" else -spots["R"]
    return abs(float(offsets(track_of([pose], w["target"]), {"L": left, "R": -left})[1][0]))


def outcome(row: dict, spots: dict[str, float]) -> dict:
    w = row["wrong_stop"]
    realigned = w["raise_pose"] is not None and from_spot(w["raise_pose"], w, spots) <= OFF_SIDE
    label = row["judge"]["label"]
    return {
        "seed": row["seed"], "counts": counts(w, spots), "lean": w["lean"], "stage": w["stage"],
        "off_cm": round(100 * from_spot(w["window"][-1], w, spots), 1) if w["window"] else None,
        "realigned": realigned, "label": label, "expert_label": row["label"],
        "failed_in": row["failed_in"], "recovered": realigned and label == "success",
    }  # fmt: skip


def verdict(rows: list[dict]) -> dict:
    used = sorted((r for r in rows if r["counts"]), key=lambda r: r["seed"])
    if len(used) < EPISODES:
        return {"counted": len(used), "recovered": None, "go": None}
    first = used[:EPISODES]
    n = sum(r["recovered"] for r in first)
    return {"counted": EPISODES, "recovered": n, "needed": NEEDED, "go": n >= NEEDED}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run = json.loads(args.run.read_text())
    spots = spots_of("ours")
    rows = [outcome(r, spots) for r in run["results"]]
    used = [r for r in rows if r["counts"]]
    print(f"{len(rows)} episodes; {len(used)} stood at a wrong stop when the correction began")
    if len(used) < len(rows):
        left_out = collections.Counter(r["stage"] for r in rows if not r["counts"])
        print(f"  the others, by how far they got: {dict(left_out)}")
    groups = {
        "all that count": used,
        "torso upright": [r for r in used if not r["lean"]],
        "torso leaning": [r for r in used if r["lean"]],
        "up to 15 cm from the expert's spot": [r for r in used if r["off_cm"] <= 15],
        "further": [r for r in used if r["off_cm"] > 15],
    }
    table = {}
    for name, g in groups.items():
        n = sum(r["recovered"] for r in g)
        ci = wilson_interval(n, len(g)) if g else (0.0, 0.0)
        table[name] = {"episodes": len(g), "recovered": n, "ci95": list(ci)}
        print(f"  {name:36s} {n:3d} of {len(g):3d}")
    for r in used:
        if not r["recovered"]:
            print(f"  not recovered: seed {r['seed']}, {r['off_cm']} cm off, lean {r['lean']}, "
                  f"realigned {r['realigned']}, judge {r['label']}, expert {r['expert_label']} "
                  f"in {r['failed_in']}")  # fmt: skip
    v = verdict(rows)
    if v["go"] is None:
        print(f"PILOT: only {v['counted']} of the {EPISODES} needed: no verdict, run more layouts")
    else:
        print(f"PILOT: {v['recovered']} of the first {EPISODES} recovered, needed {NEEDED}: "
              f"{'GO to training' if v['go'] else 'STOP, no training'}")  # fmt: skip
    provenance.save_json(args.out, {"verdict": v, "groups": table, "episodes": rows})


if __name__ == "__main__":
    main()
