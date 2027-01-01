"""Do the correction clips end where the demonstrations can take over? (D-085)

A clip's last frame is the end of the arm's raise (scripts/correction_manifest.py). From the next
one, the reach, GR00T has only the ordinary demonstrations to go by. This compares the chosen
corrections with the 1,000 demonstrations at matching steps, for each working hand and each
quantity by itself: both arms' and the waist's joints, the pelvis height, and where the target is.
Three moments: the raise's first frame, its last, and the first 15 frames of the reach (one interval
between GR00T's calls; the worst of them counts).

For each: the share of corrections within the demonstrations' middle 98%, and how far outside it the
95th percentile of the corrections lies, beside how much that quantity normally changes in 15 steps.
**The clips are extended to the end of the reach** if, at the last two moments, that distance is
larger than both the normal change and 1 degree (1 cm for lengths), for any quantity.

    python scripts/raise_handoff.py --manifest logs/walk_fix/corrections-manifest.json \\
        --recordings logs/dataset/corrections-v1 --demos logs/dataset/train-v1 \\
        --out logs/walk_fix/corrections-handoff.json
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from correction_manifest import DEMOS
from stall_check import CALL, offsets, spots_of
from stall_posture import ARMS, WAIST
from vla_stance import yaw_of

from pi_wbc import provenance
from pi_wbc.stage3 import export as E
from pi_wbc.stage3 import layout as L

NAMES = [E.STATE_NAMES[i].removesuffix("_joint") for i in ARMS + WAIST]
NAMES += ["heading", "pelvis_height", "target_ahead", "target_side"]
UNITS = ["deg"] * (len(NAMES) - 3) + ["cm"] * 3
FLOOR = 1.0  # degree or cm: less than this is no mismatch, however still the joint is
MOMENTS = {"first of the raise": slice(0, 1), "last of the raise": slice(1, 2),
           "first 15 of the reach": slice(2, 2 + CALL)}  # fmt: skip
DECIDE = ("last of the raise", "first 15 of the reach")


def quantities(d, meta: dict, hand: str, spots: dict[str, float]) -> np.ndarray:
    """(steps, NAMES) in degrees and cm, the target seen from the working hand's spot."""
    target = d["object_pose"][0, L.OBJECT_NAMES.index(meta["layout"]["target_object"]), :3]
    spot = spots["L"] if hand == "L" else -spots["R"]
    root = d["root_pose"]
    track = {"pelvis": root[:, :3], "quat": root[:, 3:7], "target": target}
    ahead, side = offsets(track, {"L": spot, "R": -spot})
    where = np.stack([np.degrees(yaw_of(root[:, 3:7])), 100 * root[:, 2], 100 * ahead, 100 * side])
    return np.concatenate([np.degrees(d["joint_pos"][:, ARMS + WAIST]), where.T], axis=1)


def moments(job: tuple[Path, str, dict, int]) -> dict:
    """One recording at the steps compared, and 15 steps later. `start`: where to look from."""
    path, hand, spots, start = job
    with np.load(path) as f:
        d = {k: f[k] for k in ("phase", "object_pose", "root_pose", "joint_pos")}
        meta = json.loads(str(f["meta"]))
    if list(meta["joint_names"]) != E.STATE_NAMES or meta["object_names"] != L.OBJECT_NAMES:
        raise ValueError(f"{path.name}: unexpected joint or object order")
    phase = d["phase"][start:]
    raising = start + int(np.flatnonzero(phase == meta["phases"].index("raise"))[0])
    reach = start + int(np.flatnonzero(phase == meta["phases"].index("reach"))[0])
    at = np.array([raising, reach - 1, *range(reach, reach + CALL)])
    x = quantities(d, meta, hand, spots)
    return {"hand": hand, "at": x[at], "later": x[at + CALL],
            "start_pitch": float(np.radians(x[start, NAMES.index("waist_pitch")]))}  # fmt: skip


def outside(x: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, np.maximum(lo - x, x - hi))


def compare(corrections: list[dict], demos: list[dict]) -> dict:
    """By moment, every quantity's coverage, distance outside and normal change (the step of the
    moment at which each is worst)."""
    c, o = (np.stack([r["at"] for r in x]) for x in (corrections, demos))
    change = np.median([np.abs(r["later"] - r["at"]) for r in demos], axis=0)
    lo, hi = np.percentile(o, [1, 99], axis=0)
    away = outside(c, lo, hi)
    coverage, far = (away == 0).mean(axis=0), np.percentile(away, 95, axis=0)
    limit = np.maximum(change, FLOOR)
    out = {}
    for name, steps in MOMENTS.items():
        rows = {}
        for q, quantity in enumerate(NAMES):
            k = int(np.argmax(far[steps, q] / limit[steps, q]))
            rows[quantity] = {
                "coverage": float(coverage[steps, q].min()), "outside_p95": float(far[steps, q][k]),
                "normal_change": float(change[steps, q][k]), "unit": UNITS[q],
                "mismatch": bool((far[steps, q] > limit[steps, q]).any()),
            }  # fmt: skip
        out[name] = rows
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--recordings", type=Path, required=True)
    parser.add_argument("--demos", type=Path, required=True, help="training set v1's recordings")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    spots = spots_of("ours")
    chosen = json.loads(args.manifest.read_text())["episodes"]
    demos = json.loads(DEMOS.read_text())
    hands = {e["seed"]: e["hand"][0].upper() for e in demos["episodes"]}
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [(args.recordings / f"{e['seed']}.npz", e["hand"], spots, e["clip"][0])
                for e in chosen]  # fmt: skip
        corrected = list(pool.map(moments, jobs, chunksize=8))
        jobs = [(args.demos / f"{s}.npz", hands[s], spots, 0) for s in demos["chosen_seeds"]]
        ordinary = list(pool.map(moments, jobs, chunksize=8))

    pitch = np.percentile([r["start_pitch"] for r in corrected], [5, 50, 95]).round(3).tolist()
    print(f"[handoff] waist pitch when a correction starts, 5/50/95%: {pitch} rad")
    table, mismatches = {}, []
    for hand, side in (("L", "left"), ("R", "right")):
        c, o = ([r for r in x if r["hand"] == hand] for x in (corrected, ordinary))
        table[side] = compare(c, o)
        for moment, rows in table[side].items():
            low = min(rows, key=lambda q: rows[q]["coverage"])
            far = max(rows, key=lambda q: rows[q]["outside_p95"]
                      / max(rows[q]["normal_change"], FLOOR))  # fmt: skip
            r = rows[far]
            print(f"[handoff] {side} hand ({len(c)} and {len(o)}), {moment}: lowest coverage "
                  f"{rows[low]['coverage']:.1%} ({low}); furthest outside {far}, "
                  f"{r['outside_p95']:.2f} {r['unit']}, normally changes by "
                  f"{r['normal_change']:.2f}")  # fmt: skip
            if moment in DECIDE:
                mismatches += [f"{side} hand, {moment}: {q}" for q in rows if rows[q]["mismatch"]]
    for m in mismatches:
        print(f"[handoff] mismatch: {m}")
    end = "EXTEND the clips to the end of the reach" if mismatches else "the clips end at the raise"
    print(f"[handoff] {end}")
    provenance.save_json(args.out, {
        "extend": bool(mismatches), "mismatches": mismatches, "floor": FLOOR,
        "start_waist_pitch_rad": pitch, "corrections": len(corrected),
        "demonstrations": len(ordinary), "table": table,
    })  # fmt: skip


if __name__ == "__main__":
    main()
