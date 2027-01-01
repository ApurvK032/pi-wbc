"""GR00T's uncorrected wrong stops, as places to send the expert to (D-080).

Takes the stalls of runs 2 and 6 through our controller that never realigned
(scripts/stall_check.py) and gives each as the target's place seen from the pelvis: ahead, and to
the left (m). The stall file holds the distance from the nearer hand's spot, which leaves two
possible places; the stance table of the same pass (scripts/vla_stance.py) says where the robot
stood when its arm came up, and the nearer of the two is taken. Episodes that never raised an arm
are left out, since nothing tells the two places apart. With `--posture` (scripts/stall_posture.py)
each stop also says whether GR00T's torso leaned there.

    python scripts/wrong_stops.py --stalls results/walk_fix/stalls.json.gz \\
        --pairs results/stage5/pairs --out results/walk_fix/wrong_stops.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

from pi_wbc import provenance

RUNS = [f"{m}-ours-p{p}" for m in ("run2", "run6") for p in (1, 2)]


def places(side: float, spots: dict[str, float]) -> list[float]:
    """Where the target can be (m to the left) when it is `side` from the nearer hand's spot."""
    out = []
    for left in (side + spots["L"], side - spots["R"]):
        nearer = min((left - spots["L"], left + spots["R"]), key=abs)
        if abs(nearer - side) < 1e-6:
            out.append(left)
    return out


def stops_of(name: str, stalls: list[dict], stances: list[dict], spots: dict) -> list[dict]:
    stance = {r["seed"]: r for r in stances}
    out = []
    for r in stalls:
        s = r["speed"]
        if s is None or s["after"] != "still_off":
            continue
        q = stance[r["seed"]]
        at_raise = q["side"] if q["hand"] == "L" else -q["side"]
        left = min(places(s["side"], spots), key=lambda v: abs(v - at_raise))
        out.append({"run": name, "seed": r["seed"], "ahead": s["ahead"], "left": round(left, 4),
                    "hand": q["hand"], "expert_hand": q["expert_hand"],
                    "solved": r["label"] == "success"})  # fmt: skip
    return out


def add_lean(stops: list[dict], posture: dict) -> None:
    """Each stop's own lean, from GR00T's measured waist pitch there."""
    pitch = {(s["run"], s["seed"]): s["waist"][2] for s in posture["stops"]}
    if set(pitch) != {(s["run"], s["seed"]) for s in stops}:
        raise ValueError("the posture file is of other stops")
    for s in stops:
        s["lean"] = pitch[s["run"], s["seed"]] > posture["lean_rad"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stalls", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--posture", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = provenance.load_json(args.stalls)
    spots = data["rule"]["spots"]["ours"]
    stops = []
    for name in RUNS:
        stances = json.loads((args.pairs / f"{name}-stance.json").read_text())["episodes"]
        stops += stops_of(name, data["episodes"][name], stances, spots)
    if args.posture is not None:
        add_lean(stops, json.loads(args.posture.read_text()))
        print(f"{sum(s['lean'] for s in stops)} of them leaning")
    provenance.save_json(args.out, {"spots": spots, "stops": stops})
    other = sum(s["hand"] != s["expert_hand"] for s in stops)
    print(f"{len(stops)} wrong stops; {other} lined up for the other hand than the expert's")
    for hand in "LR":
        spot = spots["L"] if hand == "L" else -spots["R"]
        off = [100 * abs(s["left"] - spot) for s in stops if s["expert_hand"] == hand]
        print(f"  expert's hand {hand}: {len(off)}, sideways from its spot (cm), 5/50/95%: "
              f"{np.percentile(off, [5, 50, 95]).round(1).tolist()}")  # fmt: skip


if __name__ == "__main__":
    main()
