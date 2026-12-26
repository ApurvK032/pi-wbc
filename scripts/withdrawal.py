"""Why other objects are pushed while the arm withdraws from the bin (part D, step 4; D-076).

Compares the scripted expert's recordings of the same layouts through our controller and through
NVIDIA's. Only layouts where the hand reaches across the body to the far bin are read ("cross":
the right hand at the left bin or the left hand at the right bin); the labels show that every
push happens there.

**The replay.** The expert's withdrawal (`Expert.step`, phase "retract") is computed again with
the same inverse kinematics on the recorded motion of the pelvis and waist, up to the point where
the arm is lowered. The arm follows its targets as a second-order lag (W, Z below), one setting
for every joint, chosen on the joint angles of 24 clean recordings and not on who pushed what.
The result is the hand's smallest distance to any other object: "touch" when it is 0 or less.

**The swap.** On each layout, parts of the body's motion are then taken from the other
controller's recording:

- H: the heading (and with it the palm's planned direction);
- S: the point the hand starts from, where it let go of the object;
- P: the pelvis's position;
- T: the pelvis's tilt and the waist's angles.

It is a kinematic test: forces, and the body's answer to a different arm motion, are not in it.

    .venv/bin/python scripts/withdrawal.py --export <our controller's exported folder> \\
        --out results/stage5/withdrawal/swap.json

Left-hand layouts are mirrored, so a positive heading always means turned away from the working
hand (its shoulder nearer the table).
"""

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

from pi_wbc import provenance
from pi_wbc.stage3 import layout as L
from pi_wbc.stage3.arm_ik import ArmIK, arm_joint_names

DATA = {"ours": Path("logs/dataset/train-v1"), "nvidia": Path("logs/dataset/train-v1-nvidia")}
MANIFESTS = {
    "ours": Path("results/stage3/dataset/train-v1-manifest.json"),
    "nvidia": Path("results/stage3/dataset/train-v1-nvidia-manifest.json"),
}
DT = 0.02
# the expert's retract (ExpertParams): up, then back toward the body, then the arm is lowered
UP, UP_S, BACK, BACK_S, CLEAR_X = 0.15, 0.8, 0.15, 0.8, -0.15
W, Z = 20.0, 0.9  # the arm's lag (rad/s, damping ratio)
VMAX = 37.0  # the shoulder and elbow motors' speed limit (rad/s)
FLIP = 4.0  # shoulder pitch faster than this: the arm is flipping over (rad/s)
FAR = 0.3  # distances are not measured beyond this (m)
SWAPS = ("", "H", "S", "P", "T", "HS", "HSPT")
SIDES = ("left", "right")
AT_BIN = ("lean_bin", "align_bin", "settle_bin", "reach_bin", "release", "retract")
_models: dict = {}


def is_cross(hand: str, lay: L.Layout) -> bool:
    """The hand works at the bin on the other side of the body (bins[0] is on the right)."""
    return (hand == "right") == (lay.bins.index(lay.target_bin) == 1)


def is_push(e: dict) -> bool:
    return e["label"] == "knocked_other" and e["failed_in"] == "retract"


def rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def turn(a: float, q: np.ndarray) -> np.ndarray:
    """The orientation q (x, y, z, w) turned by the angle a about the vertical."""
    z, w = math.sin(a / 2), math.cos(a / 2)
    x, y, zz, ww = q
    return np.array([w * x - z * y, w * y + z * x, w * zz + z * ww, w * ww - z * zz])


def yaw_of(q: np.ndarray) -> np.ndarray:
    x, y, z, w = np.moveaxis(np.asarray(q, dtype=float), -1, 0)
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def smooth(s: float) -> float:
    return 0.5 - 0.5 * math.cos(math.pi * min(max(s, 0.0), 1.0))


def respond(cmd: np.ndarray, w: float, z: float, sub: int = 8) -> np.ndarray:
    """The joints' path when they follow `cmd` (one row per control step) with a lag, from rest."""
    q, v, out = cmd[0].copy(), np.zeros(cmd.shape[1]), []
    h = DT / sub
    for c in cmd:
        for _ in range(sub):
            v = np.clip(v + h * (w * w * (c - q) - 2 * z * w * v), -VMAX, VMAX)
            q = q + h * v
        out.append(q.copy())
    return np.array(out)


def release_point(lay: L.Layout, pelvis: np.ndarray, yaw: float, sgn: float) -> np.ndarray:
    """Where the expert plans to let go (Expert._plan_release): the reach's best point in front of
    the robot, moved inside the bin's opening. It turns with the robot's heading."""
    r = L.OBJECTS[lay.target_object]["radius"]
    half = np.array([L.BIN_SIZE[k] / 2 - L.BIN_WALL[0] - r - 0.015 for k in (0, 1)])
    b0 = np.array(lay.bin_xy(lay.target_bin))
    ideal = pelvis[:2] + rot_z(yaw)[:2, :2] @ np.array([0.40, -0.18 * sgn])
    return b0 + np.clip(ideal - b0, -half, half)


def load_model(export: str) -> None:
    """The robot's model with one free cylinder in it, for the distances (one per process)."""
    spec = mujoco.MjSpec.from_file(str(Path(export) / "newton_model.xml"))
    body = spec.worldbody.add_body(name="object", mocap=True)
    body.add_geom(name="object", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.026, 0.06, 0])
    m = spec.compile()
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(m.nbody)]
    for side in SIDES:
        ik = ArmIK(Path(export) / "newton_model.xml", Path(export) / "policy_io.json", side)
        # the added body comes last, so the robot's own indices do not move
        if names[: ik.model.nbody] != [
            mujoco.mj_id2name(ik.model, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(ik.model.nbody)
        ] or not np.array_equal(ik.model.jnt_qposadr, m.jnt_qposadr):
            raise ValueError("the model with the object numbers the robot differently")
        ik.model, ik.data = m, mujoco.MjData(m)
        solid = (int(mujoco.mjtGeom.mjGEOM_BOX), int(mujoco.mjtGeom.mjGEOM_MESH))
        hand = (f"{side}_wrist", f"{side}_hand")
        parts = [
            g
            for g in range(m.ngeom)
            if m.geom_type[g] in solid and any(p in names[m.geom_bodyid[g]] for p in hand)
        ]
        if not parts:
            raise ValueError(f"no {side} hand in the model")
        _models[side] = (ik, parts, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "object"))


def distance(side: str, palm: np.ndarray, others: list[tuple[str, np.ndarray]]) -> float:
    """The hand's distance to the nearest other object (m), at the arm's present angles."""
    ik, parts, geom = _models[side]
    m, d, best = ik.model, ik.data, FAR
    for name, pos in others:
        if np.linalg.norm(palm[:2] - pos[:2]) > FAR + 0.05:
            continue
        o = L.OBJECTS[name]
        m.geom_size[geom, :2] = (o["radius"], o["height"] / 2)
        m.geom_rbound[geom] = 0.1
        d.geom_xpos[geom], d.geom_xmat[geom] = pos, np.eye(3).ravel()
        best = min(best, *(mujoco.mj_geomDistance(m, d, g, geom, FAR, None) for g in parts))
    return float(best)


def load(low: str, seed: int, hand: str) -> dict | None:
    """The body's motion from the release on, and what was measured in the recording itself."""
    d = np.load(DATA[low] / f"{seed}.npz")
    meta = json.loads(str(d["meta"]))
    phases, names = meta["phases"], meta["joint_names"]
    if not (d["phase"] == phases.index("retract")).any():
        return None

    def first(phase: str) -> int:
        return int(np.argmax(d["phase"] == phases.index(phase)))

    reach, release, retract = first("reach_bin"), first("release"), first("retract")
    n = len(d["phase"])
    # row 0 is the release's start, row 1 the withdrawal's; after the end the last row is held
    rows = np.minimum(np.r_[release, retract + np.arange(0, 82)], n - 1)
    root = d["root_pose"][rows].astype(float)
    q = d["joint_pos"][rows].astype(float)
    yaw = yaw_of(root[:, 3:7])
    ik, _, _ = _models[hand]
    arm = [names.index(j) for j in arm_joint_names(hand)]
    lay = L.sample(seed)
    sgn = 1.0 if hand == "right" else -1.0
    start = d["object_pose"][0, :, :3].astype(float)
    others = [(k, L.OBJECT_NAMES.index(k)) for k in lay.objects if k != lay.target_object]
    palms, clear = [], FAR
    end = min(n, retract + 120)
    for t in range(retract, end):
        ik.set_state(d["root_pose"][t, :3], d["root_pose"][t, 3:7],
                     dict(zip(names, d["joint_pos"][t].tolist(), strict=True)))  # fmt: skip
        palms.append(ik.palm_pose()[0])
        now = [(k, d["object_pose"][t, i, :3].astype(float)) for k, i in others]
        clear = min(clear, distance(hand, palms[-1], now))
    speed = np.abs(d["joint_vel"][retract:end, arm[0]])
    flip = int(np.argmax(speed > FLIP)) if (speed > FLIP).any() else None
    moved = max(
        np.linalg.norm(d["object_pose"][-1, i, :2] - start[i, :2]) for _, i in others
    )  # fmt: skip
    plan_yaw = float(yaw_of(d["root_pose"][reach, 3:7]))
    pelvis = d["root_pose"][reach, :3].astype(float)
    return {
        "H": (yaw, plan_yaw),
        "S": palms[0],
        "P": root[:, :3],
        "T": (np.array([turn(-a, k) for a, k in zip(yaw, root[:, 3:7], strict=True)]), q),
        "joints": names, "q": q, "arm": arm,
        "waist": [i for i, k in enumerate(names) if "waist" in k],
        "others": [(k, start[i]) for k, i in others],
        "measured": {
            "heading": sgn * float(yaw[1]),
            "heading_at_plan": sgn * plan_yaw,
            "heading_from": {
                k: sgn * float(yaw_of(d["root_pose"][first(k), 3:7])) for k in AT_BIN
            },
            "release_y": sgn * float(palms[0][1]),
            "planned_release_y": sgn * float(release_point(lay, pelvis, plan_yaw, sgn)[1]),
            "flip_s": None if flip is None else round(flip * DT, 2),
            "flip_x": None if flip is None else float(palms[flip][0]),
            "peak_speed": float(speed.max()),
            "clear": clear, "other_moved": float(moved),
            "ended_s": round((n - 1 - retract) * DT, 2),
        },
    }  # fmt: skip


def replay(a: dict, b: dict, swap: str, hand: str, w: float, z: float) -> dict:
    """The withdrawal on a's motion with the parts named in `swap` taken from b."""
    part = {k: (b if k in swap else a)[k] for k in "HSPT"}
    ik, _, _ = _models[hand]
    (yaw, plan_yaw), start, pelvis, (tilt, waist) = part["H"], part["S"], part["P"], part["T"]
    rot = rot_z(plan_yaw)

    def body(k: int) -> None:
        q = a["q"][k].copy()
        q[a["waist"]] = waist[k][a["waist"]]
        ik.set_state(
            pelvis[k], turn(yaw[k], tilt[k]), dict(zip(a["joints"], q.tolist(), strict=True))
        )

    q_rel = (b if swap == "HSPT" else a)["q"][0][a["arm"]]
    if swap:  # the arm's angles for letting go there
        body(0)
        q_rel = ik.solve(start, rot, q_rel, iters=300).q
    body(1)
    q = ik.solve(start, rot, q_rel, iters=100, q_rest=q_rel).q
    up = start + np.array([0.0, 0.0, UP])
    drawn = up.copy()
    drawn[0] = min(up[0] - BACK, CLEAR_X)
    cmd, out_of_reach = [], None
    for k in range(1, round((UP_S + BACK_S) / DT)):
        t = k * DT
        body(1 + k)
        if t < UP_S:
            target = start + smooth(t / UP_S) * (up - start)
        else:
            target = up + smooth((t - UP_S) / BACK_S) * (drawn - up)
        r = ik.solve(target, rot, q, iters=40, q_rest=q_rel)
        if r.pos_err < 0.03 or t >= UP_S:
            q = r.q
        if out_of_reach is None and t >= UP_S and r.pos_err > 0.03:
            out_of_reach = float(target[0])
        cmd.append(q.copy())
    path = respond(np.array(cmd), w, z)
    speed = np.r_[0.0, np.abs(np.diff(path[:, 0])) / DT]
    clear, flip_x = FAR, None
    for k in range(25, len(path)):
        body(2 + k)
        palm = ik.palm_pose(path[k])[0]
        if flip_x is None and speed[k] > FLIP:
            flip_x = float(palm[0])
        clear = min(clear, distance(hand, palm, a["others"]))
    return {"clear": clear, "flip_x": flip_x, "out_of_reach_x": out_of_reach}


def one(job: tuple[int, str, float, float]) -> dict | None:
    seed, hand, w, z = job
    ours, nvidia = load("ours", seed, hand), load("nvidia", seed, hand)
    if ours is None or nvidia is None:
        return None
    return {
        "seed": seed, "hand": hand,
        "measured": {"ours": ours["measured"], "nvidia": nvidia["measured"]},
        "ours_with": {s: replay(ours, nvidia, s, hand, w, z) for s in SWAPS},
        "nvidia_with": {s: replay(nvidia, ours, s, hand, w, z) for s in SWAPS},
    }  # fmt: skip


def summary(rows: list[dict], labels: dict) -> dict:
    out: dict = {"layouts": len(rows)}
    for low in ("ours", "nvidia"):
        pushed = [r for r in rows if is_push(labels[low][r["seed"]])]
        m = {r["seed"]: r["measured"][low] for r in rows}
        flips = [x["flip_x"] for x in m.values() if x["flip_x"] is not None]
        base = [r for r in rows if r[f"{low}_with"][""]["clear"] <= 0]
        out[low] = {
            "pushed": len(pushed),
            "replay_touches": len(base),
            "replay_touches_in_pushed": sum(r in pushed for r in base),
            "touches_with": {
                s: sum(r[f"{low}_with"][s]["clear"] <= 0 for r in rows) for s in SWAPS
            },
            "median_flip_x_with": {
                s: float(np.median([r[f"{low}_with"][s]["flip_x"] for r in rows
                                    if r[f"{low}_with"][s]["flip_x"] is not None])) for s in SWAPS
            },
            "episodes_with_a_flip": len(flips),
            "recorded_medians": {
                k: float(np.median([x[k] for x in m.values() if x[k] is not None]))
                for k in ("heading", "heading_at_plan", "release_y", "planned_release_y", "flip_s",
                          "flip_x", "peak_speed")
            },
            "median_heading_from": {
                k: float(np.median([x["heading_from"][k] for x in m.values()])) for k in AT_BIN
            },
            "push_ends_s": sorted(m[r["seed"]]["ended_s"] for r in pushed),
        }  # fmt: skip
        order = sorted(rows, key=lambda r: m[r["seed"]]["heading"])
        thirds = [order[i * len(order) // 3 : (i + 1) * len(order) // 3] for i in range(3)]
        out[low]["by_heading_third"] = [
            {"from": m[t[0]["seed"]]["heading"], "to": m[t[-1]["seed"]]["heading"], "n": len(t),
             "pushed": sum(r in pushed for r in t)} for t in thirds
        ]  # fmt: skip
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--export", type=Path, required=True, help="controller export (the model)")
    parser.add_argument("--first", type=int, help="only this many layouts (a quick look)")
    parser.add_argument("--present", action="store_true", help="skip layouts not on this computer")
    parser.add_argument("--lag", type=float, nargs=2, default=(W, Z), metavar=("W", "Z"))
    parser.add_argument("--workers", type=int, default=9)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    labels = {k: {e["seed"]: e for e in json.loads(p.read_text())["episodes"]}
              for k, p in MANIFESTS.items()}  # fmt: skip
    sides = {k: {"cross": [0, 0], "same": [0, 0]} for k in labels}  # placed, pushed
    jobs = []
    for seed, e in labels["ours"].items():
        cross = is_cross(e["hand"], L.sample(seed))
        if e["hand"] != labels["nvidia"][seed]["hand"]:
            raise ValueError(f"layout {seed}: the two recordings use different hands")
        for low in labels:
            x = labels[low][seed]
            count = sides[low]["cross" if cross else "same"]
            count[0] += x["label"] == "success" or x["failed_in"] == "retract"
            count[1] += is_push(x)
        placed = all(labels[k][seed]["label"] == "success" or is_push(labels[k][seed])
                     for k in labels)  # fmt: skip
        if cross and placed:
            jobs.append((seed, e["hand"], *args.lag))
    missing = [j for j in jobs if not all((d / f"{j[0]}.npz").exists() for d in DATA.values())]
    if missing and not args.present:
        raise SystemExit(f"{len(missing)} of {len(jobs)} layouts are not on this computer")
    jobs = [j for j in jobs if j not in missing][: args.first]
    with ProcessPoolExecutor(
        args.workers, initializer=load_model, initargs=(str(args.export),)
    ) as pool:
        rows = [r for r in pool.map(one, jobs, chunksize=4) if r is not None]
    out = {"placed_and_pushed": sides, "not_read": len(missing), "lag": list(args.lag),
           **summary(rows, labels)}  # fmt: skip
    print(json.dumps(out, indent=1))
    provenance.save_json(args.out, {**out, "export": str(args.export), "episodes": rows})


if __name__ == "__main__":
    main()
