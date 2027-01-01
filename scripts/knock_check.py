"""When, and with what, does GR00T knock other objects over? (D-092)

Reads the per-step state of closed-loop passes through our controller (`vla_eval.py --dump`) and the
expert's recordings. No simulation, no GPU. One row per episode:

- **the touch**: the first step at which the object that ended the episode has moved 3 mm and never
  comes back. Its phase is that of failure_measure.py: walk, reach (an arm is up, the target not
  lifted), carry, retract (the target lies in a bin, let go);
- **what touched it**: the part of the robot nearest to it then, or the target itself when that is
  nearer (the hand pushes the target into its neighbour);
- **the entry**: where the grasp point of the working hand is, relative to the target and along the
  robot's heading, when it first comes down to 14 cm above the table (the height of the objects).
  Its `drift` is how much nearer to the touched object (the nearest one, where none was touched)
  that is than the expert's mean entry;
- **the flip**: the working arm's shoulder pitch turning faster than 4 rad/s after the release, as
  it does in the expert's withdrawal (D-076).

A knock in the reach gets one cause, in this order:

- `early`: touched before the hand came down;
- `wrong_object`: at the entry the grasp point is nearer to another object than to the target;
- `off_aim`: the drift is over the limit, the distance from their mean that 95% of the expert's own
  entries keep;
- `on_aim`: the hand came down about where the expert's does, and touched a neighbour all the same.

How often solved episodes with an object as near drift over the limit is printed beside it: if that
is as often, the aim is not the cause.

A knock in the retract is `flip` if the shoulder flipped before or within 0.1 s of the touch.

    python scripts/knock_check.py measure --results logs/vla/walk-fix/test --dumps <folder> \\
        --runs run8-ours-p1 run8-ours-p2 --export <controller export> --out knocks.json.gz
    python scripts/knock_check.py expert --recordings logs/dataset/val-v1 --seeds 40000-40255 \\
        --export <controller export> --out expert.json.gz
    python scripts/knock_check.py report --expert expert.json.gz --new knocks.json.gz --out out.json
"""

import argparse
import collections
import gzip
import itertools
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
from failure_measure import DT, SHOULDERS, phase_ends
from vla_stance import yaw_of

from pi_wbc import provenance
from pi_wbc.stage3 import export as E
from pi_wbc.stage3 import layout as L
from pi_wbc.stage3.arm_ik import ArmIK

SIDES = ("left", "right")
TOUCHED = 0.003  # m an object has moved when it counts as touched
ABOVE = 0.17  # m above the table: the hand has been up
ENTRY = 0.14  # and has now come down
GRASP_IN_PALM = np.array([0.085, 0.062, 0.0])  # the expert's grasp point (ExpertParams), right hand
HAND_ROOM = 0.12  # m the expert wants beside the target for its right hand (ExpertParams)
FLIP = 4.0  # rad/s (D-076)
FLIP_LATE = 5  # steps after the touch in which a flip still counts
FAR = 0.3  # m; distances are not measured beyond this
CAUSES = ("early", "wrong_object", "off_aim", "on_aim")
PHASES = ("walk", "reach", "carry", "retract")
NEAR_CM = (12, 14, 16, 20, 30, 70)
CLOSE = 0.16  # m; an object this near is in the way of the hand
HANDS = ("the expert's hand", "the other hand")
_model: dict = {}


def load_model(export: str) -> None:
    """The robot, and a loose cylinder for the distances (one of each per process)."""
    spec = mujoco.MjSpec.from_file(str(Path(export) / "newton_model.xml"))
    spec.worldbody.add_body(name="object", mocap=True).add_geom(
        name="object", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.026, 0.06, 0]
    )
    m = spec.compile()
    iks = {s: ArmIK(Path(export) / "newton_model.xml", Path(export) / "policy_io.json", s)
           for s in SIDES}  # fmt: skip
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(m.nbody)]
    ik = iks["right"]
    if names[: ik.model.nbody] != [
        mujoco.mj_id2name(ik.model, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(ik.model.nbody)
    ] or not np.array_equal(ik.model.jnt_qposadr, m.jnt_qposadr):
        raise ValueError("the model with the object numbers the robot differently")
    parts = {
        g: names[m.geom_bodyid[g]].rpartition("Robot_")[2].removesuffix("_link")
        for g in range(m.ngeom)
        if "Robot_" in names[m.geom_bodyid[g]]
    }
    if not any("hand" in p for p in parts.values()):
        raise ValueError("no hand in the model")
    _model.update(iks=iks, m=m, d=mujoco.MjData(m), parts=parts,
                  geom=mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "object"))  # fmt: skip


def nearest_part(track: dict, k: int, name: str, pos: np.ndarray) -> tuple[str, float]:
    """The part of the robot nearest to an (upright) object at step k, and its distance."""
    ik, m, d, geom = _model["iks"]["right"], _model["m"], _model["d"], _model["geom"]
    set_state(ik, track, k)
    d.qpos[:] = ik.data.qpos
    mujoco.mj_kinematics(m, d)
    o = L.OBJECTS[name]
    m.geom_size[geom, :2] = (o["radius"], o["height"] / 2)
    m.geom_rbound[geom] = 0.1
    d.geom_xpos[geom], d.geom_xmat[geom] = pos, np.eye(3).ravel()
    gaps = {g: mujoco.mj_geomDistance(m, d, g, geom, FAR, None) for g in _model["parts"]}
    g = min(gaps, key=gaps.get)
    return _model["parts"][g], float(gaps[g])


def set_state(ik: ArmIK, track: dict, k: int) -> None:
    ik.set_state(track["pelvis"][k], track["quat"][k],
                 dict(zip(E.STATE_NAMES, track["joints"][k].tolist(), strict=True)))  # fmt: skip


def grasp_point(track: dict, k: int, side: str) -> np.ndarray:
    ik = _model["iks"][side]
    set_state(ik, track, k)
    p, rot = ik.palm_pose()
    return p + rot @ (GRASP_IN_PALM * [1, 1 if side == "right" else -1, 1])


def entry(track: dict, a: int, b: int, side: str, target: np.ndarray) -> dict | None:
    """The grasp point relative to `target` when the hand first comes down, between steps a and b:
    forward along the robot's heading, and outward (toward the working hand)."""
    been_above = False
    for k in range(a, b):
        g = grasp_point(track, k, side)
        height = g[2] - L.TABLE_TOP
        been_above |= height > ABOVE
        if been_above and height <= ENTRY:
            yaw = float(yaw_of(track["quat"][k]))
            dx, dy = g[:2] - target[:2]
            left = -math.sin(yaw) * dx + math.cos(yaw) * dy
            return {"k": k, "yaw": yaw, "forward": float(math.cos(yaw) * dx + math.sin(yaw) * dy),
                    "outward": float(-left if side == "right" else left),
                    "xy": [float(g[0]), float(g[1])]}  # fmt: skip
    return None


def toward(e: dict, side: str, target: np.ndarray, other: np.ndarray) -> list[float]:
    """The direction from the target to another object, in the entry's forward and outward axes."""
    dx, dy = other[:2] - target[:2]
    c, s, size = math.cos(e["yaw"]), math.sin(e["yaw"]), math.hypot(dx, dy)
    left = (-s * dx + c * dy) / size
    return [float((c * dx + s * dy) / size), float(-left if side == "right" else left)]


def touch_step(moved: np.ndarray) -> int:
    """The first step from which an object stays away from its place (`moved`: m from it)."""
    at_home = np.flatnonzero(moved <= TOUCHED)
    return int(at_home[-1]) + 1 if len(at_home) else 0


def crowding(lay: L.Layout) -> dict:
    """The nearest other object's distance, and the hand the expert would use (Expert.reset)."""
    tx, ty, _ = lay.object_pos(lay.target_object)
    wall = L.BIN_Y - L.BIN_SIZE[1] / 2
    room, near = {"right": ty + wall, "left": wall - ty}, math.inf
    for name in lay.objects:
        if name != lay.target_object:
            x, y, _ = lay.object_pos(name)
            near = min(near, math.dist((tx, ty), (x, y)))
            side = "right" if y < ty else "left"
            room[side] = min(room[side], abs(y - ty) - L.OBJECTS[name]["radius"])
    left = room["right"] < HAND_ROOM and room["left"] > room["right"]
    return {"near": near, "expert_hand": "left" if left else "right"}


def measure(track: dict, lay: L.Layout, side: str | None, placed_s: float | None, label) -> dict:
    """One episode's row. `track`: per control step pelvis, quat, joints, objects; and start."""
    target = L.OBJECT_NAMES.index(lay.target_object)
    others = [L.OBJECT_NAMES.index(x) for x in lay.objects if x != lay.target_object]
    objects, start = track["objects"], track["start"]
    ends = phase_ends(track, target, placed_s)
    n = ends[-1]
    row = {"seed": lay.seed, "label": label, "hand": side, **crowding(lay), "steps": n,
           "arm_up": None if ends[0] == n else ends[0], "lifted": None if ends[1] == n else ends[1],
           "placed": None if ends[2] == n else ends[2], "entry": None, "flip": None,
           "knock": None}  # fmt: skip
    if row["arm_up"] is None:
        side = None
    if side is not None:
        row["cross"] = (side == "right") == (lay.bins.index(lay.target_bin) == 1)
        row["entry"] = entry(track, ends[0], ends[1], side, start[target])
        if row["entry"] is not None:
            near = min(others, key=lambda i: math.dist(start[i, :2], start[target, :2]))
            row["entry"]["toward"] = toward(row["entry"], side, start[target], start[near])
        if row["placed"] is not None:
            shoulder = track["joints"][ends[2] : n, SHOULDERS[SIDES.index(side)]]
            fast = np.flatnonzero(np.abs(np.diff(shoulder)) / DT > FLIP)
            row["flip"] = int(fast[0]) + 1 + ends[2] if len(fast) else None
    if label != "knocked_other":
        return row
    moved = np.linalg.norm(objects[:, others, :2] - start[others, :2], axis=2)
    j = int(np.argmax(moved[-1]))
    hit, k = others[j], min(touch_step(moved[:, j]), n - 1)
    if moved[-1, j] <= 0.019:  # the judge ends the episode once it is over 2 cm
        raise ValueError(
            f"layout {lay.seed}: nothing was knocked in the dump; is it another run's?"
        )
    name = L.OBJECT_NAMES[hit]
    part, gap = nearest_part(track, k, name, objects[k, hit].astype(float))
    between = float(np.linalg.norm(objects[k, hit, :2] - objects[k, target, :2]))
    between -= L.OBJECTS[name]["radius"] + L.OBJECTS[lay.target_object]["radius"]
    level = abs(float(objects[k, hit, 2] - objects[k, target, 2])) < 0.12
    if level and between < gap:
        part, gap = "target", between
    phase = next(p for p, end in zip(PHASES, ends, strict=True) if k < end)
    row["knock"] = {"object": name, "step": k, "phase": phase, "part": part, "gap": gap}
    if phase == "reach" and (e := row["entry"]) is not None and e["k"] <= k:
        d = [math.dist(e["xy"], start[i, :2]) for i in (target, hit, *others)]
        row["knock"]["nearer_other"] = min(d[1:]) < d[0]
        e["toward"] = toward(e, side, start[target], start[hit])
    return row


def policy_batch(job: tuple[Path, dict]) -> list[dict]:
    path, results = job
    d = np.load(path)
    if [str(x) for x in d["objects"]] != L.OBJECT_NAMES:
        raise ValueError(f"{path}: unexpected object order")
    a = {k: d[f"step_{k}"] for k in ("pelvis", "pelvis_quat", "joints", "objects", "palms")}
    rows = []
    for i, seed in enumerate(int(s) for s in d["seeds"][: a["pelvis"].shape[1]]):
        r, lay = results[seed], L.sample(seed)
        n = min(len(a["pelvis"]), round(r["time_s"] / DT))  # its own end
        track = {"pelvis": a["pelvis"][:n, i], "quat": a["pelvis_quat"][:n, i],
                 "joints": a["joints"][:n, i], "objects": a["objects"][:n, i],
                 "start": a["objects"][0, i]}  # fmt: skip
        target = L.OBJECT_NAMES.index(lay.target_object)
        to_target = np.linalg.norm(a["palms"][:n, i] - track["start"][target], axis=2)
        side = SIDES[int(np.argmin(to_target.min(axis=0)))]  # as in failure_measure.py
        rows.append(measure(track, lay, side, r["placed_s"], r["label"]))
    return rows


def expert_episode(path: Path) -> dict:
    d = np.load(path)
    meta = json.loads(str(d["meta"]))
    if list(meta["joint_names"]) != E.STATE_NAMES or meta["object_names"] != L.OBJECT_NAMES:
        raise ValueError(f"{path}: unexpected joint or object order")
    track = {"pelvis": d["root_pose"][1:, :3], "quat": d["root_pose"][1:, 3:7],
             "joints": d["joint_pos"][1:], "objects": d["object_pose"][1:, :, :3],
             "start": d["object_pose"][0, :, :3]}  # fmt: skip
    release = d["phase"] == list(meta["phases"]).index("retract")
    placed_s = round(float(np.argmax(release)) * DT, 2) if release.any() else None
    sh = track["joints"][:, SHOULDERS]
    side = "left" if np.ptp(sh[:, 0]) > np.ptp(sh[:, 1]) else "right"
    return measure(track, L.sample(int(path.stem)), side, placed_s, None)


def entry_limit(rows: list[dict]) -> dict:
    """The expert's mean entry and the distance from it that 95% of its own entries keep."""
    xy = np.array([[r["entry"]["forward"], r["entry"]["outward"]] for r in rows
                   if r["entry"] is not None and r["lifted"] is not None])  # fmt: skip
    mean = xy.mean(axis=0)
    off = np.linalg.norm(xy - mean, axis=1)
    return {"mean": mean.tolist(), "limit": float(np.percentile(off, 95)), "episodes": len(xy)}


def drift(e: dict, ref: dict) -> float:
    """How much nearer to the other object the hand came in than the expert's does (m)."""
    f, o = e["forward"] - ref["mean"][0], e["outward"] - ref["mean"][1]
    return f * e["toward"][0] + o * e["toward"][1]


def cause(row: dict, ref: dict) -> str:
    """Why an object was knocked in the reach (see the top)."""
    e, k = row["entry"], row["knock"]
    if e is None or e["k"] > k["step"]:
        return "early"
    if k["nearer_other"]:
        return "wrong_object"
    return "off_aim" if drift(e, ref) > ref["limit"] else "on_aim"


def by_flip(row: dict) -> bool:
    return row["flip"] is not None and row["flip"] <= row["knock"]["step"] + FLIP_LATE


def count(values) -> dict:
    return dict(collections.Counter(values).most_common())


def summary(rows: list[dict], ref: dict) -> dict:
    knocks = [r for r in rows if r["knock"] is not None]
    at = {p: [r for r in knocks if r["knock"]["phase"] == p] for p in PHASES}
    placed = [r for r in rows if r["placed"] is not None]
    off = {}
    close = [r for r in rows if r["near"] < CLOSE]
    solved = [r for r in close if r["label"] == "success"]
    hit = [r for r in close if r in at["reach"]]
    for who, mine in (("solved", solved), ("knocked in the reach", hit)):
        x = [drift(r["entry"], ref) for r in mine if r["entry"] is not None]
        off[who] = {"episodes": len(x), "median": float(np.median(x)) if x else None,
                    "over_limit": sum(v > ref["limit"] for v in x)}  # fmt: skip
    near = []
    for a, b in itertools.pairwise(NEAR_CM):
        mine = [r for r in rows if a <= 100 * r["near"] < b]
        near.append({"from_cm": a, "to_cm": b, "episodes": len(mine),
                     "reach": sum(r in at["reach"] for r in mine),
                     "retract": sum(r in at["retract"] for r in mine)})  # fmt: skip
    return {
        "episodes": len(rows), "knocked": len(knocks),
        "phase": {p: len(v) for p, v in at.items()},
        "reach_cause": {c: sum(cause(r, ref) == c for r in at["reach"]) for c in CAUSES},
        "reach_part": count(part_group(r) for r in at["reach"]),
        "retract_part": count(part_group(r) for r in at["retract"]),
        "retract_flip": sum(by_flip(r) for r in at["retract"]),
        "retract_cross": sum(r["cross"] for r in at["retract"]),
        "placed": {"cross": sum(r["cross"] for r in placed),
                   "cross_flipped": sum(r["cross"] and r["flip"] is not None for r in placed),
                   "same_side": sum(not r["cross"] for r in placed),
                   "same_side_flipped": sum(not r["cross"] and r["flip"] is not None
                                            for r in placed)},
        "gap_cm_95": float(100 * np.percentile([r["knock"]["gap"] for r in knocks], 95))
        if knocks else None,
        "drift_cm": {w: {**v, "median": None if v["median"] is None else 100 * v["median"]}
                         for w, v in off.items()},
        "by_nearest_object": near, "by_hand": by_hand(rows),
    }  # fmt: skip


def by_hand(rows: list[dict]) -> dict:
    """Episodes that used the hand the expert would use, and the other ones. `same_layout` compares
    the two on the layouts where both happened, resampling those layouts (95% interval, points)."""
    out, layouts = {}, collections.defaultdict(lambda: ([], []))
    up = [r for r in rows if r["arm_up"] is not None]
    for r in up:
        layouts[r["seed"]][r["hand"] != r["expert_hand"]].append(r["label"] == "success")
    for i, name in enumerate(HANDS):
        mine = [r for r in up if (r["hand"] != r["expert_hand"]) == bool(i)]
        knocked = [r for r in mine if r["knock"] is not None]
        out[name] = {"episodes": len(mine), "solved": sum(r["label"] == "success" for r in mine),
                     "reach": sum(r["knock"]["phase"] == "reach" for r in knocked)}  # fmt: skip
    d = np.array([100 * (np.mean(a) - np.mean(b)) for a, b in layouts.values() if a and b])
    if len(d):
        means = np.random.default_rng(0).choice(d, (20_000, len(d))).mean(axis=1)
        out["same_layout"] = {"layouts": len(d), "gain": float(d.mean()),
                              "ci95": np.percentile(means, [2.5, 97.5]).tolist()}  # fmt: skip
    return out


def part_group(row: dict) -> str:
    """Which finger, palm or wrist; the other hand and the body are named as such."""
    part = row["knock"]["part"]
    if part == "target":
        return part
    side, _, rest = part.partition("_")
    if side not in SIDES or not ("hand" in rest or "wrist" in rest):
        return "body"
    if side != row["hand"]:
        return "other hand"
    return next(w for w in ("index", "middle", "thumb", "palm", "wrist") if w in rest)


def show(name: str, s: dict) -> None:
    print(f"\n== {name}: {s['knocked']} of {s['episodes']} episodes knocked another object")
    print("   first touch in:", ", ".join(f"{p} {n}" for p, n in s["phase"].items()))
    print("   reach, cause:", ", ".join(f"{c} {n}" for c, n in s["reach_cause"].items()))
    print("   reach, part:", s["reach_part"])
    print(f"   retract: {s['retract_flip']} of {s['phase']['retract']} after a flip, "
          f"{s['retract_cross']} with the far bin; part: {s['retract_part']}")  # fmt: skip
    p = s["placed"]
    print(f"   arm flips after the release: far bin {p['cross_flipped']} of {p['cross']}, "
          f"near bin {p['same_side_flipped']} of {p['same_side']}")  # fmt: skip
    for w, v in s["drift_cm"].items():
        if v["episodes"]:
            print(f"   drift with an object within 16 cm, {w}: median {v['median']:.1f} cm, "
                  f"over the limit {v['over_limit']} of {v['episodes']}")  # fmt: skip
    for b in s["by_nearest_object"]:
        print(f"   nearest object {b['from_cm']}-{b['to_cm']} cm: {b['episodes']} episodes, "
              f"knocked in the reach {b['reach']}, in the retract {b['retract']}")  # fmt: skip
    for w in HANDS:
        v = s["by_hand"][w]
        print(f"   {w}: {v['episodes']} episodes, solved {v['solved']}, "
              f"knocked in the reach {v['reach']}")  # fmt: skip
    if d := s["by_hand"].get("same_layout"):
        print(f"   the expert's hand against the other on the same {d['layouts']} layouts: "
              f"{d['gain']:+.1f} points ({d['ci95'][0]:.1f} to {d['ci95'][1]:.1f})")  # fmt: skip


def read(path: Path) -> dict:
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as f:
        return json.load(f)["runs"]


def report(args) -> None:
    ref = entry_limit([r for rows in read(args.expert).values() for r in rows])
    f, o, limit = (100 * v for v in (*ref["mean"], ref["limit"]))
    print(f"the expert's entry: {f:.1f} cm forward, {o:.1f} outward of the target; "
          f"limit {limit:.1f} cm ({ref['episodes']} episodes)")  # fmt: skip
    out = {}
    for name in ("old", "new"):
        rows = [r for path in getattr(args, name) for rs in read(path).values() for r in rs]
        if rows:
            out[name] = summary(rows, ref)
            show({"old": "without corrections", "new": "with corrections"}[name], out[name])
    if args.out:
        provenance.save_json(args.out, {
            "expert_entry": ref, "old_files": [p.name for p in args.old],
            "new_files": [p.name for p in args.new], "groups": out})  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="kind", required=True)
    m = sub.add_parser("measure", help="closed-loop passes and their --dump folders")
    m.add_argument("--results", type=Path, required=True)
    m.add_argument("--dumps", type=Path, required=True)
    m.add_argument("--runs", nargs="+", required=True)
    e = sub.add_parser("expert", help="the scripted expert's recordings")
    e.add_argument("--recordings", type=Path, required=True)
    e.add_argument("--seeds", required=True, help="a-b, inclusive")
    for s in (m, e):
        s.add_argument("--export", type=Path, required=True, help="controller export (the model)")
        s.add_argument("--workers", type=int, default=4)
        s.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("report", help="the tables, from the files of the other two")
    r.add_argument("--expert", type=Path, required=True)
    r.add_argument("--old", type=Path, nargs="*", default=[], help="passes without corrections")
    r.add_argument("--new", type=Path, nargs="*", default=[], help="passes with corrections")
    r.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.kind == "report":
        return report(args)

    runs = {}
    with ProcessPoolExecutor(
        args.workers, initializer=load_model, initargs=(str(args.export),)
    ) as pool:
        if args.kind == "expert":
            a, b = (int(x) for x in args.seeds.split("-"))
            paths = [args.recordings / f"{s}.npz" for s in range(a, b + 1)]
            runs["expert"] = list(pool.map(expert_episode, paths, chunksize=4))
        else:
            for name in args.runs:
                run = json.loads((args.results / f"{name}.json").read_text())
                if run["low_level"] != "ours" or run["fps"] != 50:
                    raise ValueError(f"{name}: not a 50 fps run through our controller")
                results = {r["seed"]: r for r in run["results"]}
                files = sorted((args.dumps / f"{name}-dump").glob("batch-*.npz"))
                rows = pool.map(policy_batch, [(f, results) for f in files])
                runs[name] = [r for batch in rows for r in batch]
                if sorted(r["seed"] for r in runs[name]) != sorted(results):
                    raise ValueError(f"{name}: the dump and the result hold different layouts")
    provenance.save_json(args.out, {"runs": runs})
    print(f"[knocks] {args.out.name}: " + ", ".join(f"{k} {len(v)}" for k, v in runs.items()))


if __name__ == "__main__":
    main()
