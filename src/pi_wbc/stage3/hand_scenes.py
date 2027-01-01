"""Still scenes that ask one question: does the head camera show which hand to use? (D-094)

In the demonstrations the robot already walks toward the spot of the hand it will use, so its own
position gives the hand away before the objects do. Here the robot's pose is drawn without regard to
the hand, and the scenes come in pairs: both members have the same robot, camera, light, target,
bins and instruction, and differ only in where one of the other objects stands, which reverses
the hand the expert would use. What tells the members apart is in the picture, beside the target.

The postures are real ones, from the expert's walks (`make_postures` needs MuJoCo and recordings).
They carry the torso's pose, so where the camera looks is known without a simulator. Everything
else is numpy, and each scene depends only on its layout's seed.
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import numpy as np

from pi_wbc.stage3 import appearance as A
from pi_wbc.stage3 import layout as L

HAND_ROOM = 0.12  # m the expert wants beside the target for its right hand (ExpertParams)
DISTANCES = (0.6, 1.0, 1.25, 1.5)  # m from the pelvis to the target along the robot's heading
TRAIN_DISTANCE = (0.55, 1.55)
# how the expert's walks pass these distances, without regard to the hand: between the 1st and 99th
# percentile of 604 demonstrations (left 0.47, yaw 0.72), a little inside
SIDEWAYS = 0.45  # m, the target to the left or right of the pelvis, at most
YAW = 0.6  # rad away from facing the table, at most
MARGIN_PX = 8  # an object's centre counts as in the picture this far inside its edge
SETS = {"train": (16_000, 40_000), "pairs": (45_000, 46_000), "natural": (46_000, 47_000)}
PAIRED = ("train", "pairs")
# the way up to the table, for the reader that runs beside GR00T (D-096): the `train` layouts again
WALK_LAYOUTS = (16_000, 28_000)
WALK_X, WALK_Y = (0.25, 3.0), (-1.0, 1.0)  # m: pelvis to the table's front edge; to the side
STREAM = 0x4A_4D  # rng stream id, so scenes never share random numbers with layouts or looks
POSTURES = Path(__file__).parents[3] / "results/walk_fix/hand_gate/postures.npz"


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Product of (x, y, z, w) quaternions."""
    ax, ay, az, aw = np.moveaxis(np.asarray(a, dtype=float), -1, 0)
    bx, by, bz, bw = np.moveaxis(np.asarray(b, dtype=float), -1, 0)
    return np.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz],
                    axis=-1)  # fmt: skip


def quat_apply(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    q, v = np.asarray(q, dtype=float), np.asarray(v, dtype=float)
    t = 2 * np.cross(q[..., :3], v)
    return v + q[..., 3:] * t + np.cross(q[..., :3], t)


def yaw_quat(yaw: float) -> np.ndarray:
    return np.array([0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)])


def room(lay: L.Layout) -> dict[str, float]:
    """Free space beside the target on its right and left, as the expert measures it."""
    _, ty, _ = lay.object_pos(lay.target_object)
    wall = L.BIN_Y - L.BIN_SIZE[1] / 2
    out = {"right": ty + wall, "left": wall - ty}
    for name in lay.objects:
        if name != lay.target_object:
            _, y, _ = lay.object_pos(name)
            side = "right" if y < ty else "left"
            out[side] = min(out[side], abs(y - ty) - L.OBJECTS[name]["radius"])
    return out


def hand_of(lay: L.Layout) -> str:
    """The hand the expert uses on this layout (Expert.reset)."""
    r = room(lay)
    return "left" if r["right"] < HAND_ROOM and r["left"] > r["right"] else "right"


def margin(lay: L.Layout) -> float:
    """How far (m) the room is from where the rule changes its mind."""
    r = room(lay)
    short, tighter = HAND_ROOM - r["right"], r["left"] - r["right"]  # left if both are positive
    return min(short, tighter) if hand_of(lay) == "left" else max(-short, -tighter)


def partner(lay: L.Layout, rng: np.random.Generator, tries: int = 300):
    """The same layout with one other object moved so that the expert would use the other hand, and
    that object's name; None if no legal place was found."""
    others = [n for n in lay.objects if n != lay.target_object]
    want = "right" if hand_of(lay) == "left" else "left"
    for _ in range(tries):
        name = others[int(rng.integers(2))]
        k = lay.objects.index(name)
        p = (float(rng.uniform(*L.OBJECT_X)), float(rng.uniform(*L.OBJECT_Y)))
        rest = [q for j, q in enumerate(lay.object_xy) if j != k]
        if any(math.dist(p, q) < L.OBJECT_SPACING for q in rest):
            continue
        xy = tuple(p if j == k else q for j, q in enumerate(lay.object_xy))
        moved = dataclasses.replace(lay, object_xy=xy)
        if hand_of(moved) == want:
            return moved, name
    return None


@dataclasses.dataclass(frozen=True)
class Pose:
    """Where the robot stands (env frame), and which recorded posture it has."""

    x: float
    y: float
    yaw: float
    posture: int


def draw_pose(
    target_xy: tuple[float, float], distance: float, rng: np.random.Generator, n: int
) -> Pose:
    """A robot with the target `distance` ahead; sideways place and heading know no hand."""
    left, yaw = rng.uniform(-SIDEWAYS, SIDEWAYS), rng.uniform(-YAW, YAW)
    c, s = math.cos(yaw), math.sin(yaw)
    return Pose(float(target_xy[0] - c * distance + s * left),
                float(target_xy[1] - s * distance - c * left), float(yaw),
                int(rng.integers(n)))  # fmt: skip


def camera(pose: Pose, postures: dict, look: A.Look) -> tuple[np.ndarray, np.ndarray]:
    """The head camera's pose, as `appearance.camera_poses` computes it in the simulator."""
    turn = yaw_quat(pose.yaw)
    torso = postures["torso"][pose.posture]  # in the pelvis' heading frame, height above the floor
    pos = np.array([pose.x, pose.y, 0.0]) + quat_apply(turn, torso[:3])
    quat = quat_mul(turn, torso[3:])
    tilt = np.array(look.cam_tilt)
    angle = float(np.linalg.norm(tilt))
    axis = tilt / angle if angle > 0 else np.array([1.0, 0.0, 0.0])
    error = np.append(axis * math.sin(angle / 2), math.cos(angle / 2))
    return (pos + quat_apply(quat, np.array(A.HEAD_CAM_POS) + np.array(look.cam_shift)),
            quat_mul(quat_mul(quat, np.array(A.HEAD_CAM_ROT)), error))  # fmt: skip


def project(points: np.ndarray, pos: np.ndarray, quat: np.ndarray) -> np.ndarray:
    """Pixels (u right, v down) of env-frame points; NaN behind the camera."""
    inverse = np.append(-quat[:3], quat[3])
    p = quat_apply(np.broadcast_to(inverse, (len(points), 4)), np.asarray(points) - pos)
    w, h = A.HEAD_CAM_SIZE
    f = (w / 2) / math.tan(math.radians(A.HEAD_CAM_HFOV_DEG) / 2)
    ahead = np.where(p[:, 0] > 0.05, p[:, 0], np.nan)
    return np.stack([w / 2 - f * p[:, 1] / ahead, h / 2 - f * p[:, 2] / ahead], axis=-1)


def in_picture(uv: np.ndarray) -> np.ndarray:
    w, h = A.HEAD_CAM_SIZE
    with np.errstate(invalid="ignore"):
        return ((uv[:, 0] >= MARGIN_PX) & (uv[:, 0] < w - MARGIN_PX)
                & (uv[:, 1] >= MARGIN_PX) & (uv[:, 1] < h - MARGIN_PX))  # fmt: skip


def load_postures(path: str | Path = POSTURES) -> dict:
    with np.load(path) as d:
        return {k: d[k] for k in d.files}


def scene(
    name: str, group: str, lay: L.Layout, pose: Pose, distance: float, moved, postures: dict
) -> dict:
    """One picture to render, as plain JSON."""
    uv = project(np.array([lay.object_pos(n) for n in lay.objects]),
                 *camera(pose, postures, A.sample_look(lay.seed)))  # fmt: skip
    seen = in_picture(uv)
    r = room(lay)
    return {
        "name": name, "group": group, "seed": lay.seed, "distance": round(distance, 4),
        "hand": hand_of(lay), "margin": round(margin(lay), 4),
        "room": [round(r["right"], 4), round(r["left"], 4)],
        "objects": list(lay.objects), "object_xy": [list(p) for p in lay.object_xy],
        "bins": list(lay.bins), "target": lay.target_object, "bin": lay.target_bin,
        "instruction": lay.instruction, "moved": moved, "pose": dataclasses.asdict(pose),
        "uv": [[round(float(x), 1) for x in p] for p in uv], "seen": [bool(s) for s in seen],
    }  # fmt: skip


def place_robot(lay, distance, rng, postures, tries: int = 200) -> tuple[Pose | None, int]:
    """A pose from which the target's centre is in the picture, and how many were drawn."""
    look = A.sample_look(lay.seed)
    at = np.array([lay.object_pos(lay.target_object)])
    for k in range(1, tries + 1):
        pose = draw_pose(at[0, :2], distance, rng, len(postures["torso"]))
        if in_picture(project(at, *camera(pose, postures, look)))[0]:
            return pose, k
    return None, tries


def make(group: str, seeds: range, postures: dict) -> tuple[list[dict], dict]:
    """The scenes of one set, and how many layouts and poses were left out."""
    out, tally = [], {"layouts": len(seeds), "no_partner": 0, "no_pose": 0, "drawn": 0, "kept": 0}
    for seed in seeds:
        rng = np.random.default_rng([STREAM, seed])
        lay = L.sample(seed)
        members = [(lay, None)]
        if group != "natural":
            other = partner(lay, rng)
            if other is None:
                tally["no_partner"] += 1
                continue
            members = [(lay, other[1]), other]
        distances = (float(rng.uniform(*TRAIN_DISTANCE)),) if group == "train" else DISTANCES
        for d in distances:
            pose, drawn = place_robot(lay, d, rng, postures)
            tally["drawn"] += drawn
            if pose is None:
                tally["no_pose"] += 1
                continue
            tally["kept"] += 1
            for which, (member, moved) in zip("ab", members, strict=False):
                name = f"{seed}-{round(100 * d):03d}{which}"
                out.append(scene(name, group, member, pose, d, moved, postures))
    return out, tally


def make_walk(seeds: range, postures: dict, view: int = 0) -> list[dict]:
    """One picture per layout from anywhere between the start and the table. Half of them look about
    where the target is; the others look anywhere, so that many do not show it. `distance` is how
    far ahead the target is, below zero if it is behind. Another `view` is another pose."""
    out = []
    for seed in seeds:
        rng = np.random.default_rng([STREAM, seed, 1 + view])
        lay = L.sample(seed)
        tx, ty, _ = lay.object_pos(lay.target_object)
        x, y = -float(rng.uniform(*WALK_X)), float(rng.uniform(*WALK_Y))
        toward = math.atan2(ty - y, tx - x) + float(rng.uniform(-0.5, 0.5))
        yaw = toward if rng.random() < 0.5 else float(rng.uniform(-math.pi / 2, math.pi / 2))
        pose = Pose(x, y, yaw, int(rng.integers(len(postures["torso"]))))
        ahead = math.cos(yaw) * (tx - x) + math.sin(yaw) * (ty - y)
        out.append(scene(f"{seed}-walk", "walk", lay, pose, ahead, None, postures))
    return out


def to_layout(s: dict) -> L.Layout:
    """The layout of a scene (the objects' masses play no part in a picture)."""
    lay = L.sample(s["seed"])
    return dataclasses.replace(lay, object_xy=tuple(tuple(p) for p in s["object_xy"]))


def make_postures(recordings: list[Path], model_xml: Path, count: int) -> dict:
    """Postures of the expert while it walks up, one per recording: joints, the pelvis' height and
    tilt, and the torso's pose, all with the heading and the place on the floor taken out."""
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(model_xml))
    data = mujoco.MjData(model)
    torso = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    if torso < 0:
        torso = next(i for i in range(model.nbody) if model.body(i).name.endswith("torso_link"))
    joints, pelvis, torsos, seeds = [], [], [], []
    rng = np.random.default_rng(STREAM)
    for path in recordings[:count]:
        d = np.load(path)
        meta = json.loads(str(d["meta"]))
        walking = (d["phase"] == meta["phases"].index("walk_obj")) & (
            np.linalg.norm(d["root_vel"][:, :2], axis=1) > 0.3
        )
        k = int(rng.choice(np.flatnonzero(walking)))
        root, q = d["root_pose"][k].astype(float), d["joint_pos"][k].astype(float)
        x, y, z, w = root[3:]
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        tilt = quat_mul(yaw_quat(-yaw), root[3:])
        data.qpos[:3] = (0.0, 0.0, root[2])
        data.qpos[3:7] = (tilt[3], *tilt[:3])  # MuJoCo puts w first
        for name, v in zip(meta["joint_names"], q, strict=True):
            j = next(i for i in range(model.njnt) if model.joint(i).name.endswith(name))
            data.qpos[model.jnt_qposadr[j]] = v
        mujoco.mj_kinematics(model, data)
        t = data.xquat[torso]
        joints.append(q)
        pelvis.append([root[2], *tilt])
        torsos.append([*data.xpos[torso], t[1], t[2], t[3], t[0]])
        seeds.append(int(path.stem))
    return {"joint_names": np.array(meta["joint_names"]), "joints": np.array(joints, np.float32),
            "pelvis": np.array(pelvis, np.float32), "torso": np.array(torsos, np.float32),
            "seeds": np.array(seeds)}  # fmt: skip
