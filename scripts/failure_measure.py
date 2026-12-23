"""Measure what each layer did in every episode, for the failure table (stage 5, part C).

Measures only; no threshold on a failure is applied here. `failure_table.py` fixes the limits
from the expert's episodes and then applies them. The same code measures the scripted expert's
recordings and a policy's closed-loop runs (`vla_eval.py --dump`), so the two compare.

An episode is cut into phases by what happens in the simulator, not by anyone's intention:

- `walk`: until an arm comes up (a shoulder pitch 0.3 rad from its start, as in vla_stance.py);
- `reach`: until the target is lifted 3 cm;
- `carry`: until the target is in a bin and out of the hand (the judge's `placed_s`);
- `retract`: the rest.

What the low level did, as the largest value in each phase (with the time it was reached):

- `drift`: how far the pelvis moved over the ground in 2 s, commanded to stand for all of
  them and for the second before;
- `track`: how far the pelvis ended from where its velocity command would have brought it in
  1 s, when that command was firm (a component of at least 0.15 m/s or rad/s, the expert's
  smallest) and steady (no component changing by more than 0.15) all through it;
- `lean`: the torso's pitch (pelvis pitch plus waist pitch) against the waist pitch commanded,
  and `height`: the pelvis height against the one commanded, both only where the command had
  been steady for 1 s and the robot was commanded to stand.

What the high level did (policy runs): the stance when its arm came up, the hand it used, which
objects its hand came near, what it knocked and when, and where it let go of the target.

    python scripts/failure_measure.py expert --recordings logs/dataset/val-v1 \\
        --low-level ours --out logs/vla/failures/expert-ours.json
    python scripts/failure_measure.py policy --result logs/vla/run-p1.json --dump <folder> \\
        --out logs/vla/failures/run-p1.json
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from vla_stance import arm_up, shown, target_in_body, yaw_of

from pi_wbc import provenance
from pi_wbc.stage3 import export as E
from pi_wbc.stage3 import layout as L
from pi_wbc.stage3.judge import JudgeParams

DT = 0.02  # s per control step
FIRM = 0.149  # the expert's smallest moving command is 0.15 (navigate.py)
STEADY = 0.15  # a velocity command may change this much within a tracking window
STEADY_BODY = 0.02  # rad or m: a body command that counts as constant
SECOND = round(1 / DT)
PHASES = ("walk", "reach", "carry", "retract")
SHOULDERS = [E.STATE_NAMES.index(f"{s}_shoulder_pitch_joint") for s in ("left", "right")]
WAIST_PITCH = E.STATE_NAMES.index("waist_pitch_joint")
JUDGE = JudgeParams()


def stands_ours(cmd: np.ndarray) -> np.ndarray:
    """Our controller stands below 0.1 m/s and 0.1 rad/s (pi_wbc.tasks.mdp.is_standing)."""
    return (np.linalg.norm(cmd[:, :2], axis=1) < 0.1) & (np.abs(cmd[:, 2]) < 0.1)


def stands_nvidia(cmd: np.ndarray) -> np.ndarray:
    """NVIDIA's stands while the whole command's norm is below 0.05 (nvidia_wbc.WALK_ABOVE)."""
    return np.linalg.norm(cmd, axis=1) < 0.05


STANDS = {"ours": stands_ours, "nvidia": stands_nvidia}


def pitch_of(quat: np.ndarray) -> np.ndarray:
    """Pitch (nose down positive) from (x, y, z, w) quaternions."""
    x, y, z, w = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]
    return np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))


def all_true(ok: np.ndarray, n: int) -> np.ndarray:
    """For every step, whether `ok` held at it and at the n - 1 steps before it."""
    out = np.zeros(len(ok), dtype=bool)
    if len(ok) >= n:
        out[n - 1 :] = sliding_window_view(ok, n).all(axis=1)
    return out


def spread(x: np.ndarray, n: int) -> np.ndarray:
    """For every step, the largest change of any column over it and the n - 1 before it."""
    out = np.full(len(x), np.inf)
    if len(x) >= n:
        w = sliding_window_view(x, n, axis=0)
        out[n - 1 :] = (w.max(axis=2) - w.min(axis=2)).max(axis=1)
    return out


def low_level(track: dict, stands) -> dict[str, np.ndarray]:
    """The four low-level measures at every step; NaN where a measure does not apply.

    `track` holds, per control step, the command and the state after it."""
    pos, quat, cmd, body = (track[k] for k in ("pelvis", "quat", "velocity", "body"))
    n = len(pos)
    yaw = yaw_of(quat)
    out = {k: np.full(n, np.nan) for k in ("drift", "track", "lean", "height")}
    standing = stands(cmd)

    two = 2 * SECOND
    k = np.flatnonzero(all_true(standing, two + SECOND))
    out["drift"][k] = np.linalg.norm(pos[k, :2] - pos[k - two, :2], axis=1)

    firm = (np.abs(cmd) >= FIRM).any(axis=1)
    k = np.flatnonzero(all_true(firm, SECOND) & (spread(cmd, SECOND) <= STEADY))
    k = k[k >= SECOND]  # the state before the window is the one after step k - SECOND
    c, s = np.cos(yaw), np.sin(yaw)
    step = DT * np.stack([c * cmd[:, 0] - s * cmd[:, 1], s * cmd[:, 0] + c * cmd[:, 1]], axis=1)
    total = np.cumsum(step, axis=0)
    asked = total[k] - total[k - SECOND]
    out["track"][k] = np.linalg.norm(pos[k, :2] - pos[k - SECOND, :2] - asked, axis=1)

    k = np.flatnonzero(all_true(standing, SECOND) & (spread(body, SECOND) <= STEADY_BODY))
    torso = pitch_of(quat) + track["joints"][:, WAIST_PITCH]
    out["lean"][k] = np.abs(torso[k] - body[k, 3])
    out["height"][k] = np.abs(pos[k, 2] - body[k, 0])
    return out


def phase_ends(track: dict, target: int, placed_s: float | None) -> list[int]:
    """The step at which each phase ends (the episode's length if it never does)."""
    n = len(track["pelvis"])
    up = arm_up(track["joints"][:, SHOULDERS])
    z = track["objects"][:, target, 2]
    lifted = z - track["start"][target, 2] > JUDGE.lifted_dz
    a = n if up is None else up
    b = int(np.argmax(lifted)) if lifted.any() else n
    c = n if placed_s is None else min(n, round(placed_s / DT))
    b = max(a, b)
    return [a, b, max(b, c), n]


def peaks(values: dict[str, np.ndarray], ends: list[int]) -> dict:
    out = {}
    for name, v in values.items():
        rows, start = {}, 0
        for phase, end in zip(PHASES, ends, strict=True):
            part = v[start:end]
            if np.isfinite(part).any():
                k = int(np.nanargmax(part))
                rows[phase] = {"max": float(part[k]), "at_s": round((start + k + 1) * DT, 2),
                               "steps": int(np.isfinite(part).sum())}  # fmt: skip
            start = end
        out[name] = rows
    return out


def stance(track: dict, k: int, target: int, hand: str) -> dict:
    yaw = yaw_of(track["quat"][k])
    f, s = target_in_body(track["start"][target], track["pelvis"][k], yaw, hand)
    return {"hand": hand, "forward": f, "side": s, "yaw": float(yaw)}


def common(track: dict, low: str, target: int, placed_s: float | None) -> tuple[dict, list[int]]:
    ends = phase_ends(track, target, placed_s)
    n = ends[-1]
    names = dict(zip(PHASES, ends, strict=True))
    row = {
        "steps": n,
        "arm_up_s": None if ends[0] == n else round(ends[0] * DT, 2),
        "lifted_s": None if ends[1] == n else round(ends[1] * DT, 2),
        "placed_s": placed_s,
        "last_phase": next(p for p in PHASES if names[p] == n),
        "low_level": peaks(low_level(track, STANDS[low]), ends),
    }
    return row, ends


def expert_episode(job: tuple[Path, str]) -> dict:
    path, low = job
    d = np.load(path)
    meta = json.loads(str(d["meta"]))
    if list(meta["joint_names"]) != E.STATE_NAMES or meta["object_names"] != L.OBJECT_NAMES:
        raise ValueError(f"{path}: unexpected joint or object order")
    seed = int(path.stem)
    lay = L.sample(seed)
    target = L.OBJECT_NAMES.index(lay.target_object)
    # a recording holds the state before each command: the state after it is the next row
    track = {
        "pelvis": d["root_pose"][1:, :3], "quat": d["root_pose"][1:, 3:7],
        "joints": d["joint_pos"][1:], "objects": d["object_pose"][1:, :, :3],
        "start": d["object_pose"][0, :, :3],
        "velocity": d["cmd_velocity"][:-1], "body": d["cmd_body"][:-1],
    }  # fmt: skip
    release = d["phase"] >= list(meta["phases"]).index("retract")
    done = d["phase"] == list(meta["phases"]).index("failed")
    placed = release & ~done
    placed_s = round(float(np.argmax(placed)) * DT, 2) if placed.any() else None
    row, ends = common(track, low, target, placed_s)
    row = {"seed": seed, **row}
    if row["arm_up_s"] is not None:
        sh = track["joints"][:, SHOULDERS]
        hand = "L" if np.ptp(sh[:, 0]) > np.ptp(sh[:, 1]) else "R"
        row["stance"] = stance(track, ends[0], target, hand)
    return row


def policy_batch(job: tuple[Path, dict, str]) -> list[dict]:
    path, results, low = job
    d = np.load(path)
    execute, frame = int(d["execute"]), d["frame"]
    if [str(x) for x in d["objects"]] != L.OBJECT_NAMES:
        raise ValueError(f"{path}: unexpected object order")
    chunk, steps = d["chunk"], len(d["step_pelvis"])
    if not np.array_equal(frame, np.arange(len(frame)) * execute):
        raise ValueError(f"{path}: policy calls are not {execute} steps apart")
    arrays = {k: d[f"step_{k}"] for k in ("pelvis", "pelvis_quat", "joints", "objects", "palms")}
    calls, within = np.divmod(np.arange(steps), execute)
    rows = []
    for i, seed in enumerate(int(s) for s in d["seeds"][: arrays["pelvis"].shape[1]]):
        r = results[seed]
        lay = L.sample(seed)
        target = L.OBJECT_NAMES.index(lay.target_object)
        n = min(steps, round(r["time_s"] / DT))  # its own end
        command = chunk[calls[:n], i, within[:n]]
        start = arrays["objects"][0, i]
        track = {
            "pelvis": arrays["pelvis"][:n, i], "quat": arrays["pelvis_quat"][:n, i],
            "joints": arrays["joints"][:n, i], "objects": arrays["objects"][:n, i],
            "start": start, "velocity": command[:, 32:35],
            "body": np.concatenate([command[:, 31:32], command[:, 28:31]], axis=1),
        }  # fmt: skip
        row, ends = common(track, low, target, r["placed_s"])
        row = {"seed": seed, "label": r["label"], "time_s": r["time_s"], **row}
        palms = arrays["palms"][:n, i]  # (steps, left and right, 3)
        obj = track["objects"]
        present = [L.OBJECT_NAMES.index(x) for x in lay.objects]
        # how close either palm came to every object on the table, before anything was lifted
        reach = np.linalg.norm(palms[:, :, None] - obj[:, None, present], axis=3)
        row["nearest_palm_m"] = {
            L.OBJECT_NAMES[p]: float(reach[: ends[1], :, j].min()) for j, p in enumerate(present)
        }
        if row["arm_up_s"] is not None:
            to_target = np.linalg.norm(palms - start[target], axis=2)
            hand = "LR"[int(np.argmin(to_target.min(axis=0)))]
            row["stance"] = stance(track, ends[0], target, hand)
            row["moved_in_reach_m"] = float(
                np.linalg.norm(track["pelvis"][ends[1] - 1, :2] - track["pelvis"][ends[0], :2])
            )
        others = [p for p in present if p != target]
        moved = np.linalg.norm(obj[-1, others, :2] - start[others, :2], axis=1)
        if r["label"] == "knocked_other":
            hit = others[int(np.argmax(moved))]
            gap = np.linalg.norm(palms[-1] - obj[-1, hit], axis=1)
            to_target = np.linalg.norm(palms[-1] - obj[-1, target], axis=1)
            row["knocked"] = {
                "object": L.OBJECT_NAMES[hit],
                "palm": "LR"[int(np.argmin(gap))],
                "palm_to_it_m": float(gap.min()),
                "palm_to_target_m": float(to_target.min()),
            }
        if row["lifted_s"] is not None:
            held = np.linalg.norm(palms - obj[:, None, target], axis=2).min(axis=1)
            last = np.flatnonzero(held < JUDGE.held_dist)
            if len(last):
                k = int(last[-1])
                to_bin = np.abs(obj[k, target, :2] - np.array(lay.bin_xy(lay.target_bin)))
                row["let_go"] = {"at_s": round((k + 1) * DT, 2), "from_bin_x_m": float(to_bin[0]),
                                 "from_bin_y_m": float(to_bin[1])}  # fmt: skip
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="kind", required=True)
    e = sub.add_parser("expert", help="the scripted expert's recordings")
    e.add_argument("--recordings", type=Path, required=True)
    e.add_argument("--low-level", choices=list(STANDS), required=True)
    e.add_argument("--seeds", default="40000-40255", help="a-b, inclusive")
    p = sub.add_parser("policy", help="a closed-loop run and its --dump folder")
    p.add_argument("--result", type=Path, required=True)
    p.add_argument("--dump", type=Path, required=True)
    for s in (e, p):
        s.add_argument("--out", type=Path, required=True)
        s.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    with ProcessPoolExecutor(args.workers) as pool:
        if args.kind == "expert":
            a, b = (int(x) for x in args.seeds.split("-"))
            jobs = [(args.recordings / f"{s}.npz", args.low_level) for s in range(a, b + 1)]
            episodes = list(pool.map(expert_episode, jobs, chunksize=4))
            info = {"recordings": shown(args.recordings), "low_level": args.low_level}
        else:
            run = json.loads(args.result.read_text())
            if run["fps"] != 50 or run["snap_velocity"] or run["vel_scale"] != [1.0, 1.0, 1.0]:
                raise ValueError("commands are read from the dump: only plain 50 fps runs")
            results = {r["seed"]: r for r in run["results"]}
            files = sorted(args.dump.glob("batch-*.npz"))
            jobs = [(f, results, run["low_level"]) for f in files]
            episodes = [r for rows in pool.map(policy_batch, jobs) for r in rows]
            if sorted(r["seed"] for r in episodes) != sorted(results):
                raise ValueError("the dump and the result file do not hold the same layouts")
            info = {"result": shown(args.result), "dump": shown(args.dump),
                    "low_level": run["low_level"], "policy_seed": run["policy_seed"],
                    "approach_recordings": run["approach_recordings"],
                    "run_commit": run["provenance"]["git"]["commit"]}  # fmt: skip
    episodes.sort(key=lambda r: r["seed"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    provenance.save_json(args.out, {"kind": args.kind, **info, "episodes": episodes})
    print(f"[measure] {args.out}: {len(episodes)} episodes")


if __name__ == "__main__":
    main()
