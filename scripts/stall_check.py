"""Does GR00T stop at the table in the wrong place and stay there? The gate of D-079.

Reads the per-step state of the eight closed-loop passes of D-068 (`vla_eval.py --dump`) and the
expert's recordings of the same 256 validation layouts. No simulation, no GPU.

**A stall** is a full second, ending at a policy call and before any arm rises, in which the robot
is at the table (the target 0.30 to 0.60 m ahead, heading within 0.35 rad), more than 6 cm to the
side of both hands' spots, and slower than 0.05 m/s at every step. The spots are the expert's mean
stances (results/stage5/failures/table.json). An episode counts once, at its first stall, by what
it did next: `realigned` (within 6 cm of a spot when an arm came up), `still_off`, or `no_arm`.

**The gate**, on our controller's two models, both passes, 1,024 episodes: with F failed and S
solved among the stalled episodes that never realigned, correcting them at the 81% solved from a
good stance would gain 0.81 (F + S) - S. Training goes ahead only if that is at least 52, which is
5 points. The gate says whether a gain is plausible; only the evaluation can show one.

Two other rules for "stopped" are counted beside it and can't change the verdict: a command that
the controller takes as "stand", and a pelvis that stays within 3 cm of where the second began. The
expert's own recordings give the false-alarm rate.

    python scripts/stall_check.py --results logs/vla --dumps <folder> \\
        --recordings logs/dataset/val-v1 --recordings-nvidia logs/dataset/val-v1-nvidia \\
        --out logs/vla/stalls.json
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from failure_measure import FIRM, SHOULDERS, STANDS
from vla_stance import arm_up, yaw_of

from pi_wbc import provenance
from pi_wbc.stage3 import export as E
from pi_wbc.stage3 import layout as L

ROOT = Path(__file__).resolve().parents[1]
DT = 0.02  # s per control step
SECOND = 50  # control steps
CALL = 15  # control steps between GR00T's policy calls; the expert is looked at as often
FORWARD = (0.30, 0.60)  # m, the target ahead of the pelvis
HEADING = 0.35  # rad from facing the table
OFF_SIDE = 0.06  # m to the side of both hands' spots
SLOW = 0.05  # m/s
STILL = 0.03  # m from where the second began (the displacement rule)
RULES = ("speed", "command", "displacement")  # the first is the rule; the others are checks
AFTER = ("realigned", "still_off", "no_arm")
GOOD_STANCE = 0.81  # solved from within 6 cm of the spot, through our controller (D-068)
NEEDED = 52  # episodes of 1,024: 5 points
MODELS = {"ours": ("run2", "run6"), "nvidia": ("run5", "run7")}


def spots_of(low: str) -> dict[str, float]:
    """How far to its side each hand's spot has the target (m), from the failure table."""
    table = json.loads((ROOT / "results/stage5/failures/table.json").read_text())
    return {h: table["limits"][low]["stance"][h]["side"]["spot"] for h in "LR"}


def offsets(track: dict, spots: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    """At every step: the target ahead of the pelvis, and the signed sideways distance (m) from
    the nearer hand's spot. Positive: the target is further left than it should be, so the robot
    stands too far right."""
    d = track["target"][:2] - track["pelvis"][:, :2]
    yaw = yaw_of(track["quat"])
    c, s = np.cos(yaw), np.sin(yaw)
    ahead, left = c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]
    both = np.stack([left - spots["L"], left + spots["R"]])
    return ahead, np.take_along_axis(both, np.abs(both).argmin(axis=0)[None], axis=0)[0]


def stopped(track: dict, end: int, rule: str, stands) -> bool:
    """Whether the robot was stopped for the second of steps before `end`."""
    xy = track["pelvis"][end - SECOND - 1 : end, :2]  # 51 positions: 50 steps
    if rule == "speed":
        return bool((np.linalg.norm(np.diff(xy, axis=0), axis=1) / DT < SLOW).all())
    if rule == "displacement":
        return bool((np.linalg.norm(xy - xy[0], axis=1) <= STILL).all())
    return bool(stands(track["velocity"][end - SECOND : end]).all())


def measure(track: dict, spots: dict[str, float], low: str) -> dict:
    """One episode: its first stall by each rule, and its stance when an arm came up.

    `track` holds the state after each control step and the velocity command of that step."""
    n = len(track["pelvis"])
    up = arm_up(track["shoulders"])
    before = n if up is None else up  # only states before the arm is up
    ahead, side = offsets(track, spots)
    near = (ahead >= FORWARD[0]) & (ahead <= FORWARD[1]) & (np.abs(yaw_of(track["quat"])) < HEADING)
    off = near & (np.abs(side) > OFF_SIDE)
    moving = (np.abs(track["velocity"]) >= FIRM).any(axis=1)
    after = "no_arm" if up is None else "still_off" if abs(side[up]) > OFF_SIDE else "realigned"
    row = {
        "arm_up_s": None if up is None else round((up + 1) * DT, 2),
        "off_side_at_arm_up": None if up is None else round(float(side[up]), 4),
        "off_s": round(float(off[:before].sum()) * DT, 2),  # time off to the side at the table
        "off_moving_s": round(float((off & moving)[:before].sum()) * DT, 2),  # with a firm command
    }
    for rule in RULES:
        row[rule] = None
        for end in range(CALL, before + 1, CALL):
            if end <= SECOND or not off[end - SECOND - 1 : end].all():
                continue
            if stopped(track, end, rule, STANDS[low]):
                row[rule] = {
                    "at_s": round(end * DT, 2),
                    "side": round(float(side[end - 1]), 4),
                    "ahead": round(float(ahead[end - 1]), 4),
                    "after": after,
                }
                break
    return row


def expert_episode(job: tuple[Path, str, dict]) -> dict:
    path, low, spots = job
    d = np.load(path)
    meta = json.loads(str(d["meta"]))
    if list(meta["joint_names"]) != E.STATE_NAMES or meta["object_names"] != L.OBJECT_NAMES:
        raise ValueError(f"{path.name}: unexpected joint or object order")
    seed = int(path.stem)
    # a recording holds the state before each command: the state after it is the next row
    track = {
        "pelvis": d["root_pose"][1:, :3], "quat": d["root_pose"][1:, 3:7],
        "shoulders": d["joint_pos"][1:][:, SHOULDERS], "velocity": d["cmd_velocity"][:-1],
        "target": d["object_pose"][0, L.OBJECT_NAMES.index(L.sample(seed).target_object), :3],
    }  # fmt: skip
    return {"seed": seed, "label": meta["outcome"]["label"], **measure(track, spots, low)}


def policy_batch(job: tuple[Path, dict, str, dict]) -> list[dict]:
    path, results, low, spots = job
    d = np.load(path)
    execute, chunk = int(d["execute"]), d["chunk"]
    if [str(x) for x in d["objects"]] != L.OBJECT_NAMES:
        raise ValueError(f"{path.name}: unexpected object order")
    if execute != CALL or not np.array_equal(d["frame"], np.arange(len(chunk)) * CALL):
        raise ValueError(f"{path.name}: policy calls are not {CALL} steps apart")
    pelvis, quat, joints = d["step_pelvis"], d["step_pelvis_quat"], d["step_joints"]
    objects = d["step_objects"][0]
    calls, within = np.divmod(np.arange(len(pelvis)), CALL)
    rows = []
    for i, seed in enumerate(int(s) for s in d["seeds"][: pelvis.shape[1]]):
        r = results[seed]
        n = min(len(pelvis), round(r["time_s"] / DT))  # its own end
        track = {
            "pelvis": pelvis[:n, i], "quat": quat[:n, i], "shoulders": joints[:n, i][:, SHOULDERS],
            "velocity": chunk[calls[:n], i, within[:n]][:, 32:35],
            "target": objects[i, L.OBJECT_NAMES.index(L.sample(seed).target_object)],
        }  # fmt: skip
        rows.append({"seed": seed, "label": r["label"], **measure(track, spots, low)})
    return rows


def count(rows: list[dict], rule: str) -> dict:
    """Stalled episodes by what they did next and whether they were solved."""
    out = {a: {"solved": 0, "failed": 0} for a in AFTER}
    for r in rows:
        if r[rule] is not None:
            out[r[rule]["after"]]["solved" if r["label"] == "success" else "failed"] += 1
    return out


def gate(rows: list[dict]) -> dict:
    """The verdict, from the speed rule alone."""
    c = count(rows, RULES[0])
    failed, solved = (c["still_off"][k] + c["no_arm"][k] for k in ("failed", "solved"))
    gain = GOOD_STANCE * (failed + solved) - solved
    return {"episodes": len(rows), "failed": failed, "solved": solved,
            "possible_gain": round(gain, 1), "needed": NEEDED, "go": gain >= NEEDED}  # fmt: skip


def check_seeds(name: str, rows: list[dict], seeds: list[int]) -> None:
    if sorted(r["seed"] for r in rows) != seeds:
        raise ValueError(f"{name}: not exactly one episode for each of the {len(seeds)} layouts")


def print_table(name: str, rows: list[dict]) -> None:
    for rule in RULES:
        c = count(rows, rule)
        cells = "   ".join(f"{a} {c[a]['solved']:3d} / {c[a]['failed']:3d}" for a in AFTER)
        total = sum(sum(v.values()) for v in c.values())
        print(f"{name:15s} {rule:13s} {total:4d} of {len(rows):4d}   {cells}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, required=True, help="folder of the result files")
    parser.add_argument("--dumps", type=Path, required=True, help="folder of the dump folders")
    parser.add_argument("--recordings", type=Path, required=True, help="the expert, through ours")
    parser.add_argument("--recordings-nvidia", type=Path, required=True, help="through NVIDIA's")
    parser.add_argument("--layouts", default="40000-40255", help="a-b, inclusive")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    a, b = (int(x) for x in args.layouts.split("-"))
    seeds = list(range(a, b + 1))
    folders = {"ours": args.recordings, "nvidia": args.recordings_nvidia}

    expert, runs = {}, {}
    with ProcessPoolExecutor(args.workers) as pool:
        for low, models in MODELS.items():
            spots = spots_of(low)
            jobs = [(folders[low] / f"{s}.npz", low, spots) for s in seeds]
            expert[low] = list(pool.map(expert_episode, jobs, chunksize=4))
            for model in models:
                for p in (1, 2):
                    name = f"s5-{model}-ck20000-val-{low}-p{p}"
                    run = json.loads((args.results / f"{name}.json").read_text())
                    plain = run["fps"] == 50 and not run["snap_velocity"]
                    if not plain or run["vel_scale"] != [1.0, 1.0, 1.0] or run["low_level"] != low:
                        raise ValueError(f"{name}: not a plain 50 fps run through {low}")
                    results = {r["seed"]: r for r in run["results"]}
                    files = sorted((args.dumps / f"{name}-dump").glob("batch-*.npz"))
                    jobs = [(f, results, low, spots) for f in files]
                    rows = [r for batch in pool.map(policy_batch, jobs) for r in batch]
                    check_seeds(name, rows, seeds)
                    runs[f"{model}-{low}-p{p}"] = rows

    def of(low: str, model: str = "") -> list[dict]:
        return [r for k, v in runs.items() if k.startswith(model) and f"-{low}-" in k for r in v]

    print("stalled episodes, then solved / failed by what they did next")
    for low, models in MODELS.items():
        print_table(f"expert {low}", expert[low])
        for model in models:
            print_table(f"{model} {low}", of(low, model))
    verdict = gate(of("ours"))
    by_model = {m: gate(of("ours", m)) for m in MODELS["ours"]}
    for m, g in by_model.items():
        print(f"{m}: F = {g['failed']}, S = {g['solved']}, possible gain {g['possible_gain']}")
    print(f"GATE: F = {verdict['failed']}, S = {verdict['solved']} of {verdict['episodes']}: "
          f"possible gain {verdict['possible_gain']}, needed {NEEDED}: "
          f"{'GO to the pilot' if verdict['go'] else 'STOP, no training'}")  # fmt: skip

    args.out.parent.mkdir(parents=True, exist_ok=True)
    provenance.save_json(args.out, {
        "rule": {"forward_m": FORWARD, "heading_rad": HEADING, "off_side_m": OFF_SIDE,
                 "slow_m_s": SLOW, "still_m": STILL, "steps": SECOND, "call": CALL,
                 "good_stance": GOOD_STANCE, "spots": {k: spots_of(k) for k in MODELS}},
        "gate": verdict,
        "by_model": by_model,
        "counts": {k: {r: count(v, r) for r in RULES}
                   for k, v in {**runs, **{f"expert-{k}": v for k, v in expert.items()}}.items()},
        "episodes": {**runs, **{f"expert-{k}": v for k, v in expert.items()}},
    })  # fmt: skip


if __name__ == "__main__":
    main()
