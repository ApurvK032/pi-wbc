"""Do two closed-loop runs of the same layouts repeat? (D-067)

Compares two runs made with `vla_eval.py --dump` on the same layouts with the same settings
(and, for a policy server, the same sampling seed). For each robot it gives both runs' labels
and end times, the first control step at which a joint differs by more than 1e-4 rad and the
first at which the pelvis is more than 1 cm away from its place in the other run; over all
robots, how the largest joint difference grows in the first control steps, and how far apart
the policy's first answers and the states given to its second call are.

    uv run python scripts/vla_repeat.py --a logs/vla/x-a.json --b logs/vla/x-b.json \\
        --out logs/vla/x-repeat.json

Each run's dump is expected beside its result file as `<name>-dump`.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from pi_wbc import provenance

DT = 0.02  # s per control step
JOINTS_APART = 1e-4  # rad
PELVIS_APART = 0.01  # m
STEPS = (0, 1, 2, 5, 10, 15, 25, 50)  # control steps at which the growth is reported

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--a", type=Path, required=True, help="the first run's result file")
parser.add_argument("--b", type=Path, required=True, help="the second run's result file")
parser.add_argument("--out", type=Path, required=True)


def first_over(values: np.ndarray, limit: float) -> int | None:
    """The first index at which a 1-D series is over a limit."""
    over = values > limit
    return int(np.argmax(over)) if over.any() else None


def main() -> None:
    args = parser.parse_args()
    runs = [json.loads(p.read_text()) for p in (args.a, args.b)]
    dumps = [p.with_name(p.stem + "-dump") for p in (args.a, args.b)]
    same = ("low_level", "policy_seed", "num_envs", "fps", "execute_frames", "snap_velocity")
    differ = [k for k in same if runs[0].get(k) != runs[1].get(k)]
    if differ:
        raise ValueError(f"the two runs differ in {differ}")
    labels = [{r["seed"]: r for r in run["results"]} for run in runs]
    episodes, growth, answers, states = [], [], [], []
    for file in sorted(dumps[0].glob("batch-*.npz")):
        a, b = np.load(file), np.load(dumps[1] / file.name)
        robots = a["step_pelvis"].shape[1]
        seeds = [int(s) for s in a["seeds"][:robots]]
        if seeds != [int(s) for s in b["seeds"][:robots]]:
            raise ValueError(f"{file.name}: the two runs hold different layouts")
        n = min(len(a["step_joints"]), len(b["step_joints"]))
        joints = np.abs(a["step_joints"][:n] - b["step_joints"][:n]).max(axis=2)
        pelvis = np.linalg.norm(a["step_pelvis"][:n] - b["step_pelvis"][:n], axis=2)
        growth.append([float(joints[s].max()) for s in STEPS if s < n])
        answers.append(float(np.abs(a["chunk"][0] - b["chunk"][0]).max()))
        if min(len(a["state"]), len(b["state"])) > 1:
            states.append(float(np.abs(a["state"][1] - b["state"][1]).max()))
        for i, seed in enumerate(seeds):
            ra, rb = labels[0][seed], labels[1][seed]
            end = min(n, round(min(ra["time_s"], rb["time_s"]) / DT))  # while both still run
            episodes.append({
                "seed": seed,
                "labels": [ra["label"], rb["label"]],
                "times_s": [ra["time_s"], rb["time_s"]],
                "joints_apart_step": first_over(joints[:end, i], JOINTS_APART),
                "pelvis_apart_step": first_over(pelvis[:end, i], PELVIS_APART),
            })  # fmt: skip
    episodes.sort(key=lambda e: e["seed"])
    joints_at = [e["joints_apart_step"] for e in episodes if e["joints_apart_step"] is not None]
    pelvis_at = [e["pelvis_apart_step"] for e in episodes if e["pelvis_apart_step"] is not None]
    summary = {
        "episodes": len(episodes),
        "same_label": sum(e["labels"][0] == e["labels"][1] for e in episodes),
        "same_label_and_time": sum(
            e["labels"][0] == e["labels"][1] and e["times_s"][0] == e["times_s"][1]
            for e in episodes
        ),
        "solved": [sum(e["labels"][k] == "success" for e in episodes) for k in (0, 1)],
        "joints_apart": {"episodes": len(joints_at), "median_step": float(np.median(joints_at)),
                         "first_step": min(joints_at), "last_step": max(joints_at)},
        "pelvis_apart": {"episodes": len(pelvis_at), "median_s": float(np.median(pelvis_at)) * DT,
                         "first_s": min(pelvis_at) * DT, "last_s": max(pelvis_at) * DT},
        "largest_joint_difference_at_step": dict(
            zip(STEPS, np.max(growth, axis=0).tolist(), strict=False)
        ),
        "first_answer_difference": max(answers),
        "second_call_state_difference": max(states) if states else None,
    }  # fmt: skip
    print(f"[repeat] {args.a.name} against {args.b.name}: low level {runs[0]['low_level']}, "
          f"sampling seed {runs[0].get('policy_seed')}; the same label in "
          f"{summary['same_label']} of {len(episodes)} episodes, the same label and end time in "
          f"{summary['same_label_and_time']}")  # fmt: skip
    print(
        f"[repeat] the policy's first answers differ by {summary['first_answer_difference']:g};"
        f" the states given to its second call by {summary['second_call_state_difference']}"
    )
    grown = summary["largest_joint_difference_at_step"].items()
    print("[repeat] largest joint difference (rad) at control step: "
          + ", ".join(f"{s}: {v:.1e}" for s, v in grown))  # fmt: skip
    print(f"[repeat] joints more than {JOINTS_APART:g} rad apart from step "
          f"{summary['joints_apart']['first_step']} to {summary['joints_apart']['last_step']} "
          f"(median {summary['joints_apart']['median_step']:g}); pelvis more than 1 cm apart after "
          f"a median {summary['pelvis_apart']['median_s']:.1f} s")  # fmt: skip
    provenance.save_json(args.out, {
        "a": str(args.a), "b": str(args.b), "low_level": runs[0]["low_level"],
        "policy_seed": runs[0].get("policy_seed"), "num_envs": runs[0].get("num_envs"),
        "run_commits": [r["provenance"]["git"]["commit"] for r in runs],
        "joints_apart_rad": JOINTS_APART, "pelvis_apart_m": PELVIS_APART,
        "summary": summary, "episodes": episodes,
    })  # fmt: skip


if __name__ == "__main__":
    main()
