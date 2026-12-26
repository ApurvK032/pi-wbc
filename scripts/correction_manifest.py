"""Choose the correction clips for the walk fix and write their manifest (D-082).

Inputs: a run of `expert_rollout.py --wrong-stops --record`, its recordings, and a replay check of
some of them. An episode qualifies if the robot really stood at a wrong stop when the correction
began (the pilots' rule, D-080), realigned to the expert's hand's spot, and was a success for both
the expert and the shared judge. The first `--count` that qualify, by layout seed, are chosen.

Of each only a clip is rendered and exported: from the first command of the correction to the end
of the arm's raise, plus the 29 steps that GR00T's 30-step action chunks look ahead. The walk to the
wrong stop is never shown, and what follows the raise is left to the ordinary demonstrations.
With `--through reach` the clips go on to the end of the reach (D-085, scripts/raise_handoff.py).

Every chosen recording is opened and checked: the robot stands where the run's report says it did
at the clip's first step, it was told to stand still until then, and the clip has one raise.

    python scripts/correction_manifest.py --run logs/walk_fix/corrections.json \\
        --recordings logs/dataset/corrections-v1 --replay logs/walk_fix/corrections-replay.json \\
        --count 1000 --out logs/walk_fix/corrections-manifest.json
"""

import argparse
import collections
import json
from pathlib import Path

import numpy as np
from stall_check import spots_of
from wrong_stop_pilot import outcome

from pi_wbc import provenance
from pi_wbc.stage3.detour import HOLD

HORIZON = 30  # GR00T's unitree_g1 action chunk: a frame is used only with 29 more after it
REPLAYED = 0.95  # the share of replays that must pass the first-second check (D-042)
DEMOS = Path(__file__).parents[1] / "results/stage3/dataset/train-v1-manifest.json"


def qualifies(row: dict, spots: dict[str, float]) -> bool:
    o = outcome(row, spots)
    return o["counts"] and o["recovered"] and row["label"] == "success"


def clip_of(rec: dict, wrong_stop: dict, through: str = "raise") -> tuple[int, int]:
    """The clip's first step and the one after its last. `rec` holds the recording's `phase`,
    `root_pose`, `cmd_velocity` and the phases' names."""
    start = wrong_stop["from_step"]
    gap = np.linalg.norm(rec["root_pose"][start, :2] - np.array(wrong_stop["window"][-1][:2]))
    if gap > 0.001:
        raise ValueError(f"the robot is {1000 * gap:.0f} mm from where the report has it")
    if np.abs(rec["cmd_velocity"][start - HOLD + 1 : start]).max() > 0:
        raise ValueError("it was told to move while it stood at the wrong stop")
    raising = np.flatnonzero(rec["phase"][start:] == rec["phases"].index("raise")) + start
    if len(raising) == 0 or raising[-1] - raising[0] + 1 != len(raising):
        raise ValueError("the correction does not end in one raise of the arm")
    last = int(raising[-1])
    if through == "reach":  # the phase right after the raise, to its first interruption
        after = rec["phase"][last + 1 :] != rec["phases"].index("reach")
        if after[0]:
            raise ValueError("no reach follows the raise")
        last += int(np.argmax(after)) if after.any() else len(after)
    end = last + HORIZON
    if end > len(rec["phase"]):
        raise ValueError(f"the recording ends within 30 steps of the {through}")
    return start, end


def load(path: Path) -> dict:
    d = np.load(path)
    meta = json.loads(str(d["meta"]))
    return {"phase": d["phase"], "root_pose": d["root_pose"], "cmd_velocity": d["cmd_velocity"],
            "phases": meta["phases"], "meta": meta}  # fmt: skip


def settings_differ(run: dict, demos: dict) -> list[str]:
    """What the expert did differently from the 1,000 demonstrations the clips are added to."""
    out = [k for k, v in demos["expert_params"].items() if run["expert_params"].get(k) != v]
    if run["controller_run"] != demos["controller_run"]:
        out.append("controller_run")
    if (run["low_level"], run["condition"]["name"]) != ("ours", "normal"):
        out.append("low_level or condition")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--recordings", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--through", choices=["raise", "reach"], default="raise")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run, replay = json.loads(args.run.read_text()), json.loads(args.replay.read_text())
    demos = json.loads(DEMOS.read_text())
    if run["wrong_stops"] is None:
        raise SystemExit(f"{args.run} was not made with --wrong-stops")
    if different := settings_differ(run, demos):
        raise SystemExit(f"not the demonstrations' settings: {', '.join(different)}")
    seeds = [r["seed"] for r in run["results"]]
    if used := set(seeds) & {e["seed"] for e in demos["episodes"]}:
        raise SystemExit(f"{len(used)} layouts are in the demonstrations already")
    if not {r["seed"] for r in replay["results"]} <= set(seeds):
        raise SystemExit("the replay check is of other recordings")
    passed, replayed = replay["passed"], replay["replayed"]
    print(f"[corrections] replay check: {passed} of {replayed} pass")
    if passed < REPLAYED * replayed:
        raise SystemExit(f"fewer than {REPLAYED:.0%} of the replays pass")
    failed_replay = {r["seed"] for r in replay["results"] if not r["passes"]}

    spots = spots_of("ours")
    good = [r for r in run["results"] if qualifies(r, spots) and r["seed"] not in failed_replay]
    good.sort(key=lambda r: r["seed"])
    print(f"[corrections] {len(good)} of {len(seeds)} episodes qualify")
    if len(good) < args.count:
        raise SystemExit(f"{args.count} are needed")
    clips, episodes = {}, []
    for r in good[: args.count]:
        s, stop = r["seed"], r["wrong_stop"]
        rec = load(args.recordings / f"{s}.npz")
        if (rec["meta"]["seed"], rec["meta"]["outcome"]["label"]) != (s, "success"):
            raise SystemExit(f"seed {s}: the recording is of another episode")
        try:
            start, end = clip_of(rec, stop, args.through)
        except ValueError as e:
            raise SystemExit(f"seed {s}: {e}") from None
        clips[str(s)] = [start, end]
        off = outcome(r, spots)["off_cm"]
        episodes.append({"seed": s, "hand": stop["hand"], "lean": stop["lean"], "off_cm": off,
                         "clip": [start, end], "steps": len(rec["phase"])})  # fmt: skip
    frames = np.array([b - a for a, b in clips.values()])
    off = np.array([e["off_cm"] for e in episodes])
    hands = collections.Counter(e["hand"] for e in episodes)
    chosen = [e["seed"] for e in episodes]
    print(f"[corrections] {len(chosen)} clips (layouts {chosen[0]}-{chosen[-1]}), "
          f"{frames.sum()} frames; a clip lasts {np.median(frames) / 50:.1f} s (median, "
          f"{frames.min() / 50:.1f} to {frames.max() / 50:.1f}); {hands['R']} right-hand, "
          f"{hands['L']} left-hand; {sum(e['lean'] for e in episodes)} leaning; "
          f"{int((off > 15).sum())} more than 15 cm off")  # fmt: skip
    provenance.save_json(args.out, {
        "name": "walk fix, correction clips v1",
        "rule": f"D-082: the first {args.count:,} by layout seed that stood at a wrong stop, "
                "realigned and succeeded, from the correction's first command to the end of the "
                f"{args.through} plus 29 steps",
        "run": str(args.run), "recordings": str(args.recordings), "replay": str(args.replay),
        "controller_run": run["controller_run"], "expert_params": run["expert_params"],
        "wrong_stops": Path(run["wrong_stops"]).name,
        "record_commit": run["provenance"]["git"]["commit"],
        "recorded": len(seeds), "qualify": len(good),
        "replay_check": {"replayed": replayed, "pass": passed},
        "frames": int(frames.sum()), "chosen_seeds": chosen, "clips": clips, "episodes": episodes,
    })  # fmt: skip


if __name__ == "__main__":
    main()
