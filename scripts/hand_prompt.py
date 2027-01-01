"""Does a trained GR00T turn another way when its instruction names a hand? No physics (D-094).

Runs in GR00T's environment. Ordinary layouts seen from 1.25 m (the `natural` scenes). Each picture
is asked with its own instruction, with "with your left hand" and "with your right hand" added, and,
as a control of the method, with another object of the table as the target. Picture, joint readings,
batch and sampling noise are the same for all four. What counts is the turning command over the
steps that would be executed. The left hand's spot has the target to the left of the robot, so the
expert turns further right for it: the same difference is worked out for the expert.

    third_party/Isaac-GR00T-n1d6/.venv/bin/python scripts/hand_prompt.py --model <checkpoint> \\
        --name run8 --scenes logs/hand_gate/scenes --pictures logs/hand_gate/pictures \\
        --out logs/hand_gate/prompt-run8.json.gz
"""

import argparse
import gzip
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from pi_wbc.stage3 import export as E
from pi_wbc.stage3 import hand_scenes as H
from pi_wbc.stage3 import layout as L
from pi_wbc.stage3 import navigate as nav

DISTANCE = 1.25  # m
EXECUTED = 15  # steps of each answer that the robot would carry out
STANCE = (0.40, 0.18)  # the expert's place for the target: ahead, and toward the working hand
TURN = 2  # navigate_command is vx, vy, yaw rate


def expert_turn(scene: dict, hand: str) -> float:
    """The yaw rate the expert would command from this pose, for this hand."""
    p = scene["pose"]
    target = scene["object_xy"][scene["objects"].index(scene["target"])]
    rel = (STANCE[0], STANCE[1] * (1 if hand == "left" else -1))
    goal = nav.stance_for(torch.tensor([target]), rel, torch.zeros(1))
    return float(nav.command(torch.tensor([[p["x"], p["y"], p["yaw"]]]), goal)[0][0, 2])


def other_target(scene: dict) -> tuple[str, float]:
    """The instruction with the object furthest to the side as the target, and on which side of the
    real one it is, seen along the robot's heading: +1 for the left."""
    yaw = scene["pose"]["yaw"]
    place = dict(zip(scene["objects"], scene["object_xy"], strict=True))
    at = place[scene["target"]]
    side = {n: -np.sin(yaw) * (p[0] - at[0]) + np.cos(yaw) * (p[1] - at[1])
            for n, p in place.items() if n != scene["target"]}  # fmt: skip
    name = max(side, key=lambda n: abs(side[n]))
    text = scene["instruction"].replace(L.describe(scene["target"]), L.describe(name))
    return text, float(np.sign(side[name]))


def prompts(scene: dict) -> dict[str, str]:
    text = scene["instruction"]
    return {
        "plain": text,
        "left": f"{text} with your left hand",
        "right": f"{text} with your right hand",
        "other_target": other_target(scene)[0],
    }


def main() -> None:
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.policy import Gr00tPolicy

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--pictures", type=Path, required=True)
    parser.add_argument("--count", type=int, default=256)
    parser.add_argument("--noise", type=int, default=8, help="answers per picture and instruction")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    text = gzip.decompress((args.scenes / "natural.json.gz").read_bytes())
    scenes = [s for s in json.loads(text)["scenes"] if s["distance"] == DISTANCE][: args.count]
    postures = H.load_postures()
    if [str(j) for j in postures["joint_names"]] != E.STATE_NAMES:
        raise ValueError("the postures' joints are not in GR00T's order")
    slices = E.modality()["state"]
    policy = Gr00tPolicy(model_path=str(args.model), embodiment_tag=EmbodimentTag.UNITREE_G1,
                         device=args.device, strict=True)  # fmt: skip
    pictures = zipfile.ZipFile(args.pictures / "natural.zip")
    rows = []
    for start in range(0, len(scenes), args.batch):
        batch = scenes[start : start + args.batch]
        images = np.stack([
            np.asarray(Image.open(io.BytesIO(pictures.read(f"{s['name']}.jpg")))) for s in batch
        ])  # fmt: skip
        joints = postures["joints"][[s["pose"]["posture"] for s in batch]]
        state = {k: joints[:, None, s["start"] : s["end"]].astype(np.float32)
                 for k, s in slices.items()}  # fmt: skip
        turns = {}
        for what in ("plain", "left", "right", "other_target"):
            texts = [[prompts(s)[what]] for s in batch]
            answers = []
            for noise in range(args.noise):
                torch.manual_seed(1000 * start + noise)  # the same noise for every instruction
                action, _ = policy.get_action({
                    "video": {"ego_view": images[:, None]}, "state": state,
                    "language": {policy.language_key: texts},
                })  # fmt: skip
                answers.append(action["navigate_command"][:, :EXECUTED, TURN].mean(axis=1))
            turns[what] = np.stack(answers)
        for i, s in enumerate(batch):
            rows.append({
                "scene": s["name"], **{k: float(v[:, i].mean()) for k, v in turns.items()},
                "noise_sd": float(turns["plain"][:, i].std(ddof=1)),
                "other_side": other_target(s)[1],
                "expert_left": expert_turn(s, "left"), "expert_right": expert_turn(s, "right"),
            })  # fmt: skip
    out = {"name": args.name, "model": str(args.model), "distance": DISTANCE,
           "noise": args.noise, "executed": EXECUTED, "rows": rows}  # fmt: skip
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(gzip.compress(json.dumps(out).encode(), mtime=0))
    print(f"[prompt] {args.name}: {len(rows)} pictures, 4 instructions, {args.noise} answers each")


if __name__ == "__main__":
    main()
