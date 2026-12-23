"""Film a crowd of robots at several points of a teacher's training, and make the front-page GIF.

`film` (Isaac Lab, a GPU; msi/jobs/training_clip.sbatch) loads each checkpoint in turn into the
same robots of the training task, with its randomization, random commands and kicks, and one
camera that sees every robot (pi_wbc.stage3.herd). Two things differ from training: the policy's
mean action is used, without exploration noise, and a robot that falls stays down, where training
puts it back on its feet at once. It writes `<name>/<view>-<frame>.jpg` and `<name>.json` with the
share of robots down at every frame. `<name>` is the training iteration, e.g. `it00200`.

    python scripts/training_clip.py film --checkpoints <run>/model_0.pt <run>/model_200.pt \\
        --level 0 --out logs/training_clip --viz none physics=newton_mjwarp

`gif` (any computer) joins some of those clips, each with its label, into one GIF:

    python scripts/training_clip.py gif --frames logs/training_clip --view near \\
        --clips it00000=2.6 it00100=3.4 it09998=6 --out results/stage1/training.gif
"""

import argparse
import json
import re
from pathlib import Path

FPS = 12.5  # one picture every 4 control steps (50 Hz)
EVERY = 4
SIZE = (960, 540)
DOWN = 0.45  # m: a pelvis below this is down (the judge's fall height, pi_wbc.stage3.judge)
VIEWS = {  # (eye, target) from the middle of the front row; the crowd stretches along +y, z up
    "near": ((1.5, -5.0, 2.4), (-0.5, 6.0, 0.2)),
    "high": ((4.0, -9.0, 7.5), (0.0, 9.0, 0.0)),
}


def iteration_of(checkpoint: Path) -> int:
    m = re.fullmatch(r"model_(\d+)\.pt", checkpoint.name)
    if m is None:
        raise ValueError(f"{checkpoint}: expected model_<iteration>.pt")
    return int(m[1])


def look_at(eye, target):
    """(x, y, z, w) rotation of a camera at `eye` looking at `target` (Isaac Lab's "world"
    camera convention: forward +x, up +z)."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    f = np.asarray(target, float) - np.asarray(eye, float)
    f /= np.linalg.norm(f)
    left = np.cross([0.0, 0.0, 1.0], f)
    left /= np.linalg.norm(left)
    return tuple(Rotation.from_matrix(np.stack([f, left, np.cross(f, left)], axis=1)).as_quat())


def film(argv: list[str]) -> None:
    from isaaclab.app import add_launcher_args, launch_simulation

    parser = argparse.ArgumentParser(prog="training_clip.py film")
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--level", type=float, required=True, help="curriculum level (0-1): commands and kicks"
    )
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--seconds", type=float, default=6.0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--no-shadows", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    add_launcher_args(parser)
    args, overrides = parser.parse_known_args(argv)
    iterations = [iteration_of(c) for c in args.checkpoints]
    for c in args.checkpoints:
        if not c.exists():
            raise FileNotFoundError(c)

    import gymnasium as gym
    import isaaclab.sim as sim_utils
    import torch
    from isaaclab.sensors import CameraCfg
    from isaaclab_newton.renderers import NewtonWarpRendererCfg
    from isaaclab_rl.rsl_rl import (
        RslRlVecEnvWrapper,
        check_rsl_rl_version,
        create_rsl_rl_runner,
        handle_deprecated_rsl_rl_cfg,
    )
    from isaaclab_tasks.utils import resolve_task_config
    from PIL import Image

    import pi_wbc.tasks  # noqa: F401
    from pi_wbc import provenance
    from pi_wbc.stage3.herd import see_all_worlds

    def tt(x):
        return x.torch if hasattr(x, "torch") else x

    task = "PiWbc-G1-Teacher"
    env_cfg, agent_cfg = resolve_task_config(task, "rsl_rl_cfg_entry_point", overrides=overrides)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    env_cfg.commands.body_pose.initial_level = args.level
    env_cfg.commands.upper_body.initial_level = args.level
    env_cfg.terminations.base_contact = None  # a robot that falls stays down
    env_cfg.episode_length_s = 1.0e4
    solver = env_cfg.sim.physics.solver_cfg
    solver.njmax, solver.nconmax = 1200, 300  # a robot on the ground has many contacts
    env_cfg.scene.film_cam = CameraCfg(
        prim_path="{ENV_REGEX_NS}/film_cam",
        update_period=0.0,
        width=SIZE[0],
        height=SIZE[1],
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, clipping_range=(0.05, 150.0)),
        # every robot has a camera; only the first one's is used, so the others see only sky
        offset=CameraCfg.OffsetCfg(
            pos=(0.0, 0.0, 50.0),
            rot=look_at((0.0, 0.0, 50.0), (10.0, 0.0, 60.0)),
            convention="world",
        ),
        renderer_cfg=NewtonWarpRendererCfg(enable_shadows=not args.no_shadows),
    )
    with launch_simulation(env_cfg, args):
        env = gym.make(task, cfg=env_cfg)
        venv = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = create_rsl_rl_runner(venv, agent_cfg)
        base = venv.unwrapped
        robot, cam = base.scene["robot"], base.scene["film_cam"]
        base.reset(seed=args.seed)
        see_all_worlds(cam._renderer.newton_sensor.model)
        origins = base.scene.env_origins
        middle = (origins[:, 0].min() + origins[:, 0].max()) / 2
        front = torch.stack([middle, origins[:, 1].min(), torch.zeros_like(middle)])

        def picture(view: str) -> Image.Image:
            eye, target = (front + torch.tensor(v, device=base.device) for v in VIEWS[view])
            rot = torch.tensor([look_at(eye.tolist(), target.tolist())], device=base.device)
            cam.set_world_poses(eye[None], rot.float(), env_ids=[0], convention="world")
            cam.update(EVERY * base.step_dt, force_recompute=True)
            rgb = tt(cam.data.output["rgb"])[0, ..., :3]
            return Image.fromarray(rgb.clamp(0, 255).to(torch.uint8).cpu().numpy())

        steps = round(args.seconds / base.step_dt)
        for checkpoint, iteration in zip(args.checkpoints, iterations, strict=True):
            runner.load(str(checkpoint.resolve()))
            policy = runner.get_inference_policy(device=base.device)
            name = f"it{iteration:05d}"
            folder = args.out / name
            folder.mkdir(parents=True, exist_ok=True)
            down, broken = [], 0
            # no_grad, not inference_mode: tensors made in inference mode can't be changed by
            # the next checkpoint's reset
            with torch.no_grad():
                base.reset(seed=args.seed)  # the same robots, headings and first commands
                obs = venv.get_observations()
                for k in range(steps):
                    if k % EVERY == 0:
                        z = tt(robot.data.root_pos_w)[:, 2]
                        broken = max(broken, int((~torch.isfinite(z)).sum()))
                        down.append(round(float((z < DOWN).float().mean()), 4))
                        for view in VIEWS:
                            picture(view).save(folder / f"{view}-{k // EVERY:03d}.jpg", quality=90)
                    obs, _, _, _ = venv.step(torch.nan_to_num(policy(obs)))
            info = {
                "iteration": iteration, "checkpoint": str(checkpoint), "level": args.level,
                "robots": args.num_envs, "seed": args.seed, "fps": FPS, "frames": len(down),
                "views": VIEWS, "shadows": not args.no_shadows, "overrides": overrides,
                "share_down": down, "robots_with_broken_physics": broken,
            }  # fmt: skip
            provenance.save_json(args.out / f"{name}.json", info)
            print(f"[clip] {name}: {len(down)} frames; down at the end {down[-1]:.1%}; "
                  f"broken physics in {broken}", flush=True)  # fmt: skip
        env.close()


def label_of(info: dict, k: int) -> str:
    """The training iteration, and how many robots are down in picture `k`."""
    n = info["iteration"]
    when = "Before training" if n == 0 else f"After {n:,} iterations"
    return f"{when}: {round(info['share_down'][k] * info['robots'])} of {info['robots']} down"


def gif(argv: list[str]) -> None:
    from PIL import Image, ImageDraw, ImageFont

    parser = argparse.ArgumentParser(prog="training_clip.py gif")
    parser.add_argument("--frames", type=Path, required=True, help="film's --out folder")
    parser.add_argument("--view", choices=list(VIEWS), default="near")
    parser.add_argument("--clips", nargs="+", required=True, metavar="NAME=SECONDS")
    parser.add_argument("--width", type=int, default=720)
    parser.add_argument("--colors", type=int, default=32)
    parser.add_argument("--crop-top", type=float, default=0.12, help="share cut off: empty sky")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    font = ImageFont.load_default(size=round(args.width / 26))
    pictures = []
    for clip in args.clips:
        name, seconds = clip.split("=")
        info = json.loads((args.frames / f"{name}.json").read_text())
        n = round(float(seconds) * FPS)
        if n > info["frames"]:
            raise ValueError(f"{name} has {info['frames']} frames, {n} asked for")
        for k in range(n):
            img = Image.open(args.frames / name / f"{args.view}-{k:03d}.jpg").convert("RGB")
            img = img.crop((0, round(args.crop_top * img.height), img.width, img.height))
            img = img.resize((args.width, round(args.width * img.height / img.width)))
            ImageDraw.Draw(img).text(
                (args.width * 0.03, args.width * 0.02), label_of(info, k), font=font, fill="white",
                stroke_width=3, stroke_fill="black",
            )  # fmt: skip
            pictures.append(img)
    # one palette for the whole GIF, from pictures spread over it: colours then stay still
    sample = pictures[:: max(1, len(pictures) // 12)]
    sheet = Image.new("RGB", (sample[0].width, sample[0].height * len(sample)))
    for i, img in enumerate(sample):
        sheet.paste(img, (0, i * img.height))
    palette = sheet.quantize(args.colors, method=Image.Quantize.MEDIANCUT)
    flat = [p.quantize(palette=palette, dither=Image.Dither.NONE) for p in pictures]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    flat[0].save(args.out, save_all=True, append_images=flat[1:], duration=round(1000 / FPS),
                 loop=0, optimize=True)  # fmt: skip
    print(f"[clip] {args.out}: {len(flat)} frames, {args.out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    import sys

    commands = {"film": film, "gif": gif}
    if len(sys.argv) < 2 or sys.argv[1] not in commands:
        sys.exit(__doc__)
    commands[sys.argv[1]](sys.argv[2:])
