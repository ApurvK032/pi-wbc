"""Closed-loop evaluation of a VLA in the pick-place task (stage 4 draft, design section 6).

The stage 1 controller keeps the robot balanced (as for the expert); a policy sends the task's
commands. Every `--execute` frames (`--fps`: 25 or 50 per second, D-048) the head camera is
rendered live with each
episode's look (pi_wbc.stage3.appearance: colours, patterns, light, camera mount; the sun's
direction is global per batch, since live physics can't turn the scene as rendering did), and
the policy gets the image, the 43 joint positions and the instruction and returns a chunk of
commands in the export's 35-value layout (pi_wbc.stage3.export); each command is held for two
50 Hz control steps.

Every control step is judged by the shared judge (pi_wbc.stage3.judge, D-052), as the expert's
episodes and the replay check are: a fall or another object moved more than 2 cm ends the
episode; otherwise it ends `settle_s` after the target is first in a bin and out of the hand
(time for the arm to withdraw, pushes included), or at `--max-s`, labelled by its state then.

Policies:
- `replay`: the expert's recorded commands for the same layout, as the dataset holds them
  (frame k: control step 2k), from `--recordings`; it tests this loop, not a model.
- `groot`: a GR00T policy server (GR00T's `gr00t/eval/run_gr00t_server.py`, run in GR00T's own
  environment), over ZeroMQ, `--host`/`--port`.

    uv run python scripts/vla_eval.py --policy replay --recordings logs/dataset/val-v1 \\
        --seeds 40000-40031 --out logs/vla/replay-val.json --viz none
"""

import argparse
from pathlib import Path

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--policy", choices=["replay", "groot"], required=True)
parser.add_argument("--recordings", type=Path, default=None, help="replay: recorded episodes")
parser.add_argument("--fps", type=int, choices=[25, 50], default=25, help="the policy's rate")
parser.add_argument(
    "--replay-rate", type=int, choices=[25, 50], default=25, help="at 25 fps: also each step's"
)
parser.add_argument(
    "--between",
    choices=["hold", "mean"],
    default="hold",
    help="25 Hz policies: the second control step of a frame repeats its command (hold) or "
    "takes the mean of it and the next one (mean)",
)
parser.add_argument("--host", default="localhost")
parser.add_argument("--port", type=int, default=5555)
parser.add_argument("--seeds", required=True, help="layout seeds: a-b (inclusive) or a,b,c")
parser.add_argument("--num-envs", type=int, default=16)
parser.add_argument("--execute", type=int, default=8, help="frames executed per policy call")
parser.add_argument("--max-s", type=float, default=60.0)
parser.add_argument("--render-seed", type=int, default=0)
parser.add_argument("--gif", type=Path, default=None, help="save each episode's head camera here")
parser.add_argument(
    "--hero-gif",
    type=Path,
    default=None,
    help="with --num-envs 1: save each episode as a clip here, a camera across the table beside "
    "the pictures the policy was given, one frame per policy call, played at twice real speed",
)
RUN = "logs/rsl_rl/pi_wbc_g1_student/slurm-5628865-full-range-long-r"
parser.add_argument("--low-level", choices=["ours", "nvidia"], default="ours",
                    help="the controller under the policy's commands (D-046)")  # fmt: skip
parser.add_argument("--nvidia-policy-dir", type=Path, default=Path("third_party/gr00t_wbc/policy"))
parser.add_argument("--run", type=Path, default=Path(RUN), help="controller run folder")
parser.add_argument("--out", type=Path, required=True)
parser.add_argument(
    "--condition",
    default="normal",
    help="a harder condition (pi_wbc.stage3.conditions), e.g. kick-1.0, floor-0.2, delay-40, "
    "mass-3, or several joined by +",
)
parser.add_argument(
    "--dump",
    type=Path,
    default=None,
    help="save every policy call's state and actions (and the first calls' "
    "images) here, one .npz per batch, to compare with the dataset; also every control step's "
    "joint, pelvis, palm and object positions (the step_* arrays), to see how an episode fails",
)
parser.add_argument("--dump-images", type=int, default=3, help="policy calls with images saved")
parser.add_argument(
    "--arm-hold",
    type=float,
    default=0.0,
    help="diagnostic: >0 keeps the arms' last targets when no arm target in a chunk moves "
    "farther than this (rad) from them",
)
parser.add_argument(
    "--vel-scale",
    default="1,1,1",
    help="diagnostic: factors on the policy's velocity command (vx, vy, yaw rate) before the "
    "low level gets it, to test how a controller's response to commands changes the outcome",
)
parser.add_argument(
    "--state-shift",
    type=Path,
    default=None,
    help="diagnostic: a JSON list of 43 offsets (rad, in the state's joint order) added to the "
    "joint readings the policy is given, to test how the posture it reads changes the outcome; "
    "the robot and the dump keep the measured values",
)
parser.add_argument(
    "--policy-seed",
    type=int,
    default=None,
    help="with --policy groot behind scripts/groot_server.py: seed the server's action sampling "
    "at the start of every batch of robots (this number times 100,000 plus the batch's first "
    "layout seed) and record it; two passes over the same layouts take two numbers",
)
parser.add_argument(
    "--snap-velocity",
    action="store_true",
    help="diagnostic: snap the policy's velocity commands to what the scripted expert sends "
    "(pi_wbc.stage3.navigate: zero, or at least 0.15 m/s or rad/s): a component below half that "
    "minimum becomes zero, one between half the minimum and the minimum becomes the minimum",
)
parser.add_argument(
    "--approach-recordings",
    type=Path,
    default=None,
    help="diagnostic, with --policy groot at 50 fps: each layout's recorded episode in this folder "
    "is replayed until its arm starts to rise (its `raise` phase), then the policy takes over at "
    "its next call (up to --execute - 1 steps later), to test the policy from the stance the "
    "recording reached; the recordings must be made through the same --low-level",
)
parser.add_argument(
    "--hand-cue",
    choices=["read", "expert", "left", "right"],
    default=None,
    help="with --policy groot behind scripts/groot_server.py and PIWBC_HAND_READER: name the hand "
    "in the instruction once the reader sees the target --cue-distance ahead or nearer (D-096): "
    "the hand it reads from the picture, the one the expert would use, or always this one",
)
parser.add_argument("--cue-distance", type=float, default=1.25, help="m, by the reader")
add_launcher_args(parser)
args, overrides = parser.parse_known_args()

import collections  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab_newton.renderers import NewtonWarpRendererCfg  # noqa: E402
from isaaclab_rl.rsl_rl import (  # noqa: E402
    RslRlVecEnvWrapper,
    check_rsl_rl_version,
    create_rsl_rl_runner,
    handle_deprecated_rsl_rl_cfg,
)
from isaaclab_tasks.utils import resolve_task_config  # noqa: E402

import pi_wbc.tasks  # noqa: E402, F401
from pi_wbc import provenance  # noqa: E402
from pi_wbc.stage3 import appearance as A  # noqa: E402
from pi_wbc.stage3 import conditions as C  # noqa: E402
from pi_wbc.stage3 import export as E  # noqa: E402
from pi_wbc.stage3 import hand_cue as HC  # noqa: E402
from pi_wbc.stage3 import hand_scenes as H  # noqa: E402
from pi_wbc.stage3 import layout as L  # noqa: E402
from pi_wbc.stage3.judge import Judge, JudgeParams  # noqa: E402
from pi_wbc.stage3.navigate import DEFAULT as NAV  # noqa: E402
from pi_wbc.stats import wilson_interval  # noqa: E402
from pi_wbc.tasks.g1_pick_place import HighLevel  # noqa: E402

TASK = "PiWbc-G1-PickPlace"
FPS = args.fps
FRAME_STEP = 50 // FPS  # control steps per frame (50 Hz control)
CONTROL_DT = 1.0 / 50


def tt(x):
    return x.torch if hasattr(x, "torch") else x


def parse_seeds(text: str) -> list[int]:
    if "-" in text and "," not in text:
        a, b = (int(x) for x in text.split("-"))
        return list(range(a, b + 1))
    return [int(x) for x in text.split(",")]


HERO_EYE, HERO_TARGET = (0.75, -1.15, 1.35), (-0.45, 0.05, 0.9)  # expert_rollout.py's "hero"
HERO_SIZE, HERO_PANEL, HEAD_PANEL = (640, 400), (480, 300), (400, 300)


def hero_camera_cfg():
    """A fixed camera across the table, front right, that sees the robot, the hand and both
    bins (the view of scripts/expert_rollout.py --cam hero), for --hero-gif."""
    import isaaclab.sim as sim_utils
    from isaaclab.sensors import CameraCfg
    from scipy.spatial.transform import Rotation

    f = np.asarray(HERO_TARGET, float) - np.asarray(HERO_EYE, float)
    f /= np.linalg.norm(f)
    left = np.cross([0.0, 0.0, 1.0], f)
    left /= np.linalg.norm(left)
    rot = Rotation.from_matrix(np.stack([f, left, np.cross(f, left)], axis=1)).as_quat()
    return CameraCfg(
        prim_path="{ENV_REGEX_NS}/hero_cam",
        update_period=0.0,
        width=HERO_SIZE[0],
        height=HERO_SIZE[1],
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, clipping_range=(0.05, 30.0)),
        offset=CameraCfg.OffsetCfg(pos=HERO_EYE, rot=tuple(rot), convention="world"),
        renderer_cfg=NewtonWarpRendererCfg(enable_shadows=True),
    )


class ReplayPolicy:
    """The expert's recorded commands, in the dataset's layout. At 25 Hz (as the dataset holds
    them) frame k gives control step 2k's command, held for two control steps; at 50 Hz every
    control step gets its own recorded command (as in scripts/replay_check.py)."""

    def __init__(self, folder: Path, rate: int):
        self.folder = folder
        self.per_step = rate == 50 and FRAME_STEP == 2

    def reset(self, seeds: list[int]) -> None:
        self.actions = []
        for s in seeds:
            d = np.load(self.folder / f"{s}.npz")
            meta = json.loads(str(d["meta"]))
            ep = {k: d[k] for k in ("phase", "joint_pos", "cmd_body", "cmd_arm_hand",
                                     "cmd_velocity")}  # fmt: skip
            even = E.episode_arrays(ep, meta, FRAME_STEP)[1]  # one row per frame
            if self.per_step:  # the same rows for steps 1, 3, 5, ... (the arrays shifted by one)
                odd = E.episode_arrays({k: v[1:] for k, v in ep.items()}, meta)[1]
                full = np.empty((len(even) + len(odd), even.shape[1]), dtype=np.float32)
                full[0::2], full[1::2] = even, odd
                self.actions.append(full)
            else:
                self.actions.append(even)

    def act(self, images, state, texts, frame: int, horizon: int) -> np.ndarray:
        scale = 2 if self.per_step else 1
        out = []
        for a in self.actions:
            idx = np.arange(frame * scale, (frame + horizon) * scale)
            out.append(a[np.minimum(idx, len(a) - 1)])  # past the end: hold the last
        return np.stack(out)


def raise_step(folder: Path, seed: int) -> int:
    """The control step at which a recorded episode's arm starts to rise."""
    d = np.load(folder / f"{seed}.npz")
    rising = d["phase"] == list(json.loads(str(d["meta"]))["phases"]).index("raise")
    if not rising.any():
        raise ValueError(f"the recording of layout {seed} never raises an arm: no hand-over")
    return int(np.argmax(rising))


class GrootPolicy:
    """A GR00T policy server (GR00T's run_gr00t_server.py): its ZeroMQ + msgpack protocol."""

    per_step = False

    def __init__(self, host: str, port: int):
        import zmq

        self.zmq = zmq
        self.socket = zmq.Context().socket(zmq.REQ)
        self.socket.connect(f"tcp://{host}:{port}")

    @staticmethod
    def _encode(obj):
        if isinstance(obj, np.ndarray):
            buf = io.BytesIO()
            np.save(buf, obj, allow_pickle=False)
            return {"__ndarray_class__": True, "as_npy": buf.getvalue()}
        return obj

    @staticmethod
    def _decode(obj):
        if isinstance(obj, dict) and "__ndarray_class__" in obj:
            return np.load(io.BytesIO(obj["as_npy"]), allow_pickle=False)
        return obj

    def _call(self, endpoint: str, data=None):
        import msgpack

        request = {"endpoint": endpoint}
        if data is not None:
            request["data"] = data
        self.socket.send(msgpack.packb(request, default=self._encode))
        reply = self.socket.recv()
        if reply == b"ERROR":
            raise RuntimeError("GR00T server error")
        out = msgpack.unpackb(reply, object_hook=self._decode)
        if isinstance(out, dict) and "error" in out:
            raise RuntimeError(f"GR00T server error: {out['error']}")
        return out

    def reset(self, seeds: list[int]) -> None:
        self._call("reset", {"options": None})

    def seed(self, seed: int) -> None:
        """Seed the server's sampling (scripts/groot_server.py's extra endpoint)."""
        if self._call("seed", {"seed": seed}).get("seed") != seed:
            raise RuntimeError("the policy server did not take the seed")

    def hand(self, images, targets: list[str]) -> dict:
        """Which hand, and how far ahead the target is (groot_server.py's reader, D-096)."""
        return self._call("hand", {"images": images, "targets": targets})

    def act(self, images, state, texts, frame: int, horizon: int) -> np.ndarray:
        m = E.modality()
        obs = {
            "video": {"ego_view": images[:, None]},
            "state": {k: state[:, None, s["start"]:s["end"]].astype(np.float32)
                      for k, s in m["state"].items()},
            "language": {"annotation.human.task_description": [[t] for t in texts]},
        }  # fmt: skip
        action, _ = self._call("get_action", {"observation": obs, "options": None})
        parts = [np.asarray(action[k], dtype=np.float32) for k in E.ACTION_GROUPS]
        chunk = np.concatenate(parts, axis=-1)  # (n, model horizon, 35)
        if chunk.shape[1] < horizon:
            raise ValueError(f"the model returns {chunk.shape[1]} steps, {horizon} are executed")
        return chunk[:, :horizon]


def main() -> None:
    seeds_all = parse_seeds(args.seeds)
    env_cfg, agent_cfg = resolve_task_config(
        TASK, "rsl_rl_cfg_entry_point", overrides=[*overrides, "physics=newton_mjwarp"]
    )
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    n = min(args.num_envs, len(seeds_all))
    env_cfg.scene.num_envs = n
    condition = C.parse(args.condition)
    C.set_config(env_cfg, condition)
    A.add_look_assets(env_cfg.scene)
    # rendered only when asked (the scene updates sensors lazily); a long update period would
    # leave every environment "up to date" and force_recompute would then render nothing
    env_cfg.scene.head_cam = A.head_camera_cfg(NewtonWarpRendererCfg(enable_shadows=True))
    if args.hero_gif is not None:
        if n != 1:
            raise ValueError("--hero-gif records one robot at a time: use --num-envs 1")
        env_cfg.scene.hero_cam = hero_camera_cfg()
    policy = (ReplayPolicy(args.recordings, args.replay_rate) if args.policy == "replay"
              else GrootPolicy(args.host, args.port))  # fmt: skip
    if args.policy_seed is not None and args.policy != "groot":
        raise ValueError("--policy-seed goes with --policy groot")
    if args.hand_cue is not None and args.policy != "groot":
        raise ValueError("--hand-cue goes with --policy groot")
    approach = None
    if args.approach_recordings is not None:
        if args.policy != "groot" or FPS != 50:
            raise ValueError("--approach-recordings goes with --policy groot and --fps 50")
        approach = ReplayPolicy(args.approach_recordings, 50)
    results, gif_frames, hero_frames = [], {}, {}
    with launch_simulation(env_cfg, args):
        env = gym.make(TASK, cfg=env_cfg)
        venv = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = create_rsl_rl_runner(venv, agent_cfg)
        runner.load(str((args.run / "model_2999.pt").resolve()))
        controller = runner.get_inference_policy(device=venv.unwrapped.device)
        base = venv.unwrapped
        dev = base.device
        hl = HighLevel(env)
        applied = C.Applied(base, condition)
        nv = None
        if args.low_level == "nvidia":
            from pi_wbc.stage3.nvidia_wbc import NvidiaLowLevel

            nv = NvidiaLowLevel(env, args.nvidia_policy_dir)
        robot, cam = base.scene["robot"], base.scene["head_cam"]
        objects = [base.scene[f"obj_{name}"] for name in L.OBJECT_NAMES]
        torso = robot.body_names.index("torso_link")
        joint_ids = [robot.joint_names.index(j) for j in E.STATE_NAMES]
        arm_hand_cols = [hl.arm_hand_names.index(j) for g in ("left_arm", "right_arm",
                         "left_hand", "right_hand") for j in E.ACTION_GROUPS[g]]  # fmt: skip
        looks_out = A.LookRenderer(cam, n)
        looks_out.install_textures()
        hero = hero_out = None
        if args.hero_gif is not None:  # the same floor, table and walls as the head camera sees
            hero = base.scene["hero_cam"]
            hero_out = A.LookRenderer(hero, n)
            hero_out.install_textures()
        origins = base.scene.env_origins
        unit = torch.tensor([0.0, 0.0, 0.0, 1.0], device=dev)
        max_frames = round(args.max_s * FPS)
        vel_scale = [float(x) for x in args.vel_scale.split(",")]
        if len(vel_scale) != 3:
            raise ValueError("--vel-scale takes three factors: vx,vy,yaw rate")
        vel_scale_t = torch.tensor(vel_scale, device=dev)
        snap_min = torch.tensor([NAV.min_speed, NAV.min_speed, NAV.min_turn], device=dev)
        state_shift = None
        if args.state_shift is not None:
            state_shift = np.asarray(json.loads(args.state_shift.read_text()), dtype=np.float32)
            if state_shift.shape != (len(joint_ids),):
                raise ValueError(f"--state-shift takes {len(joint_ids)} offsets")
        judge_params = JudgeParams(max_s=args.max_s)
        palm_ids = [robot.body_names.index(f"{s}_hand_palm_link") for s in ("left", "right")]

        def scene_state():
            o = origins[:, None]
            every = (torch.stack([tt(x.data.root_pos_w) for x in objects], dim=1) - o).cpu().numpy()
            palms = (tt(robot.data.body_link_pos_w)[:, palm_ids] - o).cpu().numpy()
            z = (tt(robot.data.root_pos_w)[:, 2] - origins[:, 2]).cpu().numpy()
            up = (-tt(robot.data.projected_gravity_b)[:, 2]).cpu().numpy()
            return z, up, every, palms

        t0 = time.perf_counter()
        for start in range(0, len(seeds_all), n):
            seeds = seeds_all[start : start + n]
            m = len(seeds)
            seeds_p = seeds + [seeds[0]] * (n - m)
            lays = [C.sample(s, condition) for s in seeds_p]
            base.pick_place_layouts = lays
            base.reset()
            applied.reset(seeds_p)
            hl.reset(list(range(n)))
            if nv is not None:
                nv.reset()
            policy.reset(seeds_p)
            if args.policy_seed is not None:
                policy.seed(args.policy_seed * 100_000 + seeds[0])
            if approach is not None:
                approach.reset(seeds_p)
                handover = np.array([raise_step(args.approach_recordings, s) for s in seeds_p])
            looks = [A.sample_look(s, args.render_seed) for s in seeds_p]
            looks_out.set_looks(looks)
            if hero_out is not None:
                hero_out.set_looks(looks)
            # the sun: the renderer turned each scene by its scene_yaw under one sun from -x
            # (D-043), so seen from the unturned scene the light comes from -x turned by
            # -scene_yaw. Newton has one sun: each episode's camera is rendered with its own.
            suns = []
            for x in looks[:m]:
                e = math.radians(A.SUN_ELEVATIONS_DEG[x.sun_elevation])
                az = -x.scene_yaw
                suns.append(np.array([[math.cos(e) * math.cos(az), math.cos(e) * math.sin(az),
                                       -math.sin(e)]], dtype=np.float32))  # fmt: skip

            def place(asset, xyz):
                pose = torch.cat([torch.as_tensor(xyz, device=dev, dtype=torch.float32),
                                  unit.repeat(n, 1)], dim=-1)  # fmt: skip
                pose[:, :3] += origins
                asset.write_root_pose_to_sim_index(root_pose=pose)

            place(base.scene["look_floor"],
                  [(*A.FLOOR_CENTER, A.FLOOR_TOP - A.FLOOR_SIZE[2] / 2)] * n)  # fmt: skip
            for wall in ("wall_back", "wall_left", "wall_right"):
                place(base.scene[f"look_{wall}"], [A.wall_poses(x)[wall] for x in looks])
            shift = torch.tensor([x.cam_shift for x in looks], device=dev)
            tilt = torch.tensor([x.cam_tilt for x in looks], device=dev)
            gain = torch.tensor([x.gain for x in looks], device=dev)
            tint = torch.tensor([x.tint for x in looks], device=dev)
            texts = [lay.instruction for lay in lays]
            cues, told_at = None, {}
            if args.hand_cue is not None:
                hands = [H.hand_of(lay) for lay in lays]
                cues = HC.Cues(args.hand_cue, texts, hands, args.cue_distance)
            obs = venv.get_observations()
            judge = Judge(lays, scene_state()[2], judge_params)
            chunk = None
            t = 0.0
            calls, call_s = 0, 0.0
            held_calls = 0
            dump = collections.defaultdict(list)
            with torch.no_grad():
                for k in range(max_frames):
                    if k % args.execute == 0:  # render, ask the policy
                        root = tt(robot.data.body_pos_w)
                        quat_t = tt(robot.data.body_quat_w)[:, torso]
                        pos, quat = A.camera_poses(root[:, torso], quat_t, shift, tilt)
                        cam.set_world_poses(pos, quat, convention="world")
                        views = []
                        for i, sun in enumerate(suns):  # one render per episode's sun
                            looks_out.ctx.lights_orientation.assign(sun)
                            cam.update(1.0 / FPS, force_recompute=True)
                            views.append(tt(cam.data.output["rgb"])[i, ..., :3].clone())
                        views += [views[0]] * (n - m)
                        rgb = A.apply_light(torch.stack(views), gain, tint)
                        images = rgb.cpu().numpy()
                        state = tt(robot.data.joint_pos)[:, joint_ids].cpu().numpy()
                        tc = time.perf_counter()
                        seen = state if state_shift is None else state + state_shift
                        asked = [] if cues is None else cues.waiting()
                        if asked:  # the robots that have not been told a hand yet
                            answer = policy.hand(images[asked], [cues.targets[i] for i in asked])
                            for i in cues.take(k, asked, answer):  # where it was told, to compare
                                told_at[i] = (
                                    (tt(robot.data.root_pos_w)[i] - origins[i]).cpu().tolist(),
                                    tt(robot.data.root_quat_w)[i].cpu().tolist(),
                                )
                            texts = cues.texts
                        chunk = policy.act(images, seen, texts, k, args.execute + 1)
                        call_s += time.perf_counter() - tc
                        calls += 1
                        if approach is not None and (k < handover).any():
                            # the recording's commands until its arm starts to rise
                            chunk = np.array(chunk)
                            early = k < handover
                            recorded = approach.act(images, seen, texts, k, args.execute + 1)
                            chunk[early] = recorded[early]
                        if args.dump is not None:
                            dump["frame"].append(k)
                            dump["state"].append(state[:m])
                            dump["chunk"].append(np.asarray(chunk[:m]))
                            dump["pelvis"].append(
                                tt(robot.data.root_pos_w)[:m].cpu().numpy()
                                - origins[:m].cpu().numpy()
                            )
                            dump["pelvis_quat"].append(
                                tt(robot.data.root_quat_w)[:m].cpu().numpy().copy()
                            )
                            if len(dump["images"]) < args.dump_images:
                                dump["images"].append(images[:m])
                        if args.arm_hold > 0:  # keep the arms still unless asked to move
                            chunk = np.array(chunk)
                            held = hl.arm_hand[:, arm_hand_cols[:14]].cpu().numpy()
                            move = np.abs(chunk[:, :, :14] - held[:, None]).max(axis=(1, 2))
                            still = move < args.arm_hold
                            chunk[still, :, :14] = held[still, None]
                            held_calls += int(still[:m].sum())
                        if args.gif is not None:
                            for i in range(m):
                                if not judge.done[i]:
                                    gif_frames.setdefault(seeds[i], []).append(images[i, ::2, ::2])
                        if hero is not None:  # one robot: its sun, and its light on the image
                            hero_out.ctx.lights_orientation.assign(suns[0])
                            hero.update(1.0 / FPS, force_recompute=True)
                            view = tt(hero.data.output["rgb"])[:1, ..., :3]
                            view = A.apply_light(view, gain, tint)[0].cpu().numpy()
                            hero_frames.setdefault(seeds[0], []).append((view, images[0]))
                    for sub in range(FRAME_STEP):
                        i = k % args.execute
                        if policy.per_step:
                            a = chunk[:, i * FRAME_STEP + sub]
                        elif sub == 1 and args.between == "mean":  # halfway to the next command
                            a = 0.5 * (chunk[:, i] + chunk[:, i + 1])
                        else:
                            a = chunk[:, i]
                        a = torch.as_tensor(a, device=dev)
                        hl.arm_hand[:, arm_hand_cols] = a[:, :28]
                        hl.body_goal[:] = torch.cat([a[:, 31:32], a[:, 28:31]], dim=1)
                        velocity = a[:, 32:35] * vel_scale_t
                        if args.snap_velocity:  # zero, or at least the expert's minimum
                            size = velocity.abs()
                            velocity = torch.where(
                                size < snap_min / 2,
                                torch.zeros_like(velocity),
                                torch.sign(velocity) * torch.maximum(size, snap_min),
                            )
                        hl.velocity[:] = velocity
                        hl.apply()
                        applied.before_step(k * FRAME_STEP + sub)
                        obs, _, _, _ = venv.step(controller(obs) if nv is None else nv.act())
                        t += CONTROL_DT
                        scene = scene_state()
                        judge.step(t, *scene)  # every control step
                        if args.dump is not None:
                            dump["step_joints"].append(
                                tt(robot.data.joint_pos)[:m, joint_ids].cpu().numpy()
                            )
                            dump["step_pelvis"].append(
                                (tt(robot.data.root_pos_w)[:m] - origins[:m]).cpu().numpy()
                            )
                            dump["step_pelvis_quat"].append(
                                tt(robot.data.root_quat_w)[:m].cpu().numpy().copy()
                            )
                            dump["step_objects"].append(scene[2][:m])
                            dump["step_palms"].append(scene[3][:m])
                    if judge.done[:m].all():
                        break
            judge.finish(t, "time limit")
            if args.dump is not None:
                args.dump.mkdir(parents=True, exist_ok=True)
                arrays = {k: np.stack(v) for k, v in dump.items() if v}
                np.savez_compressed(args.dump / f"batch-{seeds[0]}.npz", seeds=np.array(seeds),
                                    execute=args.execute, objects=np.array(L.OBJECT_NAMES),
                                    **arrays)  # fmt: skip
            for i in range(m):
                r = judge.result(i)
                row = {"seed": seeds[i], "instruction": texts[i], **r}
                if cues is not None:
                    c = cues.given[i]
                    row["cue"] = None if c is None else {
                        **vars(c), "expert": cues.expert[i], "pelvis": told_at[i][0],
                        "pelvis_quat": told_at[i][1],
                    }  # fmt: skip
                results.append(row)
                print(f"[vla] seed {seeds[i]}: {r['label']:13s} at {r['time_s']:5.1f} s "
                      f"({r['ended_by']}) '{texts[i]}'", flush=True)  # fmt: skip
            if args.arm_hold > 0:
                print(f"[vla] arms held in {held_calls} of {calls * m} episode calls", flush=True)
            print(f"[vla] batch: {calls} policy calls, {1000 * call_s / max(calls, 1):.0f} ms each",
                  flush=True)  # fmt: skip
        wall = time.perf_counter() - t0
        ok = sum(r["label"] == "success" for r in results)
        lo, hi = wilson_interval(ok, len(results))
        labels = dict(collections.Counter(r["label"] for r in results))
        print(f"[vla] success {ok}/{len(results)} ({lo:.0%}-{hi:.0%}); {labels}; {wall:.0f} s")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        provenance.save_json(args.out, {
            "policy": args.policy, "recordings": str(args.recordings),
            "fps": FPS, "replay_rate": args.replay_rate if args.policy == "replay" else None,
            "between": args.between,
            "server": None if args.policy == "replay" else f"{args.host}:{args.port}",
            "controller_run": str(args.run), "low_level": args.low_level,
            "condition": {"name": args.condition, **vars(condition)},
            "execute_frames": args.execute, "arm_hold": args.arm_hold, "vel_scale": vel_scale,
            "state_shift": None if state_shift is None else state_shift.tolist(),
            "approach_recordings": None if approach is None else str(args.approach_recordings),
            "num_envs": n,
            "snap_velocity": args.snap_velocity,
            "policy_seed": args.policy_seed,
            "hand_cue": args.hand_cue,
            "cue_distance": args.cue_distance if args.hand_cue else None,
            "max_s": args.max_s, "judge": judge_params.__dict__,
            "render_seed": args.render_seed, "episodes": len(results), "success": ok,
            "success_ci95": [lo, hi], "labels": labels, "results": results,
        })  # fmt: skip
        if args.gif is not None:
            from PIL import Image

            args.gif.mkdir(parents=True, exist_ok=True)
            for s, frames in gif_frames.items():
                imgs = [Image.fromarray(f) for f in frames]
                imgs[0].save(args.gif / f"{s}.gif", save_all=True, append_images=imgs[1:],
                             duration=1000 // FPS * args.execute, loop=0)  # fmt: skip
        if args.hero_gif is not None:
            from PIL import Image

            args.hero_gif.mkdir(parents=True, exist_ok=True)
            for s, frames in hero_frames.items():
                imgs = []
                for view, head in frames:  # the camera across the table | what the policy got
                    both = Image.new("RGB", (HERO_PANEL[0] + HEAD_PANEL[0], HERO_PANEL[1]))
                    both.paste(Image.fromarray(view).resize(HERO_PANEL, Image.LANCZOS), (0, 0))
                    both.paste(Image.fromarray(head).resize(HEAD_PANEL, Image.LANCZOS),
                               (HERO_PANEL[0], 0))  # fmt: skip
                    imgs.append(both)
                # one palette for the whole clip and no dithering: half the file of PIL's default
                picks = imgs[:: max(1, len(imgs) // 8)][:8]
                sheet = Image.new("RGB", (both.width, both.height * len(picks)))
                for j, x in enumerate(picks):
                    sheet.paste(x, (0, both.height * j))
                palette = sheet.quantize(256, Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
                imgs = [x.quantize(palette=palette, dither=Image.Dither.NONE) for x in imgs]
                imgs[0].save(args.hero_gif / f"{s}.gif", save_all=True, append_images=imgs[1:],
                             duration=1000 // FPS * args.execute // 2, loop=0)  # fmt: skip
        env.close()


if __name__ == "__main__":
    main()
