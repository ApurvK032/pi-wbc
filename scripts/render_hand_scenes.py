"""Render the still scenes of the camera test from the head camera (D-094).

The same render-only copy of the pick-place scene, renderer and looks as render_episodes.py, but
one picture per scene instead of a video. The scenes come from scripts/hand_gate.py. Pictures go
into one zip per file of scenes (JPEG, quality 95, full colour), to keep the number of files low.

Two checks, whose failure stops the script, since every later number rests on them:
- the simulator's camera stands where `hand_scenes.camera` says (within 5 mm and 0.5 degrees);
- what changes between the two pictures of a pair is where the moved object was and is now: the
  middle of the changed pixels' distances to those places is under 40 pixels, from 1 m or further.

    python scripts/render_hand_scenes.py --scenes logs/hand_gate/scenes/pairs.json.gz \\
        --out logs/hand_gate/pictures/pairs.zip --viz none
"""

import argparse
from pathlib import Path

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--scenes", type=Path, required=True)
parser.add_argument("--num-envs", type=int, default=64)
parser.add_argument("--limit", type=int, default=None, help="render only the first N scenes")
parser.add_argument("--sheet", type=Path, default=None, help="save a contact sheet of six pairs")
parser.add_argument("--out", type=Path, required=True, help="the zip to write")
add_launcher_args(parser)
args, overrides = parser.parse_known_args()

import io  # noqa: E402
import time  # noqa: E402
import zipfile  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab.utils import instantiate  # noqa: E402
from isaaclab_newton.renderers import NewtonWarpRendererCfg  # noqa: E402
from isaaclab_tasks.utils import resolve_task_config  # noqa: E402
from PIL import Image  # noqa: E402

import pi_wbc.tasks  # noqa: E402, F401
from pi_wbc import provenance  # noqa: E402
from pi_wbc.stage3 import appearance as A  # noqa: E402
from pi_wbc.stage3 import hand_scenes as H  # noqa: E402
from pi_wbc.stage3 import layout as L  # noqa: E402
from pi_wbc.tasks.g1_pick_place import BIN_PARTS, PARK  # noqa: E402

TASK = "PiWbc-G1-PickPlace"


def tt(x):
    return x.torch if hasattr(x, "torch") else x


def jpeg(picture: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(picture).save(buf, "JPEG", quality=95, subsampling=0)
    return buf.getvalue()


def camera_error(pos, quat, want_pos, want_quat) -> tuple[float, float]:
    """Distance (mm) and angle (degrees) between two camera poses."""
    dot = min(1.0, abs(float(np.dot(quat / np.linalg.norm(quat), want_quat))))
    return 1000 * float(np.linalg.norm(pos - want_pos)), float(np.degrees(2 * np.arccos(dot)))


def main() -> None:
    scenes = provenance.load_json(args.scenes)["scenes"][: args.limit]
    postures = H.load_postures()
    looks = {s: A.sample_look(s) for s in {x["seed"] for x in scenes}}
    batches = []  # one sun height at a time; the members of a pair stay next to each other
    for e in range(len(A.SUN_ELEVATIONS_DEG)):
        group = [x for x in scenes if looks[x["seed"]].sun_elevation == e]
        batches += [(e, group[i : i + args.num_envs]) for i in range(0, len(group), args.num_envs)]
    n = max(len(b) for _, b in batches)

    env_cfg, _ = resolve_task_config(
        TASK, "rsl_rl_cfg_entry_point", overrides=[*overrides, "physics=newton_mjwarp"]
    )
    env_cfg.scene.num_envs = n
    A.add_look_assets(env_cfg.scene)
    env_cfg.scene.head_cam = A.head_camera_cfg(NewtonWarpRendererCfg(enable_shadows=True))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    unfinished = args.out.with_suffix(".unfinished")
    errors, pairs, waiting, sheet, done = [], [], {}, [], 0
    with launch_simulation(env_cfg, args):
        sim = sim_utils.SimulationContext(env_cfg.sim)
        world = instantiate(env_cfg.scene)
        sim.reset()
        dev = sim.device
        robot, cam = world["robot"], world["head_cam"]
        torso = robot.body_names.index("torso_link")
        origins = world.env_origins
        looks_out = A.LookRenderer(cam, n)
        looks_out.install_textures()
        joint_ids = torch.tensor(
            [robot.joint_names.index(str(j)) for j in postures["joint_names"]], device=dev
        )
        upright = torch.tensor([0.0, 0.0, 0.0, 1.0], device=dev).repeat(n, 1)
        zeros6 = torch.zeros(n, 6, device=dev)
        t_start = time.perf_counter()
        with (
            zipfile.ZipFile(unfinished, "w", zipfile.ZIP_STORED) as zipped,
            ThreadPoolExecutor(8) as pool,
        ):
            for elevation, batch in batches:
                m = len(batch)
                full = batch + [batch[0]] * (n - m)  # unused environments repeat the first
                lk = [looks[x["seed"]] for x in full]
                lays = [H.to_layout(x) for x in full]
                looks_out.set_looks(lk)
                looks_out.set_sun(A.SUN_ELEVATIONS_DEG[elevation])
                yaw = torch.tensor([x.scene_yaw for x in lk], device=dev)

                def place(asset, xyz, quat=upright, yaw=yaw):
                    xyz = torch.as_tensor(np.asarray(xyz), device=dev, dtype=torch.float32)
                    pose = A.turn_poses(torch.cat([xyz, quat], dim=-1), yaw)
                    pose[:, :3] += origins
                    asset.write_root_pose_to_sim_index(root_pose=pose)

                table = (L.TABLE_CENTER[0], L.TABLE_CENTER[1], L.TABLE_TOP / 2)
                place(world["table"], [table] * n)
                floor = (*A.FLOOR_CENTER, A.FLOOR_TOP - A.FLOOR_SIZE[2] / 2)
                place(world["look_floor"], [floor] * n)
                for wall in ("wall_back", "wall_left", "wall_right"):
                    place(world[f"look_{wall}"], [A.wall_poses(x)[wall] for x in lk])
                for name in L.BIN_NAMES:
                    centre = np.array([(*lay.bin_xy(name), L.TABLE_TOP) for lay in lays])
                    for part, (_, offset) in BIN_PARTS.items():
                        place(world[f"{name}_{part}"], centre + np.array(offset))
                for k, name in enumerate(L.OBJECT_NAMES):  # two are parked, as in the episodes
                    parked = (PARK[0], PARK[1] + 0.3 * k, L.OBJECTS[name]["height"] / 2)
                    place(world[f"obj_{name}"],
                          [lay.object_pos(name) if name in lay.objects else parked
                           for lay in lays])  # fmt: skip
                poses = [H.Pose(**x["pose"]) for x in full]
                body = postures["pelvis"][[p.posture for p in poses]]
                quat = np.stack([H.quat_mul(H.yaw_quat(p.yaw), b[1:])
                                 for p, b in zip(poses, body, strict=True)])  # fmt: skip
                xyz = [(p.x, p.y, b[0]) for p, b in zip(poses, body, strict=True)]
                place(robot, xyz, torch.as_tensor(quat, device=dev, dtype=torch.float32))
                robot.write_root_velocity_to_sim_index(root_velocity=zeros6)
                q = torch.zeros(n, robot.num_joints, device=dev)
                q[:, joint_ids] = torch.as_tensor(
                    postures["joints"][[p.posture for p in poses]], device=dev
                )
                robot.write_joint_position_to_sim_index(position=q)
                robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q))
                sim.forward()
                robot.update(0.0)
                pos, rot = A.camera_poses(
                    tt(robot.data.body_pos_w)[:, torso], tt(robot.data.body_quat_w)[:, torso],
                    torch.tensor([x.cam_shift for x in lk], device=dev),
                    torch.tensor([x.cam_tilt for x in lk], device=dev),
                )  # fmt: skip
                cam.set_world_poses(pos, rot, convention="world")
                cam.update(1.0 / 50, force_recompute=True)
                rgb = A.apply_light(
                    tt(cam.data.output["rgb"])[..., :3],
                    torch.tensor([x.gain for x in lk], device=dev),
                    torch.tensor([x.tint for x in lk], device=dev),
                )
                rgb = rgb.cpu().numpy()
                back = A.turn_poses(torch.cat([pos - origins, rot], dim=-1), -yaw).cpu().numpy()
                for i, x in enumerate(batch):
                    errors.append(camera_error(back[i, :3], back[i, 3:],
                                               *H.camera(poses[i], postures, lk[i])))  # fmt: skip
                    base = x["name"][:-1]
                    if x["group"] not in H.PAIRED:
                        continue
                    if base not in waiting:
                        waiting[base] = (x, rgb[i].copy())
                        continue
                    first, picture = waiting.pop(base)
                    k = x["objects"].index(x["moved"])
                    gap = np.abs(rgb[i].astype(int) - picture.astype(int)).max(axis=-1) > 25
                    v, u = np.nonzero(gap)
                    near = [np.hypot(u - p[0], v - p[1]) for p in (first["uv"][k], x["uv"][k])]
                    pairs.append({
                        "pair": base, "distance": x["distance"], "changed_px": int(gap.sum()),
                        "off_px": float(np.median(np.minimum(*near))) if len(u) else None,
                    })  # fmt: skip
                    if args.sheet is not None and len(sheet) < 12:
                        sheet += [picture, rgb[i].copy()]
                names = [f"{x['name']}.jpg" for x in batch]
                for name, data in zip(names, pool.map(jpeg, rgb[:m]), strict=True):
                    zipped.writestr(name, data)
                done += m
            elapsed = time.perf_counter() - t_start
        mm, deg = np.array(errors).T
        far = [p["off_px"] for p in pairs if p["distance"] >= 1.0 and p["off_px"] is not None]
        off = float(np.median(far)) if far else None
        print(f"[pictures] {done} in {elapsed / 60:.1f} min; the camera is at most "
              f"{mm.max():.1f} mm and {deg.max():.2f} degrees from where it should be")  # fmt: skip
        if pairs:
            share = np.mean([p["changed_px"] >= 100 for p in pairs])
            print(f"[pictures] {len(pairs)} pairs: the moved object changes 100 pixels or more in "
                  f"{share:.1%}; the change is {off} pixels (median) from its places")  # fmt: skip
        if args.sheet is not None and sheet:
            w, h = A.HEAD_CAM_SIZE
            img = Image.new("RGB", (4 * w // 2, 3 * h // 2))
            for j, f in enumerate(sheet):
                img.paste(Image.fromarray(f).resize((w // 2, h // 2)),
                          ((j % 4) * w // 2, (j // 4) * h // 2))  # fmt: skip
            args.sheet.parent.mkdir(parents=True, exist_ok=True)
            img.save(args.sheet)
        if mm.max() > 5 or deg.max() > 0.5 or (off is not None and off > 40) or waiting:
            raise SystemExit("STOPPED: the pictures do not show the scenes that were asked for")
        unfinished.rename(args.out)
        provenance.save_json(args.out.with_suffix(".json"), {
            "scenes": str(args.scenes), "pictures": done, "jpeg_quality": 95,
            "camera_error_mm": float(mm.max()), "camera_error_deg": float(deg.max()),
            "change_off_px": off, "elapsed_s": round(elapsed, 1), "pairs": pairs,
        })  # fmt: skip


if __name__ == "__main__":
    main()
