"""Check in a running simulation that part D's harder conditions really apply (D-071).

    python scripts/check_conditions.py --condition normal --out <a.json> --viz none
    python scripts/check_conditions.py --condition kick-1.0+floor-0.1+delay-60+mass-3 \\
        --baseline <a.json> --out <b.json> --viz none

Builds the pick-and-place task and reads each part where the simulation holds it: the objects'
masses; the friction of the feet, of the rest of the robot and of the ground; the physics step at
which new leg targets apply; the pelvis's velocity before and after a kick, and once more after a
control step. With `--baseline` (the normal condition's file) the feet must also slide clearly
further than there after a shove. Exits with status 1 if anything is off.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--condition", required=True)
parser.add_argument("--baseline", type=Path, default=None)
parser.add_argument("--num-envs", type=int, default=64)
parser.add_argument("--out", type=Path, required=True)
add_launcher_args(parser)
args, overrides = parser.parse_known_args()

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab_tasks.utils import resolve_task_config  # noqa: E402

import pi_wbc.tasks  # noqa: E402, F401
from pi_wbc import provenance  # noqa: E402
from pi_wbc.stage3 import conditions as C  # noqa: E402
from pi_wbc.stage3 import layout as L  # noqa: E402

TASK = "PiWbc-G1-PickPlace"
SEEDS = [50_000 + i for i in range(args.num_envs)]


def tt(x):
    return x.torch if hasattr(x, "torch") else x


def span(x) -> list[float]:
    return [round(float(x.min()), 4), round(float(x.max()), 4)]


def masses(base, cond) -> tuple[dict, bool]:
    """Every object on a table: its mass in the simulation over the layout's own."""
    ratio = []
    for i, seed in enumerate(SEEDS):
        lay = L.sample(seed)
        for name, kg in zip(lay.objects, lay.object_mass, strict=True):
            ratio.append(float(tt(base.scene[f"obj_{name}"].data.body_mass)[i].sum()) / kg)
    r = np.array(ratio)
    return {"mass_over_layout": span(r)}, bool(np.allclose(r, cond.mass, rtol=1e-3))


def friction(base, applied, cond) -> tuple[dict, bool]:
    from pi_wbc.tasks.g1_robust import NOMINAL_FRICTION

    shapes, cols = applied.foot_shapes()
    view = shapes["view"]
    rest = [k for k in range(view.shape[1]) if k not in cols]
    want = NOMINAL_FRICTION if cond.floor is None else cond.floor
    ground = float(base.cfg.scene.terrain.physics_material.static_friction)
    feet, others = view[:, cols], view[:, rest]
    ok = torch.allclose(feet, torch.full_like(feet, want))
    ok = ok and torch.allclose(others, torch.full_like(others, NOMINAL_FRICTION)) and ground < want
    return {"feet": span(feet), "rest_of_robot": span(others), "ground_setting": ground}, bool(ok)


def delay(base, cond) -> tuple[dict, bool]:
    """How long after the action jumps from zero to one the leg targets jump."""
    term = base.action_manager.get_term("joint_pos")
    robot, seen = base.scene["robot"], []
    zero = torch.zeros(base.num_envs, base.action_manager.total_action_dim, device=base.device)
    original = term.apply_actions

    def recording():
        original()
        seen.append(tt(robot.data.joint_pos_target)[:, term._joint_ids].clone())

    actions = cond.delay_steps // base.cfg.decimation + 2
    for _ in range(actions):
        base.step(zero)
    old = term._processed_actions.clone()
    term.apply_actions = recording
    for _ in range(actions):
        base.step(torch.ones_like(zero))
    term.apply_actions = original
    new, calls = term._processed_actions, len(seen) // actions
    # nearer to the new targets than to the old: the crouch part of both may still be moving
    hits = [k for k, t in enumerate(seen) if (t - new).abs().mean() < (t - old).abs().mean()]
    late = hits[0] * base.cfg.decimation / calls if hits else None
    want = cond.delay_steps
    if calls == 1:  # the physics takes all its steps in one call: whole control steps only
        want = -(-want // base.cfg.decimation) * base.cfg.decimation
    return {"physics_steps_late": late, "calls_per_action": calls}, late == want


def kick(base, applied, cond) -> tuple[dict, bool]:
    robot = base.scene["robot"]
    zero = torch.zeros(base.num_envs, base.action_manager.total_action_dim, device=base.device)
    for _ in range(5):
        base.step(zero)
    before = tt(robot.data.root_vel_w)[:, :2].clone()
    applied.before_step(applied.kick_steps - 1)  # not a kick's step: nothing may happen
    still = torch.allclose(tt(robot.data.root_vel_w)[:, :2], before)
    applied.before_step(applied.kick_steps)
    jump = (tt(robot.data.root_vel_w)[:, :2] - before).cpu().numpy()
    want = np.stack([C.kick_of(s, 1, cond.kick) for s in SEEDS])
    ok = still and bool(np.allclose(jump, want, atol=1e-4))
    base.step(zero)
    after = (tt(robot.data.root_vel_w)[:, :2] - before).cpu().numpy()
    out = {"jump_mps": span(np.linalg.norm(jump, axis=1))}
    if cond.kick:  # the part of the kick still there one control step later
        kept = (after * want).sum(axis=1) / cond.kick**2
        out["kept_after_20_ms"] = round(float(np.median(kept)), 3)
        ok = ok and out["kept_after_20_ms"] > 0.3
    return out, ok


def slide(base) -> float:
    """Mean foot travel (cm) in the 0.1 s after a 1 m/s sideways shove (stage 1's slide test)."""
    robot = base.scene["robot"]
    zero = torch.zeros(base.num_envs, base.action_manager.total_action_dim, device=base.device)
    for _ in range(round(0.4 / base.step_dt)):
        base.step(zero)
    feet = [i for i, n in enumerate(robot.body_names) if n.endswith(C.FOOT)]
    start = tt(robot.data.body_pos_w)[:, feet, :2].clone()
    vel = tt(robot.data.root_vel_w).clone()
    vel[:, 1] = 1.0
    robot.write_root_velocity_to_sim_index(
        root_velocity=vel, env_ids=torch.arange(base.num_envs, device=base.device)
    )
    for _ in range(round(0.1 / base.step_dt)):
        base.step(zero)
    travel = (tt(robot.data.body_pos_w)[:, feet, :2] - start).norm(dim=-1)
    return round(100 * float(travel.mean()), 2)


def main() -> None:
    cond = C.parse(args.condition)
    env_cfg, _ = resolve_task_config(
        TASK, "rsl_rl_cfg_entry_point", overrides=[*overrides, "physics=newton_mjwarp"]
    )
    env_cfg.scene.num_envs = args.num_envs
    C.set_config(env_cfg, cond)
    report: dict = {"condition": args.condition, "num_envs": args.num_envs}
    good = {}
    with launch_simulation(env_cfg, args):
        base = gym.make(TASK, cfg=env_cfg).unwrapped
        applied = C.Applied(base, cond)

        def fresh():
            base.pick_place_layouts = [C.sample(s, cond) for s in SEEDS]
            base.reset()
            applied.reset(SEEDS)

        with torch.no_grad():
            fresh()
            report["mass"], good["mass"] = masses(base, cond)
            report["delay"], good["delay"] = delay(base, cond)
            fresh()
            report["kick"], good["kick"] = kick(base, applied, cond)
            fresh()
            report["foot_travel_cm"] = slide(base)
            # read last: the values must have survived resets and stepping
            report["friction"], good["friction"] = friction(base, applied, cond)
        if args.baseline is not None:
            normal = json.loads(args.baseline.read_text())["foot_travel_cm"]
            report["foot_travel_cm_normal"] = normal
            good["slide"] = report["foot_travel_cm"] > 1.3 * normal
        report["passed"] = good
        provenance.save_json(args.out, report)
        for key in ("mass", "delay", "kick", "friction", "foot_travel_cm"):
            print(f"[check] {args.condition}: {key} {report[key]}", flush=True)
        print(f"[check] {args.condition}: {'ok' if all(good.values()) else 'FAILED'} {good}",
              flush=True)  # fmt: skip
        base.close()
    sys.exit(0 if all(good.values()) else 1)


if __name__ == "__main__":
    main()
