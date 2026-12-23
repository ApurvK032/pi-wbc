"""The harder conditions of stage 5's part D (docs/STAGE5_PART_D.md, D-071), at test time only.

A condition is named by its parts, joined by "+": `normal`, `kick-1.0` (m/s), `floor-0.2`
(friction of the feet), `delay-40` (ms), `mass-3` (times the layout's object masses).

- kick: every 5 s the pelvis's velocity jumps by this much in a random horizontal direction, as in
  stage 1's MuJoCo bench. Directions come from the layout's seed, so every controller gets the
  same kicks on the same layout.
- floor: the friction of the shapes of both ankle-roll links. Newton uses the larger friction of
  two touching surfaces and the task's ground has 0.05, so the feet's value decides. The hands
  keep theirs: stage 1's friction setting changes the whole robot and would test the grip.
- delay: the 15 leg and waist targets apply this much later (`pi_wbc.delay`). Arms and hands are
  set by the high level and are not delayed.
- mass: the layout's object masses, multiplied.

`normal` changes nothing: no call here then touches the simulation.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np

from pi_wbc.stage3 import layout as L

KICK_EVERY_S = 5.0
PHYSICS_MS = 5.0  # one physics step of the task
FOOT = "ankle_roll_link"


@dataclasses.dataclass(frozen=True)
class Condition:
    kick: float = 0.0  # m/s
    floor: float | None = None  # friction of the feet; None: as the task has it
    delay_ms: float = 0.0
    mass: float = 1.0

    @property
    def delay_steps(self) -> int:
        """The delay in physics steps."""
        steps = self.delay_ms / PHYSICS_MS
        if abs(steps - round(steps)) > 1e-9:
            raise ValueError(f"a delay is a multiple of {PHYSICS_MS:g} ms, not {self.delay_ms:g}")
        return round(steps)


def parse(name: str) -> Condition:
    fields = {"kick": "kick", "floor": "floor", "delay": "delay_ms", "mass": "mass"}
    values: dict[str, float] = {}
    for part in [] if name == "normal" else name.split("+"):
        kind, _, number = part.partition("-")
        if kind not in fields or fields[kind] in values:
            raise ValueError(f"condition {name!r}: {part!r} is unknown or given twice")
        value = float(number)
        if not (math.isfinite(value) and value > 0):
            raise ValueError(f"condition {name!r}: {part!r} needs a number above 0")
        values[fields[kind]] = value
    cond = Condition(**values)
    _ = cond.delay_steps  # raises for a delay the simulation can't make
    return cond


def sample(seed: int, cond: Condition) -> L.Layout:
    """The layout of a seed, with the condition's object masses."""
    lay = L.sample(seed)
    if cond.mass == 1.0:
        return lay
    return dataclasses.replace(lay, object_mass=tuple(m * cond.mass for m in lay.object_mass))


def kick_of(seed: int, number: int, speed: float) -> np.ndarray:
    """(vx, vy) added to the pelvis of a layout at its kick `number` (1, 2, ...), world frame."""
    angle = np.random.default_rng([0xD1CE, seed, number]).uniform(-math.pi, math.pi)
    return speed * np.array([math.cos(angle), math.sin(angle)])


def set_config(env_cfg, cond: Condition) -> None:
    """The parts that are fixed when the environment is made. Call before `gym.make`."""
    env_cfg.actions.joint_pos.fixed_delay_steps = cond.delay_steps


class Applied:
    """Applies a condition to a running pick-place environment: `reset(seeds)` after every
    `env.reset()`, `before_step(k)` before control step k (from 0) of the batch."""

    def __init__(self, base, cond: Condition):
        self.base, self.cond = base, cond
        self.robot = base.scene["robot"]
        self.kick_steps = round(KICK_EVERY_S / base.step_dt)
        self.seeds: list[int] = []

    def reset(self, seeds: list[int]) -> None:
        self.seeds = list(seeds)
        if self.cond.floor is not None:
            self.set_foot_friction(self.cond.floor)

    def set_foot_friction(self, value: float) -> None:
        from newton import ModelFlags

        ground = self.base.cfg.scene.terrain.physics_material
        if max(ground.static_friction, ground.dynamic_friction) > value:
            raise ValueError(f"the ground's friction is above {value}: the feet's can't decide")
        friction, cols = self.foot_shapes()
        friction["view"][:, cols] = value
        self.base.sim.physics_manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)

    def foot_shapes(self) -> tuple[dict, list[int]]:
        """Newton's friction values of the robots' shapes, and the columns of the feet's."""
        from pi_wbc.tasks.mdp import _shape_friction

        friction = _shape_friction(self.base, "robot")
        names = friction["body_names"]
        cols = [k for k, b in enumerate(friction["shape_body"]) if names[b].endswith(FOOT)]
        feet = {names[friction["shape_body"][k]] for k in cols}
        if len(feet) != 2:
            raise RuntimeError(f"expected the shapes of two feet, found {sorted(feet)}")
        return friction, cols

    def before_step(self, k: int) -> None:
        if self.cond.kick and k > 0 and k % self.kick_steps == 0:
            self.kick(k // self.kick_steps)

    def kick(self, number: int) -> None:
        import torch

        data = self.robot.data.root_vel_w
        vel = (data.torch if hasattr(data, "torch") else data).clone()
        push = np.stack([kick_of(s, number, self.cond.kick) for s in self.seeds])
        vel[:, :2] += torch.as_tensor(push, device=vel.device, dtype=vel.dtype)
        ids = torch.arange(len(self.seeds), device=vel.device)
        self.robot.write_root_velocity_to_sim_index(root_velocity=vel, env_ids=ids)
