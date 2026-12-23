"""A fixed delay between new joint targets and the moment they apply, of any length.

Stage 1's latency randomization (`tasks.mdp.delayed_targets`) can hold back one action, so at most
one control step (20 ms). This keeps as many past targets as the delay needs.
"""

from __future__ import annotations

import torch


class DelayLine:
    """Targets come in once per control step (`push`) and are read at each of its physics steps
    (`read`), `delay` physics steps late. Until the first target is old enough, `start` applies."""

    def __init__(self, delay: int, steps_per_action: int, start: torch.Tensor):
        if delay < 0 or steps_per_action < 1:
            raise ValueError("the delay can't be negative, and an action lasts at least one step")
        self.delay, self.steps_per_action = delay, steps_per_action
        self.start = start.clone()
        self.lines = [start.clone() for _ in range(self.age(0) + 1)]  # newest first

    def age(self, substep: int) -> int:
        """How many actions ago the targets were given that apply at this physics step."""
        return max(0, -((substep - self.delay) // self.steps_per_action))

    def push(self, targets: torch.Tensor) -> None:
        self.lines = [targets.clone(), *self.lines[:-1]]

    def read(self, substep: int) -> torch.Tensor:
        return self.lines[self.age(substep)]

    def reset(self, ids) -> None:
        for line in self.lines:
            line[ids] = self.start[ids]
