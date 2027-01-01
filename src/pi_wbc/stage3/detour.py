"""The scripted expert, first sent to a wrong stop at the table and then corrected (D-079, D-080).

GR00T often stops at the table to the side of where a hand can work and stays there. Here the
robot walks to such a stop through normal physics, stands still for `HOLD` steps, and only then
is the expert's own stance given back to it: from that step on every command is the expert's
correction. The wrong stops are real ones: where GR00T stood relative to its target
(results/walk_fix/wrong_stops.json), drawn per layout among those whose layout has the same expert
hand. Some are held with the torso already leaning, as the expert holds it once it is at the
table: where GR00T leaned, if the file says so (D-083), else in half of the layouts (the pilots).
From there the correction is the expert's small steps (`align_obj`) if its own stance is within
45 cm; otherwise the robot straightens up and walks (`walk_obj`), as the expert would.

Nothing else changes: the same phases, checks and time limits, the wrong walk included.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from pi_wbc.stage3 import navigate as nav
from pi_wbc.stage3.expert import Expert, P

HOLD = 125  # control steps (2.5 s) standing at the wrong stop: the last second must be still
WINDOW = 51  # poses kept from before the correction: one second of 50 Hz steps


def load_stops(path: str | Path) -> dict[str, list[dict]]:
    """GR00T's wrong stops, by the hand the expert uses on their layouts."""
    stops = json.loads(Path(path).read_text())["stops"]
    return {hand: [s for s in stops if s["expert_hand"] == hand] for hand in "LR"}


def draw(stops: dict[str, list[dict]], seed: int, side: str) -> dict:
    """The wrong stop of one layout: the target `ahead` of and to the `left` of the pelvis (m),
    and whether the torso leans there. Depends only on the layout's seed and the expert's hand."""
    rng = np.random.default_rng([0x57_09, seed])
    pool = stops["L" if side == "left" else "R"]
    s = pool[int(rng.integers(len(pool)))]
    coin = bool(rng.random() < 0.5)
    return {"ahead": s["ahead"], "left": s["left"], "lean": s.get("lean", coin)}


class DetourExpert(Expert):
    def __init__(self, *args, stops: str | Path, **kw):
        super().__init__(*args, **kw)
        self.stops = load_stops(stops)
        self.detour: list[dict] = [{} for _ in range(self.n)]
        self.poses: list[list] = [[] for _ in range(self.n)]

    def reset(self, env_ids) -> None:
        super().reset(env_ids)
        layouts = self.base.pick_place_layouts
        for i in env_ids:
            lay = layouts[i]
            stop = draw(self.stops, lay.seed, self.side[i])
            obj = torch.tensor(lay.object_pos(lay.target_object)[:2], device=self.dev)[None]
            zero = torch.zeros(1, device=self.dev)
            self.detour[i] = {"stage": "going", "held": 0, "right": self.goal[i].clone(), **stop}
            self.goal[i] = nav.stance_for(obj, (stop["ahead"], stop["left"]), zero)[0]
            self.poses[i] = []

    def step(self) -> None:
        pose = self._base_pose().cpu().numpy()  # the state before this step's command
        for i, d in enumerate(self.detour):
            if d["stage"] in ("going", "hold"):
                self.poses[i] = [*self.poses[i][-(WINDOW - 1) :], pose[i].tolist()]
            if d["stage"] == "hold" and d["held"] >= HOLD:  # the correction starts here
                d["stage"] = "correcting"
                d["from_step"] = int(self.age[i])
                self.goal[i] = d["right"]
                gap = float(np.linalg.norm(d["right"][:2].cpu().numpy() - pose[i, :2]))
                if d["lean"] and gap <= self.p.nav.far:
                    self._go(i, "align_obj")
                else:  # further off it turns and walks, which the expert only does upright
                    self.hl.body_goal[i, 3] = 0.0
                    self._go(i, "walk_obj")
        super().step()
        for i, d in enumerate(self.detour):
            if d["stage"] in ("going", "hold"):
                if self.phase[i] == P["failed"]:
                    d["stage"] = "failed"
                    continue
                if d["stage"] == "going" and self.phase[i] != P["walk_obj"]:  # it has arrived
                    d["stage"] = "hold"
                if d["stage"] == "hold":
                    d["held"] += 1
                    self._go(i, "walk_obj")
                    self.hl.velocity[i] = 0.0
                    self.hl.body_goal[i, 3] = self.p.lean if d["lean"] else 0.0
            elif d["stage"] == "correcting" and self.phase[i] == P["raise"]:
                d["stage"] = "raised"
                d["raise_pose"] = pose[i].tolist()

    def report(self, i: int) -> dict:
        """What the pilot's verdict needs of one episode (scripts/wrong_stop_pilot.py)."""
        d, lay = self.detour[i], self.base.pick_place_layouts[i]
        return {
            "stage": d["stage"], "ahead": d["ahead"], "left": d["left"], "lean": d["lean"],
            "hand": "L" if self.side[i] == "left" else "R",
            "target": list(lay.object_pos(lay.target_object)[:2]),
            "from_step": d.get("from_step"),
            "window": self.poses[i] if "from_step" in d else None,
            "raise_pose": d.get("raise_pose"),
        }  # fmt: skip
