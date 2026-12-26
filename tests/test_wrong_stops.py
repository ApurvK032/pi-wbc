"""The pilot of D-080: the detour to a wrong stop, the stops it uses, and its verdict."""

import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import wrong_stop_pilot as W
import wrong_stops as S

from pi_wbc.stage3 import detour as D
from pi_wbc.stage3 import layout as L
from pi_wbc.stage3 import navigate as nav
from pi_wbc.stage3.expert import Expert, ExpertParams, P

STOPS = Path(__file__).parents[1] / "results/walk_fix/wrong_stops.json"
SPOTS = {"L": 0.20, "R": 0.15}


def by_coin() -> dict[str, list[dict]]:
    """The stops without GR00T's own posture, as the pilots had them: half of the draws lean."""
    stops = D.load_stops(STOPS)
    return {h: [{k: v for k, v in s.items() if k != "lean"} for s in x] for h, x in stops.items()}


# -- the stops -------------------------------------------------------------------------------------
def test_a_distance_from_the_nearer_spot_can_mean_two_places():
    assert S.places(0.10, SPOTS) == pytest.approx([0.30, -0.05])
    assert S.places(-0.10, SPOTS) == pytest.approx([0.10, -0.25])
    assert S.places(0.30, SPOTS) == pytest.approx([0.50])  # past the left spot only


def test_the_place_nearer_the_stance_is_taken():
    stall = {"seed": 1, "label": "success",
             "speed": {"side": 0.10, "ahead": 0.42, "after": "still_off"}}  # fmt: skip
    stance = {"seed": 1, "hand": "R", "side": 0.04, "expert_hand": "L"}  # the target 4 cm right
    (stop,) = S.stops_of("run", [stall], [stance], SPOTS)
    assert stop["left"] == pytest.approx(-0.05)
    assert stop["solved"] and stop["expert_hand"] == "L"
    stall["speed"]["after"] = "realigned"
    assert S.stops_of("run", [stall], [stance], SPOTS) == []


def test_the_stops_are_off_both_spots_and_every_draw_is_fixed_by_the_seed():
    stops = D.load_stops(STOPS)
    spots = W.spots_of("ours")
    assert len(stops["L"]) + len(stops["R"]) == 173
    for s in stops["L"] + stops["R"]:
        assert min(abs(s["left"] - spots["L"]), abs(s["left"] + spots["R"])) >= 0.0599
    a = [D.draw(stops, s, "right") for s in range(13_000, 13_200)]
    assert a == [D.draw(stops, s, "right") for s in range(13_000, 13_200)]
    assert {x["left"] for x in a} <= {s["left"] for s in stops["R"]}
    # GR00T leaned at nearly all of them (D-084); without that, a coin decides
    assert sum(s["lean"] for s in stops["L"] + stops["R"]) == 170
    assert sum(x["lean"] for x in a) > 180
    assert 70 < sum(D.draw(by_coin(), s, "right")["lean"] for s in range(13_000, 13_200)) < 130


# -- the detour, with the expert's own step replaced by a perfect walker ---------------------------
def walker(monkeypatch, seeds) -> D.DetourExpert:
    """A DetourExpert without a simulator: poses follow the goal at 1 cm per step, and the
    phases needed here advance as the expert's do."""
    e = D.DetourExpert.__new__(D.DetourExpert)
    n = len(seeds)
    e.n, e.dev, e.p = n, "cpu", ExpertParams()
    lays = [L.sample(s) for s in seeds]
    e.base = types.SimpleNamespace(pick_place_layouts=lays)
    e.hl = types.SimpleNamespace(velocity=torch.zeros(n, 3), body_goal=torch.zeros(n, 4))
    e.phase, e.t = np.zeros(n, dtype=int), np.zeros(n, dtype=int)
    e.age, e.paused = np.zeros(n, dtype=int), np.zeros(n, dtype=int)
    e.side = ["right" if s % 2 else "left" for s in seeds]
    e.goal = torch.zeros(n, 3)
    e.pose = torch.tensor([[-0.6, 0.0, 0.0]] * n)
    e.stops, e.detour = by_coin(), [{} for _ in range(n)]
    e.poses = [[] for _ in range(n)]

    def reset(self, env_ids):
        for i in env_ids:
            lay = lays[i]
            obj = torch.tensor(lay.object_pos(lay.target_object)[:2])[None]
            rel = (0.40, -0.18 if self.side[i] == "right" else 0.18)
            self.goal[i] = nav.stance_for(obj, rel, torch.zeros(1))[0]

    def step(self):
        gap = self.goal[:, :2] - self.pose[:, :2]
        for i in range(self.n):
            if self.phase[i] == P["failed"]:
                continue
            self.age[i] += 1
            self.t[i] += 1
            far = float(gap[i].norm())
            self.hl.velocity[i, :2] = 0.0 if far < 0.005 else gap[i] / far * 0.5
            if self.phase[i] in (P["walk_obj"], P["align_obj"]) and far < 0.005:
                self.phase[i] = P["lean_obj"] if self.phase[i] == P["walk_obj"] else P["raise"]
            elif self.phase[i] == P["lean_obj"]:
                self.hl.body_goal[i, 3] = self.p.lean
                self.phase[i] = P["align_obj"]

    monkeypatch.setattr(Expert, "reset", reset)
    monkeypatch.setattr(Expert, "step", step)
    monkeypatch.setattr(D.DetourExpert, "_base_pose", lambda self: self.pose.clone())
    e.reset(range(n))
    return e


def play(e, steps: int, fail_at: int | None = None):
    log = []
    for k in range(steps):
        if k == fail_at:
            e.phase[:] = P["failed"]
        e.step()
        log.append((e.phase.copy(), e.hl.velocity.clone(), e.hl.body_goal.clone(),
                    [d["stage"] for d in e.detour]))  # fmt: skip
        gap = e.goal[:, :2] - e.pose[:, :2]
        d = gap.norm(dim=1, keepdim=True)
        moving = e.hl.velocity[:, :2].norm(dim=1, keepdim=True) > 0
        e.pose[:, :2] += torch.where(moving, gap / d.clamp(min=1e-9) * d.clamp(max=0.01), 0 * gap)
    return log


def test_the_detour_stands_at_the_wrong_stop_and_then_goes_to_the_experts(monkeypatch):
    seeds = list(range(13_000, 13_024))
    e = walker(monkeypatch, seeds)
    right = [d["right"].clone() for d in e.detour]
    log = play(e, 700)
    spots = W.spots_of("ours")
    seen = set()
    for i, seed in enumerate(seeds):
        w = e.report(i)
        assert w["stage"] == "raised"
        k = w["from_step"]
        held = [s for s in range(700) if log[s][3][i] == "hold"]
        assert held == list(range(k - D.HOLD, k))  # the correction is the very next step
        assert all(float(log[s][1][i].abs().sum()) == 0 for s in held)
        lean = ExpertParams().lean if w["lean"] else 0.0
        assert all(float(log[s][2][i, 3]) == pytest.approx(lean) for s in held)
        assert float(log[k][1][i].abs().sum()) > 0  # it moves off at once
        gap = float((right[i][:2] - torch.tensor(w["window"][-1][:2])).norm())
        steps = w["lean"] and gap <= 0.45
        assert log[k][0][i] == (P["align_obj"] if steps else P["walk_obj"])
        assert float(log[k][2][i, 3]) == pytest.approx(lean if steps else 0.0)
        seen.add((w["lean"], gap <= 0.45))
        assert len(w["window"]) == D.WINDOW
        assert torch.allclose(e.goal[i], right[i])
        # the stop is the drawn one, and the expert ends on its own spot
        lay = L.sample(seed)
        x, y, _ = lay.object_pos(lay.target_object)
        assert w["window"][-1][:2] == pytest.approx([x - w["ahead"], y - w["left"]], abs=0.006)
        assert W.from_spot(w["raise_pose"], w, {"L": 0.18, "R": 0.18}) < 0.01
    assert seen == {(True, True), (True, False), (False, True), (False, False)}
    # a stop drawn at 6.0 cm can end just inside: those don't count
    assert sum(W.counts(e.report(i), spots) for i in range(len(seeds))) >= 18


def test_the_next_batch_starts_afresh(monkeypatch):
    e = walker(monkeypatch, [13_000, 13_001])
    play(e, 700)
    first = [e.report(i) for i in range(2)]
    e.reset(range(2))
    assert [(d["stage"], d["held"]) for d in e.detour] == [("going", 0)] * 2
    assert e.poses == [[], []]
    assert all(e.report(i)[k] is None for i in range(2)
               for k in ("from_step", "window", "raise_pose"))  # fmt: skip
    e.phase[:], e.t[:], e.age[:] = 0, 0, 0
    e.pose[:] = torch.tensor([-0.6, 0.0, 0.0])
    e.hl.body_goal[:] = 0.0
    play(e, 700)
    assert [e.report(i) for i in range(2)] == first


def test_a_failure_on_the_way_never_starts_a_correction(monkeypatch):
    e = walker(monkeypatch, [13_000, 13_001])
    play(e, 200, fail_at=5)
    for i in range(2):
        w = e.report(i)
        assert (w["stage"], w["from_step"], w["window"]) == ("failed", None, None)
        assert not W.counts(w, SPOTS)


# -- the verdict -----------------------------------------------------------------------------------
def stop_row(seed=1, y=0.30, raise_y=0.15, label="success", x=-0.42, jump=0.0, **kw) -> dict:
    """The target at the origin, the right hand's spot at y = 0.15 with SPOTS."""
    window = [[x, y, 0.0]] * 25 + [[x, y + jump, 0.0]] * 26
    w = {"stage": "raised", "ahead": 0.42, "left": -y, "lean": False, "hand": "R",
         "target": [0.0, 0.0], "from_step": 300, "window": window,
         "raise_pose": [x, raise_y, 0.0], **kw}  # fmt: skip
    return {"seed": seed, "label": label, "failed_in": None, "judge": {"label": label},
            "wrong_stop": w}  # fmt: skip


def test_only_real_wrong_stops_count():
    assert W.outcome(stop_row(), SPOTS)["counts"]
    assert not W.outcome(stop_row(y=0.20), SPOTS)["counts"]  # 5 cm from the right hand's spot
    assert not W.outcome(stop_row(y=-0.16), SPOTS)["counts"]  # 4 cm from the left hand's
    assert not W.outcome(stop_row(x=-0.70), SPOTS)["counts"]  # not at the table
    assert not W.outcome(stop_row(jump=0.002), SPOTS)["counts"]  # one step at 0.1 m/s
    assert not W.outcome(stop_row(window=None), SPOTS)["counts"]


def test_recovered_means_realigned_to_the_experts_hand_and_judged_a_success():
    r = W.outcome(stop_row(), SPOTS)
    assert r["recovered"] and r["off_cm"] == pytest.approx(15.0)
    assert not W.outcome(stop_row(label="knocked_other"), SPOTS)["recovered"]
    assert not W.outcome(stop_row(raise_y=0.22), SPOTS)["recovered"]
    assert not W.outcome(stop_row(raise_y=-0.20), SPOTS)["recovered"]  # the left hand's spot
    assert not W.outcome(stop_row(raise_pose=None), SPOTS)["recovered"]


def test_the_verdict_uses_the_first_32_by_seed():
    def rows(good, bad, start=0):
        return [{"seed": start + i, "counts": True, "recovered": i < good}
                for i in range(good + bad)]  # fmt: skip

    assert W.verdict(rows(29, 3))["go"] is True
    assert W.verdict(rows(28, 4))["go"] is False
    assert W.verdict(rows(31, 0))["go"] is None
    late = rows(0, 20, start=100)  # failures past the 32nd change nothing, in any order
    assert W.verdict(late + rows(32, 0))["go"] is True
    skipped = [{"seed": -1, "counts": False, "recovered": False}]
    assert W.verdict(skipped + rows(29, 3))["recovered"] == 29
