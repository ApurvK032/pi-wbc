"""The knock check (scripts/knock_check.py): when a touch happens, the entry, and its causes."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import knock_check as K

from pi_wbc.stage3 import layout as L

REF = {"mean": [0.0, 0.03], "limit": 0.02, "episodes": 9}


def test_the_touch_is_where_the_object_leaves_for_good():
    moved = np.array([0.0, 0.004, 0.001, 0.0, 0.004, 0.01, 0.021])  # a wobble, then the push
    assert K.touch_step(moved) == 4
    assert K.touch_step(np.array([0.01, 0.02])) == 0


@pytest.fixture
def hand(monkeypatch):
    """Grasp points given per step, instead of the robot's kinematics."""

    def use(points):
        monkeypatch.setattr(K, "grasp_point", lambda track, k, side: np.array(points[k]))
        return {"quat": np.tile([0.0, 0.0, 0.0, 1.0], (len(points), 1))}

    return use


def test_the_entry_needs_a_hand_that_has_been_up(hand):
    top = L.TABLE_TOP
    # rising past 14 cm is not an entry; coming down to it after 17 cm is
    points = [(0, 0, top + z) for z in (-0.1, 0.10, 0.15, 0.20, 0.15)] + [(0.11, -0.25, top + 0.13)]
    track = hand(points)
    e = K.entry(track, 0, 6, "right", np.array([0.10, -0.20, top]))
    assert e["k"] == 5
    assert (e["forward"], e["outward"]) == pytest.approx((0.01, 0.05))  # the right hand's out is -y
    e = K.entry(track, 0, 6, "left", np.array([0.10, -0.20, top]))
    assert e["outward"] == pytest.approx(-0.05)
    assert K.entry(track, 0, 5, "right", np.zeros(3)) is None


def test_the_drift_counts_only_toward_the_other_object():
    e = {"yaw": 0.0, "forward": 0.0, "outward": 0.07}
    target, outer, inner = np.zeros(2), np.array([0.0, -0.12]), np.array([0.0, 0.12])
    assert K.drift({**e, "toward": K.toward(e, "right", target, outer)}, REF) == pytest.approx(0.04)
    assert K.drift({**e, "toward": K.toward(e, "right", target, inner)}, REF) == pytest.approx(
        -0.04
    )
    # the same for the left hand, mirrored, and with the robot turned a quarter
    assert K.toward(e, "left", target, inner) == pytest.approx([0.0, 1.0])
    assert K.toward({"yaw": math.pi / 2}, "right", target, outer) == pytest.approx([-1.0, 0.0])


@pytest.mark.parametrize(
    ("entry_at", "outward", "nearer_other", "cause"),
    [(None, 0.0, False, "early"), (50, 0.03, False, "early"), (10, 0.20, True, "wrong_object"),
     (10, 0.06, False, "off_aim"), (10, 0.04, False, "on_aim"), (10, -0.05, False, "on_aim")],
)  # fmt: skip
def test_every_knock_in_the_reach_gets_one_cause(entry_at, outward, nearer_other, cause):
    e = entry_at and {"k": entry_at, "forward": 0.0, "outward": outward, "toward": [0.0, 1.0]}
    row = {"entry": e, "knock": {"step": 20, "nearer_other": nearer_other}}
    assert K.cause(row, REF) == cause


def test_a_flip_counts_until_just_after_the_touch():
    for flip, yes in ((None, False), (90, True), (105, True), (106, False)):
        assert K.by_flip({"flip": flip, "knock": {"step": 100}}) is yes


def test_the_hand_is_chosen_as_the_expert_does():
    torch = pytest.importorskip("torch")
    assert torch
    from pi_wbc.stage3.expert import ExpertParams, _side_room

    p = ExpertParams()
    assert p.hand_room == K.HAND_ROOM
    assert tuple(K.GRASP_IN_PALM) == p.grasp_in_palm
    for seed in range(300):
        room = _side_room(L.sample(seed))
        left = room["right"] < p.hand_room and room["left"] > room["right"]
        assert K.crowding(L.sample(seed))["expert_hand"] == ("left" if left else "right")


def episode(seed=3):
    """A robot that stands still with its right arm up from step 10; nothing moves yet."""
    lay, n = L.sample(seed), 60
    start = np.zeros((5, 3))
    for name in lay.objects:
        start[L.OBJECT_NAMES.index(name)] = lay.object_pos(name)
    joints = np.zeros((n, len(K.E.STATE_NAMES)))
    joints[10:, K.SHOULDERS[1]] = -0.5
    track = {"pelvis": np.zeros((n, 3)), "quat": np.tile([0.0, 0.0, 0.0, 1.0], (n, 1)),
             "joints": joints, "objects": np.tile(start, (n, 1, 1)), "start": start}  # fmt: skip
    return lay, track


def test_a_knock_is_measured_at_its_touch(monkeypatch):
    lay, track = episode()
    monkeypatch.setattr(K, "entry", lambda *a: None)
    monkeypatch.setattr(K, "nearest_part", lambda *a: ("right_hand_right_hand_palm", 0.001))
    other = next(x for x in lay.objects if x != lay.target_object)
    track["objects"][40:, L.OBJECT_NAMES.index(other), 0] += np.linspace(0.005, 0.03, 20)
    row = K.measure(track, lay, "right", None, "knocked_other")
    assert row["knock"]["object"] == other
    assert (row["knock"]["step"], row["knock"]["phase"]) == (40, "reach")
    assert K.part_group(row) == "palm"
    assert K.part_group({**row, "hand": "left"}) == "other hand"
    s = K.summary([row, K.measure(episode()[1], lay, "right", None, "success")], REF)
    assert s["phase"] == {"walk": 0, "reach": 1, "carry": 0, "retract": 0}
    assert s["reach_cause"]["early"] == 1


def test_the_hands_are_compared_on_layouts_that_saw_both():
    def row(seed, hand, label):
        return {"seed": seed, "hand": hand, "expert_hand": "right", "label": label, "arm_up": 1,
                "knock": None}  # fmt: skip

    rows = [row(1, "right", "success"), row(1, "left", "dropped"), row(1, "left", "success"),
            row(2, "right", "success"), row(3, "left", "dropped")]  # fmt: skip
    out = K.by_hand([*rows, {**row(4, None, "timed_out"), "arm_up": None}])
    assert out["the expert's hand"] == {"episodes": 2, "solved": 2, "reach": 0}
    assert out["the other hand"] == {"episodes": 3, "solved": 1, "reach": 0}
    assert out["same_layout"]["layouts"] == 1
    assert out["same_layout"]["gain"] == pytest.approx(50)


def test_a_dump_of_another_run_is_refused(monkeypatch):
    lay, track = episode()
    monkeypatch.setattr(K, "entry", lambda *a: None)
    with pytest.raises(ValueError, match="another run"):
        K.measure(track, lay, "right", None, "knocked_other")
