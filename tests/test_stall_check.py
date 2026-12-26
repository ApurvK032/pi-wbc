"""The stall check (scripts/stall_check.py): what counts as a stall, what follows it, the gate."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import stall_check as S

SPOTS = {"L": 0.20, "R": 0.15}
RIGHT_SPOT = 0.15  # the pelvis's y that puts a target at y = 0 on the right hand's spot


def track(ys, arm_at=None, x=-0.45, yaw=0.0, command=0.0) -> dict:
    """A robot facing the table with the target at the origin, at sideways places `ys`."""
    n = len(ys)
    pelvis = np.zeros((n, 3))
    pelvis[:, 0], pelvis[:, 1] = x, ys
    quat = np.tile([0.0, 0.0, np.sin(yaw / 2), np.cos(yaw / 2)], (n, 1))
    shoulders = np.zeros((n, 2))
    if arm_at is not None:
        shoulders[arm_at:, 1] = 0.5
    velocity = np.zeros((n, 3))
    velocity[:, 1] = command
    return {"pelvis": pelvis, "quat": quat, "shoulders": shoulders, "velocity": velocity,
            "target": np.zeros(3)}  # fmt: skip


def run(*args, low="ours", **kw) -> dict:
    return S.measure(track(*args, **kw), SPOTS, low)


def test_the_side_is_measured_from_the_nearer_spot():
    ahead, side = S.offsets(track([0.15, 0.25, -0.20, -0.30, 0.0]), SPOTS)
    assert ahead == pytest.approx([0.45] * 5)
    # y = 0 lies between the spots: 0.15 from the right hand's, 0.20 from the left hand's
    assert side == pytest.approx([0.0, -0.10, 0.0, 0.10, 0.15])


def test_the_side_follows_the_robots_heading():
    t = track([0.0], yaw=np.pi / 2)  # facing +y: the target is behind-right of it
    ahead, side = S.offsets(t, SPOTS)
    assert ahead == pytest.approx([0.0], abs=1e-9)
    assert side == pytest.approx([-0.45 + 0.15])


def test_a_stop_10_cm_off_is_a_stall_at_the_first_call_after_a_full_second():
    row = run([RIGHT_SPOT + 0.10] * 200, arm_at=150)
    for rule in S.RULES:
        assert row[rule]["at_s"] == 1.2  # step 60: the first call with 51 states behind it
        assert row[rule]["after"] == "still_off"
    assert row["arm_up_s"] == pytest.approx(3.02)
    assert row["off_side_at_arm_up"] == pytest.approx(-0.10)


@pytest.mark.parametrize("change", [
    {"ys": [RIGHT_SPOT + 0.05] * 200},  # close enough to the right hand's spot
    {"ys": [-0.20 - 0.05] * 200},  # close enough to the left hand's
    {"x": -0.70}, {"x": -0.25},  # not at the table's distance
    {"yaw": 0.4},  # not facing it
    {"arm_at": 40},  # the arm rises first
])  # fmt: skip
def test_what_is_not_a_stall(change):
    ys = change.pop("ys", [RIGHT_SPOT + 0.12] * 200)
    row = run(ys, **change)
    assert all(row[rule] is None for rule in S.RULES)


def test_one_fast_step_breaks_the_second():
    ys = np.full(110, RIGHT_SPOT + 0.10)
    ys[55:] += 0.002  # 0.1 m/s for one step; every window at a call up to step 105 contains it
    row = run(ys)
    assert row["speed"] is None
    assert row["displacement"] is not None


def test_slow_creep_is_a_stall_by_speed_and_not_by_displacement():
    ys = RIGHT_SPOT + 0.10 + 0.04 * S.DT * np.arange(200)  # 0.04 m/s: 4 cm in the second
    row = run(ys)
    assert row["speed"] is not None
    assert row["displacement"] is None


def test_the_command_rule_uses_each_controllers_own_stand_rule():
    ys = [RIGHT_SPOT + 0.10] * 200
    assert run(ys, command=0.07)["command"] is not None  # ours stands below 0.1 m/s
    assert run(ys, command=0.07, low="nvidia")["command"] is None  # NVIDIA's below 0.05
    assert run(ys, command=0.07)["speed"] is not None  # the robot did not move, whatever was sent


def test_what_happens_after_a_stall():
    stop = [RIGHT_SPOT + 0.12] * 100
    walk = list(np.linspace(RIGHT_SPOT + 0.12, RIGHT_SPOT, 60))
    row = run([*stop, *walk, *[RIGHT_SPOT] * 60], arm_at=200)
    assert row["speed"]["after"] == "realigned"
    assert run([*stop, *stop])["speed"]["after"] == "no_arm"


def test_time_off_to_the_side_with_and_without_a_firm_command():
    row = run([RIGHT_SPOT + 0.12] * 100, command=0.15)
    assert row["off_s"] == row["off_moving_s"] == 2.0
    assert run([RIGHT_SPOT + 0.12] * 100)["off_moving_s"] == 0.0


def rows(after: str, solved: int, failed: int, rule: str = "speed") -> list[dict]:
    base = dict.fromkeys(S.RULES)
    row = {**base, rule: {"after": after}}
    return [{**row, "label": "success"}] * solved + [{**row, "label": "timed_out"}] * failed


def test_the_gate_subtracts_what_is_already_solved():
    assert S.gate(rows("still_off", 0, 65))["go"]  # 0.81 x 65 = 52.7
    assert not S.gate(rows("still_off", 0, 64))["go"]  # 51.8
    g = S.gate(rows("still_off", 20, 40) + rows("no_arm", 10, 24))  # Codex's example
    assert (g["failed"], g["solved"]) == (64, 30)
    assert g["possible_gain"] == pytest.approx(46.1)
    assert not g["go"]


def test_the_gate_ignores_realigned_episodes_and_the_other_rules():
    g = S.gate(rows("realigned", 50, 200) + rows("still_off", 0, 200, rule="displacement"))
    assert (g["failed"], g["solved"], g["go"]) == (0, 0, False)


def test_a_missing_or_repeated_layout_is_an_error():
    S.check_seeds("run", [{"seed": 2}, {"seed": 1}], [1, 2])
    for bad in ([1], [1, 1], [1, 2, 2]):
        with pytest.raises(ValueError):
            S.check_seeds("run", [{"seed": s} for s in bad], [1, 2])
