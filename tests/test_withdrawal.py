"""The withdrawal's replay (scripts/withdrawal.py): its geometry, its lag, and that it still copies
the expert's own numbers."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import withdrawal as W

from pi_wbc.stage3 import layout as L
from pi_wbc.stage3.expert import ExpertParams


def test_the_replay_uses_the_experts_withdrawal():
    p = ExpertParams()
    assert (
        p.retract_up, p.retract_rise_s, p.retract_back, p.retract_back_s, p.retract_clear_x,
    ) == (W.UP, W.UP_S, W.BACK, W.BACK_S, W.CLEAR_X)  # fmt: skip


def test_turn_adds_to_the_heading_and_keeps_the_tilt():
    tilt = np.array([0.03, 0.1, 0.0, 0.0])
    tilt[3] = math.sqrt(1 - tilt @ tilt)
    q = W.turn(0.4, tilt)
    assert W.yaw_of(q) - W.yaw_of(tilt) == pytest.approx(0.4)
    assert W.turn(-0.4, q) == pytest.approx(tilt)
    up = lambda k: 1 - 2 * (k[0] ** 2 + k[1] ** 2)  # noqa: E731
    assert up(q) == pytest.approx(up(tilt))


def test_the_arm_lags_and_arrives():
    cmd = np.zeros((60, 2))
    cmd[5:, 0] = 1.0
    path = W.respond(cmd, W.W, W.Z)
    assert path[4, 0] == 0 and 0 < path[5, 0] < 0.2  # it does not jump with the command
    assert path[-1, 0] == pytest.approx(1.0, abs=0.01)
    assert not path[:, 1].any()


def test_the_far_bin_is_across_the_body():
    lay = L.sample(10160)  # its target bin is the one on the left
    assert lay.bins.index(lay.target_bin) == 1
    assert W.is_cross("right", lay) and not W.is_cross("left", lay)


def test_the_release_point_moves_with_the_heading_and_stays_in_the_bin():
    lay = L.sample(10160)
    b = np.array(lay.bin_xy(lay.target_bin))
    pelvis = np.array([b[0] - 0.40, b[1] + 0.18, 0.78])
    ahead = W.release_point(lay, pelvis, 0.0, 1.0)
    assert ahead == pytest.approx(b)
    assert W.release_point(lay, pelvis, 0.1, 1.0)[1] > ahead[1]  # turned left: further left
    far = W.release_point(lay, pelvis, 1.0, 1.0)
    assert abs(far - b)[1] < L.BIN_SIZE[1] / 2 - L.BIN_WALL[0]


def test_only_pushes_in_the_withdrawal_count():
    assert W.is_push({"label": "knocked_other", "failed_in": "retract"})
    assert not W.is_push({"label": "knocked_other", "failed_in": "lower"})
    assert not W.is_push({"label": "dropped", "failed_in": "retract"})
