"""GR00T's posture at its wrong stops, and the corrections beside the demonstrations (D-083)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import stall_posture as Q
import wrong_stops as S

from pi_wbc.stage3 import detour as D
from pi_wbc.stage3 import export as E
from pi_wbc.stage3 import layout as L
from pi_wbc.stage3.expert import PHASES, P
from test_wrong_stops import SPOTS


def test_the_posture_is_read_at_the_end_of_the_still_second(tmp_path):
    joints = np.zeros((60, 2, 43), np.float32)
    joints[:, 1, Q.WAIST[2]] = np.arange(60) / 100  # the pitch tells the step
    chunk = np.zeros((4, 2, 16, 35), np.float32)
    chunk[:, 1, :, Q.PITCH_GOAL] = np.arange(4)[:, None] * 15 + np.arange(16)
    np.savez(tmp_path / "batch-7.npz", seeds=[7, 8], execute=15, step_joints=joints, chunk=chunk)
    (row,) = Q.stops_in((tmp_path / "batch-7.npz", {8: {"seed": 8, "at_s": 0.90}}))
    assert row["waist"][2] == pytest.approx(0.44)  # after 45 steps: row 44
    assert row["pitch_goal"] == 44
    assert Q.stops_in((tmp_path / "batch-7.npz", {9: {"seed": 9, "at_s": 0.9}})) == []


def test_the_pose_at_the_raise_is_seen_from_the_working_hand(tmp_path):
    lay = L.sample(14_000)
    n, k = 30, 12
    x, y, z = lay.object_pos(lay.target_object)
    root = np.tile(np.array([x - 0.42, y + SPOTS["R"] + 0.02, 0.76, 0, 0, 0, 1]), (n, 1))
    objects = np.zeros((n, 5, 7))
    objects[:, L.OBJECT_NAMES.index(lay.target_object), :3] = [x, y, z]
    phase = np.full(n, P["walk_obj"])
    phase[3] = P["raise"]  # an earlier raise, before the start, doesn't count
    phase[k:] = P["raise"]
    meta = {"joint_names": E.STATE_NAMES, "object_names": L.OBJECT_NAMES, "phases": PHASES,
            "layout": lay.to_dict()}  # fmt: skip
    path = tmp_path / "14000.npz"
    np.savez(path, meta=np.array(json.dumps(meta)), phase=phase, root_pose=root,
             object_pose=objects, joint_pos=np.arange(n)[:, None] * np.ones(43) / 100)  # fmt: skip
    r = Q.at_the_raise((path, "R", SPOTS, 5))
    assert r["raise"]["ahead_cm"] == pytest.approx(42)
    assert r["raise"]["side_cm"] == pytest.approx(-2, abs=1e-6)
    assert r["raise"]["waist_pitch_deg"] == pytest.approx(np.degrees(k / 100))
    assert r["start"]["arms"][0] == pytest.approx(0.05)
    assert Q.at_the_raise((path, "R", SPOTS, 0))["raise"]["arms"][0] == pytest.approx(0.03)


def test_the_share_inside_uses_each_columns_own_range():
    ref = np.stack([np.linspace(0, 1, 101), np.linspace(10, 11, 101)], axis=1)
    assert Q.inside(np.array([[0.5, 10.5], [0.5, 0.5]]), ref) == pytest.approx(0.75)


def test_one_bad_joint_is_not_hidden_by_the_others():
    """Codex's example: one joint outside in every episode, 13 inside, was 92.9% when pooled."""
    ref = np.tile(np.linspace(0, 1, 101)[:, None], (1, 14))
    x = np.full((100, 14), 0.5)
    x[:, 3] = 2.0
    assert Q.inside(x, ref) == pytest.approx(13 / 14)
    assert Q.worst_joint(x, ref) == (E.STATE_NAMES[Q.ARMS[3]], 0.0)


def test_leaning_is_counted_by_distance():
    def stop(off, pitch):
        return {"off": off, "waist": [0, 0, pitch], "pitch_goal": 0.28}

    t = Q.lean_table([stop(0.1, 0.0), stop(0.1, 0.29), stop(0.4, 0.15), stop(0.4, 0.0)])
    assert (t["up to 15 cm"]["leaning"], t["up to 15 cm"]["between"]) == (1, 0)
    assert (t["further"]["leaning"], t["further"]["between"]) == (1, 1)


def test_a_stops_own_lean_replaces_the_coin():
    stops = [{"run": "a", "seed": s, "ahead": 0.4, "left": 0.3} for s in (1, 2)]
    posture = {
        "lean_rad": 0.14,
        "stops": [
            {"run": "a", "seed": 1, "waist": [0, 0, 0.28]},
            {"run": "a", "seed": 2, "waist": [0, 0, 0.02]},
        ],
    }
    coin = [D.draw({"R": stops}, s, "right")["lean"] for s in range(50)]
    assert set(coin) == {True, False}
    S.add_lean(stops, posture)
    assert [s["lean"] for s in stops] == [True, False]
    for which in (0, 1):
        assert {D.draw({"R": stops[which:][:1]}, s, "right")["lean"] for s in range(50)} \
            == {which == 0}  # fmt: skip
    with pytest.raises(ValueError):
        S.add_lean(stops[:1], posture)
