"""The camera test (D-094): its scenes, its classifier and its verdict."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import hand_gate as G
import hand_prompt as HP

from pi_wbc.stage3 import appearance as A
from pi_wbc.stage3 import export as E
from pi_wbc.stage3 import hand_scenes as H
from pi_wbc.stage3 import layout as L


@pytest.fixture(scope="module")
def postures():
    return H.load_postures()


@pytest.fixture(scope="module")
def pairs(postures):
    return H.make("pairs", range(45_000, 45_060), postures)[0]


@pytest.fixture(scope="module")
def natural(postures):
    return H.make("natural", range(46_000, 46_060), postures)[0]


def test_the_hand_is_the_experts():
    expert = pytest.importorskip("pi_wbc.stage3.expert")
    for seed in range(300):
        lay = L.sample(seed)
        assert H.room(lay) == pytest.approx(expert._side_room(lay))
        r = expert._side_room(lay)
        left = r["right"] < expert.ExpertParams().hand_room and r["left"] > r["right"]
        assert H.hand_of(lay) == ("left" if left else "right")
        assert H.margin(lay) >= 0
    assert expert.ExpertParams().stance_rel == (HP.STANCE[0], -HP.STANCE[1])


def test_the_members_of_a_pair_differ_only_in_one_other_object(pairs):
    assert len(G.pairs_of(pairs)) * 2 == len(pairs)
    for a, b in G.pairs_of(pairs).values():
        same = ("seed", "distance", "objects", "bins", "target", "bin", "instruction", "pose")
        assert all(a[k] == b[k] for k in same)
        moved = [n for n, p, q in zip(a["objects"], a["object_xy"], b["object_xy"], strict=True)
                 if p != q]  # fmt: skip
        assert moved == [b["moved"]] and moved != [a["target"]]
        for p in b["object_xy"]:
            assert L.OBJECT_X[0] <= p[0] <= L.OBJECT_X[1]
            assert L.OBJECT_Y[0] <= p[1] <= L.OBJECT_Y[1]
        for i in range(3):
            for j in range(i):
                assert math.dist(b["object_xy"][i], b["object_xy"][j]) >= L.OBJECT_SPACING


def test_the_target_is_in_the_picture_at_the_distance_asked_for(pairs):
    for s in pairs:
        k = s["objects"].index(s["target"])
        assert s["seen"][k]
        p, (tx, ty) = s["pose"], s["object_xy"][k]
        ahead = math.cos(p["yaw"]) * (tx - p["x"]) + math.sin(p["yaw"]) * (ty - p["y"])
        assert ahead == pytest.approx(s["distance"], abs=1e-3)


def test_the_sets_share_no_layout_and_none_was_used_before():
    spans = [range(*r) for r in H.SETS.values()]
    for i, a in enumerate(spans):
        assert all(not set(a) & set(b) for b in spans[:i])
        assert all(L.split_of(s) == "train" for s in (a[0], a[-1]))
        for used in (range(10_000, 15_440), range(40_000, 42_000)):
            assert not set(a) & set(used)


def test_projection_puts_left_on_the_left_and_the_axis_in_the_middle():
    forward = np.array([0.0, 0.0, 0.0, 1.0])
    uv = H.project(
        np.array([[2.0, 0, 0], [2, 0.5, 0], [2, 0, 0.5], [-1, 0, 0]]), np.zeros(3), forward
    )
    assert uv[0] == pytest.approx([320, 240])
    assert uv[1][0] < 320 and uv[1][1] == pytest.approx(240)
    assert uv[2][1] < 240
    assert np.isnan(uv[3]).all()
    assert H.in_picture(uv).tolist() == [True, True, True, False]
    edge = 2 * math.tan(math.radians(A.HEAD_CAM_HFOV_DEG) / 2)
    assert H.project(np.array([[2.0, edge, 0]]), np.zeros(3), forward)[0][0] == pytest.approx(0)


def test_the_camera_agrees_with_the_simulators_formula(postures):
    pytest.importorskip("isaaclab")
    import torch

    look, pose = A.sample_look(5), H.Pose(-1.0, 0.2, 0.4, 3)
    turn = H.yaw_quat(pose.yaw)
    t = postures["torso"][3]
    pos = np.array([pose.x, pose.y, 0]) + H.quat_apply(turn, t[:3])
    args = (pos, H.quat_mul(turn, t[3:]), look.cam_shift, look.cam_tilt)
    want = A.camera_poses(*(torch.tensor(np.array(a), dtype=torch.float32)[None] for a in args))
    got = H.camera(pose, postures, look)
    assert got[0] == pytest.approx(want[0][0].numpy(), abs=1e-4)
    assert abs(float(got[1] @ want[1][0].numpy())) == pytest.approx(1, abs=1e-5)


def test_postures_are_in_groots_joint_order_and_upright(postures):
    assert [str(j) for j in postures["joint_names"]] == E.STATE_NAMES
    assert np.linalg.norm(postures["torso"][:, 3:], axis=1) == pytest.approx(1, abs=1e-4)
    assert (postures["pelvis"][:, 0] > 0.7).all() and (postures["pelvis"][:, 4] > 0.99).all()


def perfect(scenes, flip=0.0, seed=0):
    """Answers that are right except for a share of the scenes."""
    wrong = np.random.default_rng(seed).random(len(scenes)) < flip
    return {s["name"]: (1.0 if s["hand"] == "left" else -1.0) * (-1 if w else 1)
            for s, w in zip(scenes, wrong, strict=True)}  # fmt: skip


def answers(pairs, natural, picture, position=None):
    """`picture`: the share of wrong answers at each distance."""
    by = {}
    for d, flip in picture.items():
        by |= perfect([s for s in pairs if s["distance"] == d], flip)
    blind = position or {s["name"]: 1.0 for s in pairs}  # the same for both members
    nat = perfect(natural)
    return {"pairs": {"picture": by, "backbone": by, "position": blind},
            "natural": dict.fromkeys(G.KINDS, nat)}  # fmt: skip


@pytest.mark.parametrize(
    ("wrong", "verdict"),
    [
        ({0.6: 0, 1.0: 0, 1.25: 0.05, 1.5: 0.5}, "PASS"),
        ({0.6: 0, 1.0: 0, 1.25: 0.4, 1.5: 0}, "FAIL"),
        ({0.6: 0.4, 1.0: 0, 1.25: 0, 1.5: 0}, "INCONCLUSIVE"),
    ],
)
def test_the_rule(pairs, natural, wrong, verdict):
    out = G.judge(pairs, natural, answers(pairs, natural, wrong))
    assert out["verdict"] == verdict
    assert out["pairs"]["1.25"]["position"]["accuracy"] == 0.5
    assert out["natural"]["1.25"]["all"]["picture"] == 1.0


def test_a_picture_no_better_than_position_does_not_pass(pairs, natural):
    good = answers(pairs, natural, dict.fromkeys(H.DISTANCES, 0))
    good["pairs"]["position"] = good["pairs"]["picture"]
    assert G.judge(pairs, natural, good)["verdict"] == "FAIL"


def test_steering_needs_the_right_sign_and_size():
    def rows(left, right):
        noise = np.random.default_rng(0).normal(0, 0.02, 100)
        return {"rows": [{"left": left + e, "right": right, "plain": 0.0, "other_target": -0.2,
                          "other_side": -1.0, "expert_left": -0.3, "expert_right": 0.3}
                         for e in noise]}  # fmt: skip

    assert G.steering(rows(-0.1, 0.1))["steers"]
    assert not G.steering(rows(0.1, -0.1))["steers"]
    assert not G.steering(rows(-0.03, 0.03))["steers"]  # real, but too small to change the hand
    assert G.steering(rows(0, 0))["other_target_turn"] == pytest.approx(0.2)


def test_the_expert_turns_right_for_its_left_hand(natural):
    s = {"pose": {"x": -1.1, "y": 0.0, "yaw": 0.0}, "objects": ["red_can"], "target": "red_can",
         "object_xy": [[0.15, 0.0]]}  # fmt: skip
    assert HP.expert_turn(s, "left") == pytest.approx(-HP.expert_turn(s, "right"))
    assert HP.expert_turn(s, "left") < 0
    for s in natural:
        p = HP.prompts(s)
        assert p["left"] == s["instruction"] + " with your left hand"
        assert p["other_target"] != p["plain"]
        assert L.describe(s["bin"]) in p["other_target"]


def test_the_places_taught_to_the_finder_are_the_scenes_own(pairs, natural, postures):
    P = pytest.importorskip("pi_wbc.stage3.hand_probe")
    for scenes in (pairs, natural):
        for s, uv in zip(scenes, P.places(scenes, postures), strict=True):
            for name in L.OBJECT_NAMES:
                got = uv[L.OBJECT_NAMES.index(name)]
                if name not in s["objects"]:
                    assert np.isnan(got).all()
                elif s["seen"][k := s["objects"].index(name)]:
                    assert (got + 1) * P.HALF == pytest.approx(s["uv"][k], abs=0.1)


def test_new_poses_keep_the_target_in_the_picture(pairs, postures):
    P = pytest.importorskip("pi_wbc.stage3.hand_probe")
    uv, keep = P.more_poses(pairs, postures, np.random.default_rng(0))
    target = P.target_of(pairs).astype(bool)
    assert keep.mean() > 0.5 and np.isfinite(uv[:, :5][target][keep]).all()
    on_table = np.array([[n in s["objects"] for n in L.OBJECT_NAMES] for s in pairs])
    assert not np.isfinite(uv[:, :5][~on_table]).any()


def test_the_finder_and_the_reader_answer_for_every_picture(pairs, postures):
    torch = pytest.importorskip("torch")
    from pi_wbc.stage3 import hand_probe as P

    seeds = np.array([s["seed"] for s in pairs])
    held = P.held_out(seeds)
    assert held.any() and not set(seeds[held]) & set(seeds[~held])
    uv = P.places(pairs, postures)
    patches = torch.randn(len(pairs), 4, 2 * P.POINTS)
    patches[:, 1] = 3 * torch.tensor(np.nan_to_num(uv), dtype=torch.float32).flatten(1)
    finder, log = P.train_finder(patches, uv, seeds, seed=0, steps=300, batch=64)
    assert log["median_px"] < 60  # a guess of the middle is about 150 off
    reader = P.train_reader(pairs, postures, log["spread_px"], "cpu", seed=0, steps=30)
    assert P.read(finder, reader, patches, pairs).shape == (len(pairs),)
    blind = P.train_position(pairs, "cpu", seed=0, steps=30)
    with torch.no_grad():
        a = blind(torch.tensor(P.position_input(pairs)))[:, 0].numpy()
    assert a[::2] == pytest.approx(a[1::2], abs=1e-5)  # the same for both members of a pair


def test_the_reader_works_out_the_hand_from_true_places(postures):
    torch = pytest.importorskip("torch")
    from pi_wbc.stage3 import hand_probe as P

    torch.set_num_threads(4)
    learn = H.make("train", range(16_000, 17_500), postures)[0]
    test = [s for s in H.make("pairs", range(45_000, 45_200), postures)[0] if s["margin"] > 0.02]
    reader = P.train_reader(learn, postures, 1.0, "cpu", seed=0, steps=1200, batch=512)
    uv = P.places(test, postures)
    there, target = torch.tensor(np.isfinite(uv[..., 0])), torch.tensor(P.target_of(test))
    x = P.reader_input(torch.tensor(np.nan_to_num(uv), dtype=torch.float32), there, target)
    with torch.no_grad():
        left = reader(x)[:, 0].numpy() > 0
    assert np.mean(left == [s["hand"] == "left" for s in test]) > 0.8
