"""Whether the correction clips end where the demonstrations can take over (D-085)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import raise_handoff as H

from pi_wbc.stage3 import export as E
from pi_wbc.stage3 import layout as L
from pi_wbc.stage3.expert import PHASES, P
from test_wrong_stops import SPOTS

ELBOW, ROLL = H.NAMES.index("right_elbow"), H.NAMES.index("waist_roll")
DEMOS = Path(__file__).parents[1] / "logs/dataset/train-v1"


def rows(n: int, seed: int, **shift) -> list[dict]:
    """n episodes, one degree of spread; the elbow moves 20 degrees in 15 steps, the rest none.
    `shift`: how far a quantity is off at every moment, for all episodes."""
    x = np.random.default_rng(seed).normal(size=(n, 17, len(H.NAMES)))
    for name, by in shift.items():
        x[:, :, H.NAMES.index(name)] += by
    later = x.copy()
    later[:, :, ELBOW] += 20
    return [{"hand": "R", "at": a, "later": b} for a, b in zip(x, later, strict=True)]


def flagged(**shift) -> set[str]:
    table = H.compare(rows(300, 1, **shift), rows(700, 2))
    return {q for m in H.DECIDE for q, r in table[m].items() if r["mismatch"]}


def test_a_mismatch_is_judged_by_its_size():
    assert flagged() == set()
    assert flagged(waist_roll=0.5) == set()  # outside more often, but by under a degree
    assert flagged(waist_roll=6) == {"waist_roll"}  # no other quantity hides it
    assert flagged(right_elbow=6) == set()  # less than the elbow moves in 15 steps
    assert flagged(right_elbow=30) == {"right_elbow"}


def test_the_coverage_is_each_quantitys_own_and_the_worst_step_counts():
    c, o = rows(300, 1), rows(700, 2)
    for r in c:
        r["at"][9, ROLL] += 50  # one frame of the reach
    table = H.compare(c, o)
    r = table["first 15 of the reach"]["waist_roll"]
    assert r["coverage"] == 0 and r["mismatch"] and r["outside_p95"] > 40
    assert not table["last of the raise"]["waist_roll"]["mismatch"]
    assert table["first 15 of the reach"]["waist_yaw"]["coverage"] > 0.9


def test_the_steps_compared(tmp_path):
    lay, n = L.sample(14_000), 200
    x, y, z = lay.object_pos(lay.target_object)
    phase = np.full(n, P["walk_obj"])
    phase[60:135], phase[135:] = P["raise"], P["reach"]
    objects = np.zeros((n, 5, 7))
    objects[:, L.OBJECT_NAMES.index(lay.target_object), :3] = [x, y, z]
    root = np.tile([x - 0.42, y + SPOTS["R"] + 0.02, 0.76, 0, 0, 0, 1], (n, 1))
    meta = {"joint_names": E.STATE_NAMES, "object_names": L.OBJECT_NAMES, "phases": PHASES,
            "layout": lay.to_dict()}  # fmt: skip
    joints = np.radians(np.arange(n))[:, None] * np.ones(43)  # the angle tells the step
    np.savez(tmp_path / "1.npz", meta=np.array(json.dumps(meta)), phase=phase, root_pose=root,
             object_pose=objects, joint_pos=joints)  # fmt: skip
    r = H.moments((tmp_path / "1.npz", "R", SPOTS, 30))
    assert r["at"][:, ELBOW] == pytest.approx([60, 134, *range(135, 150)])
    assert r["later"][:, ELBOW] == pytest.approx([75, 149, *range(150, 165)])
    assert r["at"][0, -4:] == pytest.approx([0, 76, 42, -2])
    assert r["start_pitch"] == pytest.approx(np.radians(30))


@pytest.mark.skipif(not DEMOS.exists(), reason="needs the recorded training set")
def test_demonstrations_match_each_other():
    m = json.loads(H.DEMOS.read_text())
    right = [e["seed"] for e in m["episodes"] if e["hand"] == "right" and e["label"] == "success"]
    files = [DEMOS / f"{s}.npz" for s in right if (DEMOS / f"{s}.npz").exists()][:120]
    x = [H.moments((f, "R", H.spots_of("ours"), 0)) for f in files]
    table = H.compare(x[::2], x[1::2])
    assert not [q for k in H.DECIDE for q, r in table[k].items() if r["mismatch"]]
