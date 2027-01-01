"""The comparison that says whether the corrections helped (D-087)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import stall_check as S
import walk_fix_compare as W
import walk_fix_stalls as T

from pi_wbc.stage3 import layout as L
from test_stall_check import track

RESULTS = Path(__file__).parents[1] / "results"
PAIRS = RESULTS / "stage5/pairs"


def arrays(old: float, new: tuple[float, float], n: int = 256, seed: int = 0):
    """Solved or not, (2 training seeds, 2 passes, n layouts), at the given rates."""
    rng = np.random.default_rng(seed)
    a = rng.random((2, 2, n)) < old
    b = np.stack([rng.random((2, n)) < r for r in new])
    return a.astype(float), b.astype(float)


def test_the_gain_is_per_seed_and_the_interval_joint():
    old, new = arrays(0.6, (0.8, 0.9))
    g = W.gains(old, new)
    want = 100 * (new.mean(axis=(1, 2)) - old.mean(axis=(1, 2)))
    assert g["by_seed"] == pytest.approx(want.tolist())
    assert g["mean"] == pytest.approx(want.mean())
    # the textbook interval of the layouts' means
    joint = 100 * (new - old).mean(axis=(0, 1))
    half = 1.96 * joint.std(ddof=1) / np.sqrt(len(joint))
    assert g["ci95"] == pytest.approx((want.mean() - half, want.mean() + half), abs=0.3)


def test_layouts_are_resampled_whole():
    """Eight equal episodes of a layout tell no more than one."""
    one = (np.random.default_rng(1).random(256) < 0.6).astype(float)
    new, old = np.tile(one, (2, 2, 1)), np.zeros((2, 2, 256))
    lo, hi = W.gains(old, new)["ci95"]
    assert hi - lo == pytest.approx(2 * 196 * one.std() / 16, rel=0.05)


@pytest.mark.parametrize(
    ("by_seed", "ci95", "validation", "test"),
    [
        ([9.0, 7.0], (2.0, 14.0), True, True),
        ([5.0, 3.0], (0.5, 7.5), False, True),  # under 5 points
        ([13.0, -1.0], (1.0, 11.0), False, False),  # one seed lost
        ([9.0, 7.0], (-0.1, 16.0), False, False),
    ],
)
def test_the_two_rules(by_seed, ci95, validation, test):
    g = {"by_seed": by_seed, "mean": float(np.mean(by_seed)), "ci95": ci95}
    assert (W.verdict(g, "validation"), W.verdict(g, "test")) == (validation, test)


def write(folder: Path, model: str, k: int, change=lambda run: None) -> None:
    source = {"run8-ours": "run2-ours", "run9-ours": "run6-ours"}[model]
    run = json.loads((PAIRS / f"{source}-p{k}.json").read_text())
    change(run)
    (folder / f"{model}-p{k}.json").write_text(json.dumps(run))


def compare(tmp_path, monkeypatch, *more) -> dict:
    out = tmp_path / "out.json"
    argv = ["x", "--stage", "validation", "--old", str(PAIRS), "--new", str(tmp_path), "--out"]
    monkeypatch.setattr(sys, "argv", [*argv, str(out), *more])
    W.main()
    return json.loads(out.read_text())


def test_from_the_files(tmp_path, monkeypatch):
    def better(run):  # 40 failures become successes
        for r in [r for r in run["results"] if r["label"] != "success"][:40]:
            r["label"] = "success"

    for model in ("run8-ours", "run9-ours"):
        for k in (1, 2):
            write(tmp_path, model, k)
    same = compare(tmp_path, monkeypatch, "--stalls", str(RESULTS / "walk_fix/stalls.json.gz"))
    assert same["gains"]["mean"] == 0 and not same["passed"]
    # D-080's stalls of runs 2 and 6, and D-068's failures (177, 180, 176 and 172 of 256 solved)
    assert set(same["walks"]) == {"run2-ours", "run6-ours"}
    for model, failed in (("run2-ours", 512 - 177 - 180), ("run6-ours", 512 - 176 - 172)):
        w = same["walks"][model]
        assert w["failed_before_raise"] + w["failed_after_raise"] == failed
    for model in ("run8-ours", "run9-ours"):
        for k in (1, 2):
            write(tmp_path, model, k, better)
    out = compare(tmp_path, monkeypatch)
    assert out["gains"]["by_seed"] == pytest.approx([15.625, 15.625])
    assert out["passed"] and out["verdict"] == "GO to the test"
    assert [p["solved"] for p in out["models"]["run2-ours"]["passes"]] == [177, 180]


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r.update(policy_seed=3),
        lambda r: r.update(low_level="nvidia"),
        lambda r: r.update(condition={"name": "mass-3"}),
        lambda r: r["results"].pop(),
        lambda r: r["judge"].update(held_dist=0.2),
    ],
)
def test_another_kind_of_run_is_refused(tmp_path, monkeypatch, change):
    for model in ("run8-ours", "run9-ours"):
        for k in (1, 2):
            write(tmp_path, model, k)
    write(tmp_path, "run9-ours", 2, change)
    with pytest.raises(ValueError):
        compare(tmp_path, monkeypatch)


def test_how_the_walks_went():
    def row(label, up, after):
        return {"label": label, "arm_up_s": up, "speed": after and {"after": after}}

    w = W.walks([row("success", 9.0, None), row("success", 12.0, "realigned"),
                 row("timed_out", None, "no_arm"), row("knocked", 20.0, "still_off"),
                 row("dropped", 9.0, None)])  # fmt: skip
    assert w == {"episodes": 5, "stalled": 3, "realigned": 1, "still_off": 1, "no_arm": 1,
                 "failed_before_raise": 1, "failed_after_raise": 2}  # fmt: skip


def test_the_stalls_of_a_dump(tmp_path, monkeypatch):
    """Two robots, 180 steps: one stops 10 cm off and raises an arm there, one stands right."""
    seeds, n = [40000, 40001], 180
    objects = np.zeros((n, 2, len(L.OBJECT_NAMES), 3))
    for i, s in enumerate(seeds):
        objects[:, i, L.OBJECT_NAMES.index(L.sample(s).target_object)] = [0.0, 0.0, 0.8]
    spot = T.spots_of("ours")["R"]
    robots = [track([spot + off] * n, arm_at=150) for off in (0.10, 0.0)]
    joints = np.zeros((n, 2, 43))
    for i, r in enumerate(robots):
        joints[:, i, S.SHOULDERS] = r["shoulders"]
    dump = tmp_path / "run8-ours-p1-dump"
    dump.mkdir()
    np.savez(dump / "batch-0.npz", execute=15, chunk=np.zeros((n // 15, 2, 15, 35)),
             objects=np.array(L.OBJECT_NAMES), frame=np.arange(n // 15) * 15, seeds=seeds,
             step_pelvis=np.stack([r["pelvis"] for r in robots], 1),
             step_pelvis_quat=np.stack([r["quat"] for r in robots], 1), step_joints=joints,
             step_objects=objects)  # fmt: skip
    run = {"low_level": "ours", "fps": 50,
           "results": [{"seed": s, "label": x, "time_s": n * 0.02}
                       for s, x in zip(seeds, ("knocked", "success"), strict=True)]}  # fmt: skip
    (tmp_path / "run8-ours-p1.json").write_text(json.dumps(run))
    out = tmp_path / "stalls.json"
    monkeypatch.setattr(sys, "argv", ["x", "--results", str(tmp_path), "--dumps", str(tmp_path),
                                      "--runs", "run8-ours-p1", "--out", str(out)])  # fmt: skip
    T.main()
    d = json.loads(out.read_text())
    assert d["counts"]["run8-ours-p1"]["still_off"] == {"solved": 0, "failed": 1}
    assert sum(sum(v.values()) for v in d["counts"]["run8-ours-p1"].values()) == 1
