"""Part D's harder conditions: names, masses, kicks, the delay line and the choice of levels."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from pi_wbc.stage3 import conditions as C
from pi_wbc.stage3 import layout as L


def test_names() -> None:
    assert C.parse("normal") == C.Condition()
    assert C.parse("kick-1.0") == C.Condition(kick=1.0)
    assert C.parse("kick-1.0+floor-0.1+delay-60+mass-3") == C.Condition(1.0, 0.1, 60.0, 3.0)
    assert C.parse("delay-40").delay_steps == 8
    for bad in ("", "kick", "kick-0", "kick--1", "kick-1+kick-2", "wind-3", "delay-7", "mass-nan"):
        with pytest.raises(ValueError):
            C.parse(bad)


def test_mass_changes_only_the_masses() -> None:
    assert C.sample(50_003, C.parse("kick-1.0")) == L.sample(50_003)
    heavy, plain = C.sample(50_003, C.parse("mass-3")), L.sample(50_003)
    assert heavy.object_mass == pytest.approx([3 * m for m in plain.object_mass])
    a, b = heavy.to_dict(), plain.to_dict()
    assert a.pop("object_mass") != b.pop("object_mass")
    assert a == b


def test_kicks_depend_on_layout_and_number_only() -> None:
    kick = C.kick_of(40_000, 1, 1.5)
    assert np.linalg.norm(kick) == pytest.approx(1.5)
    assert np.array_equal(kick, C.kick_of(40_000, 1, 1.5))
    assert np.allclose(C.kick_of(40_000, 1, 0.5), kick / 3)
    assert not np.allclose(kick, C.kick_of(40_000, 2, 1.5))
    many = np.array([C.kick_of(s, 1, 1.0) for s in range(40_000, 42_000)])
    assert np.abs(many.mean(axis=0)).max() < 0.06  # no preferred direction


def test_applied_kicks_every_five_seconds_and_normal_touches_nothing() -> None:
    torch = pytest.importorskip("torch")

    class Robot:
        def __init__(self):
            self.data = type("D", (), {"root_vel_w": torch.ones(3, 6)})()
            self.writes = []

        def write_root_velocity_to_sim_index(self, root_velocity, env_ids):
            self.writes.append(root_velocity)

    def run(name):
        robot = Robot()
        base = type("B", (), {"scene": {"robot": robot}, "step_dt": 0.02})()
        applied = C.Applied(base, C.parse(name))
        applied.reset([7, 8, 9])
        at = []
        for k in range(800):
            n = len(robot.writes)
            applied.before_step(k)
            if len(robot.writes) > n:
                at.append(k)
        return robot, at

    robot, at = run("kick-1.0")
    assert at == [250, 500, 750]
    change = (robot.writes[1] - 1.0).numpy()
    assert np.allclose(change[:, :2], [C.kick_of(s, 2, 1.0) for s in (7, 8, 9)], atol=1e-6)
    assert np.all(change[:, 2:] == 0)
    assert torch.equal(robot.data.root_vel_w, torch.ones(3, 6))  # the state itself is not edited
    assert run("normal")[1] == []


@pytest.mark.parametrize("delay", [1, 4, 5, 8, 12])
def test_delay_line(delay: int) -> None:
    torch = pytest.importorskip("torch")
    from pi_wbc.delay import DelayLine

    start = torch.full((2, 1), -1.0)
    line = DelayLine(delay, 4, start)
    seen = []
    for action in range(6):
        targets = torch.full((2, 1), float(action))
        line.push(targets)
        targets += 100.0  # the caller may reuse its tensor
        seen += [line.read(k)[0, 0].item() for k in range(4)]
    want = [-1.0 if s < delay else float((s - delay) // 4) for s in range(24)]
    assert seen == want
    line.reset([1])
    assert line.read(0)[1, 0] == -1.0 and line.read(0)[0, 0] == want[20]


def test_delay_line_matches_stage_1_up_to_one_control_step() -> None:
    torch = pytest.importorskip("torch")
    from pi_wbc.delay import DelayLine

    before, now = torch.zeros(1, 3), torch.ones(1, 3)
    for delay in range(1, 5):
        line = DelayLine(delay, 4, before)
        line.push(now)
        for k in range(4):  # tasks.mdp.delayed_targets: the previous targets while k < delay
            assert torch.equal(line.read(k), before if k < delay else now)


# -- the choice of levels --------------------------------------------------------------------------

SPEC = importlib.util.spec_from_file_location(
    "condition_levels", Path(__file__).parents[1] / "scripts" / "condition_levels.py"
)
levels = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(levels)


def write_runs(folder: Path, labels) -> None:
    names = ["normal", *(x for xs in levels.LEVELS.values() for x in xs)]
    for c in levels.CONTROLLERS:
        for name in names:
            got = labels(c, name)
            j = {
                "condition": {"name": name}, "episodes": 96,
                "judge_success": 96 - sum(got.values()), "judge_labels": got,
                "results": [{"seed": 50_000 + i} for i in range(96)],
            }  # fmt: skip
            (folder / f"{c}-{name}.json").write_text(json.dumps(j))


def test_levels(tmp_path: Path) -> None:
    def labels(c, name):
        if name == "normal":
            return {"knocked_other": 4}
        kind = name.split("-")[0]
        rank = levels.LEVELS[kind].index(name)
        if kind == "kick":  # ours 90/75/50/..%, NVIDIA's lower: the second is nearest 70%
            return {"fell": [10, 24, 48, 60, 70, 80][rank] + (8 if c == "nvidia" else 0)}
        if kind == "floor":  # hardly matters
            return {"knocked_other": [4, 5, 9, 6][rank]}  # the hardest is not the lowest
        if kind == "mass":  # drops, through both
            return {"knocked_other": 4, "dropped": [2, 4, 8, 12, 30][rank]}
        return {"knocked_other": [6, 30, 60, 90][rank], "dropped": 2 if c == "nvidia" else 0}

    write_runs(tmp_path, labels)
    got = levels.choose(levels.load(tmp_path))
    assert got["kick"]["level"] == "kick-0.3" and not got["kick"]["tests_the_grip"]
    assert got["floor"]["level"] == "floor-0.1" and got["floor"]["too_mild"]
    assert got["delay"]["level"] == "delay-40" and not got["delay"]["too_mild"]
    assert got["mass"]["level"] == "mass-8" and got["mass"]["tests_the_grip"]


def test_levels_refuse_a_file_from_another_condition(tmp_path: Path) -> None:
    write_runs(tmp_path, lambda c, name: {})
    (tmp_path / "nvidia-kick-0.5.json").write_text((tmp_path / "nvidia-kick-1.0.json").read_text())
    with pytest.raises(ValueError, match=r"ran kick-1\.0"):
        levels.load(tmp_path)
