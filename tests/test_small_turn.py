"""The smallest-turn setting of the expert and the rule that judges it (D-075)."""

import importlib.util
import json
from pathlib import Path

import pytest
import torch

from pi_wbc.stage3 import navigate as nav
from pi_wbc.stage3.expert import ExpertParams, with_min_turn

SPEC = importlib.util.spec_from_file_location(
    "small_turn", Path(__file__).parents[1] / "scripts" / "small_turn.py"
)
S = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(S)


def test_only_the_smallest_turn_changes() -> None:
    old, new = ExpertParams(), with_min_turn(ExpertParams(), 0.3)
    assert (new.nav.min_turn, new.nav_bin.min_turn) == (0.3, 0.3)
    assert with_min_turn(new, 0.15) == old  # everything else, the bin's tolerances too, is kept
    pose, goal = torch.tensor([[0.0, 0.0, 0.11]]), torch.zeros(1, 3)  # where seed 3 stops
    assert nav.command(pose, goal, old.nav)[0][0, 2] == pytest.approx(-0.165)
    assert nav.command(pose, goal, new.nav)[0][0, 2] == pytest.approx(-0.3)


def solved() -> dict:
    d = {(c, k): (85, 85) for c in S.RUNS for k in S.CONDITIONS}
    return d | {("ours-s3", "normal"): (20, 85)}


@pytest.mark.parametrize(
    ("run", "passes", "fails"),
    [
        (("ours-s3", "normal"), (20, 72), (20, 71)),
        (("nvidia", "normal"), (95, 90), (95, 89)),
        (("ours-s3", "delay-50"), (75, 65), (75, 64)),
    ],
)
def test_rule(run, passes, fails) -> None:
    assert S.judge(solved()) == []
    assert S.judge(solved() | {run: passes}) == []
    assert len(S.judge(solved() | {run: fails})) == 1


def write(path: Path, controller: str, condition: str, turn: float, ok: int) -> None:
    low_level, folder = S.RUNS[controller]
    rows = [
        {"seed": s, "failed_in": None if i < ok else "align_obj",
         "judge": {"label": "success" if i < ok else "timed_out"}}
        for i, s in enumerate(S.SEEDS)
    ]  # fmt: skip
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({
        "low_level": low_level, "controller_run": f"logs/x/{folder}",
        "condition": {"name": condition}, "results": rows,
        "expert_params": {"nav": {"min_turn": turn}, "nav_bin": {"min_turn": turn}},
    }))  # fmt: skip


def test_reads_both_folders_and_refuses_a_wrong_file(tmp_path: Path, capsys) -> None:
    turn, dev = tmp_path / "turn", tmp_path / "dev"
    for c in S.RUNS:
        for k in S.CONDITIONS:
            stuck = (c, k) == ("ours-s3", "normal")
            first = c in ("ours-s1", "nvidia")  # already run in step 1
            old = dev / f"{c}-{k}.json" if first else turn / f"{c}-{k}-0.15.json"
            write(old, c, k, 0.15, 20 if stuck else 90)
            write(turn / f"{c}-{k}-0.3.json", c, k, 0.3, 88)
    args = ["--results", str(turn), "--before", str(dev), "--out", str(tmp_path / "o.json")]
    S.main(args)
    out = capsys.readouterr().out
    assert "RULE: PASSED" in out
    assert "ours-s3   20 ->  88" in out and "stuck 76 -> 8" in out
    assert json.loads((tmp_path / "o.json").read_text())["passed"] is True
    write(turn / "nvidia-normal-0.3.json", "nvidia", "normal", 0.15, 88)  # the setting was lost
    with pytest.raises(ValueError, match=r"turn at the object is 0.15, not 0.3"):
        S.main(args)
