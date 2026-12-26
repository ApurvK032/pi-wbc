"""Part D's main comparison and the rules that judge it (D-074)."""

import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "main_test", Path(__file__).parents[1] / "scripts" / "main_test.py"
)
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)


def counts(**changes: int) -> dict:
    """Every randomized seed solves 200 and every partner 190, except where changed."""
    d = {(k, c): 190 if k.startswith("plain") else 200 for k in M.RUNS for c in M.CONDITIONS}
    return d | {tuple(key.split("__")): value for key, value in changes.items()}


def test_a_claim_needs_all_three_seeds_ahead() -> None:
    assert all(v["all_three_ahead"] for v in M.verdicts(counts()).values())
    for level in (190, 180):  # a tie is not a lead either
        d = counts() | {("ours-s2", "mass-6"): level}
        assert [c for c, v in M.verdicts(d).items() if not v["all_three_ahead"]] == ["mass-6"]


def test_losses_are_from_each_controllers_own_normal_result() -> None:
    v = M.verdicts(counts() | {("ours-s1", "delay-50"): 150, ("plain-s1", "delay-50"): 100})
    assert v["delay-50"]["losses_from_normal"] == [[50, 90], [0, 0], [0, 0]]
    assert v["delay-50"]["leads"] == [50, 10, 10]
    assert v["delay-50"]["ahead_in_normal_too"]


def test_paired_counts_and_exact_test() -> None:
    r = M.paired({1, 2, 3, 4, 5, 6}, {6, 7})
    assert (r["only_first"], r["only_second"], r["difference"]) == (5, 1, 4)
    assert r["p"] == pytest.approx(2 * (1 + 6) / 64)
    assert M.paired({1}, {1})["p"] == 1.0


def result(controller: str, condition: str, turn: float = M.TURN) -> dict:
    low_level, folder = M.RUNS[controller]
    return {
        "low_level": low_level,
        "controller_run": f"logs/{folder}",
        "checkpoint": M.LAST,
        "condition": {"name": condition},
        "expert_params": {"nav": {"min_turn": turn}, "nav_bin": {"min_turn": turn}},
        "provenance": {"git": {"commit": "a" * 40, "dirty": False}, "gpus": [{"name": "GPU"}]},
        "results": [{"seed": s, "judge": {"label": "success"}} for s in M.SEEDS],
    }


def test_a_file_that_is_another_run_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "x.json"
    path.write_text(json.dumps(result("ours-s1", "normal")))
    M.load(path, "ours-s1", "normal", M.TURN)
    for wrong in (
        ("plain-s1", "normal", 0.3),
        ("ours-s1", "mass-6", 0.3),
        ("ours-s1", "normal", 0.15),
    ):
        with pytest.raises(ValueError):
            M.load(path, *wrong)


def test_no_verdict_while_runs_are_missing(tmp_path: Path) -> None:
    for controller in M.RUNS:
        for condition in M.CONDITIONS:
            text = json.dumps(result(controller, condition))
            (tmp_path / f"{controller}-{condition}.json").write_text(text)
    out = tmp_path / "out" / "main_test.json"
    M.main(["--results", str(tmp_path), "--out", str(out)])
    d = json.loads(out.read_text())
    assert d["missing"] == [] and not d["rule"]["normal"]["all_three_ahead"]  # all level
    (tmp_path / "plain-s3-mass-6.json").unlink()
    M.main(["--results", str(tmp_path), "--out", str(out)])
    d = json.loads(out.read_text())
    assert d["missing"] == ["plain-s3-mass-6.json"] and d["rule"] is None
